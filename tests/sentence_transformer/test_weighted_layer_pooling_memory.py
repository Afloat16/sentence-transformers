from __future__ import annotations

from copy import deepcopy
from types import MethodType

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer, WeightedLayerPooling


def _stack_all_layers(self, features):
    layers = torch.stack(features["all_layer_embeddings"])[self.layer_start :]
    weights = self.layer_weights[:, None, None, None].expand(layers.size())
    features["token_embeddings"] = (weights * layers).sum(dim=0) / self.layer_weights.sum()
    return features


@pytest.mark.parametrize("selected_dtype", [torch.float16, torch.float32])
def test_weighted_pooling_preserves_hidden_state_dtype_promotion(selected_dtype):
    layers = [torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)]
    layers += [torch.randn(2, 5, 8, dtype=selected_dtype, requires_grad=True) for _ in range(3)]
    pooling = WeightedLayerPooling(8, num_hidden_layers=3, layer_start=1).to(dtype=selected_dtype)
    reference = deepcopy(pooling)
    expected = _stack_all_layers(reference, {"all_layer_embeddings": layers})["token_embeddings"]
    actual = pooling({"all_layer_embeddings": layers})["token_embeddings"]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual_grads = torch.autograd.grad(actual.square().mean(), (*layers[1:], pooling.layer_weights), retain_graph=True)
    expected_grads = torch.autograd.grad(expected.square().mean(), (*layers[1:], reference.layer_weights))
    torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("layer_start", [4, 12])
def test_weighted_pooling_does_not_retain_unselected_layer_copies(container, layer_start):
    layers = container(torch.randn(2, 5, 8, requires_grad=True) for _ in range(13))
    pooling = WeightedLayerPooling(8, num_hidden_layers=12, layer_start=layer_start)
    saved = []

    def pack(tensor):
        saved.append(tensor.untyped_storage().nbytes())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        output = pooling({"all_layer_embeddings": layers})["token_embeddings"]
        output.sum().backward()

    selected_bytes = (13 - layer_start) * layers[0].numel() * layers[0].element_size()
    assert max(saved) <= selected_bytes
    assert pooling.layer_weights.grad is not None
    assert all(layer.grad is not None for layer in layers[layer_start:])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("layer_start", [0, 4, 12])
def test_weighted_pooling_preserves_values_and_gradients(dtype, layer_start):
    torch.manual_seed(31)
    layers = [torch.randn(2, 5, 8, dtype=dtype, requires_grad=True) for _ in range(13)]
    pooling = WeightedLayerPooling(8, num_hidden_layers=12, layer_start=layer_start).to(dtype=dtype)
    with torch.no_grad():
        pooling.layer_weights.copy_(torch.rand_like(pooling.layer_weights) + 0.1)
    reference = deepcopy(pooling)
    reference_layers = [layer.detach().clone().requires_grad_() for layer in layers]
    actual = pooling({"all_layer_embeddings": layers})["token_embeddings"]
    expected = _stack_all_layers(reference, {"all_layer_embeddings": reference_layers})["token_embeddings"]
    actual.square().mean().backward()
    expected.square().mean().backward()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(pooling.layer_weights.grad, reference.layer_weights.grad, rtol=0, atol=0)
    for layer, reference_layer in zip(layers[layer_start:], reference_layers[layer_start:]):
        torch.testing.assert_close(layer.grad, reference_layer.grad, rtol=0, atol=0)


def test_weighted_pooling_native_bert_training_matches_full_stack(tmp_path):
    vocab = ["[PAD]", "[UNK]", "red", "blue", "green", "car", "boat"]
    tokenizer = Tokenizer(models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", model_max_length=32
    ).save_pretrained(tmp_path)
    torch.manual_seed(13)
    BertModel(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=6,
            num_attention_heads=4,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            output_hidden_states=True,
        )
    ).save_pretrained(tmp_path)
    model = SentenceTransformer(
        modules=[Transformer(str(tmp_path)), WeightedLayerPooling(32, num_hidden_layers=6, layer_start=4), Pooling(32)]
    ).train()
    reference = deepcopy(model)
    reference[1].forward = MethodType(_stack_all_layers, reference[1])
    sentences = ["red car", "blue boat", "green red car", "boat"]
    actual = model(model.preprocess(sentences))["sentence_embedding"]
    expected = reference(reference.preprocess(sentences))["sentence_embedding"]
    actual.square().mean().backward()
    expected.square().mean().backward()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual_grads = {name: parameter.grad for name, parameter in model.named_parameters() if parameter.grad is not None}
    expected_grads = {
        name: parameter.grad for name, parameter in reference.named_parameters() if parameter.grad is not None
    }
    assert actual_grads and any(torch.count_nonzero(grad) for grad in actual_grads.values())
    torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)
