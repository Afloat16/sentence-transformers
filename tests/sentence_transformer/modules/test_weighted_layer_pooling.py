from __future__ import annotations

from copy import deepcopy
from types import MethodType

import pytest
import torch

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, WeightedLayerPooling


def _reference_forward(self, features):
    layers = torch.stack(features["all_layer_embeddings"])[self.layer_start :]
    weights = self.layer_weights[:, None, None, None].expand_as(layers)
    features["token_embeddings"] = (weights * layers).sum(dim=0) / self.layer_weights.sum()
    return features


@pytest.mark.parametrize("layer_start", [0, 4, 12, -2])
@pytest.mark.parametrize(
    ("embedding_dtype", "weight_dtype"),
    [
        (torch.float32, torch.float32),
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float32),
        (torch.float32, torch.float64),
    ],
)
def test_weighted_layer_pooling_output_and_gradients(layer_start, embedding_dtype, weight_dtype):
    generator = torch.Generator().manual_seed(42)
    layers = [
        torch.randn(2, 8, 7, generator=generator, dtype=embedding_dtype).transpose(1, 2).requires_grad_()
        for _ in range(13)
    ]
    weights = torch.nn.Parameter(torch.linspace(0.5, 1.5, len(layers[layer_start:]), dtype=weight_dtype))
    pooling = WeightedLayerPooling(8, num_hidden_layers=12, layer_start=layer_start, layer_weights=weights)

    reference = _reference_forward(pooling, {"all_layer_embeddings": layers})["token_embeddings"]
    actual = pooling({"all_layer_embeddings": layers})["token_embeddings"]
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    direction = torch.randn(actual.shape, generator=generator, dtype=actual.dtype)
    reference_grads = torch.autograd.grad(reference, [weights, *layers], direction)
    actual_grads = torch.autograd.grad(actual, [weights, *layers], direction, allow_unused=True)
    for actual_grad, reference_grad in zip(actual_grads, reference_grads):
        if actual_grad is None:
            assert torch.count_nonzero(reference_grad) == 0
        else:
            torch.testing.assert_close(actual_grad, reference_grad, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("excluded_dtype", "selected_dtype", "weight_dtype"),
    [
        (torch.float64, torch.float32, torch.float32),
        (torch.float32, torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float16, torch.float16),
    ],
)
def test_weighted_layer_pooling_preserves_excluded_layer_dtype(excluded_dtype, selected_dtype, weight_dtype):
    generator = torch.Generator().manual_seed(42)
    layers = [torch.randn(2, 7, 8, generator=generator, dtype=excluded_dtype).requires_grad_()]
    layers.extend(torch.randn(2, 7, 8, generator=generator, dtype=selected_dtype).requires_grad_() for _ in range(2))
    weights = torch.nn.Parameter(torch.tensor([0.5, 1.5], dtype=weight_dtype))
    pooling = WeightedLayerPooling(8, num_hidden_layers=2, layer_start=1, layer_weights=weights)

    reference = _reference_forward(pooling, {"all_layer_embeddings": layers})["token_embeddings"]
    actual = pooling({"all_layer_embeddings": layers})["token_embeddings"]
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    reference_grads = torch.autograd.grad(reference.square().mean(), [weights, *layers[1:]])
    actual_grads = torch.autograd.grad(actual.square().mean(), [weights, *layers[1:]])
    for actual_grad, reference_grad in zip(actual_grads, reference_grads):
        torch.testing.assert_close(actual_grad, reference_grad, rtol=0, atol=0)


@pytest.mark.parametrize("autocast_enabled", [False, True])
def test_weighted_layer_pooling_native_model(stsb_bert_tiny_model, autocast_enabled):
    transformer = stsb_bert_tiny_model[0]
    transformer.auto_model.config.output_hidden_states = True
    model = SentenceTransformer(
        modules=[transformer, WeightedLayerPooling(128, num_hidden_layers=2, layer_start=1), Pooling(128)],
        device="cpu",
    ).eval()
    reference_model = deepcopy(model)
    reference_model[1].forward = MethodType(_reference_forward, reference_model[1])
    texts = ["A person is riding a bicycle.", "Two people are walking along a river."]
    features = model.preprocess(texts)

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast_enabled):
        reference = reference_model(dict(features))["sentence_embedding"]
        actual = model(dict(features))["sentence_embedding"]
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    reference.square().mean().backward()
    actual.square().mean().backward()
    for (name, parameter), (_, reference_parameter) in zip(
        model.named_parameters(), reference_model.named_parameters()
    ):
        if reference_parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, reference_parameter.grad, rtol=0, atol=0, msg=name)
