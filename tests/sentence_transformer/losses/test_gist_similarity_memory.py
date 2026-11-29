from __future__ import annotations

from copy import deepcopy
from types import MethodType

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import CachedGISTEmbedLoss, GISTEmbedLoss
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer


@pytest.fixture
def local_gist_model(tmp_path):
    vocab = ["[PAD]", "[UNK]", "red", "green", "blue", "car", "train", "boat", "fast", "slow"]
    tokenizer = Tokenizer(models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", model_max_length=32
    ).save_pretrained(tmp_path)
    torch.manual_seed(17)
    BertModel(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
    ).save_pretrained(tmp_path)
    model = SentenceTransformer(modules=[Transformer(str(tmp_path)), Pooling(16)])
    model.model_card_data.generate_widget_examples = False
    return model


def _loss_without_models(loss_class):
    loss = loss_class.__new__(loss_class)
    torch.nn.Module.__init__(loss)
    loss.similarity_fct = torch.nn.CosineSimilarity(dim=-1)
    return loss


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
def test_gist_similarity_does_not_save_pairwise_embedding_copies(loss_class):
    anchors = torch.randn(24, 48, requires_grad=True)
    candidates = torch.randn(31, 48, requires_grad=True)
    saved_sizes = []

    def pack(tensor):
        saved_sizes.append(tensor.numel())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        scores = _loss_without_models(loss_class).sim_matrix(anchors, candidates)
        scores.sum().backward()

    # Saving the normalized rows and output matrix is sufficient. A pairwise copy has
    # 24 * 31 * 48 elements and grows with the product of both batch sizes and dimension.
    assert max(saved_sizes) <= anchors.numel() + candidates.numel() + scores.numel()
    assert anchors.grad is not None and candidates.grad is not None


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("autocast", [False, True])
def test_gist_similarity_preserves_cosine_values_and_gradients(loss_class, dtype, autocast):
    generator = torch.Generator().manual_seed(23)
    anchors = torch.randn(7, 13, generator=generator, dtype=dtype)
    candidates = torch.randn(9, 13, generator=generator, dtype=dtype)
    if dtype in (torch.float32, torch.float64):
        anchors[0] = 0
        anchors[1] *= 1e-10
        candidates[0] *= 1e-10
    anchors.requires_grad_()
    candidates.requires_grad_()
    weights = torch.randn(7, 9, generator=generator, dtype=dtype)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        actual = _loss_without_models(loss_class).sim_matrix(anchors, candidates)
        expected = torch.nn.functional.cosine_similarity(anchors[:, None], candidates[None], dim=-1)
    actual_grads = torch.autograd.grad((actual * weights).sum(), (anchors, candidates), retain_graph=True)
    expected_grads = torch.autograd.grad((expected * weights).sum(), (anchors, candidates))
    # Matrix products and elementwise reductions round differently in reduced precision.
    tolerance = 4 * torch.finfo(dtype).eps if dtype in (torch.float16, torch.bfloat16) else None
    kwargs = {"rtol": tolerance, "atol": tolerance} if tolerance is not None else {}
    torch.testing.assert_close(actual, expected, **kwargs)
    torch.testing.assert_close(actual_grads, expected_grads, **kwargs)


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
def test_gist_similarity_promotes_mixed_input_dtypes(loss_class):
    anchors = torch.randn(4, 11, dtype=torch.float32, requires_grad=True)
    candidates = torch.randn(5, 11, dtype=torch.float64, requires_grad=True)
    actual = _loss_without_models(loss_class).sim_matrix(anchors, candidates)
    expected = torch.nn.functional.cosine_similarity(anchors[:, None], candidates[None], dim=-1)
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual.sum(), (anchors, candidates), retain_graph=True)
    expected_grads = torch.autograd.grad(expected.sum(), (anchors, candidates))
    torch.testing.assert_close(actual_grads, expected_grads)


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
def test_gist_training_matches_broadcast_cosine(local_gist_model, loss_class):
    model = local_gist_model.train()
    guide = deepcopy(model).eval()
    kwargs = {"mini_batch_size": 2} if loss_class is CachedGISTEmbedLoss else {}
    loss = loss_class(model, guide, temperature=0.5, **kwargs)
    reference = deepcopy(loss)

    def broadcast_cosine(self, anchors, candidates):
        return self.similarity_fct(anchors[:, None], candidates[None])

    reference.sim_matrix = MethodType(broadcast_cosine, reference)
    columns = [
        ["red car", "green train", "blue boat"],
        ["fast red car", "slow green train", "fast blue boat"],
        ["blue train", "red boat", "green car"],
    ]
    actual = loss([model.preprocess(column) for column in columns], labels=None)
    expected = reference([reference.model.preprocess(column) for column in columns], labels=None)
    actual.backward()
    expected.backward()
    torch.testing.assert_close(actual, expected)
    actual_grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    expected_grads = {name: p.grad for name, p in reference.model.named_parameters() if p.grad is not None}
    assert actual_grads and any(torch.count_nonzero(grad) for grad in actual_grads.values())
    torch.testing.assert_close(actual_grads, expected_grads, rtol=2e-4, atol=2e-6)
