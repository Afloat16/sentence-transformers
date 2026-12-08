from __future__ import annotations

import math
from copy import deepcopy

import pytest
import torch

import sentence_transformers.sentence_transformer.losses.gist_embed as ge
from sentence_transformers.sentence_transformer.losses import CachedGISTEmbedLoss, GISTEmbedLoss


def _make_loss(margin: float) -> GISTEmbedLoss:
    """Build a GISTEmbedLoss without loading real models.

    ``forward`` encodes via ``self.model`` / ``self.guide``. We replace both with a fake
    that returns precomputed embeddings carried on the feature dict, so no model is needed.
    """
    obj = GISTEmbedLoss.__new__(GISTEmbedLoss)
    torch.nn.Module.__init__(obj)
    obj.temperature = 0.01
    obj.similarity_fct = torch.nn.CosineSimilarity(dim=-1)
    obj.margin_strategy = "absolute"
    obj.margin = margin
    obj.contrast_anchors = True
    obj.contrast_positives = True
    obj.gather_across_devices = True
    obj.must_retokenize = False
    obj.cross_entropy_loss = torch.nn.CrossEntropyLoss()

    fake = lambda sentence_feature: {"sentence_embedding": sentence_feature["sentence_embedding"]}
    obj.model = fake
    obj.guide = fake
    return obj


@pytest.fixture
def simulate_rank1_world2(monkeypatch):
    """Run the rank=1/world=2 gather path in a single process: ``all_gather_with_grad``
    prepends a deterministic rank-0 block, and the rank is reported as 1 (offset = batch_size).
    """
    per = 3

    def fake_gather(tensor: torch.Tensor) -> torch.Tensor:
        g = torch.Generator().manual_seed(1234)
        rank0_block = torch.randn(per, tensor.size(1), generator=g)
        return torch.cat([rank0_block, tensor], dim=0)

    monkeypatch.setattr(ge, "all_gather_with_grad", fake_gather)
    monkeypatch.setattr(ge, "get_rank", lambda: 1)
    return per


def _features(per: int, dim: int = 16, seed: int = 7):
    g = torch.Generator().manual_seed(seed)
    anchors = torch.randn(per, dim, generator=g)
    positives = torch.randn(per, dim, generator=g)
    return [{"sentence_embedding": anchors}, {"sentence_embedding": positives}]


def test_gather_rank1_positive_not_masked_with_margin(simulate_rank1_world2):
    """Regression for the rank>0 positive-mask offset bug in the non-cached GISTEmbedLoss.

    The old ``torch.eye(*shape)`` mask protects columns [0..batch-1], but on rank 1 each
    anchor's positive is at gathered column ``offset + row``. With ``margin > 0`` the unprotected
    positive is masked to -inf, the CE-target logit becomes -inf, and the loss is +inf. The
    offset-aware mask keeps it finite.
    """
    per = simulate_rank1_world2
    loss = _make_loss(margin=0.1)(_features(per), labels=None)
    assert torch.isfinite(loss), f"rank>0 loss must be finite, got {loss.item()}"


def test_gather_rank1_margin_zero_baseline(simulate_rank1_world2):
    """Sanity baseline: with margin=0 the positive equals its own threshold and is not
    suppressed regardless of the mask, so the loss is finite both before and after the fix.
    """
    per = simulate_rank1_world2
    loss = _make_loss(margin=0.0)(_features(per), labels=None)
    assert torch.isfinite(loss)


def test_positive_mask_protects_ce_target_column(simulate_rank1_world2):
    """Drive the real loss and assert it protects exactly the CE-target column.

    We capture the (masked) score matrix the loss feeds to cross-entropy and check that every
    anchor's CE-target logit survived suppression (is finite). With the old offset-unaware
    ``torch.eye`` mask, on rank 1 that column is set to -inf, so this fails on the pre-fix code.
    """
    per = simulate_rank1_world2
    loss_fn = _make_loss(margin=0.1)

    captured = []
    real_ce = loss_fn.cross_entropy_loss

    def capturing_ce(scores, labels):
        captured.append((scores, labels))
        return real_ce(scores, labels)

    # cross_entropy_loss is registered as an nn.Module child, so drop it before assigning a plain callable.
    del loss_fn.cross_entropy_loss
    loss_fn.cross_entropy_loss = capturing_ce

    loss = loss_fn(_features(per), labels=None)

    assert captured, "cross-entropy was never called"
    for scores, labels in captured:
        target_logits = scores[torch.arange(scores.size(0)), labels]
        assert torch.isfinite(target_logits).all(), (
            f"each anchor's CE-target logit must survive masking, got {target_logits.tolist()}"
        )
    assert torch.isfinite(loss)


@pytest.mark.parametrize("identical_pairs", [False, True])
def test_gather_rank1_matches_global_batch(simulate_rank1_world2, identical_pairs):
    per = simulate_rank1_world2
    features = _features(per)
    for feature, guide_feature in zip(features, _features(per, seed=13)):
        feature["guide_embedding"] = guide_feature["sentence_embedding"]
    if identical_pairs:
        features[1] = {key: value.clone() for key, value in features[0].items()}
    global_features = [{key: ge.all_gather_with_grad(value) for key, value in feature.items()} for feature in features]
    loss_fn = _make_loss(margin=0.0)
    loss_fn.guide = lambda feature: {"sentence_embedding": feature["guide_embedding"]}
    loss_fn.temperature = 1.0
    loss_fn.cross_entropy_loss = torch.nn.CrossEntropyLoss(reduction="none")

    gathered = loss_fn(features, labels=None)
    loss_fn.gather_across_devices = False
    reference = loss_fn(global_features, labels=None)[per:]

    torch.testing.assert_close(gathered, reference)


def _make_relative_loss(margin: float) -> GISTEmbedLoss:
    """relative-margin GISTEmbedLoss with no gather/contrast, fed precomputed embeddings (#3819)."""
    obj = GISTEmbedLoss.__new__(GISTEmbedLoss)
    torch.nn.Module.__init__(obj)
    obj.temperature = 0.01
    obj.similarity_fct = torch.nn.CosineSimilarity(dim=-1)
    obj.margin_strategy = "relative"
    obj.margin = margin
    obj.contrast_anchors = False
    obj.contrast_positives = False
    obj.gather_across_devices = False
    obj.must_retokenize = False
    obj.cross_entropy_loss = torch.nn.CrossEntropyLoss()

    fake = lambda sentence_feature: {"sentence_embedding": sentence_feature["sentence_embedding"]}
    obj.model = fake
    obj.guide = fake
    return obj


def _negative_score_features():
    """anchor0's positive has a negative cosine (-0.50). A non-paired candidate (column 1) is
    *more* similar (-0.49). anchor1 is paired with that candidate (diagonal cosine 1.0)."""
    a0 = [1.0, 0.0, 0.0]
    p0 = [-0.50, math.sqrt(1 - 0.50**2), 0.0]  # cos(a0, p0) = -0.50
    p1 = [-0.49, 0.0, math.sqrt(1 - 0.49**2)]  # cos(a0, p1) = -0.49 (more similar than the positive)
    a1 = p1  # cos(a1, p1) = 1.0
    anchors = torch.tensor([a0, a1])
    positives = torch.tensor([p0, p1])
    return [{"sentence_embedding": anchors}, {"sentence_embedding": positives}]


def test_relative_margin_negative_positive_score_suppresses_closer_negative():
    """Regression for #3819 in GISTEmbedLoss: with ``margin_strategy="relative"`` and a negative
    positive-pair score, a candidate more similar to the anchor than the positive must still be
    suppressed. The old ``positive * (1 - margin)`` threshold rises for negative scores and lets
    it through, filtering less than ``margin=0``."""
    loss_fn = _make_relative_loss(margin=0.05)

    captured = []
    real_ce = loss_fn.cross_entropy_loss

    def capturing_ce(scores, labels):
        captured.append(scores)
        return real_ce(scores, labels)

    del loss_fn.cross_entropy_loss
    loss_fn.cross_entropy_loss = capturing_ce

    loss = loss_fn(_negative_score_features(), labels=None)

    assert captured, "cross-entropy was never called"
    scores = captured[0]
    # anchor0's closer-than-positive candidate (column 1) must be suppressed to -inf.
    assert scores[0, 1].item() == float("-inf"), f"closer negative must be masked, got {scores[0, 1].item()}"
    # the true positive (CE target) must survive masking, and the loss stays finite.
    assert torch.isfinite(scores[0, 0]) and torch.isfinite(loss)


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
def test_self_pairs_are_excluded_when_guide_scores_tie(loss_class, stsb_bert_tiny_model) -> None:
    model = stsb_bert_tiny_model.to("cpu").eval()
    loss_fn = loss_class(model, guide=model)
    features = [model.preprocess(["A man is playing a guitar."]) for _ in range(2)]

    loss = loss_fn(features, labels=None)
    loss.backward()

    assert loss.item() == 0.0


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scale", [1.0, 1e-10, 0.0])
def test_gist_similarity_matches_broadcast_cosine(loss_class, dtype, scale) -> None:
    loss_fn = _make_loss(margin=0.0)
    generator = torch.Generator().manual_seed(42)
    # Different row counts also cover local anchors against gathered candidates.
    anchors = (torch.randn(16, 5, generator=generator, dtype=dtype).T * scale).requires_grad_()
    candidates = (torch.randn(16, 7, generator=generator, dtype=dtype).T * scale).requires_grad_()
    weights = torch.randn(5, 7, generator=generator, dtype=dtype)

    expected = loss_fn.similarity_fct(anchors.unsqueeze(1), candidates.unsqueeze(0))
    actual = loss_class.sim_matrix(loss_fn, anchors, candidates)
    expected_gradients = torch.autograd.grad((expected * weights).sum(), (anchors, candidates), retain_graph=True)
    actual_gradients = torch.autograd.grad((actual * weights).sum(), (anchors, candidates))

    torch.testing.assert_close(actual, expected)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gist_similarity_preserves_autocast_precision(loss_class, dtype) -> None:
    loss_fn = _make_loss(margin=0.0)
    generator = torch.Generator().manual_seed(42)
    anchors = torch.randn(5, 128, generator=generator, dtype=dtype, requires_grad=True)
    candidates = torch.randn(7, 128, generator=generator, dtype=dtype, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = loss_fn.similarity_fct(anchors.unsqueeze(1), candidates.unsqueeze(0))
        actual = loss_class.sim_matrix(loss_fn, anchors, candidates)

    assert actual.dtype == expected.dtype
    torch.testing.assert_close(
        actual,
        expected,
        atol=1e-3 if dtype == torch.bfloat16 else 1e-7,
        rtol=1.6e-2 if dtype == torch.bfloat16 else 1e-5,
    )


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_gist_guide_similarity_is_unchanged(loss_class, requires_grad) -> None:
    loss_fn = _make_loss(margin=0.0)
    generator = torch.Generator().manual_seed(42)
    anchors = torch.randn(5, 128, generator=generator, requires_grad=requires_grad)
    candidates = torch.randn(7, 128, generator=generator, requires_grad=requires_grad)
    with torch.no_grad():
        expected = loss_fn.similarity_fct(anchors.unsqueeze(1), candidates.unsqueeze(0))
        actual = loss_class.sim_matrix(loss_fn, anchors, candidates)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if not requires_grad:
        torch.testing.assert_close(loss_class.sim_matrix(loss_fn, anchors, candidates), expected, rtol=0, atol=0)


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
def test_gist_similarity_keeps_custom_cosine(loss_class) -> None:
    class ShiftedCosine(torch.nn.CosineSimilarity):
        def forward(self, first, second):
            return super().forward(first, second) + 1

    loss_fn = _make_loss(margin=0.0)
    loss_fn.similarity_fct = ShiftedCosine(dim=-1, eps=1e-3)
    anchors, candidates = (feature["sentence_embedding"] for feature in _features(3))
    expected = loss_fn.similarity_fct(anchors.unsqueeze(1), candidates.unsqueeze(0))
    torch.testing.assert_close(loss_class.sim_matrix(loss_fn, anchors, candidates), expected)


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
@pytest.mark.parametrize("eps", [1e-8, 1e-3])
def test_gist_similarity_preserves_mixed_dtype_and_epsilon(loss_class, eps) -> None:
    loss_fn = _make_loss(margin=0.0)
    loss_fn.similarity_fct = torch.nn.CosineSimilarity(dim=-1, eps=eps)
    generator = torch.Generator().manual_seed(42)
    anchors = (torch.randn(5, 16, generator=generator, dtype=torch.float32) * 1e-4).requires_grad_()
    candidates = (torch.randn(7, 16, generator=generator, dtype=torch.float64) * 1e-4).requires_grad_()
    expected = loss_fn.similarity_fct(anchors.unsqueeze(1), candidates.unsqueeze(0))
    actual = loss_class.sim_matrix(loss_fn, anchors, candidates)
    assert actual.dtype == expected.dtype == torch.float64
    torch.testing.assert_close(actual, expected)
    expected_gradients = torch.autograd.grad(expected.sum(), (anchors, candidates), retain_graph=True)
    actual_gradients = torch.autograd.grad(actual.sum(), (anchors, candidates))
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
def test_gist_similarity_backward_storage(loss_class) -> None:
    loss_fn = _make_loss(margin=0.0)
    anchors = torch.randn(32, 128, requires_grad=True)
    candidates = torch.randn(64, 128, requires_grad=True)
    saved_storage = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        saved_storage[storage.data_ptr()] = storage.nbytes()
        return tensor.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        scores = loss_class.sim_matrix(loss_fn, anchors, candidates)
    scores.sum().backward()

    # Scoring should retain row embeddings, not a copy per anchor/candidate pair.
    embedding_bytes = (anchors.numel() + candidates.numel()) * anchors.element_size()
    assert sum(saved_storage.values()) < 5 * embedding_bytes


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
def test_gist_matrix_scoring_matches_broadcast_training(loss_class, stsb_bert_tiny_model, tmp_path) -> None:
    from datasets import Dataset

    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from tests.sentence_transformer.losses.utils import disable_dropout

    model = stsb_bert_tiny_model.to("cpu")
    disable_dropout(model)
    dataset = Dataset.from_dict(
        {
            "anchor": ["What are pandas?", "What is the capital of France?", "How do birds fly?", "Why does it rain?"],
            "positive": [
                "Pandas are a kind of bear.",
                "Paris is the capital of France.",
                "Birds use wings.",
                "Clouds release water.",
            ],
        }
    )
    results = []
    for use_broadcast in (True, False):
        student, guide = deepcopy(model), deepcopy(model)
        loss = loss_class(student, guide=guide)
        if use_broadcast:
            loss.sim_matrix = lambda first, second: loss.similarity_fct(first.unsqueeze(1), second.unsqueeze(0))
        trainer = SentenceTransformerTrainer(
            model=student,
            loss=loss,
            train_dataset=dataset,
            args=SentenceTransformerTrainingArguments(
                output_dir=str(tmp_path / str(use_broadcast)),
                use_cpu=True,
                max_steps=2,
                per_device_train_batch_size=4,
                optim="sgd",
                learning_rate=1e-3,
                save_strategy="no",
                logging_strategy="no",
                report_to=[],
                disable_tqdm=True,
            ),
        )
        result = trainer.train()
        assert result.global_step == 2
        results.append(
            (
                result.training_loss,
                {name: parameter.detach().clone() for name, parameter in student.named_parameters()},
            )
        )

    assert results[0][0] == pytest.approx(results[1][0], rel=1e-4, abs=1e-5)
    assert any(not torch.equal(parameter, results[0][1][name]) for name, parameter in model.named_parameters())
    for name, parameter in results[0][1].items():
        torch.testing.assert_close(parameter, results[1][1][name], rtol=1e-5, atol=1e-6, msg=name)
