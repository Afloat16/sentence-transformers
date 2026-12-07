from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from datasets import Dataset
from transformers import TrainerCallback

from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.sentence_transformer.losses import CachedGISTEmbedLoss, GISTEmbedLoss


@pytest.fixture(params=[GISTEmbedLoss, CachedGISTEmbedLoss])
def gist_loss(request, stsb_bert_tiny_model):
    model = stsb_bert_tiny_model.to("cpu")
    return request.param(model, guide=model)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("autocast", [False, True])
def test_similarity_matches_cosine_values_and_gradients(gist_loss, dtype, autocast):
    generator = torch.Generator().manual_seed(21)
    # Slices also cover the non-contiguous embeddings used by loss decorators.
    first = torch.randn(13, 50, generator=generator, dtype=dtype)[:, ::2].requires_grad_()
    second = torch.randn(17, 50, generator=generator, dtype=dtype)[:, ::2].requires_grad_()
    with torch.no_grad():
        first[0].zero_()
        first[1].mul_(1e-9)
        second[1].mul_(1e-9)

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        expected = torch.nn.functional.cosine_similarity(first.unsqueeze(1), second.unsqueeze(0), dim=-1)
        actual = gist_loss.sim_matrix(first, second)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    expected_grads = torch.autograd.grad(expected.sum(), (first, second))
    actual_grads = torch.autograd.grad(actual.sum(), (first, second))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-5, atol=1e-6, equal_nan=True)


def test_similarity_saves_vectors_without_pairwise_copies(gist_loss):
    first = torch.randn(32, 128, requires_grad=True)
    second = torch.randn(47, 128, requires_grad=True)
    saved_storages = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        saved_storages[storage.data_ptr()] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        gist_loss.sim_matrix(first, second).sum().backward()

    # Both input vectors, their norms, and their normalized copies fit in this
    # linear budget; the previous pairwise normalized copies do not.
    input_bytes = (first.numel() + second.numel()) * first.element_size()
    assert sum(saved_storages.values()) < 4 * input_bytes


class _ScaledCosine(torch.nn.CosineSimilarity):
    def forward(self, first, second):
        return 2 * super().forward(first, second)


@pytest.mark.parametrize(
    "similarity_fct",
    [torch.nn.CosineSimilarity(dim=-1, eps=1e-4), torch.nn.CosineSimilarity(dim=1), _ScaledCosine(dim=-1)],
)
def test_custom_similarity_is_preserved(gist_loss, similarity_fct):
    gist_loss.similarity_fct = similarity_fct
    first = torch.randn(4, 7) * 1e-6
    second = torch.randn(5, 7) * 1e-6
    expected = similarity_fct(first.unsqueeze(1), second.unsqueeze(0))
    torch.testing.assert_close(gist_loss.sim_matrix(first, second), expected, rtol=0, atol=0)


def test_similarity_module_hooks_are_preserved(gist_loss):
    first = torch.randn(4, 7)
    second = torch.randn(5, 7)
    expected = 2 * torch.nn.functional.cosine_similarity(first.unsqueeze(1), second.unsqueeze(0), dim=-1)
    gist_loss.similarity_fct.register_forward_hook(lambda module, inputs, output: 2 * output)
    torch.testing.assert_close(gist_loss.sim_matrix(first, second), expected, rtol=0, atol=0)


def test_tied_guide_scores_keep_identical_filtering_masks(gist_loss):
    gist_loss.eval()
    texts = ["A man plays the guitar.", "A man plays the guitar.", "A woman runs.", "A dog barks."]
    scores = []
    gist_loss.cross_entropy_loss.register_forward_pre_hook(
        lambda module, inputs: scores.append(inputs[0].detach().clone())
    )
    with torch.no_grad():
        actual = gist_loss([gist_loss.model.preprocess(texts) for _ in range(3)], labels=None)
        gist_loss.similarity_fct = torch.nn.CosineSimilarity(dim=-1)
        expected = gist_loss([gist_loss.model.preprocess(texts) for _ in range(3)], labels=None)
    assert len(scores) == 2
    assert torch.isneginf(scores[0]).any()
    assert torch.isfinite(scores[0]).any()
    torch.testing.assert_close(scores[0], scores[1], rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("loss_class", [GISTEmbedLoss, CachedGISTEmbedLoss])
@pytest.mark.parametrize("shared_guide", [False, True])
def test_trainer_matches_broadcast_cosine(stsb_bert_tiny_model, tmp_path, loss_class, shared_guide):
    texts = [
        "A kitten is sleeping on a red sofa.",
        "The astronaut walks on the surface of the moon.",
        "A chef prepares pasta in the kitchen.",
        "The train arrives at the station.",
        "Two children play football outside.",
        "A scientist examines a cell under the microscope.",
        "The violinist performs a classical concerto.",
        "The software developer fixes a Python program.",
    ]
    dataset = Dataset.from_dict(
        {
            "anchor": texts * 2,
            "positive": texts * 2,
            "negative": (texts[1:] + texts[:1]) * 2,
        }
    )

    def train(use_reference):
        model = deepcopy(stsb_bert_tiny_model).to("cpu")
        guide = model if shared_guide else deepcopy(model)
        kwargs = {"mini_batch_size": 3} if loss_class is CachedGISTEmbedLoss else {}
        loss = loss_class(
            model,
            guide=guide,
            temperature=0.1,
            margin_strategy="relative" if shared_guide else "absolute",
            margin=0.01,
            **kwargs,
        )
        if use_reference:
            loss.similarity_fct = torch.nn.CosineSimilarity(dim=-1)

        scores = []
        loss.cross_entropy_loss.register_forward_pre_hook(
            lambda module, inputs: scores.append(inputs[0].detach().clone())
        )
        gradients = []

        class RecordGradients(TrainerCallback):
            def on_pre_optimizer_step(self, args, state, control, **kwargs):
                gradients.append(
                    {
                        name: parameter.grad.detach().clone()
                        for name, parameter in model.named_parameters()
                        if parameter.grad is not None
                    }
                )

        trainer = SentenceTransformerTrainer(
            model=model,
            loss=loss,
            train_dataset=dataset,
            args=SentenceTransformerTrainingArguments(
                output_dir=str(tmp_path / str(use_reference)),
                use_cpu=True,
                max_steps=2,
                per_device_train_batch_size=8,
                seed=1729,
                save_strategy="no",
                logging_strategy="no",
                report_to=[],
                disable_tqdm=True,
            ),
            callbacks=[RecordGradients()],
        )
        result = trainer.train()
        return (
            result.training_loss,
            scores,
            gradients,
            {name: parameter.detach().clone() for name, parameter in model.named_parameters()},
            torch.get_rng_state(),
        )

    expected_loss, expected_scores, expected_grads, expected_weights, expected_rng = train(True)
    actual_loss, actual_scores, actual_grads, actual_weights, actual_rng = train(False)
    assert actual_loss == pytest.approx(expected_loss, rel=1e-5, abs=1e-6)
    assert len(actual_scores) == len(expected_scores)
    for actual, expected in zip(actual_scores, expected_scores):
        assert torch.equal(torch.isneginf(actual), torch.isneginf(expected))
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    assert len(actual_grads) == len(expected_grads) == 2
    for actual, expected in zip(actual_grads, expected_grads):
        assert actual.keys() == expected.keys()
        assert any(gradient.count_nonzero() for gradient in actual.values())
        for name in actual:
            torch.testing.assert_close(actual[name], expected[name], rtol=1e-4, atol=1e-6, msg=name)
    for name in actual_weights:
        torch.testing.assert_close(
            actual_weights[name], expected_weights[name], msg=lambda detail: f"{name}: {detail}"
        )
    assert torch.equal(actual_rng, expected_rng)
