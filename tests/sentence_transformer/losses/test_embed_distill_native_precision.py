from __future__ import annotations

import pytest
import torch
from torch.nn import functional as F

from sentence_transformers import SentenceTransformer
from sentence_transformers.base.modules import Dense
from sentence_transformers.sentence_transformer.losses import EmbedDistillLoss, MSELoss
from sentence_transformers.sentence_transformer.modules import Pooling, WordEmbeddings
from sentence_transformers.sentence_transformer.modules.tokenizer import WhitespaceTokenizer
from sentence_transformers.util import is_training_available


def _model(bias: list[float]) -> SentenceTransformer:
    word_embeddings = WordEmbeddings(
        WhitespaceTokenizer(vocab=["PAD", "red", "blue"], stop_words=[]),
        embedding_weights=torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        update_embeddings=True,
    )
    dense = Dense(2, 2, activation_function=None, init_weight=torch.zeros(2, 2), init_bias=torch.tensor(bias))
    return SentenceTransformer(modules=[word_embeddings, Pooling(2, "mean"), dense], device="cpu")


def _reference(student: torch.Tensor, teacher: torch.Tensor, metric: str) -> torch.Tensor:
    if metric == "mse":
        return F.mse_loss(student, teacher)
    if metric == "l2":
        return torch.linalg.vector_norm(student - teacher, dim=-1).mean()
    return (1 - F.cosine_similarity(student, teacher, dim=-1)).mean()


@pytest.mark.skipif(not is_training_available(), reason="Training requires datasets and accelerate")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("metric", ["mse", "l2", "cosine", "mse_wrapper"])
def test_native_low_precision_distillation_keeps_teacher_targets(dtype: torch.dtype, metric: str, tmp_path) -> None:
    from datasets import Dataset

    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments

    texts = ["red", "blue"]
    teacher = _model([1.0004, 0.9998])
    targets = teacher.encode(texts, convert_to_tensor=True).clone()
    model = _model([1.0, 1.0]).to(dtype=dtype)
    loss = MSELoss(model) if metric == "mse_wrapper" else EmbedDistillLoss(model, distance_metric=metric)

    # These distinct FP32 targets all round to the current student output in both low-precision dtypes.
    assert torch.equal(targets.to(dtype), torch.ones_like(targets, dtype=dtype))
    reference_embeddings = model.encode(texts, convert_to_tensor=True).float().clone().requires_grad_()
    expected = _reference(reference_embeddings, targets, "mse" if metric == "mse_wrapper" else metric)
    expected.backward()
    expected_bias_gradient = reference_embeddings.grad.to(dtype).sum(dim=0)
    assert expected_bias_gradient.abs().sum() > 0

    gradients = []
    bias = model[2].linear.bias
    hook = bias.register_hook(lambda gradient: gradients.append(gradient.detach().clone()))
    initial_bias = bias.detach().clone()
    # The update must exceed the parameter dtype's rounding interval. L2 has unit-norm
    # gradients; MSE and cosine gradients shrink with the small teacher-student difference.
    learning_rate = 0.01 if metric == "l2" else 32.0
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    trainer = SentenceTransformerTrainer(
        model=model,
        loss=loss,
        optimizers=(optimizer, None),
        train_dataset=Dataset.from_dict({"sentence": texts, "label": targets.tolist()}),
        args=SentenceTransformerTrainingArguments(
            output_dir=str(tmp_path),
            max_steps=1,
            per_device_train_batch_size=2,
            use_cpu=True,
            learning_rate=learning_rate,
            max_grad_norm=0.0,
            weight_decay=0.0,
            save_strategy="no",
            logging_strategy="no",
            report_to="none",
            disable_tqdm=True,
            dataloader_pin_memory=False,
        ),
    )
    result = trainer.train()
    hook.remove()

    assert result.global_step == 1
    assert result.training_loss == pytest.approx(expected.item(), rel=1e-5, abs=1e-12)
    assert len(gradients) == 1
    torch.testing.assert_close(gradients[0], expected_bias_gradient, rtol=0, atol=0)
    expected_bias = torch.add(initial_bias, expected_bias_gradient, alpha=-learning_rate)
    torch.testing.assert_close(bias, expected_bias, rtol=0, atol=0)
    assert not torch.equal(bias, initial_bias)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    assert torch.isfinite(loss([model.preprocess(texts)], targets))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("metric", ["mse", "l2", "cosine"])
def test_full_precision_distillation_preserves_dtype(dtype: torch.dtype, metric: str) -> None:
    model = _model([1.0, 1.0]).to(dtype=dtype)
    teacher = _model([1.2, 0.8])
    targets = teacher.encode(["red", "blue"], convert_to_tensor=True).clone()
    loss = EmbedDistillLoss(model, distance_metric=metric)

    actual = loss([model.preprocess(["red", "blue"])], targets)
    expected = _reference(torch.ones(2, 2, dtype=dtype), targets.to(dtype), metric)

    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.backward()
    assert torch.isfinite(model[2].linear.bias.grad).all()
