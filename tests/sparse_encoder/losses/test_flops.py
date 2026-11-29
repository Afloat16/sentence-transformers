from __future__ import annotations

import pytest
import torch

from sentence_transformers.sparse_encoder.losses import FlopsLoss
from sentence_transformers.sparse_encoder.modules import SpladePooling


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_flops_loss_large_vocabulary(dtype: torch.dtype) -> None:
    embeddings = torch.full((2, 32768), 2.015625, dtype=dtype, requires_grad=True)
    loss = FlopsLoss(None).compute_loss_from_embeddings(embeddings)

    assert loss.item() == 133128.0
    assert loss.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    (loss * 3e-5).backward()
    torch.testing.assert_close(embeddings.grad, torch.full_like(embeddings, 2.015625 * 3e-5))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_flops_loss_threshold(dtype: torch.dtype) -> None:
    embeddings = torch.tensor([[1.0, 1.0, 0.0], [2.0, 0.0, 0.0]], dtype=dtype, requires_grad=True)
    loss = FlopsLoss(None, threshold=1).compute_loss_from_embeddings(embeddings)

    assert loss.item() == 0.5
    loss.backward()
    torch.testing.assert_close(embeddings.grad, torch.tensor([[0.5, 0.5, 0.0], [0.0, 0.0, 0.0]], dtype=dtype))


def test_flops_loss_with_half_precision_sum_pooling() -> None:
    logits = torch.full((2, 128, 1024), 0.1, dtype=torch.float16, requires_grad=True)
    embeddings = SpladePooling(pooling_strategy="sum")(
        {"token_embeddings": logits, "attention_mask": torch.ones(2, 128, dtype=torch.long)}
    )["sentence_embedding"]
    loss = FlopsLoss(None).compute_loss_from_embeddings(embeddings) * 3e-5
    reference = embeddings.float().mean(dim=0).square().sum() * 3e-5

    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, reference)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0
