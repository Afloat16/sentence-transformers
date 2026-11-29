from __future__ import annotations

import pytest
import torch

from sentence_transformers import SparseEncoder
from sentence_transformers.sparse_encoder.losses import CachedSpladeLoss, SparseMSELoss, SpladeLoss
from sentence_transformers.sparse_encoder.modules import SpladePooling


@pytest.mark.parametrize("loss_class", [SpladeLoss, CachedSpladeLoss])
@pytest.mark.parametrize("num_columns", [1, 2])
@pytest.mark.parametrize("per_column_labels", [False, True])
def test_sparse_mse_composition_preserves_targets(loss_class, num_columns: int, per_column_labels: bool) -> None:
    model = SparseEncoder(modules=[SpladePooling(embedding_dimension=3)])
    logits = [(torch.arange(1.0, 10.0).reshape(3, 1, 3) + column).requires_grad_() for column in range(num_columns)]
    features = [
        {"token_embeddings": values, "attention_mask": torch.ones(3, 1, dtype=torch.long)} for values in logits
    ]
    targets = [model(dict(column))["sentence_embedding"].detach() + 0.25 for column in features]
    labels = (torch.stack(targets, dim=1) if per_column_labels else targets[0]).requires_grad_()

    base_loss = SparseMSELoss(model)
    reference = base_loss([dict(column) for column in features], labels)
    reference_grads = torch.autograd.grad(reference, logits)
    teacher_columns = targets if per_column_labels else [targets[0]] * num_columns
    direct = base_loss.compute_loss_from_embeddings(
        [model(dict(column))["sentence_embedding"] for column in features], teacher_columns
    )
    torch.testing.assert_close(direct, reference)

    kwargs = {"mini_batch_size": 2} if loss_class is CachedSpladeLoss else {}
    loss = loss_class(model, base_loss, document_regularizer_weight=0.0, use_document_regularizer_only=True, **kwargs)
    components = loss([dict(column) for column in features], labels)
    torch.testing.assert_close(components["base_loss"], reference)
    sum(components.values()).backward()
    for values, expected_grad in zip(logits, reference_grads):
        torch.testing.assert_close(values.grad, expected_grad)
    assert labels.grad is None
