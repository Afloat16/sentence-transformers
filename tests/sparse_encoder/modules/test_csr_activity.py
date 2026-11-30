from __future__ import annotations

import torch
from datasets import Dataset

from sentence_transformers import SparseEncoderTrainer, SparseEncoderTrainingArguments
from sentence_transformers.sparse_encoder.losses import CSRLoss
from sentence_transformers.sparse_encoder.modules import SparseAutoEncoder


def test_csr_activity_tracks_main_latents_once_per_forward() -> None:
    torch.manual_seed(7)
    module = SparseAutoEncoder(input_dim=8, hidden_dim=32, k=2, k_aux=8, dead_threshold=2)
    inputs = torch.randn(3, 8)
    expected = torch.zeros(32, dtype=torch.long)

    for _ in range(4):
        output = module({"sentence_embedding": inputs})
        active = (output["sentence_embedding"] > 1e-5).any(dim=0)
        expected = torch.where(active, 1, expected + 1)
        torch.testing.assert_close(module.stats_last_nonzero, expected)


def test_csr_auxiliary_loss_can_revive_latents_used_only_by_4k_reconstruction() -> None:
    torch.manual_seed(7)
    module = SparseAutoEncoder(input_dim=8, hidden_dim=32, k=2, k_aux=32, dead_threshold=2)
    inputs = torch.randn(3, 8)

    for _ in range(3):
        output = module({"sentence_embedding": inputs})

    main_active = (output["sentence_embedding"] > 1e-5).any(dim=0)
    expanded_active = (output["sentence_embedding_encoded_4k"] > 1e-5).any(dim=0)
    reconstruction_only = expanded_active & ~main_active
    assert reconstruction_only.any()
    assert (module.stats_last_nonzero[reconstruction_only] == 3).all()
    assert (output["auxiliary_embedding"][:, reconstruction_only] > 0).any()

    output["decoded_embedding_aux"].square().mean().backward()
    assert torch.isfinite(module.encoder.weight.grad).all()
    assert module.encoder.weight.grad[reconstruction_only].abs().sum() > 0


def test_csr_trainer_updates_activity_from_the_sparse_training_representation(csr_bert_tiny_model, tmp_path) -> None:
    model = csr_bert_tiny_model
    module = model[-1]
    expected = torch.zeros_like(module.stats_last_nonzero)
    observed = []

    def check_activity(module, inputs, output):
        nonlocal expected
        active = (output["sentence_embedding"] > 1e-5).any(dim=0)
        expected = torch.where(active, 1, expected + 1)
        torch.testing.assert_close(module.stats_last_nonzero, expected)
        observed.append(expected.clone())

    handle = module.register_forward_hook(check_activity)
    original_weight = module.encoder.weight.detach().clone()
    trainer = SparseEncoderTrainer(
        model=model,
        loss=CSRLoss(model),
        train_dataset=Dataset.from_dict(
            {"anchor": ["A cat sleeps", "A bird flies"], "positive": ["The cat is asleep", "A flying bird"]}
        ),
        args=SparseEncoderTrainingArguments(
            output_dir=str(tmp_path),
            use_cpu=True,
            max_steps=2,
            per_device_train_batch_size=2,
            save_strategy="no",
            report_to="none",
            disable_tqdm=True,
        ),
    )
    try:
        result = trainer.train()
    finally:
        handle.remove()
    assert len(observed) == 4
    assert torch.isfinite(torch.tensor(result.training_loss))
    assert not torch.equal(module.encoder.weight, original_weight)
