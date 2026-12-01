from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from tokenizers.processors import TemplateProcessing
from transformers import BertConfig, BertForMaskedLM, PreTrainedTokenizerFast

from sentence_transformers import SparseEncoder, SparseEncoderTrainer, SparseEncoderTrainingArguments
from sentence_transformers.sparse_encoder.losses import CachedSpladeLoss, SparseMSELoss, SpladeLoss


@pytest.fixture(scope="module")
def local_sparse_encoder(tmp_path_factory: pytest.TempPathFactory) -> SparseEncoder:
    model_dir = tmp_path_factory.mktemp("sparse-mse-model")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    tokenizer = Tokenizer(models.WordLevel({word: index for index, word in enumerate(vocab)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        model_max_length=32,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    ).save_pretrained(model_dir)
    with torch.random.fork_rng():
        torch.manual_seed(23)
        BertForMaskedLM(
            BertConfig(
                vocab_size=len(vocab),
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                max_position_embeddings=32,
                hidden_dropout_prob=0.0,
                attention_probs_dropout_prob=0.0,
            )
        ).save_pretrained(model_dir)
    model = SparseEncoder(str(model_dir), device="cpu")
    model.model_card_data.generate_widget_examples = False
    return model


def _wrapped_loss(model: SparseEncoder, cached: bool) -> torch.nn.Module:
    kwargs = {
        "model": model,
        "loss": SparseMSELoss(model),
        "document_regularizer_weight": 0.0,
        "use_document_regularizer_only": True,
    }
    return CachedSpladeLoss(**kwargs, mini_batch_size=2) if cached else SpladeLoss(**kwargs)


def _trainer(model: SparseEncoder, loss: torch.nn.Module, dataset: Dataset, output_dir: Path) -> SparseEncoderTrainer:
    args = SparseEncoderTrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=len(dataset),
        per_device_eval_batch_size=len(dataset),
        max_steps=1,
        save_strategy="no",
        learning_rate=1e-3,
        weight_decay=0.0,
        report_to=[],
        disable_tqdm=True,
        use_cpu=True,
    )
    return SparseEncoderTrainer(model=model, args=args, train_dataset=dataset, eval_dataset=dataset, loss=loss)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize(
    ("num_columns", "batch_size", "per_column"),
    [(1, 3, False), (3, 2, False), (2, 1, False), (2, 3, True), (3, 2, True), (2, 1, True)],
)
def test_sparse_mse_wrapper_matches_teacher_rows(
    local_sparse_encoder: SparseEncoder,
    tmp_path: Path,
    cached: bool,
    num_columns: int,
    batch_size: int,
    per_column: bool,
) -> None:
    model = deepcopy(local_sparse_encoder)
    texts = ["alpha beta", "gamma", "delta epsilon zeta"]
    columns = [[texts[(row + column) % len(texts)] for row in range(batch_size)] for column in range(num_columns)]
    teachers = [
        model.encode(column, convert_to_tensor=True, convert_to_sparse_tensor=False, show_progress_bar=False)
        for column in columns
    ]
    # These are actual encode() outputs. Different per-row teacher targets must not be broadcast across a batch.
    labels = torch.stack(teachers, dim=1) if per_column else teachers[0]
    dataset = Dataset.from_dict(
        {**{f"text_{i}": column for i, column in enumerate(columns)}, "label": labels.tolist()}
    )
    loss = _wrapped_loss(model, cached)
    trainer = _trainer(model, loss, dataset, tmp_path)

    model.train()
    model.zero_grad()
    embeddings = [model(model.preprocess(column))["sentence_embedding"] for column in columns]
    expected = torch.stack(
        [
            torch.nn.functional.mse_loss(embedding, teachers[i] if per_column else teachers[0])
            for i, embedding in enumerate(embeddings)
        ]
    ).mean()
    expected.backward()
    reference_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    assert trainer.evaluate()["eval_loss"] == pytest.approx(expected.item(), abs=1e-10)
    model.train()
    model.zero_grad()
    features = [model.preprocess(column) for column in columns]
    actual = sum(loss(features, labels).values())
    actual.backward()
    assert actual.item() == pytest.approx(expected.item(), abs=1e-10)
    for name, parameter in model.named_parameters():
        if name in reference_grads:
            torch.testing.assert_close(parameter.grad, reference_grads[name], rtol=1e-4, atol=5e-7, msg=name)


@pytest.mark.parametrize("wrapper", [None, SpladeLoss, CachedSpladeLoss])
def test_sparse_mse_trainer_preserves_exact_teacher_match(
    local_sparse_encoder: SparseEncoder, tmp_path: Path, wrapper: type[torch.nn.Module] | None
) -> None:
    model = deepcopy(local_sparse_encoder)
    texts = ["alpha beta", "gamma", "delta epsilon zeta"]
    labels = model.encode(texts, convert_to_tensor=True, convert_to_sparse_tensor=False, show_progress_bar=False)
    dataset = Dataset.from_dict({"text": texts, "label": labels.tolist()})
    loss = SparseMSELoss(model) if wrapper is None else _wrapped_loss(model, cached=wrapper is CachedSpladeLoss)
    trainer = _trainer(model, loss, dataset, tmp_path)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    result = trainer.train()

    assert result.global_step == 1
    assert result.training_loss == 0.0
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)


def test_sparse_mse_precomputed_teacher_lists_remain_supported(local_sparse_encoder: SparseEncoder) -> None:
    loss = SparseMSELoss(local_sparse_encoder)
    student = torch.tensor([[0.1, 0.2], [0.3, 0.4]], requires_grad=True)
    teacher = torch.tensor([[0.2, 0.3], [0.4, 0.5]], requires_grad=True)
    actual = loss.compute_loss_from_embeddings([student], [teacher])
    expected = torch.nn.functional.mse_loss(student, teacher)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert teacher.grad is not None
    torch.testing.assert_close(teacher.grad, 2 * (teacher.detach() - student.detach()) / teacher.numel())
