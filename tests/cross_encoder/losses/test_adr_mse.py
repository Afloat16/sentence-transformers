from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
from sentence_transformers.cross_encoder.losses import ADRMSELoss


def _pairwise_label_ranks(labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Original pairwise definition, retained as a numerical reference."""
    labels_j, labels_i = labels.unsqueeze(1), labels.unsqueeze(2)
    greater = ((labels_j > labels_i) & mask.unsqueeze(1)).sum(dim=-1).float()
    equal = ((labels_j == labels_i) & mask.unsqueeze(1)).sum(dim=-1).float()
    return greater + (equal + 1.0) / 2.0


class _PairwiseADRMSELoss(ADRMSELoss):
    _label_ranks = staticmethod(_pairwise_label_ranks)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_label_ranks_match_pairwise_definition(dtype: torch.dtype) -> None:
    labels = torch.tensor(
        [[3, 3, -2, -2, 0, 1], [-4, -4, -4, 0, 0, 0], [-1, 0, 0, 0, 0, 0], [2, 2, 2, 2, 2, 2]],
        dtype=dtype,
    )
    mask = torch.tensor(
        [
            [True, True, True, True, False, False],
            [True, True, True, False, False, False],
            [True, False, False, False, False, False],
            [False, True, False, True, False, True],
        ]
    )
    ranks = ADRMSELoss._label_ranks(labels, mask)
    torch.testing.assert_close(ranks, _pairwise_label_ranks(labels, mask), rtol=0, atol=0)
    torch.testing.assert_close(ranks[0, :4], torch.tensor([1.5, 1.5, 3.5, 3.5]), rtol=0, atol=0)
    torch.testing.assert_close(ranks[1, :3], torch.full((3,), 2.0), rtol=0, atol=0)
    torch.testing.assert_close(ranks[2, :1], torch.ones(1), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_label_ranks_preserve_nonfinite_comparisons(dtype: torch.dtype) -> None:
    labels = torch.tensor(
        [
            [float("inf"), float("inf"), -float("inf"), float("nan"), 0, float("inf")],
            [float("nan"), float("nan"), 0, 0, 0, 0],
            [1, 2, 3, 4, 5, 6],
        ],
        dtype=dtype,
    )
    mask = torch.tensor([[True, True, True, True, True, False], [True, True, False, False, False, False], [False] * 6])
    ranks = ADRMSELoss._label_ranks(labels, mask)
    torch.testing.assert_close(ranks, _pairwise_label_ranks(labels, mask), rtol=0, atol=0)
    assert ranks[0, 3] == 0.5  # A NaN compares neither greater nor equal, including to itself.
    torch.testing.assert_close(ranks[2], torch.full((6,), 0.5), rtol=0, atol=0)


@pytest.fixture(scope="module")
def local_cross_encoder_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A native CrossEncoder with deterministic weights and no model downloads."""
    model_path = tmp_path_factory.mktemp("adr_mse_model")
    vocab = {
        word: i for i, word in enumerate(["[PAD]", "[UNK]", "query", "first", "second", "doc", "0", "1", "2", "3"])
    }
    with torch.random.fork_rng():
        torch.manual_seed(42)
        BertForSequenceClassification(
            BertConfig(
                vocab_size=len(vocab),
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_labels=1,
                max_position_embeddings=32,
                hidden_dropout_prob=0.0,
                attention_probs_dropout_prob=0.0,
            )
        ).save_pretrained(model_path)
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", model_max_length=16
    ).save_pretrained(model_path)
    return model_path


def _check_cpu_dtype(dtype: torch.dtype) -> None:
    if dtype == torch.bfloat16 and sys.platform == "win32":
        pytest.skip("bfloat16 CPU matmul can hard-crash on some Windows machines.")


@pytest.mark.parametrize("model_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "label_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int64, torch.bool]
)
@pytest.mark.parametrize("nonfinite", [False, True])
def test_loss_and_gradients_match_pairwise_labels(
    local_cross_encoder_path: Path, model_dtype: torch.dtype, label_dtype: torch.dtype, nonfinite: bool
) -> None:
    _check_cpu_dtype(model_dtype)
    if nonfinite and not label_dtype.is_floating_point:
        pytest.skip("Non-finite values only apply to floating-point labels.")
    model = CrossEncoder(str(local_cross_encoder_path), device="cpu").to(model_dtype)
    model.train()
    values = [[3, 3, -2, -2], [-4, -4], [1]]
    if nonfinite:
        values = [[float("inf"), float("inf"), -float("inf"), float("nan")], [float("nan"), 0], [1]]
    elif label_dtype == torch.bool:
        values = [[True, True, False, False], [False, False], [True]]
    labels = [torch.tensor(row, dtype=label_dtype) for row in values]
    inputs = (
        ["first query", "second query", "query"],
        [["doc 0", "doc 1", "doc 2", "doc 3"], ["doc 0", "doc 1"], ["doc 2"]],
    )

    def loss_and_gradients(loss_type: type[ADRMSELoss]):
        model.zero_grad(set_to_none=True)
        value = loss_type(model, mini_batch_size=3)(inputs, labels)
        value.backward()
        gradients = {
            name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None
        }
        assert value.dtype == torch.float32
        assert torch.isfinite(value)
        assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients.values())
        return value.detach(), gradients

    expected_loss, expected_gradients = loss_and_gradients(_PairwiseADRMSELoss)
    actual_loss, actual_gradients = loss_and_gradients(ADRMSELoss)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    torch.testing.assert_close(actual_gradients, expected_gradients, rtol=0, atol=0)


@pytest.mark.parametrize("model_dtype", [torch.float32, torch.bfloat16])
def test_cross_encoder_trainer_matches_pairwise_label_ranks(
    local_cross_encoder_path: Path, tmp_path: Path, model_dtype: torch.dtype
) -> None:
    _check_cpu_dtype(model_dtype)
    dataset = Dataset.from_dict(
        {
            "query": ["first query", "second query", "query"],
            "docs": [["doc 0", "doc 1", "doc 2", "doc 3"], ["doc 0", "doc 1"], ["doc 2"]],
            "labels": [[3.0, 3.0, -2.0, -2.0], [-4.0, -4.0], [1.0]],
        }
    )

    def train(loss_type: type[ADRMSELoss]):
        model = CrossEncoder(str(local_cross_encoder_path), device="cpu").to(model_dtype)
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        gradients = {}
        handles = [
            parameter.register_hook(lambda grad, name=name: gradients.__setitem__(name, grad.detach().clone()))
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        trainer = CrossEncoderTrainer(
            model=model,
            loss=loss_type(model, mini_batch_size=3),
            train_dataset=dataset,
            args=CrossEncoderTrainingArguments(
                output_dir=str(tmp_path / loss_type.__name__),
                max_steps=1,
                per_device_train_batch_size=3,
                learning_rate=0.01,
                save_strategy="no",
                logging_strategy="no",
                report_to=[],
                disable_tqdm=True,
                use_cpu=True,
                dataloader_pin_memory=False,
                seed=42,
                data_seed=42,
            ),
        )
        result = trainer.train()
        for handle in handles:
            handle.remove()
        after = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        assert result.global_step == 1
        assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients.values())
        assert any(not torch.equal(after[name], value) for name, value in before.items())
        return result.training_loss, gradients, after

    expected_loss, expected_gradients, expected_weights = train(_PairwiseADRMSELoss)
    actual_loss, actual_gradients, actual_weights = train(ADRMSELoss)
    assert actual_loss == expected_loss
    torch.testing.assert_close(actual_gradients, expected_gradients, rtol=0, atol=0)
    torch.testing.assert_close(actual_weights, expected_weights, rtol=0, atol=0)
