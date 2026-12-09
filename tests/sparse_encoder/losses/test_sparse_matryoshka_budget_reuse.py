from __future__ import annotations

import math
import random
from copy import deepcopy

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from torch import nn
from transformers import BertConfig, BertForMaskedLM, PreTrainedTokenizerFast, TrainerCallback

from sentence_transformers import SparseEncoder, SparseEncoderTrainer, SparseEncoderTrainingArguments
from sentence_transformers.base.modules import Transformer
from sentence_transformers.sparse_encoder.losses import (
    CachedSpladeLoss,
    SparseMarginMSELoss,
    SparseMatryoshkaLoss,
    SparseMultipleNegativesRankingLoss,
    SpladeLoss,
)
from sentence_transformers.sparse_encoder.modules import SpladePooling


@pytest.fixture(scope="module")
def local_splade_model(tmp_path_factory):
    directory = tmp_path_factory.mktemp("budget-reuse-model")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [f"word{i}" for i in range(1531)]
    tokenizer = Tokenizer(WordLevel({word: index for index, word in enumerate(vocab)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_max_length=16,
    ).save_pretrained(directory)
    with torch.random.fork_rng():
        torch.manual_seed(123)
        BertForMaskedLM(
            BertConfig(
                vocab_size=len(vocab),
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=32,
                max_position_embeddings=16,
                hidden_dropout_prob=0.0,
                attention_probs_dropout_prob=0.0,
            )
        ).save_pretrained(directory)
    return SparseEncoder(
        modules=[
            Transformer(str(directory), transformer_task="fill-mask"),
            SpladePooling(embedding_dimension=len(vocab)),
        ],
        device="cpu",
    )


class SeparateBudgets(nn.Module):
    """Reference each budget pair through an independent, single-budget public loss."""

    def __init__(self, model, documents, queries, weights, indices, make_inner):
        super().__init__()
        self.losses = nn.ModuleList(
            [
                SparseMatryoshkaLoss(
                    model,
                    make_inner(model),
                    max_active_dims=[documents[index]],
                    query_max_active_dims=[queries[index]],
                    matryoshka_weights=[weights[index] * len(documents) / len(indices)],
                )
                for index in indices
            ]
        )

    def compute_loss_from_embeddings(self, embeddings, labels=None):
        return sum(loss.compute_loss_from_embeddings(embeddings, labels) for loss in self.losses)


class SavedStorage:
    """Count unique backing storage held by autograd, releasing it with each saved value."""

    def __init__(self):
        self.references = {}
        self.live_bytes = 0
        self.peak_bytes = 0

    def pack(self, tensor):
        return SavedValue(self, tensor)

    @staticmethod
    def unpack(value):
        return value.tensor


class SavedValue:
    def __init__(self, tracker, tensor):
        self.tracker = tracker
        self.tensor = tensor.detach()
        storage = tensor.untyped_storage()
        self.key = (tensor.device, storage.data_ptr())
        self.size = storage.nbytes()
        if self.key not in tracker.references:
            tracker.live_bytes += self.size
            tracker.references[self.key] = 0
        tracker.references[self.key] += 1
        tracker.peak_bytes = max(tracker.peak_bytes, tracker.live_bytes)

    def __del__(self):
        self.tracker.references[self.key] -= 1
        if not self.tracker.references[self.key]:
            self.tracker.live_bytes -= self.size
            del self.tracker.references[self.key]


class Gradients(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        self.values = {
            name: parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None
        }


def teacher_dataset(model):
    teacher = deepcopy(model)
    rows = {
        "query": ["word1 word7", "word2 word11", "word3 word13", "word4 word17"],
        "positive": ["word1 word11 word13", "word2 word19", "word3 word23", "word4 word29"],
        "negative": ["word31 word37", "word41 word43", "word47 word53", "word59 word61"],
    }
    encoded = [
        teacher.encode(texts, convert_to_tensor=True, convert_to_sparse_tensor=False, show_progress_bar=False)
        for texts in rows.values()
    ]
    rows["label"] = (
        teacher.similarity_pairwise(encoded[0], encoded[1]) - teacher.similarity_pairwise(encoded[0], encoded[2])
    ).tolist()
    dataset = Dataset.from_dict(rows).with_format("torch", dtype=next(model.parameters()).dtype)
    assert list(dataset[0]) == list(rows)
    return dataset


def train_once(model, inner, dataset, output, cached):
    kwargs = dict(model=model, loss=inner, document_regularizer_weight=3e-5, query_regularizer_weight=5e-5)
    loss = CachedSpladeLoss(**kwargs, mini_batch_size=2) if cached else SpladeLoss(**kwargs)
    gradients = Gradients()
    initial = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    trainer = SparseEncoderTrainer(
        model=model,
        loss=loss,
        train_dataset=dataset,
        callbacks=[gradients],
        optimizers=(torch.optim.SGD(model.parameters(), lr=0.001, foreach=False), None),
        args=SparseEncoderTrainingArguments(
            output_dir=str(output),
            max_steps=1,
            per_device_train_batch_size=4,
            use_cpu=True,
            seed=42,
            data_seed=42,
            max_grad_norm=0.0,
            weight_decay=0.0,
            save_strategy="no",
            logging_strategy="no",
            report_to="none",
            disable_tqdm=True,
            dataloader_pin_memory=False,
        ),
    )
    saved = SavedStorage()
    with torch.autograd.graph.saved_tensors_hooks(saved.pack, saved.unpack):
        result = trainer.train()
    assert saved.live_bytes == 0
    final = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    assert set(gradients.values) == set(initial)
    assert all(torch.isfinite(value).all() for value in gradients.values.values())
    assert all(torch.isfinite(value).all() for value in final.values())
    assert any(not torch.equal(final[name], initial[name]) for name in initial)
    for name in initial:
        torch.testing.assert_close(
            final[name], initial[name].add(gradients.values[name], alpha=-0.001), rtol=0, atol=0
        )
    assert math.isfinite(trainer.evaluate(dataset)["eval_loss"])
    return result.training_loss, gradients.values, final, saved.peak_bytes


@pytest.mark.parametrize(
    ("sample_size", "weighted", "ties", "dtype", "cached", "ranking"),
    [
        (-1, False, False, torch.float32, False, False),
        (-1, True, False, torch.float32, False, False),
        (4, True, False, torch.float32, False, False),
        (1, False, False, torch.float32, False, False),
        (-1, True, True, torch.float64, False, False),
        (-1, False, False, torch.float32, True, False),
        (-1, True, False, torch.float32, False, True),
    ],
)
def test_repeated_budgets_preserve_native_training(
    local_splade_model, tmp_path, monkeypatch, sample_size, weighted, ties, dtype, cached, ranking
):
    base = deepcopy(local_splade_model).to(dtype=dtype)
    if ties:
        with torch.no_grad():
            head = base[0].model.cls.predictions
            head.decoder.weight[512:640].copy_(head.decoder.weight[512:513].expand(128, -1))
            head.bias[512:640].fill_(2.0)
        embeddings = base.encode(
            ["word1 word7"], convert_to_tensor=True, convert_to_sparse_tensor=False, show_progress_bar=False
        )
        tied_value = embeddings[0, 512]
        assert tied_value > 0
        assert (embeddings[0, 512:640] == tied_value).all()
        assert (embeddings.topk(64, dim=-1).values == tied_value).all()
    dataset = teacher_dataset(base)
    documents = [64, 32, 16, 64, 32, 16]
    queries = [16, 16, 16, 8, 8, 8]
    weights = [0.3, 0.2, 0.1, 0.6, 0.4, 0.2] if weighted else [1 / 6] * 6

    def make_inner(model):
        return SparseMultipleNegativesRankingLoss(model, scale=1.3) if ranking else SparseMarginMSELoss(model)

    sampled = []
    original_sample = random.sample

    def record_sample(population, k):
        indices = original_sample(population, k)
        if isinstance(population, range) and len(population) == len(documents) and k == sample_size:
            sampled.append(indices)
        return indices

    monkeypatch.setattr(random, "sample", record_sample)
    actual_model = deepcopy(base)
    actual_inner = SparseMatryoshkaLoss(
        actual_model,
        make_inner(actual_model),
        max_active_dims=documents,
        query_max_active_dims=queries,
        matryoshka_weights=weights,
        n_dims_per_step=sample_size,
    )
    actual = train_once(actual_model, actual_inner, dataset, tmp_path / "actual", cached)
    indices = sampled[0] if sample_size > 0 else list(range(len(documents)))
    expected_model = deepcopy(base)
    expected_inner = SeparateBudgets(expected_model, documents, queries, weights, indices, make_inner)
    expected = train_once(expected_model, expected_inner, dataset, tmp_path / "expected", cached)

    tolerance = {"rtol": 1e-9, "atol": 1e-11} if dtype == torch.float64 else {"rtol": 2e-5, "atol": 2e-6}
    assert actual[0] == pytest.approx(expected[0], rel=tolerance["rtol"], abs=tolerance["atol"])
    torch.testing.assert_close(actual[1], expected[1], **tolerance)
    torch.testing.assert_close(actual[2], expected[2], **tolerance)
    if sample_size == -1 and not cached and not ranking:
        assert actual[3] < expected[3] * 0.95
