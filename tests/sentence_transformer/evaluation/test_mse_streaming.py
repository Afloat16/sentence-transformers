from __future__ import annotations

import csv
import math
import tracemalloc
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from sentence_transformers import SentenceTransformer, SparseEncoder
from sentence_transformers.sentence_transformer.evaluation import MSEEvaluator, MSEEvaluatorFromDataFrame
from sentence_transformers.sentence_transformer.modules import Pooling, WordEmbeddings
from sentence_transformers.sentence_transformer.modules.tokenizer import WhitespaceTokenizer
from sentence_transformers.sparse_encoder.evaluation import SparseMSEEvaluator
from sentence_transformers.sparse_encoder.modules import SparseStaticEmbedding


@pytest.mark.parametrize("sparse", [False, True])
def test_mse_streaming_preserves_empty_input_results(sparse):
    teacher = Mock()
    student = Mock()
    embeddings = torch.empty(0, 8) if sparse else np.empty((0, 8), dtype=np.float32)
    teacher.encode.return_value = student.encode.return_value = embeddings
    teacher.sparsity.return_value = student.sparsity.return_value = {"active_dims": 0.0, "sparsity_ratio": 1.0}
    evaluator_cls = SparseMSEEvaluator if sparse else MSEEvaluator
    evaluator = evaluator_cls(np.asarray([]), np.asarray([]), teacher)
    if sparse:
        metrics = evaluator(student)
        assert metrics["active_dims"] == 0.0
        assert metrics["sparsity_ratio"] == 1.0
    else:
        with pytest.warns(RuntimeWarning):
            metrics = evaluator(student)
    assert math.isnan(metrics["negative_mse"])


@pytest.mark.parametrize("dataframe", [False, True])
def test_mse_evaluation_limits_temporary_embedding_memory(dataframe):
    count, dimension = 4096, 256
    teacher = Mock()
    student = Mock()
    student.encode.side_effect = lambda texts, **kwargs: np.ones((len(texts), dimension), dtype=np.float32)
    if dataframe:
        teacher.encode.return_value = np.zeros((1, dimension), dtype=np.float32)
        evaluator = MSEEvaluatorFromDataFrame(
            [{"en": "source", "es": "target"}] * count, teacher, [("en", "es")], batch_size=32
        )
    else:
        teacher.encode.return_value = np.zeros((count, dimension), dtype=np.float32)
        evaluator = MSEEvaluator(["source"] * count, ["target"] * count, teacher, batch_size=32)

    tracemalloc.start()
    try:
        metrics = evaluator(student)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert metrics == {"negative_mse": -100.0}
    # One full float32 embedding matrix is 4 MiB; evaluation should only retain batches.
    assert peak < count * dimension * np.dtype(np.float32).itemsize


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_mse_streaming_preserves_weighted_score(dtype, batch_size):
    sources = np.arange(35, dtype=dtype).reshape(5, 7) / 8
    targets = sources + np.arange(5, dtype=dtype)[:, None] / 4
    teacher = Mock()
    teacher.encode.return_value = sources
    student = Mock()
    student.encode.side_effect = lambda indices, **kwargs: targets[indices]
    evaluator = MSEEvaluator(list(range(5)), list(range(5)), teacher, batch_size=batch_size)

    metrics = evaluator(student)

    assert metrics["negative_mse"] == pytest.approx(-100 * ((sources - targets) ** 2).mean().item(), rel=1e-3)
    assert max(len(call.args[0]) for call in student.encode.call_args_list) <= batch_size


def test_mse_dataframe_streams_each_language_and_preserves_csv(tmp_path):
    rows = [
        {"en": "s", "es": "1", "fr": "2"},
        {"en": "s", "es": "2", "fr": "4"},
        {"en": "s", "es": "3", "fr": ""},
        {"en": "s", "es": "4", "fr": ""},
        {"en": "s", "es": "5", "fr": "8"},
    ]
    teacher = Mock()
    teacher.encode.return_value = np.zeros((1, 3), dtype=np.float32)
    student = Mock()
    student.encode.side_effect = lambda texts, **kwargs: np.repeat(
        np.asarray(texts, dtype=np.float32)[:, None], 3, axis=1
    )
    evaluator = MSEEvaluatorFromDataFrame(rows, teacher, [("en", "es"), ("en", "fr")], batch_size=2, name="parallel")

    metrics = evaluator(student, output_path=tmp_path, epoch=2, steps=3)

    assert metrics == {"parallel_negative_mse": -1950.0}
    assert max(len(call.args[0]) for call in student.encode.call_args_list) <= 2
    with (tmp_path / evaluator.csv_file).open(newline="", encoding="utf-8") as f:
        headers, row = csv.reader(f)
    assert headers == ["epoch", "steps", "en-es", "en-fr"]
    assert [float(value) for value in row] == [2, 3, 1100, 2800]


@pytest.mark.parametrize("sparse", [False, True])
def test_mse_streaming_native_models_preserve_scores_and_sparsity(sparse):
    vocab = ["[PAD]", "[UNK]", "red", "car", "blue", "boat", "green"]
    if sparse:
        tokenizer = Tokenizer(models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]")
        teacher = SparseEncoder(modules=[SparseStaticEmbedding(tokenizer, torch.ones(len(vocab)))])
        student = SparseEncoder(modules=[SparseStaticEmbedding(tokenizer, torch.arange(len(vocab)).float())])
        evaluator_cls = SparseMSEEvaluator
        encode_kwargs = {"convert_to_sparse_tensor": False, "save_to_cpu": True}
    else:
        torch.manual_seed(41)
        weights = torch.randn(len(vocab), 16)
        teacher = SentenceTransformer(modules=[WordEmbeddings(WhitespaceTokenizer(vocab=vocab), weights), Pooling(16)])
        student = SentenceTransformer(
            modules=[WordEmbeddings(WhitespaceTokenizer(vocab=vocab), weights + 0.2), Pooling(16)]
        )
        evaluator_cls = MSEEvaluator
        encode_kwargs = {"convert_to_numpy": True}
    sources = ["red car", "blue boat", "green", "red blue boat", "car"]
    targets = ["blue car", "red boat", "blue", "green red boat", "green"]
    expected_teacher = teacher.encode(sources, **encode_kwargs)
    expected_student = student.encode(targets, **encode_kwargs)
    expected_mse = -100 * ((expected_teacher - expected_student) ** 2).mean().item()
    evaluator = evaluator_cls(sources, targets, teacher, batch_size=2)

    with patch.object(student, "encode", wraps=student.encode) as encode:
        metrics = evaluator(student)

    assert metrics["negative_mse"] == pytest.approx(expected_mse, rel=1e-6)
    assert max(len(call.args[0]) for call in encode.call_args_list) <= 2
    if sparse:
        expected_sparsity = student.sparsity(expected_student)
        assert metrics["active_dims"] == pytest.approx(expected_sparsity["active_dims"])
        assert metrics["sparsity_ratio"] == pytest.approx(expected_sparsity["sparsity_ratio"])
