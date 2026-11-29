from __future__ import annotations

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from sentence_transformers import SparseEncoder
from sentence_transformers.sparse_encoder.evaluation import SparseInformationRetrievalEvaluator
from sentence_transformers.sparse_encoder.modules import SparseStaticEmbedding
from sentence_transformers.util import compute_count_vector


def test_sparse_counts_do_not_allocate_a_sort_workspace() -> None:
    generator = torch.Generator().manual_seed(23)
    rows, width, active = 2048, 1024, 64
    indices = torch.stack(
        [torch.arange(rows).repeat_interleave(active), torch.randint(width, (rows * active,), generator=generator)]
    )
    embeddings = torch.sparse_coo_tensor(indices, torch.ones(rows * active), (rows, width)).coalesce()
    expected = (embeddings.to_dense() != 0).sum(0).int()
    compute_count_vector(embeddings)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
        actual = compute_count_vector(embeddings)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Counting needs a vocabulary-sized output, not a sort workspace proportional to all nonzero entries.
    assert max(event.cpu_memory_usage for event in profile.events()) < embeddings._nnz() * 4


@pytest.mark.parametrize("layout", [torch.strided, torch.sparse_coo, torch.sparse_csr])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_count_histogram_preserves_layout_and_dtype_behavior(layout: torch.layout, dtype: torch.dtype) -> None:
    dense = torch.tensor([[2, 0, -1, 0], [0, 3, 4, 0], [0, 0, 0, 0]], dtype=dtype)
    embeddings = dense.to_sparse(layout=layout) if layout != torch.strided else dense

    actual = compute_count_vector(embeddings)

    torch.testing.assert_close(actual, torch.tensor([1, 1, 2, 0], dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(embeddings.to_dense(), dense)


def test_count_histogram_coalesces_duplicate_rows_once() -> None:
    embeddings = torch.sparse_coo_tensor([[0, 0, 0, 2], [1, 1, 3, 1]], [2.0, 3.0, -1.0, 4.0], (4, 5))

    actual = compute_count_vector(embeddings)

    torch.testing.assert_close(actual, torch.tensor([0, 2, 0, 1, 0], dtype=torch.int32), rtol=0, atol=0)
    assert not embeddings.is_coalesced()


@pytest.mark.parametrize("shape", [(0, 5), (3, 5), (0,), (5,)])
def test_count_histogram_empty_embeddings(shape: tuple[int, ...]) -> None:
    actual = compute_count_vector(torch.zeros(shape).to_sparse())
    torch.testing.assert_close(actual, torch.zeros(shape[-1], dtype=torch.int32), rtol=0, atol=0)


def test_count_histogram_single_embedding() -> None:
    actual = compute_count_vector(torch.tensor([2.0, 0.0, -3.0, 0.0]).to_sparse())
    torch.testing.assert_close(actual, torch.tensor([1, 0, 1, 0], dtype=torch.int32), rtol=0, atol=0)


@pytest.mark.parametrize("precomputed", [False, True])
def test_native_sparse_retrieval_keeps_counts_and_metrics(precomputed: bool) -> None:
    vocabulary = {"[PAD]": 0, "[UNK]": 1, "alpha": 2, "beta": 3, "gamma": 4}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]")
    model = SparseEncoder(modules=[SparseStaticEmbedding(tokenizer, torch.tensor([0.0, 0.0, 2.0, 1.0, 3.0]))])
    model.model_card_data.generate_widget_examples = False
    corpus = {"a": "alpha beta", "b": "beta", "c": "gamma"}
    evaluator = SparseInformationRetrievalEvaluator(
        queries={"q": "alpha"},
        corpus=corpus,
        relevant_docs={"q": {"a"}},
        corpus_chunk_size=2,
        accuracy_at_k=[1],
        precision_recall_at_k=[1],
        mrr_at_k=[1],
        ndcg_at_k=[1],
        map_at_k=[1],
        write_csv=False,
    )
    kwargs = {}
    if precomputed:
        kwargs["corpus_embeddings"] = model.encode_document(list(corpus.values()), convert_to_sparse_tensor=True)

    metrics = evaluator(model, **kwargs)

    assert metrics["dot_ndcg@1"] == 1.0
    assert metrics["dot_recall@1"] == 1.0
    assert metrics["avg_flops"] == pytest.approx(1 / 3)
    torch.testing.assert_close(evaluator.count_vectors["query"], torch.tensor([0, 0, 1, 0, 0], dtype=torch.int32))
    torch.testing.assert_close(evaluator.count_vectors["corpus"], torch.tensor([0, 0, 1, 2, 1], dtype=torch.int32))
