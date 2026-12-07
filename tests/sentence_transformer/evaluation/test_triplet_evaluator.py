"""
Tests the correct computation of evaluation scores from TripletEvaluator
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from sentence_transformers import SentenceTransformer
from sentence_transformers.multi_vector_encoder.evaluation import MultiVectorTripletEvaluator
from sentence_transformers.sentence_transformer.evaluation import TripletEvaluator
from sentence_transformers.sparse_encoder.evaluation import SparseTripletEvaluator
from sentence_transformers.util import (
    pairwise_cos_sim,
    pairwise_dot_score,
    pairwise_euclidean_sim,
    pairwise_manhattan_sim,
)


@pytest.mark.parametrize("container", [list, tuple, np.asarray])
@pytest.mark.parametrize("truncate_dim", [None, 32])
def test_triplet_evaluator_encodes_repeated_text_once_per_role(
    word_embeddings_model: SentenceTransformer, monkeypatch, container, truncate_dim
) -> None:
    model = word_embeddings_model
    model.prompts = {"query": "hello ", "document": "world "}
    anchors = container(["sentence", "text", "sentence", "sentence", "text"])
    positives = container(["model", "text", "vector", "model", "sentence"])
    negatives = container(["text", "vector", "model", "vector", "text"])
    kwargs = {"truncate_dim": truncate_dim, "batch_size": 2}
    expected_embeddings = [
        model.encode_query(anchors, **kwargs),
        model.encode_document(positives, **kwargs),
        model.encode_document(negatives, **kwargs),
    ]
    evaluator = TripletEvaluator(
        anchors, positives, negatives, similarity_fn_names=["cosine", "dot", "euclidean", "manhattan"], **kwargs
    )
    observed_embeddings = []
    embed_inputs = evaluator.embed_inputs

    def record_embeddings(*args, **kwargs):
        embeddings = embed_inputs(*args, **kwargs)
        observed_embeddings.append(embeddings)
        return embeddings

    monkeypatch.setattr(evaluator, "embed_inputs", record_embeddings)
    encoded_rows = []
    hook = model[0].register_forward_pre_hook(lambda _module, args: encoded_rows.append(len(args[0]["input_ids"])))
    try:
        metrics = evaluator(model)
    finally:
        hook.remove()

    for observed, expected in zip(observed_embeddings, expected_embeddings):
        np.testing.assert_array_equal(observed, expected)
    a, p, n = expected_embeddings
    for name, score_fn in [
        ("cosine", pairwise_cos_sim),
        ("dot", pairwise_dot_score),
        ("euclidean", pairwise_euclidean_sim),
        ("manhattan", pairwise_manhattan_sim),
    ]:
        expected_accuracy = (score_fn(a, p) > score_fn(a, n)).float().mean().item()
        assert metrics[f"{name}_accuracy"] == expected_accuracy
    assert sum(encoded_rows) == len(set(anchors)) + len(set(positives)) + len(set(negatives))


def test_triplet_evaluator_preserves_structured_text_inputs(stsb_bert_tiny_model, monkeypatch) -> None:
    model = stsb_bert_tiny_model
    texts = ["a person", "a dog", "a person"]
    structured = [{"text": text} for text in texts]
    expected = TripletEvaluator(texts, texts, list(reversed(texts)))(model)
    evaluator = TripletEvaluator(structured, structured, list(reversed(structured)))
    encoded_rows = []
    encode = model.encode

    def record_encode(inputs, **kwargs):
        encoded_rows.append(len(inputs))
        return encode(inputs, **kwargs)

    monkeypatch.setattr(model, "encode", record_encode)
    assert evaluator(model) == expected
    assert encoded_rows == [3, 3, 3]


def test_triplet_evaluator_embed_inputs_accepts_single_text(word_embeddings_model) -> None:
    evaluator = TripletEvaluator(["sentence"], ["text"], ["model"])
    embedding = evaluator.embed_inputs(word_embeddings_model, "sentence", encode_fn_name="query", role="anchor")
    np.testing.assert_array_equal(embedding, word_embeddings_model.encode_query("sentence"))


def test_triplet_evaluator_leaves_single_image_validation_to_the_model(stsb_bert_tiny_model) -> None:
    evaluator = TripletEvaluator(["sentence"], ["text"], ["model"])
    with pytest.raises(ValueError, match="Modality 'image' is not supported"):
        evaluator.embed_inputs(stsb_bert_tiny_model, Image.new("RGB", (4, 4)), role="anchor")


def test_TripletEvaluator(stsb_bert_tiny_model: SentenceTransformer) -> None:
    """Tests that the TripletEvaluator can be loaded & used"""
    model = stsb_bert_tiny_model
    anchors = [
        "A person on a horse jumps over a broken down airplane.",
        "Children smiling and waving at camera",
        "A boy is jumping on skateboard in the middle of a red bridge.",
    ]
    positives = [
        "A person is outdoors, on a horse.",
        "There are children looking at the camera.",
        "The boy does a skateboarding trick.",
    ]
    negatives = [
        "A person is at a diner, ordering an omelette.",
        "The kids are frowning",
        "The boy skates down the sidewalk.",
    ]
    evaluator = TripletEvaluator(anchors, positives, negatives, name="all_nli_dev")
    metrics = evaluator(model)
    assert evaluator.primary_metric == "all_nli_dev_cosine_accuracy"
    assert metrics[evaluator.primary_metric] == 1.0

    evaluator_with_margin = TripletEvaluator(anchors, positives, negatives, margin=0.7, name="all_nli_dev")
    metrics = evaluator_with_margin(model)
    assert metrics[evaluator.primary_metric] == 0.0


def test_triplet_evaluator_main_similarity_function_is_evaluated(stsb_bert_tiny_model: SentenceTransformer) -> None:
    # The model scores with cosine, so the requested euclidean accuracy must still be computed
    evaluator = TripletEvaluator(["a"], ["b"], ["c"], main_similarity_function="euclidean", name="dev")
    metrics = evaluator(stsb_bert_tiny_model)
    assert evaluator.primary_metric == "dev_euclidean_accuracy"
    assert evaluator.primary_metric in metrics


def test_triplet_evaluator_config_dict_margin() -> None:
    # The default margin is derived from _get_similarity_functions(), so it must stay recognized as
    # the default here rather than being reported as a configured margin.
    triplet = {"anchors": ["a"], "positives": ["p"], "negatives": ["n"]}
    assert "margin" not in TripletEvaluator(**triplet).get_config_dict()

    evaluator = TripletEvaluator(**triplet, margin=0.5)
    assert evaluator.get_config_dict()["margin"] == {"cosine": 0.5, "dot": 0.5, "manhattan": 0.5, "euclidean": 0.5}


def test_triplet_evaluator_rejects_unknown_margin_keys() -> None:
    with pytest.raises(ValueError, match=r"unexpected keys \['cosien'\]"):
        TripletEvaluator(anchors=["a"], positives=["p"], negatives=["n"], margin={"cosien": 0.5})


def test_triplet_evaluator_rejects_unknown_similarity_fn_names() -> None:
    # Without this guard a typo passes construction, weakens the margin validation into accepting
    # the same typo, and only fails deep in __call__ at scoring time.
    with pytest.raises(ValueError, match=r"unexpected names \['cosin'\]"):
        TripletEvaluator(anchors=["a"], positives=["p"], negatives=["n"], similarity_fn_names=["cosin"])


@pytest.mark.parametrize("evaluator_cls", [TripletEvaluator, SparseTripletEvaluator, MultiVectorTripletEvaluator])
@pytest.mark.parametrize(
    ("anchors", "positives", "negatives", "message"),
    [
        ([], [], [], "at least one"),
        (["a"], ["b", "c"], ["d"], "must have the same length"),
        (["a"], ["b"], ["c", "d"], "must have the same length"),
    ],
)
def test_triplet_rejects_invalid_inputs(evaluator_cls, anchors, positives, negatives, message) -> None:
    with pytest.raises(ValueError, match=message):
        evaluator_cls(anchors, positives, negatives)
