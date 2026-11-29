from __future__ import annotations

import copy

import pytest

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.evaluation import ParaphraseMiningEvaluator
from sentence_transformers.sentence_transformer.modules import BoW


@pytest.mark.parametrize("add_transitive_closure", [False, True])
@pytest.mark.parametrize("reverse_row", [False, True])
def test_explicit_negative_labels_do_not_change_dictionary_during_construction(
    add_transitive_closure: bool, reverse_row: bool
) -> None:
    texts = {"a": "red", "b": "blue", "c": "red red", "d": "blue blue"}
    labels = {"a": {"b": False}, "c": {"d": True}, "d": {"c": True}}
    if reverse_row:
        labels["b"] = {}
    original = copy.deepcopy(labels)
    evaluator = ParaphraseMiningEvaluator(
        texts,
        duplicates_dict=labels,
        add_transitive_closure=add_transitive_closure,
        write_csv=False,
    )

    assert evaluator.total_num_duplicates == 1
    assert labels == original
    assert {key: dict(values) for key, values in evaluator.duplicates.items()} == original


@pytest.mark.parametrize("add_transitive_closure", [False, True])
def test_native_evaluation_keeps_only_supplied_or_transitive_labels(add_transitive_closure: bool) -> None:
    model = SentenceTransformer(modules=[BoW(["red", "blue", "green"])], device="cpu")
    texts = {"a": "red", "b": "red red", "c": "red blue", "d": "green", "e": "blue green"}
    evaluator = ParaphraseMiningEvaluator(
        texts,
        duplicates_list=[("a", "b"), ("b", "c")],
        duplicates_dict={"a": {"d": False}, "d": {"a": False}},
        add_transitive_closure=add_transitive_closure,
        write_csv=False,
    )
    original = copy.deepcopy(dict(evaluator.duplicates))
    expected = ParaphraseMiningEvaluator(
        texts,
        duplicates_list=[("a", "b"), ("b", "c")],
        add_transitive_closure=add_transitive_closure,
        write_csv=False,
    )(model)

    first = evaluator(model)
    second = evaluator(model)

    assert first == pytest.approx(expected)
    assert second == pytest.approx(expected)
    assert dict(evaluator.duplicates) == original


def test_many_native_mined_pairs_do_not_become_stored_negative_labels() -> None:
    model = SentenceTransformer(modules=[BoW(["same"])], device="cpu")
    texts = {str(i): "same" for i in range(128)}
    evaluator = ParaphraseMiningEvaluator(texts, duplicates_list=[("0", "1")], top_k=127, write_csv=False)

    metrics = evaluator(model)

    assert metrics["recall"] == 1.0
    assert metrics["average_precision"] == pytest.approx(1 / (128 * 127 / 2))
    assert sum(len(values) for values in evaluator.duplicates.values()) == 2
    assert set(evaluator.duplicates) == {"0", "1"}
