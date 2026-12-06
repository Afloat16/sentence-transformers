from __future__ import annotations

import pytest
import torch

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import BoW


@pytest.mark.parametrize("cumulative", [False, True])
def test_bow_encode_repeated_and_unknown_terms(cumulative):
    bow = BoW(
        ["alpha", "beta", "gamma", "delta"],
        word_weights={"alpha": 0.1, "beta": -0.25, "gamma": 0},
        unknown_word_weight=0.75,
        cumulative_term_frequency=cumulative,
    )
    model = SentenceTransformer(modules=[bow], device="cpu")
    sentences = ["alpha beta alpha gamma delta", "unknown words", "", "alpha " * 1000, "delta beta beta"]

    expected = torch.zeros(len(sentences), 4)
    for row, sentence in zip(expected, sentences):
        for token in bow.tokenizer.tokenize(sentence):
            if cumulative:
                row[token] += bow.weights[token]
            else:
                row[token] = bow.weights[token]

    actual = model.encode(sentences, convert_to_tensor=True, show_progress_bar=False, batch_size=2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("cumulative", [False, True])
def test_bow_save_load_preserves_weighted_encoding(tmp_path, cumulative):
    model = SentenceTransformer(
        modules=[BoW(["alpha", "beta"], word_weights={"alpha": 0.1}, cumulative_term_frequency=cumulative)],
        device="cpu",
    )
    sentences = ["alpha alpha beta", "beta", ""]
    expected = model.encode(sentences, convert_to_tensor=True)
    model.save(str(tmp_path))
    restored = SentenceTransformer(str(tmp_path), device="cpu", local_files_only=True)
    actual = restored.encode(sentences, convert_to_tensor=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
