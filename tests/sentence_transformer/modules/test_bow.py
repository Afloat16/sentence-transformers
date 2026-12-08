from __future__ import annotations

import pytest
import torch

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import BoW


@pytest.mark.parametrize("cumulative", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_bow_encode_weighted_terms(cumulative, batch_size):
    model = SentenceTransformer(
        modules=[
            BoW(
                ["red", "blue", "green"],
                word_weights={"red": 0.2, "blue": -0.3},
                unknown_word_weight=0.4,
                cumulative_term_frequency=cumulative,
            )
        ],
        device="cpu",
    )
    embeddings = model.encode(
        ["red red blue", "", "missing words", "green blue green red"],
        batch_size=batch_size,
        convert_to_tensor=True,
        show_progress_bar=False,
    )
    expected = torch.tensor(
        [[0.4 if cumulative else 0.2, -0.3, 0], [0, 0, 0], [0, 0, 0], [0.2, -0.3, 0.8 if cumulative else 0.4]]
    )
    torch.testing.assert_close(embeddings, expected, rtol=0, atol=0)


@pytest.mark.parametrize("cumulative", [False, True])
def test_bow_preserves_repeated_weight_accumulation(cumulative):
    module = BoW(
        ["red", "blue", "green"],
        word_weights={"red": 0.1, "blue": -0.3, "green": 1.0 / 7},
        cumulative_term_frequency=cumulative,
    )
    tokens = [[0, 2, 0, 1, 2] * 200, [], [1] * 257]
    expected = torch.zeros(len(tokens), module.get_embedding_dimension())
    for row, indices in enumerate(tokens):
        for index in indices:
            if cumulative:
                expected[row, index] += module.weights[index]
            else:
                expected[row, index] = module.weights[index]
    actual = module.get_sentence_features(tokens)["sentence_embedding"]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("cumulative", [False, True])
def test_bow_encode_round_trip(cumulative, tmp_path):
    model = SentenceTransformer(
        modules=[BoW(["red", "blue"], word_weights={"red": 1.0 / 7}, cumulative_term_frequency=cumulative)],
        device="cpu",
    )
    sentences = ["red red blue", "blue", ""]
    expected = model.encode(sentences, convert_to_tensor=True)
    model.save(str(tmp_path))
    restored = SentenceTransformer(str(tmp_path), device="cpu")
    torch.testing.assert_close(restored.encode(sentences, convert_to_tensor=True), expected, rtol=0, atol=0)
