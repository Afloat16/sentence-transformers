from __future__ import annotations

from copy import deepcopy
from types import MethodType

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import CosineSimilarityLoss
from sentence_transformers.sentence_transformer.modules import BoW, Dense


def _scalar_features(self, tokenized_texts, pad_seq_length=0):
    vectors = []
    for tokens in tokenized_texts:
        vector = torch.zeros(self.get_embedding_dimension(), dtype=torch.float32)
        for token in tokens:
            if self.cumulative_term_frequency:
                vector[token] += self.weights[token]
            else:
                vector[token] = self.weights[token]
        vectors.append(vector)
    return {"sentence_embedding": torch.stack(vectors)}


@pytest.mark.parametrize("cumulative", [False, True])
def test_bow_does_not_dispatch_one_scalar_update_per_token(cumulative):
    module = BoW(["red", "blue", "green"], cumulative_term_frequency=cumulative)

    class CountScalarSelections(TorchDispatchMode):
        selections = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten.select.int:
                self.selections += 1
            return func(*args, **(kwargs or {}))

    mode = CountScalarSelections()
    with mode:
        result = module.get_sentence_features([[0, 1, 2] * 256] * 4)["sentence_embedding"]
    assert result.shape == (4, 3)
    assert mode.selections <= 4


@pytest.mark.parametrize("cumulative", [False, True])
@pytest.mark.parametrize("tokens", [[[0, 1, 1, 2], [], [3]], [[0] * 1024, [1, 3] * 1024, []]])
def test_bow_indexed_updates_preserve_weighted_counts(cumulative, tokens):
    module = BoW(
        ["red", "blue", "green", "unknown"],
        word_weights={"red": 0.1, "blue": -1.3, "green": 2.7},
        unknown_word_weight=0.7,
        cumulative_term_frequency=cumulative,
    )
    actual = module.get_sentence_features(tokens)["sentence_embedding"]
    expected = _scalar_features(module, tokens)["sentence_embedding"]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("cumulative", [False, True])
def test_bow_public_encoding_and_training_match_scalar_updates(cumulative):
    torch.manual_seed(29)
    model = SentenceTransformer(
        modules=[
            BoW(
                ["red", "blue", "green", "car", "boat"],
                word_weights={"red": 0.1, "blue": 1.3},
                cumulative_term_frequency=cumulative,
            ),
            Dense(5, 8),
        ]
    )
    reference = deepcopy(model)
    reference[0].get_sentence_features = MethodType(_scalar_features, reference[0])
    texts = ["Red red car!", "blue boat blue", "green unknown", ""]
    torch.testing.assert_close(
        model.encode(texts, convert_to_tensor=True), reference.encode(texts, convert_to_tensor=True)
    )

    model.train()
    reference.train()
    columns = [texts[:3], ["blue car", "green red boat", "red"]]
    labels = torch.tensor([0.2, 0.5, 0.8])
    actual = CosineSimilarityLoss(model)([model.preprocess(column) for column in columns], labels)
    expected = CosineSimilarityLoss(reference)([reference.preprocess(column) for column in columns], labels)
    actual.backward()
    expected.backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual_grads = {name: p.grad for name, p in model.named_parameters()}
    expected_grads = {name: p.grad for name, p in reference.named_parameters()}
    torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)
