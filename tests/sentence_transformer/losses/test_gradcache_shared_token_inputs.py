from __future__ import annotations

import pytest
import torch

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import (
    CachedMultipleNegativesRankingLoss,
    MultipleNegativesRankingLoss,
)
from tests.sentence_transformer.losses.utils import assert_trained, disable_dropout, gradients


@pytest.mark.parametrize("key", ["position_ids", "token_type_ids"])
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("minibatching", [{"mini_batch_size": 3}, {"mini_batch_num_tokens": 16}])
def test_cached_loss_preserves_shared_token_inputs(
    stsb_bert_tiny_model: SentenceTransformer, key: str, shared: bool, minibatching: dict
) -> None:
    model = stsb_bert_tiny_model.to("cpu")
    disable_dropout(model)
    model.train()
    columns = [
        ["a", "a much longer anchor sentence", "c and d", "the last anchor sentence", "e", "f g h", "i"],
        ["short", "a longer positive sentence", "p", "another positive text", "q r", "s", "t u"],
    ]

    def features():
        result = []
        for column in columns:
            feature = model.preprocess(column)
            width = feature["input_ids"].size(1)
            # Use non-default positions/segments so dropping the key is not a valid fix.
            value = torch.arange(width) + 7 if key == "position_ids" else torch.arange(width) % 2
            feature[key] = value.unsqueeze(0)
            if not shared:
                feature[key] = feature[key].expand(len(column), -1).clone()
            result.append(feature)
        return result

    labels = torch.zeros(len(columns[0]), dtype=torch.long)
    model.zero_grad()
    plain_loss = MultipleNegativesRankingLoss(model)(features(), labels)
    plain_loss.backward()
    plain_grads = gradients(model)

    model.zero_grad()
    batch = features()
    original = [{k: v.clone() for k, v in column.items() if isinstance(v, torch.Tensor)} for column in batch]
    cached_loss = CachedMultipleNegativesRankingLoss(model, **minibatching)(batch, labels)
    cached_loss.backward()
    cached_grads = gradients(model)

    assert_trained(cached_grads)
    assert cached_loss.item() == pytest.approx(plain_loss.item(), rel=1e-4, abs=1e-5)
    for name, grad in cached_grads.items():
        torch.testing.assert_close(grad, plain_grads[name], rtol=1e-4, atol=1e-5, msg=name)
    for column, snapshot in zip(batch, original):
        for name, value in snapshot.items():
            torch.testing.assert_close(column[name], value, rtol=0, atol=0)
