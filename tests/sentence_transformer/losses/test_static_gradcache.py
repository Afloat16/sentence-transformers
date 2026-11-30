from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.base.losses.gradcache import _create_minibatch, _get_batch_size, _minibatch_ranges
from sentence_transformers.base.modules import Router
from sentence_transformers.sentence_transformer.losses import (
    CachedMultipleNegativesRankingLoss,
    MegaBatchMarginLoss,
    MultipleNegativesRankingLoss,
)
from sentence_transformers.sentence_transformer.modules import StaticEmbedding


def make_model(routed: bool = False) -> SentenceTransformer:
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "cat": 1, "dog": 2, "bird": 3, "animal": 4}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    module = StaticEmbedding(
        tokenizer, embedding_weights=torch.randn(5, 8, generator=torch.Generator().manual_seed(42))
    )
    if routed:
        module = Router.for_query_document(query_modules=[module], document_modules=[deepcopy(module)])
    model = SentenceTransformer(modules=[module], device="cpu")
    model.model_card_data.generate_widget_examples = False
    return model


def test_embedding_bag_minibatches_preserve_empty_rows_and_rebase_offsets() -> None:
    model = make_model()
    texts = ["cat dog", "", "bird", "", "animal cat dog"]
    features = model.preprocess(texts)
    assert _get_batch_size(features) == len(texts)
    assert _minibatch_ranges(features, mini_batch_size=2, mini_batch_num_tokens=3) == [(0, 4), (4, 5)]
    for begin, end in [(0, 2), (1, 4), (3, 5), (1, 2), (0, 9)]:
        actual = _create_minibatch(features, begin, end)
        expected = model.preprocess(texts[begin:end])
        torch.testing.assert_close(actual["input_ids"], expected["input_ids"])
        torch.testing.assert_close(actual["offsets"], expected["offsets"])
        torch.testing.assert_close(model(actual)["sentence_embedding"], model(expected)["sentence_embedding"])


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.parametrize("token_budget", [None, 3])
@pytest.mark.parametrize("kind", ["mnrl", "symmetric", "margin"])
def test_static_cached_loss_matches_loss_gradients_and_update(
    routed: bool, token_budget: int | None, kind: str
) -> None:
    model = make_model(routed).double()
    reference = deepcopy(model)
    kwargs = {"mini_batch_size": 2, "mini_batch_num_tokens": token_budget}
    if kind == "margin":
        cached = MegaBatchMarginLoss(model, **kwargs)
        plain = MegaBatchMarginLoss(reference, use_mini_batched_version=False)
    else:
        config = {"scale": 2.0}
        if kind == "symmetric":
            config.update(directions=("query_to_doc", "doc_to_query"), partition_mode="per_direction")
        cached = CachedMultipleNegativesRankingLoss(model, **kwargs, **config)
        plain = MultipleNegativesRankingLoss(reference, **config)

    columns = [["cat dog", "", "bird", "animal cat dog", "dog"], ["cat", "bird animal", "", "animal", "dog cat"]]
    tasks = ["query", "document"]
    features = [model.preprocess(column, task=task) for column, task in zip(columns, tasks)]
    reference_features = [reference.preprocess(column, task=task) for column, task in zip(columns, tasks)]
    actual = cached(features, None)
    expected = plain(reference_features, None)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    (0.25 * actual).backward()
    (0.25 * expected).backward()
    for parameter, reference_parameter in zip(model.parameters(), reference.parameters()):
        assert parameter.grad is not None
        torch.testing.assert_close(parameter.grad, reference_parameter.grad, rtol=1e-10, atol=1e-12)
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    torch.optim.SGD(reference.parameters(), lr=0.1).step()
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=1e-10, atol=1e-12)


def test_static_gradcache_trains_through_trainer(tmp_path) -> None:
    model = make_model()
    initial = model[0].embedding.weight.detach().clone()
    trainer = SentenceTransformerTrainer(
        model=model,
        loss=CachedMultipleNegativesRankingLoss(model, mini_batch_size=2),
        train_dataset=Dataset.from_dict(
            {
                "anchor": ["cat", "dog", "bird", "animal"],
                "positive": ["cat animal", "dog animal", "bird animal", "cat dog"],
            }
        ),
        args=SentenceTransformerTrainingArguments(
            output_dir=str(tmp_path),
            use_cpu=True,
            max_steps=2,
            learning_rate=0.1,
            per_device_train_batch_size=4,
            save_strategy="no",
            report_to="none",
            disable_tqdm=True,
        ),
    )
    result = trainer.train()
    assert torch.isfinite(torch.tensor(result.training_loss))
    assert not torch.equal(model[0].embedding.weight, initial)
