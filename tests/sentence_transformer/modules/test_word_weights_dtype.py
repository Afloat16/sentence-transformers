from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Dense, Pooling, WordEmbeddings, WordWeights
from sentence_transformers.sentence_transformer.modules.tokenizer import WhitespaceTokenizer


def make_weighted_model(dtype: torch.dtype) -> SentenceTransformer:
    vocab = ["[PAD]", "alpha", "beta", "gamma"]
    tokenizer = WhitespaceTokenizer(vocab=vocab, stop_words=[], do_lower_case=False)
    embedding = WordEmbeddings(
        tokenizer, torch.tensor([[0.0, 0.0], [1.0, 2.0], [3.0, -1.0], [-2.0, 0.5]]), update_embeddings=True
    )
    model = SentenceTransformer(
        modules=[
            embedding,
            WordWeights(vocab, {"alpha": 2.0, "beta": 0.5, "gamma": 1.5}),
            Pooling(2),
            Dense(2, 3),
            Dense(3, 2),
        ]
    ).to(dtype=dtype)
    with torch.no_grad():
        model[3].linear.weight.copy_(torch.tensor([[0.25, 0.5], [-0.5, 0.25], [0.125, -0.25]]))
        model[3].linear.bias.fill_(0.125)
        model[4].linear.weight.copy_(torch.tensor([[0.25, 0.5, -0.25], [0.5, -0.25, 0.125]]))
        model[4].linear.bias.fill_(-0.125)
    return model


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_weighted_dan_encode_uses_the_model_dtype(dtype: torch.dtype, batch_size: int) -> None:
    model = make_weighted_model(dtype)
    texts = ["alpha beta", "gamma", "alpha beta gamma", "", "unknown"]
    reference = deepcopy(model).double().encode(texts, batch_size=batch_size, convert_to_tensor=True)

    actual = model.encode(texts, batch_size=batch_size, convert_to_tensor=True)

    assert actual.dtype == dtype
    tolerance = {torch.float16: 2e-3, torch.bfloat16: 2e-2, torch.float32: 1e-6, torch.float64: 1e-12}[dtype]
    torch.testing.assert_close(actual.double(), reference, rtol=tolerance, atol=tolerance)
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.int64])
def test_word_weights_keeps_weighted_tokens_and_denominator_in_weight_dtype(
    dtype: torch.dtype, mask_dtype: torch.dtype
) -> None:
    module = WordWeights(["pad", "alpha", "beta"], {"pad": 4.0, "alpha": 2.0, "beta": 0.5}).to(dtype)
    tokens = torch.tensor([[[1, 2], [3, 4], [9, 9]]], dtype=dtype, requires_grad=True)
    mask = torch.tensor([[1, 1, 0]], dtype=mask_dtype)
    result = module({"input_ids": torch.tensor([[1, 2, 0]]), "token_embeddings": tokens, "attention_mask": mask})

    torch.testing.assert_close(result["token_embeddings"], torch.tensor([[[2, 4], [1.5, 2], [0, 0]]], dtype=dtype))
    torch.testing.assert_close(result["token_weights_sum"], torch.tensor([2.5], dtype=dtype))
    assert result["attention_mask"] is mask
    torch.testing.assert_close(tokens.detach(), torch.tensor([[[1, 2], [3, 4], [9, 9]]], dtype=dtype))
    result["token_embeddings"].sum().backward()
    torch.testing.assert_close(tokens.grad, torch.tensor([[[2, 2], [0.5, 0.5], [0, 0]]], dtype=dtype))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_weighted_dan_training_updates_word_weights_and_projection(dtype: torch.dtype) -> None:
    model = make_weighted_model(dtype)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.25)
    before_weights = model[1].emb_layer.weight.detach().clone()
    before_projection = model[3].linear.weight.detach().clone()

    embedding = model(model.preprocess(["alpha beta", "beta gamma"]))["sentence_embedding"]
    loss = (embedding.float() - torch.tensor([[0.8, -0.2], [-0.5, 0.7]])).square().mean()
    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert parameter.grad.dtype == dtype
        assert torch.isfinite(parameter.grad).all()
    optimizer.step()
    assert not torch.equal(model[1].emb_layer.weight, before_weights)
    assert not torch.equal(model[3].linear.weight, before_projection)
