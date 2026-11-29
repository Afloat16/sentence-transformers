from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from torch.multiprocessing.reductions import StorageWeakRef
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from sentence_transformers import CrossEncoder
from sentence_transformers.base.modules import Transformer
from sentence_transformers.cross_encoder.modules import LogitScore


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("false_token_id", [None, 11])
def test_logit_scores_own_only_their_selected_values(
    dtype: torch.dtype, batch_size: int, false_token_id: int | None
) -> None:
    logits = torch.arange(batch_size * 3 * 31, dtype=dtype).reshape(batch_size, 3, 31).requires_grad_()
    head = LogitScore(true_token_id=7, false_token_id=false_token_id)
    features = {"causal_logits": logits}

    scores = head(features)["scores"]

    expected = logits[:, -1, 7]
    if false_token_id is not None:
        expected = expected - logits[:, -1, false_token_id]
    torch.testing.assert_close(scores.squeeze(1), expected, rtol=0, atol=0)
    assert scores.untyped_storage().nbytes() == scores.numel() * scores.element_size()
    assert features["causal_logits"] is logits
    scores.sum().backward()
    expected_grad = torch.zeros_like(logits)
    expected_grad[:, -1, 7] = 1
    if false_token_id is not None:
        expected_grad[:, -1, false_token_id] = -1
    torch.testing.assert_close(logits.grad, expected_grad, rtol=0, atol=0)


@pytest.fixture(scope="module")
def causal_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("local-causal-logit-score")
    vocabulary = {"[PAD]": 0, "[UNK]": 1, "alpha": 2, "beta": 3, "gamma": 4, "yes": 5, "no": 6}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", model_max_length=32
    )
    tokenizer.save_pretrained(path)
    config = LlamaConfig(
        vocab_size=257,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
        pad_token_id=0,
        attention_dropout=0.0,
    )
    with torch.random.fork_rng():
        torch.manual_seed(23)
        LlamaForCausalLM(config).save_pretrained(path)
    return path


def make_causal_reranker(path: Path, false_token_id: int | None) -> CrossEncoder:
    backbone = Transformer(
        str(path), transformer_task="text-generation", model_kwargs={"attn_implementation": "eager"}
    )
    return CrossEncoder(
        modules=[backbone, LogitScore(true_token_id=5, false_token_id=false_token_id)],
        activation_fn=torch.nn.Identity(),
        device="cpu",
    )


@pytest.mark.parametrize("false_token_id", [None, 6])
@pytest.mark.parametrize("activation", [torch.nn.Identity, torch.nn.Sigmoid])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_native_causal_predict_does_not_retain_old_vocabulary_logits(
    causal_checkpoint: Path, false_token_id: int | None, activation: type[torch.nn.Module], batch_size: int
) -> None:
    model = make_causal_reranker(causal_checkpoint, false_token_id)
    model.eval()
    pairs = [("alpha", text) for text in ["beta gamma", "gamma", "alpha beta"]] * 3
    with torch.inference_mode():
        logits = model[0](model.preprocess(pairs))["causal_logits"][:, -1]
        expected = logits[:, 5]
        if false_token_id is not None:
            expected = expected - logits[:, false_token_id]
        expected = activation()(expected)

    storages = []
    live_bytes = []

    def record_storage(module, args, output):
        storage = output["causal_logits"].untyped_storage()
        storages.append((StorageWeakRef(storage), storage.nbytes()))
        live_bytes.append(sum(size for reference, size in storages if not reference.expired()))

    hook = model[0].register_forward_hook(record_storage)
    try:
        actual = model.predict(pairs, activation_fn=activation(), batch_size=batch_size, convert_to_tensor=True)
    finally:
        hook.remove()

    torch.testing.assert_close(actual, expected)
    # The previous output dictionary can remain live while the next forward runs, but old
    # score batches must not keep every full vocabulary-sized allocation alive until stacking.
    assert max(live_bytes) <= 2 * batch_size * model.config.vocab_size * actual.element_size()
    assert all(reference.expired() for reference, _ in storages)


@pytest.mark.parametrize("false_token_id", [None, 6])
def test_native_causal_score_gradients_match_direct_logit_selection(
    causal_checkpoint: Path, false_token_id: int | None
) -> None:
    model = make_causal_reranker(causal_checkpoint, false_token_id)
    reference = deepcopy(model)
    model.train()
    reference.train()
    pairs = [("alpha", "beta gamma"), ("gamma", "alpha")]

    scores = model(model.preprocess(pairs))["scores"]
    logits = reference[0](reference.preprocess(pairs))["causal_logits"][:, -1]
    expected = logits[:, 5]
    if false_token_id is not None:
        expected = expected - logits[:, false_token_id]
    scores.square().mean().backward()
    expected.square().mean().backward()

    for actual_parameter, expected_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual_parameter.grad, expected_parameter.grad, rtol=0, atol=0)
