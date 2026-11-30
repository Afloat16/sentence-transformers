## Problem

Transformers such as BERT accept a shared `position_ids` or `token_type_ids` row with shape `(1, sequence_length)`, broadcasting it across the batch. A custom preprocessor/collator can therefore supply one position offset or segment pattern without expanding it to every sentence.

GradCache's padded-input slicing treats that row as a per-example tensor. After the first mini-batch, `value[begin:end]` is empty, so cached training fails in the real BERT embedding layer with a batch-size mismatch. The same input works with the ordinary loss. This affects explicitly supplied shared token metadata; ordinary per-example tokenizer outputs are unaffected.

Found through code analysis and confirmed with the public loss API and a native `SentenceTransformerTrainer` run using a pretrained model and STS-B sentence pairs.

## Change

Preserve a two-dimensional, single-row `position_ids` or `token_type_ids` tensor in every padded mini-batch, while applying the existing trailing-padding trim to its token axis. Per-example inputs and the separate flattened/VLM slicing paths retain their existing handling.

The regression uses non-default positions and segment IDs, compares cached versus ordinary loss and every model gradient, and checks that the original inputs are unchanged. It covers both shared and per-example tensors with fixed-size and token-budget mini-batches.

## Validation

- New regression on the base: **4 failed, 4 passed**. On the change: **8 passed**.
- Relevant final native suite: **113 passed, 2 skipped, 5 deselected**. The two skips require MPS. The five deselections require uncached DistilBERT/Gemma3 weights unavailable in this environment; the initial run's model-loading errors are retained in the evidence.
- `pre-commit run --all-files`: all Ruff/format/typos hooks passed over the repository. `git diff --check` passed.

Exact related-suite command:

```bash
pytest -q -rs \
  tests/sentence_transformer/losses/test_gradcache.py \
  tests/sentence_transformer/losses/test_cmnrl.py \
  tests/sentence_transformer/losses/test_cached_mnsrl.py \
  tests/sentence_transformer/losses/test_cached_gist_embed.py \
  tests/sentence_transformer/losses/test_merged_forward.py \
  tests/sentence_transformer/losses/test_gradcache_shared_token_inputs.py \
  -k 'not test_cmnrl_same_grad and not test_cached_gemma3_mixed_images_matches_non_cached'
```

The native Trainer reproducer uses `sentence-transformers-testing/stsb-bert-tiny-safetensors` at revision `f3cb857cba53019a20df283396bcca179cf051a4`, the first seven STS-B train pairs at dataset revision `ab7a5ac0e35aa22088bdcf23e7fd99b220e53308`, batch size 7, mini-batch size 3, and a native data collator with a custom preprocessing function. Both shared token keys are provided together. Dropout is disabled, the seed is 29, and the learning rate is `2e-5`.

The base crashes before completing a training step. The change completes one step with loss `0.37262809`, finite parameters, and a maximum word-embedding update of `2.0027e-5`. CPU validation used Python 3.12.14, Torch 2.15.0+cpu and Transformers 5.22.2. GPU and the full repository suite were not run; no speed, memory, or convergence improvement is claimed.

[Reproducers, raw baseline/final results, exact commands, and provenance](https://github.com/Afloat16/sentence-transformers/tree/verification/gradcache-shared-token-positions-20261130b/verification/gradcache-shared-token-positions).

Novelty check covered all 13 prior author PRs, all 146 current fork heads (three historical slicing implementations plus the newly published MegaBatch branches), and the full relevant upstream changes and discussions in #3862, #3859, #4157, #3854, #4161, and #4375. No prior handling of these broadcast token rows was found.

Contribution owner: @Afloat16. Significant AI assistance was used for implementation and validation, as required to be disclosed by this repository's contribution guidelines.
