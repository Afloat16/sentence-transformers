# Shared token positions and segments in GradCache

Production source: [8aea08479fa657f77094c660bdabeece2d2973c5](https://github.com/Afloat16/sentence-transformers/commit/8aea08479fa657f77094c660bdabeece2d2973c5).
Independent upstream base: `0ca75d3020649caa9ac4d46490141f2d74a8d33d`.
Tested local source: `f15d952096e5893cc7a2e849a3812880a7c59005`.
Both production trees: `92ec176997c928abbb33beb8735df03b92aa0c26`.
The source commit has two files: six production lines and eight regression cases. This verification branch is independent evidence, not another production change or a merged contribution.

## Problem and affected workflow

A custom preprocessor or data collator can provide a shared two-dimensional `(1, L)` BERT `position_ids` or `token_type_ids` row. BERT broadcasts it over the sentence batch. GradCache previously sliced its first dimension as though it contained one row per sentence, leaving later mini-batches with zero rows. Ordinary loss training accepts the same features.

The production change retains these shared rows in padded mini-batches and still trims their trailing token padding. Other per-example features and flattened/VLM custom ranges keep their original handling. This was discovered through code analysis and confirmed through actual public API and native Trainer runs, not reported as a pre-existing user incident. Default per-example tokenizer outputs were not affected.

## Recorded results

- The eight real-model regression cases: base 4 failures / 4 passes; changed 8 passes. Both shared keys, ordinary per-example controls, fixed and token-budget mini-batches, every model gradient, and input immutability are checked. Non-default positions and segment patterns prevent dropping a key from satisfying the comparison.
- Final six-module relevant suite: **113 passed, 2 MPS skips, 5 deselected**. Eight new cases are already included in 113. The initial suite tried all cases: its five failures were unavailable DistilBERT/Gemma3 model downloads, retained in the archive. They are not counted as passes.
- Repository `pre-commit run --all-files`: Ruff check, Ruff format and typos all pass (604 files considered); `git diff --check` passes.
- Native Trainer before: real BERT throws a batch-dimension 3-versus-0 RuntimeError. After: one step completes, loss `0.3726280927658081`, maximum word-embedding update `2.002716064453125e-05`, all parameters finite.
- CPU only. Python 3.12.14, Torch 2.15.0+cpu, Transformers 5.22.2, Datasets 5.2.0, huggingface_hub 1.33.0. No full repository, minimum-supported-version, GPU, performance, memory, or convergence claim.

## Real model and dataset

Model: `sentence-transformers-testing/stsb-bert-tiny-safetensors`, revision `f3cb857cba53019a20df283396bcca179cf051a4`.
Dataset: `sentence-transformers/stsb`, revision `ab7a5ac0e35aa22088bdcf23e7fd99b220e53308`, train split, first seven rows for Trainer (first six for the smaller public-loss probe). This is the ordinary original row order; no outcome-dependent row selection.
The full local train-split JSON export is 742,514 bytes, SHA-256 `273e1a5fe7711bfb40ffb8436625d1ff1acbcbd6aa8f945d3ad006df8982ee78`. Regenerate exactly with `json.dumps(dataset.to_dict(), ensure_ascii=False)` and no trailing newline. The model weights and dataset copy are not bundled.

Trainer settings: batch 7, mini-batch 3, one update, AdamW defaults with learning rate `2e-5`, seed/data seed 29, dropout disabled, one Torch/BLAS CPU thread. Native `SentenceTransformerDataCollator` calls a custom `preprocess_fn` returning `position_ids=arange(L)+7` and `token_type_ids=arange(L)%2`, both with shape `(1,L)`.

## Reproduce the Trainer workflow

Use a Sentence Transformers development environment with the pinned revisions downloaded first. The saved script is unchanged from the measured run and expects its own parent directory to be named `numeric_new`, with the dataset export one directory above it. `--checkout` selects the production source checkout independently.

```bash
mkdir -p repro/numeric_new
cp verify_st_gradcache_trainer.py repro/numeric_new/
# In your development environment, create the input export from the pinned dataset:
python - <<'PY'
from datasets import load_dataset
from pathlib import Path
import hashlib, json
data = load_dataset('sentence-transformers/stsb', revision='ab7a5ac0e35aa22088bdcf23e7fd99b220e53308', split='train')
payload = json.dumps(data.to_dict(), ensure_ascii=False).encode()
assert hashlib.sha256(payload).hexdigest() == '273e1a5fe7711bfb40ffb8436625d1ff1acbcbd6aa8f945d3ad006df8982ee78'
Path('repro/st-benchmark-data.json').write_bytes(payload)
PY
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 \
  python repro/numeric_new/verify_st_gradcache_trainer.py \
  --checkout /absolute/path/to/base-checkout --output baseline.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 \
  python repro/numeric_new/verify_st_gradcache_trainer.py \
  --checkout /absolute/path/to/source-checkout --output candidate.json
```

The Trainer script sets `local_files_only=True` for model loading. Set `HF_HOME` and `HF_DATASETS_CACHE` for your cache if needed. Our run additionally used `HF_HUB_OFFLINE=1` after downloading the exact model/data revisions. The small public-loss probe uses the same workspace convention and a fixed `numeric_new/st-gradcache-positions` checkout; the Trainer script above is the portable, checkout-selectable reproducer.

## Relevant final gate

Run from the production checkout in that development environment:

```bash
pytest -q -rs \
  tests/sentence_transformer/losses/test_gradcache.py \
  tests/sentence_transformer/losses/test_cmnrl.py \
  tests/sentence_transformer/losses/test_cached_mnsrl.py \
  tests/sentence_transformer/losses/test_cached_gist_embed.py \
  tests/sentence_transformer/losses/test_merged_forward.py \
  tests/sentence_transformer/losses/test_gradcache_shared_token_inputs.py \
  -k 'not test_cmnrl_same_grad and not test_cached_gemma3_mixed_images_matches_non_cached'
pre-commit run --all-files
git diff --check
```

The initial unfiltered run, original baseline tracebacks, final logs, exact source metadata, and raw Trainer JSON are retained. The base and changed implementations were tested with the identical submitted regression.

## Novelty and contribution policy

All 13 historical author PRs (including closed/unmerged), 146 fork heads, and upstream searches were checked. Actual `_create_minibatch` source across the initial 144 heads had three variants; both newly published MegaBatch heads were checked separately. Full patches and issue/review discussions for upstream #3862, #3859, #4157, #3854, #4161, #4375 were read. Those changes concern engine consolidation, token budgets, VLM image slicing, prior MegaBatch metadata, autocast replay and trainable-head gradients; none implements these shared two-dimensional token rows. Full audit is in the archive. This reports what was checked, not an absolute proof that no unindexed work exists.

Contribution owner: @Afloat16. Significant AI assistance was used for implementation and validation, as required to be disclosed by this repository's contribution guidelines. `CONTRIBUTING-at-base.md` preserves that exact requirement. No forced co-author attribution or stricter simultaneous-open limit was found.
