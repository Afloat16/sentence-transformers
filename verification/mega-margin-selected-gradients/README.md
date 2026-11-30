# Cached MegaBatchMarginLoss verification

Source: [`02edc2ba1012fab20b0d7ff43d56408d04081340`](https://github.com/Afloat16/sentence-transformers/commit/02edc2ba1012fab20b0d7ff43d56408d04081340), independent of upstream `0ca75d3020649caa9ac4d46490141f2d74a8d33d`.

The exact tested production file has SHA256 `ced86a2609038eb704aba91502830aeba436bbdc502f36482ab39a06e162d8a5`. Benchmark records retain the checkout's baseline HEAD because they ran before the remote source commit was created; their `source_file_sha256` identifies the actual candidate bytes. The API-created source tree was compared with the local staged tree: `c525e1f4ce385fe3ac5a297ac6ba862e84ba2fe0`.

## Scope and results

Only cached scoring with `with_backward=True` changes. Exact chunked mining retains the first hardest negative and diagonal exclusion. Selected positive/negative pairs enter the gradient graph, normalization is shared, and one backward computes the embedding gradients. The original per-chunk sum/divide/sum order is retained. Uncached and evaluation scoring retain their original algorithms.

The final raw results are `st-mega-benchmark.json` (24 complete-training records), `st-mega-loss-benchmark.json` (8 processes, each with 3 scoring workloads), and `st-mega-benchmark-summary.json`. Every measured and warmup loss is retained. The published PR body accompanies these results as `pull-request.md`.

The real model and data are pinned in `st-mega-hub-provenance.json`: the official `sentence-transformers-testing/stsb-bert-tiny-safetensors` model and `sentence-transformers/stsb` train split. Pairs are selected in dataset order with score >= 0.6, excluding equal or previously selected texts. There are 2,797 eligible pairs; workloads take 128, 512 or 2,048. All runs use maximum sequence length 32 and mini-batch size 50.

Complete training measures forward, the cached backward/replay, and AdamW updates at learning rate 2e-5. Model loading and tokenization are outside the timer. Dropout is disabled for deterministic comparisons while the model remains in training mode. The existing real-model dropout replay tests separately pass. Each fresh process performs one warmup and three measured updates. Both versions have four fresh processes, ordered ABBAABBA; CPU affinity is 6 with one Torch/BLAS thread. The three median CPU times are 269.787→255.005, 1260.196→958.389, and 5127.779→4819.374 ms. At batch 2,048 the intervals overlap and one changed run is slower; small-batch gains are also inconclusive on this shared host.

The scoring benchmark uses real embeddings from that same model, with distinct detached leaf tensors for each mini-batch, as the production GradCache path does. Each process performs two warmups and nine measurements per batch size. CPU medians are 2.296→1.777, 14.817→5.044, and 153.185→32.205 ms. This is a stage-level result, not a promise of the same end-to-end speedup.

All four repetitions of a given version and workload produce identical final state and gradient hashes. Across versions, every one of the 39 state tensors and 37 gradient tensors passes `rtol=1e-4`, with `atol=1e-6` for state and `1e-5` for gradients. Maximum state difference is 1.441e-6 and maximum gradient difference 8.941e-8. These are floating-point comparisons; the hashes differ across versions. Full-process peak RSS is approximately unchanged. GPU/TF32, convergence, and the full repository suite were not evaluated.

## Correctness and gates

- `st-mega-tests-v5.log`: all 36 relevant tests pass, including 12 new parameterized reference cases covering float64/float32/float16/bfloat16, CPU autocast, zeros, first-index ties, and singleton batches, plus all 24 existing real-model tests.
- `st-mega-precommit-final.log`: every repository pre-commit hook passes over all tracked files.
- `review_st_mega_bf16.py`, `.json`, `.log`: an independent original-vs-final cached comparison of 10 BF16 autocast cases. Losses match exactly, anchor gradients match exactly, and the largest positive-gradient difference is 1.212e-6.
- `st-mega-fork-audit.json`: all 144 pre-existing fork branches, containing three historical file versions. None implements selected-pair cached backpropagation. All 13 prior author PRs and upstream MegaBatchMarginLoss/mining PRs were also reviewed; #3862 is the existing GradCache consolidation, with a different scope.

The earlier broad prototype also changed uncached scoring and had small-batch regressions. Its `st-mega-probe-v2.log`, `st-mega-probe-v3.log`, and `st-mega-matrix-probe.json` are historical exploratory data, not measurements of this final source. The final change was narrowed to the cached backward path. The independent BF16 review also caught a change in scalar reduction order; the final implementation retains the original order. No failed experiment is treated as a final success.

## Reproduce

Create an environment satisfying this repository's development dependencies. The measured environment used Python 3.12.14, Torch 2.15.0+cpu, Transformers 5.22.2, Tokenizers 0.23.3, Datasets 5.2.0, and NumPy 2.2.6. Set `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1`, and the BLAS/OpenMP thread variables to 1. Put checkouts of the base and source commits in separate directories.

Export the pinned STS-B train split with `Dataset.to_dict()` followed by `json.dumps(..., ensure_ascii=False)` to match `dataset_export_sha256` in the raw records. Download the pinned model through its normal Hub API before invoking the benchmark; model loads inside the script use `local_files_only=True`.

Run `benchmark_st_mega_training.py --checkout CHECKOUT --data DATA.json --batch-size 512 --output RESULT.json`, changing the checkout between base and candidate. The optional `--parameters RESULT.pt` writes the final state and gradients for numerical comparison. Repeat for batch sizes 128 and 2048 in the recorded ABBAABBA order. `run_st_mega_benchmark.py` is the exact orchestration script used here; its workspace root is environment-specific.

To reproduce the scoring stage, use the same pinned model with maximum sequence length 32 and public `model.encode(..., batch_size=50, convert_to_tensor=True, show_progress_bar=False)` on the two columns of the 2,048 selected pairs. Save the two tensors with `torch.save`, then run `benchmark_st_mega_loss.py --checkout CHECKOUT --embeddings EMBEDDINGS.pt --output RESULT.json` in the same ABBAABBA order. Tensor serialization-container hashes can vary with output filename; compare the tensor values when regenerating this input. Model weights and the dataset are obtained from their original publishers, not redistributed here.

All source files in this verification directory are evidence and reproduction tools. This branch is separate from the two-file production source change. The manifest records the exact evidence files and their SHA256 digests.
