## Problem

The default cached `MegaBatchMarginLoss` backpropagates through every candidate similarity matrix and repeatedly normalizes/backpropagates the full positive batch. Each anchor's margin objective ultimately uses only its positive and its first hardest negative. This adds work to large-batch training even though the encoder activations are already handled by GradCache.

Found through code analysis and reproduced with the public loss API, a real pretrained BERT model, and STS-B sentence pairs.

## Change

- In the `with_backward=True` path, normalize embeddings once and mine negative indices under `no_grad`, using the existing matrix chunk sizes, diagonal exclusion, and first-index tie rule.
- Build the differentiable scores only for each selected positive/negative pair, then backpropagate once.
- Preserve the original per-chunk sum/divide/sum reduction order, including BF16 autocast rounding. Keep the uncached and evaluation scoring paths unchanged.

This does not approximate the negative search or change its candidate set.

## Validation and measurements

`pytest -q tests/sentence_transformer/losses/test_mega_batch_margin.py`: **36 passed**. Coverage includes the existing real-model GradCache/dropout replay, repeated forwards, gradient scaling, Matryoshka and token-budget tests, plus FP64/FP32/FP16/BF16, CPU autocast, zero vectors, tied negatives and singleton comparisons. `pre-commit run --all-files` and `git diff --check` pass.

An independent 10-case BF16 autocast comparison against the original cached implementation produced identical loss values; maximum positive-embedding gradient difference was `1.22e-6` and anchor gradients were identical.

CPU 6, one Torch/BLAS thread, Torch 2.15.0+cpu; eight fresh processes in ABBAABBA order (four per version). The real model is `sentence-transformers-testing/stsb-bert-tiny-safetensors` at revision `f3cb857cba53019a20df283396bcca179cf051a4`. STS-B train pairs have score >= 0.6 and no repeated text; maximum sequence length is 32, mini-batch size 50, and AdamW learning rate `2e-5`. Dropout is disabled for deterministic comparison. A complete measured step includes pretokenized forward, GradCache backward/replay, and optimizer update, excluding loading and tokenization.

| Batch | Cached scoring/backward CPU, before → after | Complete training-step CPU, before → after |
| --- | --- | --- |
| 128 | 2.296 → 1.777 ms | 269.787 → 255.005 ms |
| 512 | 14.817 → 5.044 ms | 1260.196 → 958.389 ms |
| 2048 | 153.185 → 32.205 ms | 5127.779 → 4819.374 ms |

Scoring-stage measurements use actual embeddings from that model and separate leaf tensors for each mini-batch, as GradCache does. Full training uses one warmup and three measured updates per process; scoring uses two warmups and nine measurements. All 39 final state tensors and 37 gradient tensors agree within `rtol=1e-4`, `atol=1e-6` for state and `1e-5` for gradients. Maximum state difference is `1.45e-6`; this is numerical agreement, not a bitwise claim.

The shared host is noisy: at batch 2048 the complete-step CPU ranges overlap (before 4569–5464 ms, after 4545–5867 ms), including a slower changed run. The small-batch complete-step result is also inconclusive. Peak process RSS is approximately unchanged; no general memory, GPU/TF32, or training-quality improvement is claimed. GPU and the full repository suite were not run.

[Reproducers, every raw run, final logs, model/data provenance, and independent comparison](https://github.com/Afloat16/sentence-transformers/tree/verification/mega-margin-selected-gradients-20261130b/verification/mega-margin-selected-gradients).

Novelty check: all 13 prior author PRs, 144 fork branches (all three historical versions of this loss), and upstream MegaBatchMarginLoss/mining PRs. The earlier GradCache consolidation (#3862) fixes different behavior and still differentiates every candidate matrix.

Contribution owner: @Afloat16. Significant AI assistance was used for implementation and validation, as required to be disclosed by this repository's contribution guidelines.
