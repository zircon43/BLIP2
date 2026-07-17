# BLIP-2 Projection Bridge Compression

In BLIP-2 (`blip2-opt-2.7b`), the Q-Former outputs `768`-dim query vectors and maps them into the LLM's `2560`-dim input space using a single linear layer (`1.97M` params). I wanted to test whether a smaller low-rank bridge with orthonormal factors (`U diag(s) Vᵀ x + b′`) or compact nonlinear MLPs (GELU / GLU) can reproduce that projection accurately without touching the frozen vision backbone or Q-Former.

**Scope note:** Everything here measures how closely the replacement bridge matches the pretrained projection's output vectors in the LLM input space—not downstream captioning or VQA accuracy. Both the image encoder and Q-Former stay completely frozen.

## Main Finding

A validation-selected **rank-544** calibrated bridge (`1,813,536` parameters) hits **0.9955 cosine similarity** and **0.0332 query-centered NMSE** (`95% CI: [0.0313, 0.0352]`) on **64 fresh held-out COCO images**—retaining ~96.7% of image-dependent output variance while cutting parameters by **7.9%** vs. the original linear layer, **46.8%** vs. width-1024 GELU, and **56.8%** vs. width-1024 GLU.

| Bridge | Params | Saved vs. Rank-544 | Cosine ↑ | NMSE ↓ | Query-Centered NMSE ↓ |
|---|---:|---:|---:|---:|---:|
| **Calibrated rank 544** | **1,813,536** | — | **0.995532** | **0.007776** | **0.033239** |
| Original linear | 1,968,640 | 7.9% | 1.000000 | 0.000000 | 0.000000 |
| `linear_adam` (3 seeds) | 1,968,640 | 7.9% | 0.999951 ± 0.000013 | — | 0.000435 ± 0.000121 |
| `gelu_w1024` (3 seeds) | 3,411,456 | 46.8% | 0.996208 ± 0.000050 | — | 0.029849 ± 0.000418 |
| `glu_w1024` (3 seeds) | 4,198,912 | 56.8% | 0.998679 ± 0.000029 | — | 0.010840 ± 0.000214 |

All pre-set thresholds (**cosine ≥ 0.99**, **NMSE ≤ 0.01**, **query-centered NMSE ≤ 0.04** including the 95% bootstrap upper bound) pass.

## How the Experiment Was Run

The work happened in two stages across **224 unique COCO images** so the finer rank search wouldn't overfit the original test split:

1. **Coarse sweep (160 images: 96 train / 32 val / 32 test)**
   - Extracted real Q-Former outputs from pinned `blip2-opt-2.7b` weights.
   - Tested linear baselines, width-256 and width-1024 GELU/GLU bridges (3 seeds × 2 learning rates), analytic GELU/GLU controls, weight SVD, and covariance-calibrated low-rank bridges from rank `16` to `768` ([`reports/INITIAL_RESULTS.md`](reports/INITIAL_RESULTS.md)).
   - Rank `512` got close (`0.9942` cosine) but slightly missed the NMSE (`0.0101 > 0.01`) and centered NMSE (`0.0413 > 0.04`) cutoffs, while the next coarse step (`768`) was already larger than the dense linear layer.

   ![Coarse rank-parameter tradeoff](reports/rank_parameter_tradeoff.png)

2. **Rank refinement & fresh holdout (64 new images)**
   - Swept ranks `544–736` on the original train/val split and locked **rank 544** (smallest rank passing validation + 95% CI upper bound `0.0386 ≤ 0.04`) into [`results/refinement/selection_before_fresh_test.json`](results/refinement/selection_before_fresh_test.json) *before* touching the new images.
   - Extracted 64 disjoint COCO images and evaluated rank 544 alongside the replayed Stage 1 baselines ([`reports/RESULTS.md`](reports/RESULTS.md)).

   ![Fresh holdout tradeoff](reports/fresh_test_tradeoff.png)

## Why Query-Centered NMSE?

BLIP-2's Q-Former uses fixed learned query slots, so raw cosine similarity looks artificially high even for a constant mean baseline. Subtracting each query position's training-image mean measures how well the bridge actually preserves **image-specific** information, and image-level bootstrapping avoids treating the 32 queries per image as independent samples.

The `s` scales in `U diag(s) Vᵀ x + b′` also matter—dropping them hurts reconstruction badly, and for `r < 590` this factored form uses fewer scalars than the dense `2560 × 768` linear layer.

## Checks & Evidence

- **22 unit/property tests passing** (`results/tests.log`, `results/tests.xml`) covering frozen weights, `float64` QR SVD orthogonality, normalization folding, image-disjoint splits, and ranged downloads.
- **Checkpoint replay:** all 38 Stage 1 checkpoints + the Stage 2 rank-544 checkpoint replayed against saved metrics (`results/artifact_verification.json`, `results/complete_verification.json`).
- **FP16 vs. FP32 extraction:** `0.999986` cosine agreement.
- **Hashes & manifests:** weights, images, features, splits, and reports are hashed in `results/FINAL_VERDICT.json` and `results/run_manifest.json`.

## Setup & Running Locally

This repo reuses my existing `gpu-test` conda environment (`PyTorch 2.15.0+cu132`, RTX 4050 6 GB VRAM) without creating new environments. [`scripts/python.sh`](scripts/python.sh) points straight to `gpu-test` and isolates any extra runtime packages under `.runtime/`.

```bash
conda activate gpu-test
scripts/python.sh -m pytest -q
```

To use a different PyTorch environment:

```bash
export BRIDGEBENCH_PYTHON=/path/to/python
```

To rerun the full pipeline from scratch (~4.4 GB encoder/Q-Former weights via byte ranges + 492 MB COCO shard, no LLM download needed):

```bash
scripts/reproduce_complete.sh
```

## Repo Layout

```text
configs/        Stage 1 & Stage 2 experiment configs
src/bridgebench/  bridge models, frozen loader, data splits, training, metrics
scripts/        download, feature extraction, training, refinement, reports, checks
tests/          22 unit & property tests
reference/      pinned BLIP-2 model config & dataset metadata
reports/        markdown writeups and PNG/PDF plots
results/        JSON/CSV metrics, logs, and verification manifests
```
