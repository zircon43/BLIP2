# Multimodal Projection Bridge | BLIP-2 course project

## Answer to the proposed claims

**The claims are supported with explicit qualifications by the completed experiments.** The first two claims describe work that has now been implemented and run. The third concerns preservation of the **pretrained bridge's embedding outputs**, rather than downstream semantic or task accuracy.

A validation-selected **rank-544** bridge maps frozen Q-Former vectors from 768 to 2560 dimensions using **1,813,536 parameters**. On **64 additional held-out images**, it reaches cosine **0.995532**, NMSE **0.007776**, and query-centered NMSE **0.033239** (95% image-bootstrap CI **[0.031283, 0.035172]**). The predeclared preservation criteria **pass, including the upper confidence bound**.

| Bridge | Parameters | Reduction with selected low-rank bridge |
|---|---:|---:|
| Original linear | 1,968,640 | 7.9% |
| GELU, hidden width 1024 | 3,411,456 | 46.8% |
| GLU, hidden width 1024 | 4,198,912 | 56.8% |

## What the results establish

- Real image-conditioned Q-Former outputs were extracted from a pinned pretrained BLIP-2 checkpoint. Image encoder, Q-Former, and original projection stayed frozen. No BLIP-2 or LLM training occurred.
- Linear, GELU, classical sigmoid GLU, weight-SVD, and training-calibrated low-rank bridges were compared. Random-initialized bridges used three seeds, two learning-rate candidates, validation-selected checkpoints, and the same maximum epoch budget.
- The selected rank-544 factorization retains **96.68%** of image-dependent output variation under the stated squared-error definition. This is a fidelity–storage tradeoff, not lossless compression.
- In these fits, width-1024 GLU has lower reconstruction error than width-1024 GELU, at higher parameter cost. The learned linear baseline is substantially more accurate than the compressed bridge for a modest increase in storage. The original linear teacher is exact by definition.
- Very low ranks do not preserve fidelity under the predeclared criteria. The result does not justify saying that any small orthogonal projection preserves alignment.

## Why there are two experiments

The original protocol used 160 distinct images: 96 training, 32 validation, and 32 test. The coarse rank grid was fixed before evaluation. Its rank-512 calibrated bridge reached 0.994236 cosine, but NMSE 0.010094 exceeded 0.01 and query-centered NMSE 0.041267 exceeded 0.04. The next grid point was near full rank. That first result alone does not establish useful compression at the fidelity boundary.

A separately recorded follow-up refined the gap with ranks 544, 576, 608, 640, 672, 704, and 736. It fitted on the original training images and selected the smallest rank passing the original validation criteria **plus the validation bootstrap upper bound**. The selected rank and a hash were saved **before** extracting or evaluating 64 fresh images. Those 64 exclude every image in the original 160. The original test motivated the follow-up grid; it was not used to choose among follow-up candidates. This is a transparent adaptive follow-up with a new holdout, not a claim that the finer grid was originally preregistered.

See [the complete initial experiment](INITIAL_RESULTS.md) for the original rank sweep, controls, seed-level comparisons, protocol, and limitations. Both stages use the same checkpoint and dataset shard; the extra holdout strengthens within-cohort checking, not cross-domain validity.

## Follow-up rank selection on original validation images

| Rank | Parameters | Validation centered NMSE | 95% CI upper | Eligible |
|---|---:|---:|---:|---|
| 544 | 1,813,536 | 0.036053 | 0.038635 | True |
| 576 | 1,920,064 | 0.028349 | 0.030287 | True |
| 608 | 2,026,592 | 0.021526 | 0.023010 | True |
| 640 | 2,133,120 | 0.015651 | 0.016734 | True |
| 672 | 2,239,648 | 0.010439 | 0.011187 | True |
| 704 | 2,346,176 | 0.006196 | 0.006690 | True |
| 736 | 2,452,704 | 0.002410 | 0.002615 | True |

## Independent follow-up results

All existing learned baselines were replayed on the fresh images without retraining. Learned rows show mean ± sample SD across the three seeds; the selected analytic row has an image-bootstrap confidence interval above.

| Bridge | Parameters | Cosine ↑ | Query-centered NMSE ↓ |
|---|---:|---:|---:|
| Calibrated rank 544 | 1,813,536 | 0.995532 | 0.033239 |
| linear_adam | 1,968,640 | 0.999951 ± 0.000013 | 0.000435 ± 0.000121 |
| gelu_w1024 | 3,411,456 | 0.996208 ± 0.000050 | 0.029849 ± 0.000418 |
| glu_w1024 | 4,198,912 | 0.998679 ± 0.000029 | 0.010840 ± 0.000214 |

## Definitions and important qualifications

The teacher is the original affine map `y = W x + b`. The low-rank bridge is `U diag(s) Vᵀ x + b′`, with orthonormal columns in U and V and learned/pretrained singular scales. A rank-reduced map cannot be an isometry of the entire 768-dimensional input space. Use **low-rank bridges with orthonormal factors** in the project description, rather than implying a strict norm-preserving orthogonal map.

NMSE is total squared error divided by total teacher-output energy. Query-centered NMSE uses energy after subtracting each query position's mean over training images. It isolates image-dependent information rather than preservation of fixed query templates. Bootstrap samples whole images, not individual correlated query vectors.

The low-rank fit uses the pretrained weight and training-input covariance. Random MLPs see teacher outputs and use a finite fitting budget. Exact analytic GELU and GLU controls reproduce the teacher, showing that their learned residual errors are not an expressivity limitation. These comparisons do not establish universal architectural superiority.

Only one pretrained checkpoint and one small COCO subset were studied. BLIP-2's pretraining may overlap related COCO data. Neither frozen-LLM caption likelihood nor captioning/VQA accuracy was evaluated. Do not present embedding cosine as downstream accuracy or broad semantic alignment.

## Verification

The unit suite covers model loading, frozen parameters, shape/gradient behavior, exact nonlinear controls, orthogonality, analytic recovery, normalization folding, image partitioning, misleading mean/template similarity, safe ranged downloads, and artifact serialization. All 38 original saved bridge checkpoints were independently replayed against their recorded test metrics. Raw weights, images, features, source files, and saved checkpoints have hashes. The follow-up also checks sample disjointness, persists selection before test extraction, and replays the selected checkpoint.

The RTX 4050 worked in On-Demand mode once GPU commands ran outside the restricted sandbox. The existing `gpu-test` conda environment was reused, and additional dependencies were installed only in `.runtime`. FP16 feature extraction versus FP32 had cosine 0.999986 in the recorded check. SVD required float64 QR-based decomposition to satisfy the orthogonality tolerance.

## Suggested course-project description

> Investigated frozen BLIP-2 Q-Former-to-LLM input projection, comparing linear, GELU, GLU, and low-rank bridges with orthonormal factors. A validation-selected rank-544 bridge achieved 0.9955 cosine similarity on 64 additional held-out COCO images while using 46.8% and 56.8% fewer parameters than width-1024 GELU and GLU bridges, respectively. Findings concern pretrained embedding reconstruction, not downstream task accuracy.

## Reproduce and inspect

Run `scripts/reproduce_complete.sh` in the documented existing PyTorch environment with GPU and network access. The base study can be run separately with `scripts/reproduce.sh`.

- [Original study](INITIAL_RESULTS.md), including primary rank sweep and plots.
- `results/FINAL_VERDICT.json`: combined machine-readable assessment.
- `results/refinement/selection_before_fresh_test.json`: finer grid, validation values, and locked selection.
- `results/refinement/results.json`, `summary.csv`, and `per_image_metrics.json`: independent held-out outcomes and paired comparisons.
- `results/artifact_verification.json` and `results/complete_verification.json`: verification evidence.
- `results/tests.xml`: executed test results.

![Fresh independent test tradeoff](fresh_test_tradeoff.png)

## Sources

[BLIP-2 paper](https://proceedings.mlr.press/v202/li23q.html), [pinned checkpoint](https://huggingface.co/Salesforce/blip2-opt-2.7b/tree/59a1ef6c1e5117b3f65523d1c6066825bcf315e3), [official implementation](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/blip_2/modeling_blip_2.py), [COCO subset](https://huggingface.co/datasets/sayakpaul/coco-30-val-2014). Pinned source material is retained in `reference/`.
