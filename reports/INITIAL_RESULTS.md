# Multimodal Projection Bridge — completed experiment

## Conclusion

The validation-selected rank is **768**. It uses **2,555,903 deployed parameters** and achieves held-out cosine **1.000000**, normalized MSE **0.000000**, and centered normalized MSE **0.000000**.

The centered-NMSE 95% image-bootstrap interval is **[0.000000, 0.000000]**. The conservative preservation test (including the upper confidence bound) **passes**.

Compared with gelu_w1024 (3,411,456 parameters), the selected bridge uses **25.1% fewer parameters**.

Compared with glu_w1024 (4,198,912 parameters), the selected bridge uses **39.1% fewer parameters**.

This supports only a scoped claim about reconstructing the existing pretrained bridge's LLM-input vectors. It does **not** establish preserved captioning, VQA, language likelihood, semantic alignment to caption token embeddings, or generalization to other checkpoints or datasets.

## Claim-by-claim assessment

1. **Investigated Q-Former-to-LLM projection:** implemented and measured on real frozen pretrained BLIP-2 image-conditioned Q-Former outputs (768 dimensions) and its existing LLM input bridge (2560 dimensions).
2. **Compared linear, GELU, GLU, and rank-constrained orthogonal-factor maps:** completed, with analytic controls, random-initialized bridge distillation, multiple seeds, and a disclosed rank sweep.
3. **Preserved alignment fidelity with fewer parameters:** supported for the stated reconstruction definition and this cohort. The factors are orthonormal and retain singular scales; a strict low-rank isometry is not being claimed.

## Protocol

- Checkpoint: `Salesforce/blip2-opt-2.7b@59a1ef6c1e5117b3f65523d1c6066825bcf315e3`. Backbone trainable parameters: zero. The frozen LLM is neither loaded nor trained.
- Data: a seeded sample of 160 distinct COCO validation images from the first shard of `sayakpaul/coco-30-val-2014`. The shard and image hashes and exact source rows are recorded. This is a convenience cohort, not the full COCO benchmark.
- Image-disjoint splits: 96 training, 32 validation, 32 test images, each contributing 32 query vectors. Train-set mean and covariance only; no token-level random splitting.
- Feature extraction: official Transformers modules, float16 inference on NVIDIA GeForce RTX 4050 Laptop GPU. Precision and content-sensitivity checks are recorded in `data/features/manifest.json`.
- Trainable bridges: seeds [11, 29, 47], learning rates [0.001, 0.003], widths [256, 1024], maximum 150 epochs, early-stopping patience 30, AdamW, normalized MSE. Normalization is fitted on training data and folded into deployed weights.
- Every trained model uses validation-selected learning rate and checkpoint. Rank is selected by the smallest calibrated model passing validation criteria; test results do not influence selection.
- Predeclared fidelity thresholds: cosine ≥ 0.99, NMSE ≤ 0.01, centered NMSE ≤ 0.04. The conservative verdict also requires the test centered-NMSE CI upper bound to pass.
- Uncertainty: 2,000 bootstrap draws over images. Query tokens within an image are not treated as independent samples. Seed SD is reported separately from image-bootstrap uncertainty.
- Numerical environment: PyTorch 2.15.0+cu132, float32 bridge experiments, deterministic algorithms, highest float32 matmul precision. Experiment elapsed time: 11.31 minutes.

SVD is computed in float64 using CUDA's QR-based `gesvd`, then factors are stored and evaluated in float32. The default float32 Jacobi SVD failed the explicit 1e-4 orthogonality tolerance on this checkpoint (maximum error approximately 4.3e-4); the accepted decomposition meets the tolerance.

## Held-out rank sweep

| Method | Rank | Parameters | Cosine ↑ | NMSE ↓ | Centered NMSE ↓ | 95% CI |
|---|---:|---:|---:|---:|---:|---|
| weight_svd | 16 | 55,824 | 0.750172 | 0.426507 | 1.743680 | [1.521152, 1.922085] |
| weight_svd | 32 | 109,088 | 0.793423 | 0.355242 | 1.452330 | [1.268700, 1.595735] |
| weight_svd | 64 | 215,616 | 0.852874 | 0.246269 | 1.006817 | [0.886008, 1.102210] |
| weight_svd | 128 | 428,672 | 0.904081 | 0.164761 | 0.673588 | [0.593260, 0.737726] |
| weight_svd | 256 | 854,784 | 0.949940 | 0.088006 | 0.359793 | [0.318175, 0.392239] |
| weight_svd | 384 | 1,280,896 | 0.972813 | 0.048546 | 0.198468 | [0.175266, 0.216633] |
| weight_svd | 512 | 1,707,008 | 0.987452 | 0.022643 | 0.092572 | [0.082137, 0.100637] |
| weight_svd | 768 | 2,559,232 | 1.000000 | 0.000000 | 0.000000 | [0.000000, 0.000000] |
| calibrated_svd | 16 | 55,824 | 0.876267 | 0.203808 | 0.833224 | [0.815607, 0.849860] |
| calibrated_svd | 32 | 109,088 | 0.907606 | 0.153855 | 0.629003 | [0.615508, 0.643311] |
| calibrated_svd | 64 | 215,616 | 0.932433 | 0.114121 | 0.466560 | [0.452465, 0.480899] |
| calibrated_svd | 128 | 428,672 | 0.956451 | 0.074661 | 0.305235 | [0.290512, 0.319128] |
| calibrated_svd | 256 | 854,784 | 0.977471 | 0.039045 | 0.159627 | [0.149229, 0.169153] |
| calibrated_svd | 384 | 1,280,896 | 0.988136 | 0.020709 | 0.084665 | [0.078619, 0.090305] |
| calibrated_svd | 512 | 1,707,008 | 0.994236 | 0.010094 | 0.041267 | [0.038069, 0.044242] |
| calibrated_svd | 768 | 2,555,903 | 1.000000 | 0.000000 | 0.000000 | [0.000000, 0.000000] |

All ranks are disclosed for transparency; only the validation-selected rank supports the confirmatory preservation claim.

## Learned bridges

Mean ± sample SD across the three seeds; each seed uses validation-selected hyperparameters.

| Architecture | Parameters | Cosine ↑ | Centered NMSE ↓ |
|---|---:|---:|---:|
| linear_adam | 1,968,640 | 0.999949 ± 0.000014 | 0.000433 ± 0.000118 |
| gelu_w256 | 854,784 | 0.974439 ± 0.000121 | 0.183463 ± 0.000857 |
| glu_w256 | 1,051,648 | 0.976524 ± 0.000063 | 0.167374 ± 0.000516 |
| gelu_w1024 | 3,411,456 | 0.995839 ± 0.000038 | 0.033635 ± 0.000276 |
| glu_w1024 | 4,198,912 | 0.998472 ± 0.000022 | 0.013533 ± 0.000168 |

## Controls

| Control | Parameters | Cosine | Centered NMSE |
|---|---:|---:|---:|
| pretrained_linear | 1,968,640 | 1.000000 | 0 |
| train_mean | 2,560 | 0.571632 | 2.76389 |
| train_query_mean | 81,920 | 0.851077 | 1 |
| gelu_exact_teacher | 5,115,904 | 1.000000 | 4.97857e-13 |
| glu_exact_teacher | 3,149,824 | 1.000000 | 0 |
| unscaled_orthogonal_r128 | 428,672 | 0.796356 | 1.58131 |
| linear_ridge | 1,968,640 | 1.000000 | 4.73109e-10 |

The unchanged linear teacher is exact by construction. GELU and GLU can also realize it analytically (GELU(x)−GELU(−x)=x; a constant sigmoid gate gives a scaled linear map). Their nonzero learned errors reflect finite-data optimization and budget, not an inability to represent the teacher.

Centered metrics subtract each query position's mean output over training images, isolating image-dependent variation rather than preserving fixed learned-query templates. The train-mean and train-query-mean controls quantify how much raw cosine can be explained without using the image. The query-mean control uses position information and is a diagnostic, not a shared token-wise bridge. The unscaled orthogonal control discards singular scales; its result must not be conflated with the scaled low-rank factorization.

## Interpretation and limitations

SVD of the pretrained weight is a compression experiment with privileged access to the teacher's parameters. The calibrated method also uses training-input covariance to allocate limited rank to directions used by these Q-Former outputs. Gradient-trained MLPs start randomly and see teacher outputs. This is not an equal-information contest and does not establish a universal advantage for low-rank bridges.

The target is the pretrained linear output, so recovering a linear map is structurally favored. Parameter savings are exact scalar-storage comparisons, not measurements of peak training memory, latency, or downstream task quality. The full-rank two-factor representation can exceed a single dense layer's parameter count.

The cohort is small and comes from one dataset shard. BLIP-2 may have seen related COCO data during its original pretraining; our image-disjoint splits establish separation only within this bridge experiment. The confidence intervals condition on this checkpoint, cohort, split, and fitting procedure. They do not account for training-corpus or domain uncertainty.

A stronger semantic-alignment claim would require frozen-LLM caption likelihood and captioning/VQA evaluation on a larger, independent image-text dataset. No such result is reported here.

## Suggested course-project wording

> Investigated frozen BLIP-2 Q-Former-to-LLM input projection and compared linear, GELU, GLU, and low-rank bridges with orthonormal factors. On a 160-image COCO subset with image-disjoint splits, a validation-selected rank-768 bridge reconstructed pretrained projection outputs with 1.0000 held-out cosine similarity, using 25.1–39.1% fewer parameters than width-1024 GELU/GLU bridges. Results concern embedding reconstruction rather than downstream task accuracy.

## Artifacts

- `results/summary.csv`: every measured run.
- `results/metrics.json`, `per_image_test_metrics.json`, `paired_comparisons.json`: metrics and paired uncertainty.
- `results/training_history.json`: all learning-rate candidates, epochs, and validation losses.
- `results/rank_selection.json`, `claim_verdict.json`: selection rule and machine-readable verdict.
- `results/checkpoints/`: fitted bridges and hash manifest.
- `results/run_manifest.json`, `data/features/manifest.json`, `data/raw/*/manifest.json`: source, software, data, checkpoint, and feature provenance.
- `results/tests.xml`: executed test suite results.

![Held-out rank and parameter tradeoff](rank_parameter_tradeoff.png)

## References

- Li et al. (2023), [BLIP-2](https://proceedings.mlr.press/v202/li23q.html).
- [Pinned Salesforce checkpoint](https://huggingface.co/Salesforce/blip2-opt-2.7b/tree/59a1ef6c1e5117b3f65523d1c6066825bcf315e3).
- [Official Transformers implementation, v4.46.3](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/blip_2/modeling_blip_2.py).
- [COCO subset source](https://huggingface.co/datasets/sayakpaul/coco-30-val-2014).
