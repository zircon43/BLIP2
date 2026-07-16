"""Generate readable conclusions and publication-style plots from recorded runs."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bridgebench.io import read_json

ROOT = Path(__file__).resolve().parents[1]


def main():
    results = read_json(ROOT / "results/metrics.json")
    cfg, runs = results["config"], results["runs"]
    verdict = read_json(ROOT / "results/claim_verdict.json")
    feature = read_json(ROOT / "data/features/manifest.json")
    manifest = read_json(ROOT / "results/run_manifest.json")
    split = read_json(ROOT / "results/splits.json")
    report = ROOT / "reports"
    report.mkdir(exist_ok=True)
    with (ROOT / "results/summary.csv").open("w") as f:
        fields = ["name", "category", "parameters", "rank", "seed", "cosine", "nmse", "centered_cosine", "centered_nmse", "test_fidelity_pass"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in runs:
            writer.writerow({k: r.get(k, r["test"].get(k, "")) for k in fields})
    learned = defaultdict(list)
    for r in runs:
        if r["category"] == "gradient_fit":
            learned[r["architecture"]].append(r)
    analytic = [r for r in runs if r["category"] in ["weight_svd", "calibrated_svd"]]
    chosen = verdict["selected"]
    oracle = next(r for r in runs if r["name"] == "pretrained_linear")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    colors = {"weight_svd": "#7c6ab5", "calibrated_svd": "#147d78"}
    for category in colors:
        rows = [r for r in analytic if r["category"] == category]
        label = "Weight SVD" if category == "weight_svd" else "Training-calibrated SVD"
        axes[0].plot([r["rank"] for r in rows], [max(r["test"]["centered_nmse"], 1e-12) for r in rows], "o-", color=colors[category], label=label)
        axes[1].plot([r["parameters"]/1e6 for r in rows], [max(r["test"]["centered_nmse"], 1e-12) for r in rows], "o-", color=colors[category], label=label)
    for name, rows in learned.items():
        value = np.mean([r["test"]["centered_nmse"] for r in rows])
        std = np.std([r["test"]["centered_nmse"] for r in rows], ddof=1)
        axes[1].errorbar(rows[0]["parameters"]/1e6, value, yerr=std, fmt="s", capsize=3, label=f"{name} (seed mean ± SD)")
    for ax in axes:
        ax.set_yscale("log")
        ax.axhline(cfg["fidelity"]["maximum_centered_nmse"], color="#b44739", ls="--", lw=1, label="Preservation threshold")
        ax.set_ylabel("Held-out centered NMSE (lower is better)")
        ax.grid(alpha=.2)
    axes[0].set_xlabel("Rank")
    axes[1].set_xlabel("Deployed parameters (millions)")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("Frozen BLIP-2 bridge reconstruction: 32 held-out COCO images")
    fig.savefig(report / "rank_parameter_tradeoff.png", dpi=180)
    fig.savefig(report / "rank_parameter_tradeoff.pdf")
    plt.close(fig)
    lines = ["# Multimodal Projection Bridge — completed experiment", "",
             "## Conclusion", ""]
    if chosen:
        t = chosen["test"]
        lines += [f"The validation-selected rank is **{chosen['rank']}**. It uses **{chosen['parameters']:,} deployed parameters** and achieves held-out cosine **{t['cosine']:.6f}**, normalized MSE **{t['nmse']:.6f}**, and centered normalized MSE **{t['centered_nmse']:.6f}**.", "",
                  f"The centered-NMSE 95% image-bootstrap interval is **[{t['centered_nmse_ci95'][0]:.6f}, {t['centered_nmse_ci95'][1]:.6f}]**. The conservative preservation test (including the upper confidence bound) **{'passes' if verdict['preserved_fidelity_conservative_test'] else 'does not pass'}**.", ""]
        for name in ["gelu_w1024", "glu_w1024"]:
            row = learned[name][0]
            lines += [f"Compared with {name} ({row['parameters']:,} parameters), the selected bridge uses **{100*(1-chosen['parameters']/row['parameters']):.1f}% fewer parameters**.", ""]
    else:
        lines += ["No rank satisfied all predeclared validation fidelity criteria. The preservation claim is unsupported under this protocol.", ""]
    lines += ["This supports only a scoped claim about reconstructing the existing pretrained bridge's LLM-input vectors. It does **not** establish preserved captioning, VQA, language likelihood, semantic alignment to caption token embeddings, or generalization to other checkpoints or datasets.", "",
              "## Claim-by-claim assessment", "",
              "1. **Investigated Q-Former-to-LLM projection:** implemented and measured on real frozen pretrained BLIP-2 image-conditioned Q-Former outputs (768 dimensions) and its existing LLM input bridge (2560 dimensions).",
              "2. **Compared linear, GELU, GLU, and rank-constrained orthogonal-factor maps:** completed, with analytic controls, random-initialized bridge distillation, multiple seeds, and a disclosed rank sweep.",
              f"3. **Preserved alignment fidelity with fewer parameters:** {'supported for the stated reconstruction definition and this cohort' if verdict['preserved_fidelity_conservative_test'] else 'not established by the conservative criterion'}. The factors are orthonormal and retain singular scales; a strict low-rank isometry is not being claimed.", "",
              "## Protocol", "",
              f"- Checkpoint: `{feature['model']}@{feature['revision']}`. Backbone trainable parameters: zero. The frozen LLM is neither loaded nor trained.",
              "- Data: a seeded sample of 160 distinct COCO validation images from the first shard of `sayakpaul/coco-30-val-2014`. The shard and image hashes and exact source rows are recorded. This is a convenience cohort, not the full COCO benchmark.",
              f"- Image-disjoint splits: {len(split['train']['indices'])} training, {len(split['validation']['indices'])} validation, {len(split['test']['indices'])} test images, each contributing 32 query vectors. Train-set mean and covariance only; no token-level random splitting.",
              f"- Feature extraction: official Transformers modules, {feature['dtype']} inference on {feature['gpu']}. Precision and content-sensitivity checks are recorded in `data/features/manifest.json`.",
              f"- Trainable bridges: seeds {cfg['seeds']}, learning rates {cfg['learning_rates']}, widths {cfg['mlp_widths']}, maximum {cfg['epochs']} epochs, early-stopping patience {cfg['patience']}, AdamW, normalized MSE. Normalization is fitted on training data and folded into deployed weights.",
              "- Every trained model uses validation-selected learning rate and checkpoint. Rank is selected by the smallest calibrated model passing validation criteria; test results do not influence selection.",
              f"- Predeclared fidelity thresholds: cosine ≥ {cfg['fidelity']['minimum_cosine']}, NMSE ≤ {cfg['fidelity']['maximum_nmse']}, centered NMSE ≤ {cfg['fidelity']['maximum_centered_nmse']}. The conservative verdict also requires the test centered-NMSE CI upper bound to pass.",
              "- Uncertainty: 2,000 bootstrap draws over images. Query tokens within an image are not treated as independent samples. Seed SD is reported separately from image-bootstrap uncertainty.",
              f"- Numerical environment: PyTorch {manifest['torch']}, float32 bridge experiments, deterministic algorithms, highest float32 matmul precision. Experiment elapsed time: {manifest['elapsed_seconds']/60:.2f} minutes.", "",
              "SVD is computed in float64 using CUDA's QR-based `gesvd`, then factors are stored and evaluated in float32. The default float32 Jacobi SVD failed the explicit 1e-4 orthogonality tolerance on this checkpoint (maximum error approximately 4.3e-4); the accepted decomposition meets the tolerance.", "",
              "## Held-out rank sweep", "",
              "| Method | Rank | Parameters | Cosine ↑ | NMSE ↓ | Centered NMSE ↓ | 95% CI |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for r in analytic:
        t = r["test"]
        lo, hi = t["centered_nmse_ci95"]
        lines.append(f"| {r['category']} | {r['rank']} | {r['parameters']:,} | {t['cosine']:.6f} | {t['nmse']:.6f} | {t['centered_nmse']:.6f} | [{lo:.6f}, {hi:.6f}] |")
    lines += ["", "All ranks are disclosed for transparency; only the validation-selected rank supports the confirmatory preservation claim.", "",
              "## Learned bridges", "", "Mean ± sample SD across the three seeds; each seed uses validation-selected hyperparameters.", "",
              "| Architecture | Parameters | Cosine ↑ | Centered NMSE ↓ |", "|---|---:|---:|---:|"]
    for name, rows in learned.items():
        c = [r["test"]["cosine"] for r in rows]
        n = [r["test"]["centered_nmse"] for r in rows]
        lines.append(f"| {name} | {rows[0]['parameters']:,} | {np.mean(c):.6f} ± {np.std(c,ddof=1):.6f} | {np.mean(n):.6f} ± {np.std(n,ddof=1):.6f} |")
    lines += ["", "## Controls", "", "| Control | Parameters | Cosine | Centered NMSE |", "|---|---:|---:|---:|"]
    for r in runs:
        if r["category"] in ["oracle", "negative_control", "analytic_dense_control", "closed_form_linear"]:
            lines.append(f"| {r['name']} | {r['parameters']:,} | {r['test']['cosine']:.6f} | {r['test']['centered_nmse']:.6g} |")
    lines += ["", "The unchanged linear teacher is exact by construction. GELU and GLU can also realize it analytically (GELU(x)−GELU(−x)=x; a constant sigmoid gate gives a scaled linear map). Their nonzero learned errors reflect finite-data optimization and budget, not an inability to represent the teacher.", "",
              "Centered metrics subtract each query position's mean output over training images, isolating image-dependent variation rather than preserving fixed learned-query templates. The train-mean and train-query-mean controls quantify how much raw cosine can be explained without using the image. The query-mean control uses position information and is a diagnostic, not a shared token-wise bridge. The unscaled orthogonal control discards singular scales; its result must not be conflated with the scaled low-rank factorization.", "",
              "## Interpretation and limitations", "",
              "SVD of the pretrained weight is a compression experiment with privileged access to the teacher's parameters. The calibrated method also uses training-input covariance to allocate limited rank to directions used by these Q-Former outputs. Gradient-trained MLPs start randomly and see teacher outputs. This is not an equal-information contest and does not establish a universal advantage for low-rank bridges.", "",
              "The target is the pretrained linear output, so recovering a linear map is structurally favored. Parameter savings are exact scalar-storage comparisons, not measurements of peak training memory, latency, or downstream task quality. The full-rank two-factor representation can exceed a single dense layer's parameter count.", "",
              "The cohort is small and comes from one dataset shard. BLIP-2 may have seen related COCO data during its original pretraining; our image-disjoint splits establish separation only within this bridge experiment. The confidence intervals condition on this checkpoint, cohort, split, and fitting procedure. They do not account for training-corpus or domain uncertainty.", "",
              "A stronger semantic-alignment claim would require frozen-LLM caption likelihood and captioning/VQA evaluation on a larger, independent image-text dataset. No such result is reported here.", "",
              "## Suggested course-project wording", ""]
    if chosen and verdict["preserved_fidelity_conservative_test"]:
        reductions = [100*(1-chosen['parameters']/learned[n][0]['parameters']) for n in ["gelu_w1024", "glu_w1024"]]
        lines += [f"> Investigated frozen BLIP-2 Q-Former-to-LLM input projection and compared linear, GELU, GLU, and low-rank bridges with orthonormal factors. On a 160-image COCO subset with image-disjoint splits, a validation-selected rank-{chosen['rank']} bridge reconstructed pretrained projection outputs with {chosen['test']['cosine']:.4f} held-out cosine similarity, using {min(reductions):.1f}–{max(reductions):.1f}% fewer parameters than width-1024 GELU/GLU bridges. Results concern embedding reconstruction rather than downstream task accuracy.", ""]
    else:
        lines += ["> Implemented and evaluated frozen BLIP-2 projection bridges, comparing linear, GELU, GLU, and low-rank orthonormal-factor maps on an image-disjoint COCO subset. Measured the parameter–reconstruction tradeoff; the predeclared fidelity preservation criterion was not established.", ""]
    lines += ["## Artifacts", "",
              "- `results/summary.csv`: every measured run.",
              "- `results/metrics.json`, `per_image_test_metrics.json`, `paired_comparisons.json`: metrics and paired uncertainty.",
              "- `results/training_history.json`: all learning-rate candidates, epochs, and validation losses.",
              "- `results/rank_selection.json`, `claim_verdict.json`: selection rule and machine-readable verdict.",
              "- `results/checkpoints/`: fitted bridges and hash manifest.",
              "- `results/run_manifest.json`, `data/features/manifest.json`, `data/raw/*/manifest.json`: source, software, data, checkpoint, and feature provenance.",
              "- `results/tests.xml`: executed test suite results.", "",
              "![Held-out rank and parameter tradeoff](rank_parameter_tradeoff.png)", "",
              "## References", "",
              "- Li et al. (2023), [BLIP-2](https://proceedings.mlr.press/v202/li23q.html).",
              "- [Pinned Salesforce checkpoint](https://huggingface.co/Salesforce/blip2-opt-2.7b/tree/59a1ef6c1e5117b3f65523d1c6066825bcf315e3).",
              "- [Official Transformers implementation, v4.46.3](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/blip_2/modeling_blip_2.py).",
              "- [COCO subset source](https://huggingface.co/datasets/sayakpaul/coco-30-val-2014).", ""]
    (report / "RESULTS.md").write_text("\n".join(lines))
    print("Wrote reports/RESULTS.md, PNG/PDF figures, and results/summary.csv")


if __name__ == "__main__":
    main()
