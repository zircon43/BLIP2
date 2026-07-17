"""Combine the original protocol and the independently tested rank refinement."""
import csv
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bridgebench.io import dump_json, read_json, sha256

ROOT = Path(__file__).resolve().parents[1]


def main():
    follow = read_json(ROOT / "results/refinement/results.json")
    primary = read_json(ROOT / "results/metrics.json")
    selection = read_json(ROOT / "results/refinement/selection_before_fresh_test.json")
    rank, params, test = follow["selected_rank"], follow["parameters"], follow["test"]
    comparisons = follow["comparisons"]
    linear = next(r for r in comparisons if r["name"] == "pretrained_linear")
    gelu = next(r for r in comparisons if r["name"] == "gelu_w1024_s11")
    glu = next(r for r in comparisons if r["name"] == "glu_w1024_s11")
    reductions = {"linear": 1-params/linear["parameters"], "gelu_w1024": 1-params/gelu["parameters"], "glu_w1024": 1-params/glu["parameters"]}
    report = ROOT / "reports/RESULTS.md"
    initial = ROOT / "reports/INITIAL_RESULTS.md"
    if not initial.exists():
        shutil.copyfile(report, initial)
    verdict = {"claim_1_real_qformer_to_llm_input_projection_investigated": True,
               "claim_2_linear_gelu_glu_orthogonal_factor_bridges_compared": True,
               "claim_3_fidelity_preserved_with_fewer_parameters_than_dense_mlps": follow["conservative_fidelity_pass"] and reductions["gelu_w1024"] > 0 and reductions["glu_w1024"] > 0,
               "selected_rank": rank, "input_dimension": 768, "output_dimension": 2560,
               "deployed_parameters": params, "parameter_reductions": reductions, "fresh_heldout_metrics": test,
               "new_test_images": 64, "original_images": 160, "original_test_images": 32,
               "scope": "Reconstruction of frozen pretrained bridge outputs on one small COCO cohort; orthonormal factors with retained singular scales.",
               "downstream_captioning_vqa_or_semantic_alignment_verified": False,
               "universal_superiority_over_linear_or_mlps_claimed": False,
               "original_grid_qualification": "Rank 512 narrowly failed original thresholds; the coarse grid selected near-full rank. Follow-up refinement is separate and tested on 64 fresh images.",
               "followup_results_sha256": sha256(ROOT / "results/refinement/results.json"),
               "base_artifact_verification_sha256": sha256(ROOT / "results/artifact_verification.json")}
    dump_json(ROOT / "results/FINAL_VERDICT.json", verdict)
    with (ROOT / "results/refinement/summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "parameters", "cosine", "nmse", "centered_nmse", "ci95_low", "ci95_high"])
        writer.writeheader()
        for row in [{"name": f"calibrated_rank_{rank}", "parameters": params, "test": test}] + comparisons:
            m = row["test"]
            writer.writerow({"name": row["name"], "parameters": row["parameters"], "cosine": m["cosine"], "nmse": m["nmse"],
                             "centered_nmse": m["centered_nmse"], "ci95_low": m["centered_nmse_ci95"][0], "ci95_high": m["centered_nmse_ci95"][1]})
    groups = defaultdict(list)
    for row in comparisons:
        if "_s" in row["name"]:
            groups[row["name"].rsplit("_s", 1)[0]].append(row)
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    rows = [(f"Calibrated rank {rank}", params, test["centered_nmse"], 0)]
    for name, values in groups.items():
        metrics = [v["test"]["centered_nmse"] for v in values]
        rows.append((name, values[0]["parameters"], np.mean(metrics), np.std(metrics, ddof=1)))
    for name, p, error, sd in rows:
        ax.errorbar(p/1e6, error, yerr=sd, fmt="o", capsize=4, label=name)
    ax.axhline(.04, ls="--", color="#a34a39", label="Predeclared fidelity threshold")
    ax.set_xlabel("Deployed scalar parameters (millions)")
    ax.set_ylabel("Query-centered NMSE on 64 fresh images")
    ax.set_title("Independent follow-up: parameter–fidelity tradeoff")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(ROOT / "reports/fresh_test_tradeoff.png", dpi=180)
    fig.savefig(ROOT / "reports/fresh_test_tradeoff.pdf")
    plt.close(fig)
    lo, hi = test["centered_nmse_ci95"]
    supported = verdict["claim_3_fidelity_preserved_with_fewer_parameters_than_dense_mlps"]
    lines = ["# Multimodal Projection Bridge | BLIP-2 course project", "",
             "## Answer to the proposed claims", "",
             f"**The claims are {'supported with explicit qualifications' if supported else 'only partly supported'} by the completed experiments.** The first two claims describe work that has now been implemented and run. The third concerns preservation of the **pretrained bridge's embedding outputs**, rather than downstream semantic or task accuracy.", "",
             f"A validation-selected **rank-{rank}** bridge maps frozen Q-Former vectors from 768 to 2560 dimensions using **{params:,} parameters**. On **64 additional held-out images**, it reaches cosine **{test['cosine']:.6f}**, NMSE **{test['nmse']:.6f}**, and query-centered NMSE **{test['centered_nmse']:.6f}** (95% image-bootstrap CI **[{lo:.6f}, {hi:.6f}]**). The predeclared preservation criteria **{'pass, including the upper confidence bound' if follow['conservative_fidelity_pass'] else 'do not all pass'}**.", "",
             "| Bridge | Parameters | Reduction with selected low-rank bridge |",
             "|---|---:|---:|",
             f"| Original linear | {linear['parameters']:,} | {100*reductions['linear']:.1f}% |",
             f"| GELU, hidden width 1024 | {gelu['parameters']:,} | {100*reductions['gelu_w1024']:.1f}% |",
             f"| GLU, hidden width 1024 | {glu['parameters']:,} | {100*reductions['glu_w1024']:.1f}% |", "",
             "## What the results establish", "",
             "- Real image-conditioned Q-Former outputs were extracted from a pinned pretrained BLIP-2 checkpoint. Image encoder, Q-Former, and original projection stayed frozen. No BLIP-2 or LLM training occurred.",
             "- Linear, GELU, classical sigmoid GLU, weight-SVD, and training-calibrated low-rank bridges were compared. Random-initialized bridges used three seeds, two learning-rate candidates, validation-selected checkpoints, and the same maximum epoch budget.",
             f"- The selected rank-{rank} factorization retains **{100*(1-test['centered_nmse']):.2f}%** of image-dependent output variation under the stated squared-error definition. This is a fidelity–storage tradeoff, not lossless compression.",
             "- In these fits, width-1024 GLU has lower reconstruction error than width-1024 GELU, at higher parameter cost. The learned linear baseline is substantially more accurate than the compressed bridge for a modest increase in storage. The original linear teacher is exact by definition.",
             "- Very low ranks do not preserve fidelity under the predeclared criteria. The result does not justify saying that any small orthogonal projection preserves alignment.", "",
             "## Why there are two experiments", "",
             "The original protocol used 160 distinct images: 96 training, 32 validation, and 32 test. The coarse rank grid was fixed before evaluation. Its rank-512 calibrated bridge reached 0.994236 cosine, but NMSE 0.010094 exceeded 0.01 and query-centered NMSE 0.041267 exceeded 0.04. The next grid point was near full rank. That first result alone does not establish useful compression at the fidelity boundary.", "",
             "A separately recorded follow-up refined the gap with ranks 544, 576, 608, 640, 672, 704, and 736. It fitted on the original training images and selected the smallest rank passing the original validation criteria **plus the validation bootstrap upper bound**. The selected rank and a hash were saved **before** extracting or evaluating 64 fresh images. Those 64 exclude every image in the original 160. The original test motivated the follow-up grid; it was not used to choose among follow-up candidates. This is a transparent adaptive follow-up with a new holdout, not a claim that the finer grid was originally preregistered.", "",
             "See [the complete initial experiment](INITIAL_RESULTS.md) for the original rank sweep, controls, seed-level comparisons, protocol, and limitations. Both stages use the same checkpoint and dataset shard; the extra holdout strengthens within-cohort checking, not cross-domain validity.", "",
             "## Follow-up rank selection on original validation images", "",
             "| Rank | Parameters | Validation centered NMSE | 95% CI upper | Eligible |", "|---|---:|---:|---:|---|"]
    for candidate in selection["candidates"]:
        m = candidate["validation"]
        lines.append(f"| {candidate['rank']} | {candidate['parameters']:,} | {m['centered_nmse']:.6f} | {m['centered_nmse_ci95'][1]:.6f} | {candidate['validation_pass']} |")
    lines += ["", "## Independent follow-up results", "",
              "All existing learned baselines were replayed on the fresh images without retraining. Learned rows show mean ± sample SD across the three seeds; the selected analytic row has an image-bootstrap confidence interval above.", "",
              "| Bridge | Parameters | Cosine ↑ | Query-centered NMSE ↓ |", "|---|---:|---:|---:|",
              f"| Calibrated rank {rank} | {params:,} | {test['cosine']:.6f} | {test['centered_nmse']:.6f} |"]
    for name, values in groups.items():
        c = [v["test"]["cosine"] for v in values]
        n = [v["test"]["centered_nmse"] for v in values]
        lines.append(f"| {name} | {values[0]['parameters']:,} | {np.mean(c):.6f} ± {np.std(c,ddof=1):.6f} | {np.mean(n):.6f} ± {np.std(n,ddof=1):.6f} |")
    lines += ["", "## Definitions and important qualifications", "",
              "The teacher is the original affine map `y = W x + b`. The low-rank bridge is `U diag(s) Vᵀ x + b′`, with orthonormal columns in U and V and learned/pretrained singular scales. A rank-reduced map cannot be an isometry of the entire 768-dimensional input space. Use **low-rank bridges with orthonormal factors** in the project description, rather than implying a strict norm-preserving orthogonal map.", "",
              "NMSE is total squared error divided by total teacher-output energy. Query-centered NMSE uses energy after subtracting each query position's mean over training images. It isolates image-dependent information rather than preservation of fixed query templates. Bootstrap samples whole images, not individual correlated query vectors.", "",
              "The low-rank fit uses the pretrained weight and training-input covariance. Random MLPs see teacher outputs and use a finite fitting budget. Exact analytic GELU and GLU controls reproduce the teacher, showing that their learned residual errors are not an expressivity limitation. These comparisons do not establish universal architectural superiority.", "",
              "Only one pretrained checkpoint and one small COCO subset were studied. BLIP-2's pretraining may overlap related COCO data. Neither frozen-LLM caption likelihood nor captioning/VQA accuracy was evaluated. Do not present embedding cosine as downstream accuracy or broad semantic alignment.", "",
              "## Verification", "",
              "The unit suite covers model loading, frozen parameters, shape/gradient behavior, exact nonlinear controls, orthogonality, analytic recovery, normalization folding, image partitioning, misleading mean/template similarity, safe ranged downloads, and artifact serialization. All 38 original saved bridge checkpoints were independently replayed against their recorded test metrics. Raw weights, images, features, source files, and saved checkpoints have hashes. The follow-up also checks sample disjointness, persists selection before test extraction, and replays the selected checkpoint.", "",
              "The RTX 4050 worked in On-Demand mode once GPU commands ran outside the restricted sandbox. The existing `gpu-test` conda environment was reused, and additional dependencies were installed only in `.runtime`. FP16 feature extraction versus FP32 had cosine 0.999986 in the recorded check. SVD required float64 QR-based decomposition to satisfy the orthogonality tolerance.", "",
              "## Suggested course-project description", ""]
    if supported:
        lines += [f"> Investigated frozen BLIP-2 Q-Former-to-LLM input projection, comparing linear, GELU, GLU, and low-rank bridges with orthonormal factors. A validation-selected rank-{rank} bridge achieved {test['cosine']:.4f} cosine similarity on 64 additional held-out COCO images while using {100*reductions['gelu_w1024']:.1f}% and {100*reductions['glu_w1024']:.1f}% fewer parameters than width-1024 GELU and GLU bridges, respectively. Findings concern pretrained embedding reconstruction, not downstream task accuracy.", ""]
    else:
        lines += ["> Investigated frozen BLIP-2 Q-Former-to-LLM input projection and compared linear, GELU, GLU, and low-rank orthonormal-factor bridges. Quantified the parameter–reconstruction tradeoff; the predefined preservation criterion was not established on the independent follow-up cohort.", ""]
    lines += ["## Reproduce and inspect", "",
              "Run `scripts/reproduce_complete.sh` in the documented existing PyTorch environment with GPU and network access. The base study can be run separately with `scripts/reproduce.sh`.", "",
              "- [Original study](INITIAL_RESULTS.md), including primary rank sweep and plots.",
              "- `results/FINAL_VERDICT.json`: combined machine-readable assessment.",
              "- `results/refinement/selection_before_fresh_test.json`: finer grid, validation values, and locked selection.",
              "- `results/refinement/results.json`, `summary.csv`, and `per_image_metrics.json`: independent held-out outcomes and paired comparisons.",
              "- `results/artifact_verification.json` and `results/complete_verification.json`: verification evidence.",
              "- `results/tests.xml`: executed test results.", "",
              "![Fresh independent test tradeoff](fresh_test_tradeoff.png)", "",
              "## Sources", "",
              "[BLIP-2 paper](https://proceedings.mlr.press/v202/li23q.html), [pinned checkpoint](https://huggingface.co/Salesforce/blip2-opt-2.7b/tree/59a1ef6c1e5117b3f65523d1c6066825bcf315e3), [official implementation](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/blip_2/modeling_blip_2.py), [COCO subset](https://huggingface.co/datasets/sayakpaul/coco-30-val-2014). Pinned source material is retained in `reference/`.", ""]
    report.write_text("\n".join(lines))
    print("Wrote combined reports/RESULTS.md and results/FINAL_VERDICT.json")


if __name__ == "__main__":
    main()
