"""Predeclared, image-disjoint bridge compression and distillation experiment."""
import argparse
import copy
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from bridgebench.bridges import (GELUBridge, GLUBridge, LinearBridge, OrthogonalBridge,
                                calibrated_bridges, fit_ridge, parameter_count, weight_svd_bridges)
from bridgebench.data import split_images
from bridgebench.io import dump_json, read_json, sha256
from bridgebench.metrics import bootstrap, paired_bootstrap_difference, per_image_metrics, summarize
from bridgebench.training import train_bridge


class Constant(torch.nn.Module):
    def __init__(self, mean):
        super().__init__()
        self.mean = torch.nn.Parameter(mean.clone(), requires_grad=False)

    def forward(self, x):
        return self.mean.expand(*x.shape[:-1], -1)


def fidelity(metrics, criteria):
    return metrics["cosine"] >= criteria["minimum_cosine"] and metrics["nmse"] <= criteria["maximum_nmse"] and metrics["centered_nmse"] <= criteria["maximum_centered_nmse"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/course_project.json")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = read_json(root / args.config)
    out = root / "results"
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    provenance = read_json(root / "data/features/manifest.json")
    if sha256(root / "data/features/qformer.npy") != provenance["qformer_sha256"]:
        raise ValueError("Feature checksum mismatch")
    if sha256(root / "data/features/teacher.safetensors") != provenance["teacher_sha256"]:
        raise ValueError("Teacher checksum mismatch")
    splits = split_images(provenance["image_ids"], cfg["split_seed"])
    dump_json(out / "splits.json", {k: {"indices": v.tolist(), "image_ids": [provenance["image_ids"][i] for i in v]} for k, v in splits.items()})
    all_x = torch.from_numpy(np.load(root / "data/features/qformer.npy")).to(args.device)
    teacher = load_file(str(root / "data/features/teacher.safetensors"), device=args.device)
    weight, bias = teacher["weight"], teacher["bias"]
    with torch.no_grad():
        all_y = torch.nn.functional.linear(all_x, weight, bias)
    x = {k: all_x[v] for k, v in splits.items()}
    y = {k: all_y[v] for k, v in splits.items()}
    train_x, train_y = x["train"].flatten(0, 1), y["train"].flatten(0, 1)
    val_x, val_y = x["validation"].flatten(0, 1), y["validation"].flatten(0, 1)
    # Remove position-specific learned-query templates, not just one global offset.
    mean_y = y["train"].mean(0)
    d_in, d_out = weight.shape[1], weight.shape[0]
    results = []
    per_image = {}
    artifacts = []

    @torch.no_grad()
    def validation(model):
        return summarize(per_image_metrics(model(x["validation"]), y["validation"], mean_y))

    @torch.no_grad()
    def register(name, model, category, extra=None):
        model.eval().requires_grad_(False)
        vp = per_image_metrics(model(x["validation"]), y["validation"], mean_y)
        tp = per_image_metrics(model(x["test"]), y["test"], mean_y)
        vm, tm = summarize(vp), summarize(tp)
        record = {"name": name, "category": category, "parameters": parameter_count(model),
                  "validation": vm, "test": {**tm, **bootstrap(tp, cfg["bootstrap_repetitions"])},
                  "validation_fidelity_pass": fidelity(vm, cfg["fidelity"]),
                  "test_fidelity_pass": fidelity(tm, cfg["fidelity"]), **(extra or {})}
        if isinstance(model, OrthogonalBridge):
            record["orthogonality_max_abs_error"] = model.orthogonality_error()
            if record["orthogonality_max_abs_error"] > 0.0001:
                raise ValueError(f"Factors are not orthonormal: {record['orthogonality_max_abs_error']}")
        path = checkpoints / f"{name}.safetensors"
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(path))
        artifacts.append({"name": name, "file": str(path.relative_to(root)), "sha256": sha256(path),
                          "class": type(model).__name__, "extra": extra or {}})
        results.append(record)
        per_image[name] = tp
        dump_json(out / "metrics.json", {"config": cfg, "runs": results})
        print(f"{name}: params={record['parameters']:,} test cosine={tm['cosine']:.6f} centered_NMSE={tm['centered_nmse']:.6f}", flush=True)
        return record

    oracle = LinearBridge(d_in, d_out, device=args.device)
    with torch.no_grad():
        oracle.weight.copy_(weight)
        oracle.bias.copy_(bias)
    register("pretrained_linear", oracle, "oracle", {"fit": "unchanged pretrained checkpoint"})
    register("train_mean", Constant(train_y.mean(0)), "negative_control")
    register("train_query_mean", Constant(mean_y), "negative_control",
             {"note": "position-specific diagnostic; not a position-agnostic shared bridge"})
    # Exact nonlinear realizations of the teacher expose expressivity vs optimization.
    gelu_exact = GELUBridge(d_in, d_out, 2*d_in).to(args.device)
    glu_exact = GLUBridge(d_in, d_out, d_in).to(args.device)
    with torch.no_grad():
        eye = torch.eye(d_in, device=args.device)
        gelu_exact.layers[0].weight.copy_(torch.cat([eye, -eye]))
        gelu_exact.layers[0].bias.zero_()
        gelu_exact.layers[-1].weight.copy_(torch.cat([weight, -weight], dim=1))
        gelu_exact.layers[-1].bias.copy_(bias)
        glu_exact.input.weight.zero_()
        glu_exact.input.weight[:d_in].copy_(eye)
        glu_exact.input.bias.zero_()
        glu_exact.output.weight.copy_(2*weight)
        glu_exact.output.bias.copy_(bias)
    register("gelu_exact_teacher", gelu_exact, "analytic_dense_control", {"width": 2*d_in})
    register("glu_exact_teacher", glu_exact, "analytic_dense_control", {"width": d_in})
    del gelu_exact, glu_exact
    # SVD-weight truncation needs no image calibration.
    models = weight_svd_bridges(weight, bias, cfg["ranks"])
    for rank, model in models.items():
        register(f"weight_svd_r{rank}", model, "weight_svd", {"rank": rank, "fit": "pretrained weight SVD; no images"})
    unscaled = models[128]
    register("unscaled_orthogonal_r128", OrthogonalBridge(unscaled.u, torch.ones_like(unscaled.singular), unscaled.v,
             bias+(weight-unscaled.u @ unscaled.v.T) @ train_x.mean(0)), "negative_control", {"rank": 128})
    del models
    models, cov_info = calibrated_bridges(weight, bias, train_x, cfg["ranks"])
    for rank, model in models.items():
        register(f"calibrated_svd_r{rank}", model, "calibrated_svd", {"rank": rank, "fit": "training-input covariance and pretrained weight", **cov_info})
    del models
    # Select rank using validation ONLY, before any trained bridge is evaluated.
    eligible = [r for r in results if r["category"] == "calibrated_svd" and r["validation_fidelity_pass"]]
    chosen = min(eligible, key=lambda r: r["parameters"]) if eligible else None
    dump_json(out / "rank_selection.json", {"criteria": cfg["fidelity"], "selection_split": "validation",
              "selected_name": chosen["name"] if chosen else None, "selected_rank": chosen["rank"] if chosen else None})
    candidates = [(regularization, fit_ridge(train_x, train_y, regularization)) for regularization in cfg["ridge_regularization"]]
    ridge_reg, ridge = min(candidates, key=lambda pair: validation(pair[1])["centered_nmse"])
    register("linear_ridge", ridge, "closed_form_linear", {"regularization": ridge_reg})
    del candidates, ridge
    factories = {"linear_adam": lambda: LinearBridge(d_in, d_out)}
    for width in cfg["mlp_widths"]:
        factories[f"gelu_w{width}"] = lambda width=width: GELUBridge(d_in, d_out, width)
        factories[f"glu_w{width}"] = lambda width=width: GLUBridge(d_in, d_out, width)
    training_records = []
    for name, factory in factories.items():
        for seed in cfg["seeds"]:
            best_model, best_record = None, None
            for lr in cfg["learning_rates"]:
                print(f"Training {name}, seed={seed}, lr={lr}", flush=True)
                candidate, record = train_bridge(factory, train_x, train_y, val_x, val_y, seed, lr, cfg)
                record["architecture"] = name
                training_records.append(record)
                if best_record is None or record["validation_normalized_mse"] < best_record["validation_normalized_mse"]:
                    best_model, best_record = candidate, record
                dump_json(out / "training_history.json", training_records)
            register(f"{name}_s{seed}", best_model, "gradient_fit", {"architecture": name, "seed": seed,
                     "learning_rate": best_record["lr"], "best_epoch": best_record["best_epoch"],
                     "fit": "random initialization; bridge-only MSE distillation"})
            del best_model, candidate
    comparisons = []
    if chosen:
        for record in results:
            if record["category"] == "gradient_fit":
                comparisons.append({"first": chosen["name"], "second": record["name"],
                                    "centered_nmse_difference_ci95": paired_bootstrap_difference(per_image[chosen["name"]], per_image[record["name"]], cfg["bootstrap_repetitions"]),
                                    "parameter_reduction": 1-chosen["parameters"]/record["parameters"]})
    dump_json(out / "paired_comparisons.json", comparisons)
    dump_json(out / "per_image_test_metrics.json", {n: {k: v.tolist() for k, v in m.items()} for n, m in per_image.items()})
    dump_json(out / "checkpoints/manifest.json", artifacts)
    conservative_pass = bool(chosen and chosen["test_fidelity_pass"] and chosen["test"]["centered_nmse_ci95"][1] <= cfg["fidelity"]["maximum_centered_nmse"])
    dump_json(out / "claim_verdict.json", {"investigated_real_qformer_to_llm_input_space": True,
              "compared_linear_gelu_glu_rank_constrained_orthogonal_factors": True,
              "rank_selected_using": "validation images only", "selected": chosen,
              "preserved_fidelity_conservative_test": conservative_pass,
              "scope": "Frozen pretrained bridge output reconstruction on a small real-image COCO subset; not downstream semantic alignment or task quality.",
              "strict_orthogonal_isometry_claim_verified": False,
              "backbone_training": False, "llm_loaded_or_evaluated": False,
              "warning": "Analytic low-rank compression accesses pretrained weights; random MLP fits use a finite optimization budget. This does not prove universal architecture superiority."})
    dump_json(out / "run_manifest.json", {"started_config_sha256": sha256(root / args.config),
              "config_path": args.config, "feature_manifest_sha256": sha256(root / "data/features/manifest.json"),
              "torch": torch.__version__, "python": platform.python_version(), "device": args.device,
              "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
              "matmul_precision": torch.get_float32_matmul_precision(), "deterministic_algorithms": True,
              "svd": "float64; CUDA QR-based gesvd; factors stored in float32",
              "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
              "elapsed_seconds": time.monotonic()-started,
              "source_sha256": {str(p.relative_to(root)): sha256(p) for folder in ["src", "scripts", "configs"] for p in (root/folder).rglob("*") if p.is_file() and p.suffix in [".py", ".json", ".sh"]}})
    print("Experiment complete", flush=True)


if __name__ == "__main__":
    main()
