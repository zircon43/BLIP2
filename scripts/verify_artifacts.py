"""Independently replay saved checkpoints and verify reported test metrics."""
import argparse
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from bridgebench.io import dump_json, read_json, sha256
from bridgebench.metrics import per_image_metrics, summarize


@torch.no_grad()
def predict(class_name, state, x):
    if class_name == "LinearBridge":
        return F.linear(x, state["weight"], state["bias"])
    if class_name == "GELUBridge":
        h = F.gelu(F.linear(x, state["layers.0.weight"], state["layers.0.bias"]))
        return F.linear(h, state["layers.2.weight"], state["layers.2.bias"])
    if class_name == "GLUBridge":
        v, g = F.linear(x, state["input.weight"], state["input.bias"]).chunk(2, -1)
        return F.linear(v*g.sigmoid(), state["output.weight"], state["output.bias"])
    if class_name == "OrthogonalBridge":
        return ((x @ state["v"])*state["singular"]) @ state["u"].T+state["bias"]
    if class_name == "Constant":
        return state["mean"].expand(*x.shape[:-1], -1)
    raise ValueError(class_name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    run = read_json(root / "results/run_manifest.json")
    for file, digest in run["source_sha256"].items():
        assert sha256(root/file) == digest, f"Source changed since run: {file}"
    assert sha256(root/run["config_path"]) == run["started_config_sha256"]
    feature = read_json(root / "data/features/manifest.json")
    assert sha256(root / "data/features/manifest.json") == run["feature_manifest_sha256"]
    assert sha256(root / "data/features/qformer.npy") == feature["qformer_sha256"]
    assert sha256(root / "data/features/teacher.safetensors") == feature["teacher_sha256"]
    assert feature["backbone_trainable_parameters"] == 0
    assert feature["llm_loaded"] is False
    weights = read_json(root / "data/raw/weights/manifest.json")
    for group in weights["groups"]:
        assert sha256(root/group["file"]) == group["sha256"]
        assert not any(n.startswith("language_model.") for n in group["tensors"])
    images = read_json(root / "data/raw/images/manifest.json")
    for image in images["images"]:
        assert sha256(root/image["file"]) == image["sha256"]
    assert len({i["source_image_sha256"] for i in images["images"]}) == 160
    splits = read_json(root / "results/splits.json")
    sets = [set(splits[k]["indices"]) for k in ["train", "validation", "test"]]
    assert len(set.union(*sets)) == 160
    assert not sets[0]&sets[1] and not sets[0]&sets[2] and not sets[1]&sets[2]
    for split in splits.values():
        assert [feature["image_ids"][i] for i in split["indices"]] == split["image_ids"]
    x = torch.from_numpy(np.load(root / "data/features/qformer.npy")).to(args.device)
    teacher = load_file(str(root / "data/features/teacher.safetensors"), device=args.device)
    with torch.no_grad():
        train_y = F.linear(x[splits["train"]["indices"]], teacher["weight"], teacher["bias"])
        target = F.linear(x[splits["test"]["indices"]], teacher["weight"], teacher["bias"])
    test_x = x[splits["test"]["indices"]]
    mean = train_y.mean(0)
    recorded = read_json(root / "results/metrics.json")
    lookup = {r["name"]: r for r in recorded["runs"]}
    checkpoint_manifest = read_json(root / "results/checkpoints/manifest.json")
    checked = []
    for artifact in checkpoint_manifest:
        path = root / artifact["file"]
        assert sha256(path) == artifact["sha256"]
        state = load_file(str(path), device=args.device)
        with torch.no_grad():
            prediction = predict(artifact["class"], state, test_x)
            values = summarize(per_image_metrics(prediction, target, mean))
        expected = lookup[artifact["name"]]
        assert sum(t.numel() for t in state.values()) == expected["parameters"]
        for metric, value in values.items():
            assert math.isclose(value, expected["test"][metric], rel_tol=2e-5, abs_tol=2e-6), (artifact["name"], metric, value, expected["test"][metric])
        if artifact["class"] == "OrthogonalBridge":
            for name in ["u", "v"]:
                factor = state[name]
                eye = torch.eye(factor.shape[1], device=args.device)
                assert (factor.T@factor-eye).abs().max() < 1e-4
        checked.append(artifact["name"])
    criteria = recorded["config"]["fidelity"]
    eligible = [r for r in lookup.values() if r["category"] == "calibrated_svd"
                and r["validation"]["cosine"] >= criteria["minimum_cosine"]
                and r["validation"]["nmse"] <= criteria["maximum_nmse"]
                and r["validation"]["centered_nmse"] <= criteria["maximum_centered_nmse"]]
    expected_name = min(eligible, key=lambda r: r["parameters"])["name"] if eligible else None
    assert read_json(root / "results/rank_selection.json")["selected_name"] == expected_name
    suite = ET.parse(root / "results/tests.xml").getroot().find("testsuite")
    assert int(suite.attrib["failures"]) == 0 and int(suite.attrib["errors"]) == 0
    assert int(suite.attrib["tests"]) >= 18
    dump_json(root / "results/artifact_verification.json", {"status": "passed", "device": args.device,
              "verified_saved_bridge_predictions": checked, "unit_tests": int(suite.attrib["tests"]),
              "checks": ["source hashes", "checkpoint hashes and parameter counts", "raw weight hashes",
                         "image hashes and duplicate rejection", "feature hashes", "image-disjoint split identities",
                         "saved-checkpoint test metric replay", "orthogonal factors", "validation-only rank selection",
                         "frozen backbones", "no LLM weights", "executed unit tests"]})
    print(f"Verified {len(checked)} saved bridges and their reported test metrics; all provenance checks passed.")


if __name__ == "__main__":
    main()
