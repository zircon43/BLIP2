"""Final independent checks of the fresh holdout and combined conclusions."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from bridgebench.io import dump_json, read_json, sha256
from bridgebench.metrics import bootstrap, per_image_metrics, summarize
from verify_artifacts import predict


def main():
    root = Path(__file__).resolve().parents[1]
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    final = read_json(root / "results/FINAL_VERDICT.json")
    primary = read_json(root / "results/artifact_verification.json")
    assert primary["status"] == "passed"
    assert len(primary["verified_saved_bridge_predictions"]) == 38
    assert sha256(root / "results/artifact_verification.json") == final["base_artifact_verification_sha256"]
    run = read_json(root / "results/run_manifest.json")
    for file, digest in run["source_sha256"].items():
        assert sha256(root/file) == digest, f"Original source changed after execution: {file}"
    out = root / "results/refinement"
    follow = read_json(out / "results.json")
    assert sha256(out / "results.json") == final["followup_results_sha256"]
    for file, key in [("qformer.npy", "fresh_features_sha256"), ("image_manifest.json", "fresh_image_manifest_sha256"),
                      ("selected_bridge.safetensors", "selected_checkpoint_sha256"),
                      ("selection_before_fresh_test.json", "selection_sha256")]:
        assert sha256(out/file) == follow[key]
    assert sha256(root / "scripts/refine_rank.py") == follow["source_sha256"]
    assert sha256(root / "configs/rank_refinement.json") == follow["config_sha256"]
    selection = read_json(out / "selection_before_fresh_test.json")
    criteria = selection["config"]["fidelity"]
    eligible = [r for r in selection["candidates"] if r["validation"]["cosine"] >= criteria["minimum_cosine"]
                and r["validation"]["nmse"] <= criteria["maximum_nmse"]
                and r["validation"]["centered_nmse_ci95"][1] <= criteria["maximum_centered_nmse"]]
    assert min(eligible, key=lambda r: r["parameters"])["rank"] == follow["selected_rank"]
    assert selection["fresh_test_evaluated"] is False
    assert selection["selection_uses_original_test"] is False
    original = read_json(root / "data/raw/images/manifest.json")["images"]
    fresh = read_json(out / "image_manifest.json")["images"]
    original_hashes = {r["source_image_sha256"] for r in original}
    fresh_hashes = {r["source_image_sha256"] for r in fresh}
    assert not original_hashes & fresh_hashes
    assert len(fresh_hashes) == 64 and len(original_hashes) == 160
    for r in fresh:
        assert sha256(root/r["file"]) == r["sha256"]
    original_x = torch.from_numpy(np.load(root / "data/features/qformer.npy")).cuda()
    fresh_x = torch.from_numpy(np.load(out / "qformer.npy")).cuda()
    split = read_json(root / "results/splits.json")
    teacher = load_file(str(root / "data/features/teacher.safetensors"), device="cuda")
    state = load_file(str(out / "selected_bridge.safetensors"), device="cuda")
    assert sum(t.numel() for t in state.values()) == follow["parameters"]
    with torch.no_grad():
        mean = F.linear(original_x[split["train"]["indices"]], teacher["weight"], teacher["bias"]).mean(0)
        target = F.linear(fresh_x, teacher["weight"], teacher["bias"])
        values = per_image_metrics(predict("OrthogonalBridge", state, fresh_x), target, mean)
        replay = {**summarize(values), **bootstrap(values)}
        for key in ["cosine", "nmse", "centered_nmse", "centered_cosine"]:
            assert math.isclose(replay[key], follow["test"][key], rel_tol=1e-5, abs_tol=1e-6)
        np.testing.assert_allclose(replay["centered_nmse_ci95"], follow["test"]["centered_nmse_ci95"], rtol=1e-5)
        for key in ["u", "v"]:
            factor = state[key]
            assert (factor.T @ factor-torch.eye(factor.shape[1], device="cuda")).abs().max() < 1e-4
    assert final["claim_3_fidelity_preserved_with_fewer_parameters_than_dense_mlps"] == (
        replay["cosine"] >= criteria["minimum_cosine"] and replay["nmse"] <= criteria["maximum_nmse"]
        and replay["centered_nmse_ci95"][1] <= criteria["maximum_centered_nmse"]
        and final["parameter_reductions"]["gelu_w1024"] > 0 and final["parameter_reductions"]["glu_w1024"] > 0)
    suite = ET.parse(root / "results/tests.xml").getroot().find("testsuite")
    assert int(suite.attrib["tests"]) >= 22
    assert int(suite.attrib["failures"]) == int(suite.attrib["errors"]) == 0
    dump_json(root / "results/complete_verification.json", {"status": "passed", "unit_tests": int(suite.attrib["tests"]),
              "original_saved_bridges_replayed": 38, "fresh_images_verified_disjoint": 64, "total_distinct_images": 224,
              "fresh_checkpoint_metrics_and_bootstrap_replayed": True, "rank_selection_rule_verified": True,
              "primary_source_integrity": True, "followup_source_integrity": True,
              "final_verdict_sha256": sha256(root / "results/FINAL_VERDICT.json"),
              "report_sha256": sha256(root / "reports/RESULTS.md"),
              "source_sha256": sha256(Path(__file__))})
    print("COMPLETE: 22 tests, 38 original checkpoints, 64 fresh disjoint images, fresh predictions/CI, orthogonality and final verdict verified.")


if __name__ == "__main__":
    main()
