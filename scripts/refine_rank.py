"""Transparent rank refinement, validated on 64 additional untouched images.

This follow-up is motivated by the original coarse sweep. Its fresh test cohort
is disjoint from all original images, including the already-observed test set.
"""
import io
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import BlipImageProcessor

from bridgebench.bridges import calibrated_bridges, parameter_count
from bridgebench.frozen import encode, load_frozen
from bridgebench.io import dump_json, read_json, sha256
from bridgebench.metrics import bootstrap, paired_bootstrap_difference, per_image_metrics, summarize
from verify_artifacts import predict

ROOT = Path(__file__).resolve().parents[1]


def passes(metrics, criteria):
    return (metrics["cosine"] >= criteria["minimum_cosine"] and metrics["nmse"] <= criteria["maximum_nmse"]
            and metrics["centered_nmse_ci95"][1] <= criteria["maximum_centered_nmse"])


def fresh_features(config, out):
    import pyarrow.parquet as pq
    original = read_json(ROOT / "data/raw/images/manifest.json")
    exclude = {i["source_row"] for i in original["images"]}
    parquet = pq.ParquetFile(ROOT / "data/raw/coco_first_shard.parquet")
    remaining = np.array(sorted(set(range(parquet.metadata.num_rows))-exclude))
    chosen = set(np.random.default_rng(config["fresh_sampling_seed"]).choice(remaining, config["fresh_image_count"], replace=False).tolist())
    image_dir = out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for row, batch in enumerate(parquet.iter_batches(batch_size=1)):
        if row not in chosen:
            continue
        record = batch.to_pylist()[0]
        raw = record["image"]["bytes"]
        path = image_dir / f"{row:05d}.png"
        with Image.open(io.BytesIO(raw)) as image:
            image.convert("RGB").save(path)
        records.append({"source_row": row, "image_id": f"shard0-row{row}", "file": str(path.relative_to(ROOT)),
                        "sha256": sha256(path), "source_image_sha256": __import__("hashlib").sha256(raw).hexdigest()})
    assert len(records) == config["fresh_image_count"]
    assert not {r["source_image_sha256"] for r in records} & {r["source_image_sha256"] for r in original["images"]}
    assert len({r["source_image_sha256"] for r in records}) == len(records)
    dump_json(out / "image_manifest.json", {"dataset": original["dataset"], "revision": original["revision"],
              "sampling_seed": config["fresh_sampling_seed"], "excluded_original_rows": sorted(exclude), "images": records})
    del parquet, batch
    print("Fresh 64-image cohort fixed; loading frozen backbone", flush=True)
    model_config, vision, qformer, query, projection = load_frozen(ROOT, "cuda", torch.float16)
    processor = BlipImageProcessor.from_dict(read_json(ROOT / "reference/preprocessor_config.json"))
    cache = np.empty((len(records), model_config.num_query_tokens, model_config.qformer_config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(records), 4):
            images = []
            for record in records[start:start+4]:
                with Image.open(ROOT/record["file"]) as image:
                    images.append(image.convert("RGB"))
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].cuda().half()
            cache[start:start+len(images)] = encode(vision, qformer, query, pixels).float().cpu().numpy()
            print(f"Follow-up encoded {start+len(images)}/{len(records)}", flush=True)
    np.save(out / "qformer.npy", cache)
    del vision, qformer, query, projection, pixels
    torch.cuda.empty_cache()
    return torch.from_numpy(cache).cuda()


def main():
    start = time.monotonic()
    config = read_json(ROOT / "configs/rank_refinement.json")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    out = ROOT / "results/refinement"
    out.mkdir(parents=True, exist_ok=True)
    # Fit and select before creating or encoding any fresh test images.
    splits = read_json(ROOT / "results/splits.json")
    original_x = torch.from_numpy(np.load(ROOT / "data/features/qformer.npy")).cuda()
    teacher = load_file(str(ROOT / "data/features/teacher.safetensors"), device="cuda")
    w, b = teacher["weight"], teacher["bias"]
    with torch.no_grad():
        train_x = original_x[splits["train"]["indices"]]
        val_x = original_x[splits["validation"]["indices"]]
        mean = torch.nn.functional.linear(train_x, w, b).mean(0)
        val_y = torch.nn.functional.linear(val_x, w, b)
        models, info = calibrated_bridges(w, b, train_x.flatten(0,1), config["ranks"])
        candidates = []
        for rank, model in models.items():
            values = per_image_metrics(model(val_x), val_y, mean)
            metrics = {**summarize(values), **bootstrap(values, config["bootstrap_repetitions"])}
            record = {"rank": rank, "actual_factor_rank": len(model.singular), "parameters": parameter_count(model),
                      "validation": metrics, "validation_pass": passes(metrics, config["fidelity"]),
                      "orthogonality_max_abs_error": model.orthogonality_error()}
            assert record["orthogonality_max_abs_error"] < 1e-4
            candidates.append(record)
            print(f"Refinement rank {rank}: validation centered NMSE {metrics['centered_nmse']:.6f}, CI {metrics['centered_nmse_ci95']}", flush=True)
        eligible = [c for c in candidates if c["validation_pass"]]
        selected = min(eligible, key=lambda c: c["parameters"]) if eligible else None
        dump_json(out / "selection_before_fresh_test.json", {"config": config, "config_sha256": sha256(ROOT / "configs/rank_refinement.json"),
                  "selection_uses_original_test": False, "fresh_test_evaluated": False, "candidates": candidates,
                  "selected_rank": selected["rank"] if selected else None, **info})
        if selected is None:
            raise RuntimeError("No refinement rank passed validation; do not manufacture a positive result")
        chosen = models[selected["rank"]]
        checkpoint = out / "selected_bridge.safetensors"
        save_file({k: v.detach().cpu().contiguous() for k,v in chosen.state_dict().items()}, str(checkpoint))
        for rank in list(models):
            if rank != selected["rank"]:
                del models[rank]
    # The saved selection is immutable during the following fresh-test stage.
    selection_hash = sha256(out / "selection_before_fresh_test.json")
    del original_x, train_x, val_x, val_y
    fresh_x = fresh_features(config, out)
    with torch.no_grad():
        fresh_y = torch.nn.functional.linear(fresh_x, w, b)
        chosen_values = per_image_metrics(chosen(fresh_x), fresh_y, mean)
        selected_metrics = {**summarize(chosen_values), **bootstrap(chosen_values, config["bootstrap_repetitions"])}
        state = load_file(str(checkpoint), device="cuda")
        replay_values = per_image_metrics(predict("OrthogonalBridge", state, fresh_x), fresh_y, mean)
        assert np.allclose(chosen_values["sse"], replay_values["sse"], rtol=1e-5, atol=1e-5)
        comparisons = []
        artifacts = read_json(ROOT / "results/checkpoints/manifest.json")
        for artifact in artifacts:
            if artifact["name"].startswith(("gelu_w1024_s", "glu_w1024_s", "linear_adam_s")) or artifact["name"] in ["pretrained_linear", "linear_ridge"]:
                assert sha256(ROOT / artifact["file"]) == artifact["sha256"]
                state = load_file(str(ROOT/artifact["file"]), device="cuda")
                values = per_image_metrics(predict(artifact["class"], state, fresh_x), fresh_y, mean)
                comparisons.append({"name": artifact["name"], "parameters": sum(t.numel() for t in state.values()),
                                    "test": {**summarize(values), **bootstrap(values, config["bootstrap_repetitions"])},
                                    "selected_minus_comparison_centered_nmse_ci95": paired_bootstrap_difference(chosen_values, values)})
    assert sha256(out / "selection_before_fresh_test.json") == selection_hash
    record = {"protocol": "Follow-up rank refinement with independent additional images; motivated by original coarse results",
              "selected_rank": selected["rank"], "parameters": selected["parameters"], "actual_factor_rank": selected["actual_factor_rank"],
              "test": selected_metrics, "conservative_fidelity_pass": passes(selected_metrics, config["fidelity"]),
              "comparisons": comparisons, "fresh_test_images": len(fresh_x), "selection_sha256": selection_hash,
              "fresh_features_sha256": sha256(out / "qformer.npy"), "fresh_image_manifest_sha256": sha256(out / "image_manifest.json"),
              "selected_checkpoint_sha256": sha256(checkpoint), "source_sha256": sha256(Path(__file__)),
              "config_sha256": sha256(ROOT / "configs/rank_refinement.json"), "elapsed_seconds": time.monotonic()-start,
              "backbone_training": False, "mlp_retraining": False, "orthogonality_max_abs_error": chosen.orthogonality_error(),
              "checkpoint_metric_replay_pass": True}
    dump_json(out / "results.json", record)
    dump_json(out / "per_image_metrics.json", {k: v.tolist() for k,v in chosen_values.items()})
    print(f"FRESH TEST: rank={selected['rank']} cosine={selected_metrics['cosine']:.6f} centered NMSE={selected_metrics['centered_nmse']:.6f} CI={selected_metrics['centered_nmse_ci95']} PASS={record['conservative_fidelity_pass']}", flush=True)


if __name__ == "__main__":
    main()
