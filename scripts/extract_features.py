"""Cache true frozen Q-Former outputs; never load or train the LLM."""
import argparse
import platform
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import BlipImageProcessor

from bridgebench.frozen import encode, load_frozen
from bridgebench.io import dump_json, read_json, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--precision", choices=["float16", "float32"], default="float16")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    torch.set_num_threads(4)
    dtype = getattr(torch, args.precision)
    if args.device == "cpu" and dtype == torch.float16:
        raise ValueError("Use --precision float32 for CPU inference")
    started = time.monotonic()
    config, vision, qformer, query, projection = load_frozen(root, args.device, dtype)
    processor = BlipImageProcessor.from_dict(read_json(root / "reference/preprocessor_config.json"))
    manifest = read_json(root / "data/raw/images/manifest.json")
    records = manifest["images"]
    dest = root / "data/features"
    dest.mkdir(parents=True, exist_ok=True)
    cache = np.lib.format.open_memmap(dest / "qformer.npy", mode="w+", dtype="float32",
                                     shape=(len(records), config.num_query_tokens, config.qformer_config.hidden_size))
    with torch.inference_mode():
        for start in range(0, len(records), args.batch_size):
            images = []
            for record in records[start:start + args.batch_size]:
                path = root / record["file"]
                if sha256(path) != record["sha256"]:
                    raise ValueError("Image checksum mismatch")
                with Image.open(path) as im:
                    images.append(im.convert("RGB"))
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(args.device, dtype=dtype)
            output = encode(vision, qformer, query, pixels)
            assert torch.isfinite(output).all()
            cache[start:start + len(images)] = output.float().cpu().numpy()
            print(f"Encoded {start + len(images)}/{len(records)} images, elapsed {time.monotonic()-started:.1f}s", flush=True)
        cache.flush()
        # Store the teacher at original checkpoint precision, not rounded FP16.
        from safetensors.torch import load_file
        original = load_file(str(root / "data/raw/weights/language_projection.safetensors"))
        save_file({k.removeprefix("language_projection."): v for k, v in original.items()}, str(dest / "teacher.safetensors"))
        # FP16 extraction repeatability and sensitivity to image content.
        a = encode(vision, qformer, query, pixels[:1])
        b = encode(vision, qformer, query, pixels[:1])
        black = encode(vision, qformer, query, torch.zeros_like(pixels[:1]))
        sanity = {"repeat_max_abs_error": (a-b).abs().max().item(),
                  "image_vs_zero_mean_abs_difference": (a-black).abs().mean().item()}
        assert sanity["repeat_max_abs_error"] < 0.01
        assert sanity["image_vs_zero_mean_abs_difference"] > 0.001
        if dtype == torch.float16 and args.device == "cuda":
            # Verify that cached FP16 inference closely tracks full FP32 inference.
            vision.float()
            qformer.float()
            projection.float()
            full = encode(vision, qformer, query.float(), pixels[:1].float())
            from torch.nn.functional import cosine_similarity
            sanity["fp16_vs_fp32_qformer_cosine"] = cosine_similarity(a.float(), full, dim=-1).mean().item()
            sanity["fp16_vs_fp32_qformer_relative_rmse"] = ((a.float()-full).square().mean()/full.square().mean()).sqrt().item()
            assert sanity["fp16_vs_fp32_qformer_cosine"] > 0.99
    dump_json(dest / "manifest.json", {"model": "Salesforce/blip2-opt-2.7b", "revision": "59a1ef6c1e5117b3f65523d1c6066825bcf315e3",
              "dtype": args.precision, "device": args.device, "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
              "torch": torch.__version__, "python": platform.python_version(), "elapsed_seconds": time.monotonic()-started,
              "backbone_trainable_parameters": 0, "llm_loaded": False, "shape": list(cache.shape),
              "qformer_sha256": sha256(dest / "qformer.npy"), "teacher_sha256": sha256(dest / "teacher.safetensors"),
              "image_manifest_sha256": sha256(root / "data/raw/images/manifest.json"), "sanity": sanity,
              "image_ids": [r["image_id"] for r in records]})
    print("Feature cache complete", flush=True)


if __name__ == "__main__":
    main()
