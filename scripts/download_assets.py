"""Download only frozen vision/Q-Former/projection weights, never the LLM.

Each original tensor group is stored in a small standalone safetensors file.
The original pinned header, offsets, URLs and local SHA256 hashes are recorded.
"""
import argparse
import json
import re
import struct
from pathlib import Path

from bridgebench.io import dump_json, fetch, read_json, sha256

MODEL = "Salesforce/blip2-opt-2.7b"
REVISION = "59a1ef6c1e5117b3f65523d1c6066825bcf315e3"
DATASET = "sayakpaul/coco-30-val-2014"
ROOT = Path(__file__).resolve().parents[1]


def tensor_group(name):
    for pattern in (r"vision_model\.encoder\.layers\.\d+", r"qformer\.encoder\.layer\.\d+"):
        match = re.match(pattern, name)
        if match:
            return match[0]
    if name.startswith("vision_model.embeddings."):
        return "vision_model.embeddings"
    if name.startswith("vision_model.post_layernorm."):
        return "vision_model.post_layernorm"
    if name.startswith("qformer.layernorm."):
        return "qformer.layernorm"
    if name.startswith("language_projection."):
        return "language_projection"
    if name == "query_tokens":
        return name
    return None


def weights():
    out = ROOT / "data/raw/weights"
    out.mkdir(parents=True, exist_ok=True)
    index_url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/model.safetensors.index.json"
    index_path = ROOT / "reference/model.safetensors.index.json"
    if not index_path.exists():
        fetch(index_url, index_path)
    mapping = read_json(index_path)["weight_map"]
    groups = {}
    headers = {}
    for name, shard in mapping.items():
        group = tensor_group(name)
        if group is None:
            continue
        if shard not in headers:
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{shard}"
            size = struct.unpack("<Q", fetch(url, start=0, end=7))[0]
            header = json.loads(fetch(url, start=8, end=7 + size))
            dump_json(ROOT / f"reference/{shard}.header.json", header)
            headers[shard] = (header, size, url)
        groups.setdefault((shard, group), []).append(name)
    manifest = {"model": MODEL, "revision": REVISION, "groups": []}
    for (shard, group), names in sorted(groups.items()):
        header, size, url = headers[shard]
        names.sort(key=lambda n: header[n]["data_offsets"][0])
        first = header[names[0]]["data_offsets"][0]
        last = header[names[-1]]["data_offsets"][1]
        assert sum(header[n]["data_offsets"][1] - header[n]["data_offsets"][0] for n in names) == last - first
        local_header = {n: {**header[n], "data_offsets": [v - first for v in header[n]["data_offsets"]]} for n in names}
        encoded = json.dumps(local_header, separators=(",", ":")).encode()
        encoded += b" " * ((-len(encoded)) % 8)
        path = out / f"{group}.safetensors"
        expected_size = 8 + len(encoded) + last - first
        if not path.exists() or path.stat().st_size != expected_size:
            print(f"Downloading {group}: {(last-first)/1e6:.1f} MB", flush=True)
            payload = path.with_suffix(".payload")
            fetch(url, payload, start=8 + size + first, end=7 + size + last)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f, payload.open("rb") as src:
                f.write(struct.pack("<Q", len(encoded)))
                f.write(encoded)
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    f.write(chunk)
            tmp.replace(path)
            payload.unlink()
        manifest["groups"].append({"group": group, "file": str(path.relative_to(ROOT)), "sha256": sha256(path),
                                   "bytes": path.stat().st_size, "source_url": url,
                                   "source_byte_range": [8 + size + first, 7 + size + last], "tensors": names})
        dump_json(out / "manifest.json", manifest)
    fetch(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/preprocessor_config.json", ROOT / "reference/preprocessor_config.json")
    fetch(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/config.json", ROOT / "reference/blip2_config.json")
    print(f"Saved {len(manifest['groups'])} groups; no language-model weights downloaded.", flush=True)


def images(count):
    import io
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    meta = json.loads(fetch(f"https://huggingface.co/api/datasets/{DATASET}"))
    revision = meta["sha"]
    dump_json(ROOT / "reference/dataset_info.json", meta)
    tree = json.loads(fetch(f"https://huggingface.co/api/datasets/{DATASET}/tree/{revision}/data"))
    entry = sorted(tree, key=lambda e: e["path"])[0]
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/{entry['path']}"
    path = ROOT / "data/raw/coco_first_shard.parquet"
    if not path.exists() or path.stat().st_size != entry["size"]:
        print(f"Downloading image shard ({entry['size']/1e6:.1f} MB)", flush=True)
        fetch(url, path)
    assert sha256(path) == entry["lfs"]["oid"]
    parquet = pq.ParquetFile(path)
    # Seed fixed before looking at any projection outcomes; no augmented duplicates.
    chosen = set(np.random.default_rng(2026).choice(parquet.metadata.num_rows, count, replace=False).tolist())
    dest = ROOT / "data/raw/images"
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    row = 0
    for batch in parquet.iter_batches(batch_size=1):
        if row in chosen:
            record = batch.to_pylist()[0]
            image = record["image"]
            raw = image["bytes"]
            p = dest / f"{row:05d}.png"
            with Image.open(io.BytesIO(raw)) as im:
                im.convert("RGB").save(p)
            records.append({"image_id": f"shard0-row{row}", "source_row": row, "file": str(p.relative_to(ROOT)),
                            "source_image_sha256": __import__("hashlib").sha256(raw).hexdigest(), "sha256": sha256(p),
                            "metadata": {k: v for k, v in record.items() if k != "image"}})
        row += 1
    assert len(records) == count
    assert len({r["source_image_sha256"] for r in records}) == count, "Duplicate images in cohort"
    dump_json(ROOT / "data/raw/images/manifest.json", {"dataset": DATASET, "revision": revision,
              "shard_url": url, "shard_sha256": sha256(path), "sampling_seed": 2026, "images": records})
    print(f"Saved {count} distinct real COCO images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["weights", "images", "all"], default="all")
    parser.add_argument("--images", type=int, default=128)
    args = parser.parse_args()
    if args.only in ("weights", "all"):
        weights()
    if args.only in ("images", "all"):
        images(args.images)
