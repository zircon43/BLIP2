"""Load official BLIP-2 modules from bounded, hashed tensor groups."""
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import Blip2Config, Blip2QFormerModel, Blip2VisionModel

from .io import read_json, sha256


def load_group(module, file, prefix, device, dtype):
    tensors = load_file(str(file), device="cpu")
    local = {k.removeprefix(prefix + "."): v for k, v in tensors.items()}
    module.load_state_dict(local, strict=True, assign=True)
    del tensors, local
    module.to(device=device, dtype=dtype)
    module.requires_grad_(False).eval()


def load_frozen(root, device="cuda", dtype=torch.float16, verify=True):
    root = Path(root)
    config = Blip2Config.from_dict(read_json(root / "reference/blip2_config.json"))
    manifest = read_json(root / "data/raw/weights/manifest.json")
    # Meta initialization avoids a second 4 GB CPU copy of the vision encoder.
    with torch.device("meta"):
        vision = Blip2VisionModel(config.vision_config)
        qformer = Blip2QFormerModel(config.qformer_config)
        projection = torch.nn.Linear(config.qformer_config.hidden_size, config.text_config.hidden_size)
    query = None
    for record in manifest["groups"]:
        file = root / record["file"]
        if verify and sha256(file) != record["sha256"]:
            raise ValueError(f"Checksum mismatch: {file}")
        group = record["group"]
        if group.startswith("vision_model."):
            module = vision.get_submodule(group.removeprefix("vision_model."))
        elif group.startswith("qformer."):
            module = qformer.get_submodule(group.removeprefix("qformer."))
        elif group == "language_projection":
            module = projection
        elif group == "query_tokens":
            query = load_file(str(file))["query_tokens"].to(device=device, dtype=dtype)
            continue
        else:
            raise ValueError(group)
        load_group(module, file, group, device, dtype)
    for model in (vision, qformer, projection):
        if any(p.is_meta for p in model.parameters()):
            raise ValueError("Incomplete pretrained checkpoint")
        model.requires_grad_(False).eval()
    assert query is not None
    return config, vision, qformer, query, projection


@torch.inference_mode()
def encode(vision, qformer, query, pixels):
    image_features = vision(pixel_values=pixels, return_dict=True).last_hidden_state
    return qformer(query_embeds=query.expand(len(pixels), -1, -1),
                   encoder_hidden_states=image_features, return_dict=True).last_hidden_state
