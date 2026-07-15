"""Image-cluster metrics and bootstrap; query tokens are not independent images."""
import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def per_image_metrics(prediction, target, train_target_mean):
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("Expected matching [images, queries, channels] tensors")
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("Nonfinite predictions or targets")
    axes = (1, 2)
    return {"sse": (prediction-target).double().square().sum(axes).cpu().numpy(),
            "energy": target.double().square().sum(axes).cpu().numpy(),
            "centered_energy": (target-train_target_mean).double().square().sum(axes).cpu().numpy(),
            "cosine": F.cosine_similarity(prediction, target, dim=-1).mean(1).cpu().numpy(),
            "centered_cosine": F.cosine_similarity(prediction-train_target_mean, target-train_target_mean, dim=-1).mean(1).cpu().numpy()}


def summarize(values):
    sse = np.sum(values["sse"])
    return {"nmse": float(sse / max(np.sum(values["energy"]), 1e-30)),
            "centered_nmse": float(sse / max(np.sum(values["centered_energy"]), 1e-30)),
            "cosine": float(np.mean(values["cosine"])),
            "centered_cosine": float(np.mean(values["centered_cosine"]))}


def bootstrap(values, repetitions=2000, seed=2026):
    rng = np.random.default_rng(seed)
    n = len(values["sse"])
    indices = rng.integers(0, n, size=(repetitions, n))
    sse = values["sse"][indices].sum(1)
    centered = sse / values["centered_energy"][indices].sum(1).clip(1e-30)
    cosine = values["cosine"][indices].mean(1)
    return {"centered_nmse_ci95": np.quantile(centered, [0.025, 0.975]).tolist(),
            "cosine_ci95": np.quantile(cosine, [0.025, 0.975]).tolist()}


def paired_bootstrap_difference(first, second, repetitions=2000, seed=2026):
    """CI of first-minus-second centered NMSE using paired image resampling."""
    if not np.allclose(first["centered_energy"], second["centered_energy"]):
        raise ValueError("Paired metrics must have the same targets")
    rng = np.random.default_rng(seed)
    n = len(first["sse"])
    indices = rng.integers(0, n, size=(repetitions, n))
    difference = (first["sse"]-second["sse"])[indices].sum(1)
    denominator = first["centered_energy"][indices].sum(1).clip(1e-30)
    return np.quantile(difference/denominator, [0.025, 0.975]).tolist()
