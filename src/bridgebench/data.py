"""Image-level partitioning with reproducible identities and no token leakage."""
import numpy as np


def split_images(image_ids, seed=2026, train_fraction=0.6, validation_fraction=0.2):
    if len(set(image_ids)) != len(image_ids):
        raise ValueError("Duplicate image identities")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1-train_fraction:
        raise ValueError("Invalid split proportions")
    order = np.random.default_rng(seed).permutation(len(image_ids))
    n_train = int(len(order)*train_fraction)
    n_validation = int(len(order)*validation_fraction)
    splits = {"train": order[:n_train], "validation": order[n_train:n_train+n_validation],
              "test": order[n_train+n_validation:]}
    if any(len(v) == 0 for v in splits.values()):
        raise ValueError("Not enough images")
    return splits
