"""Train replacement bridges on cached embeddings; no BLIP-2 module is involved."""
import copy
import random
import time

import numpy as np
import torch
from torch import nn

from .bridges import GELUBridge, GLUBridge, LinearBridge


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def fold_normalization(model, mean_x, scale_x, mean_y, scale_y):
    """Fold training-only centering/scaling into deployed weights, at zero cost."""
    model = copy.deepcopy(model).eval()
    if isinstance(model, LinearBridge):
        old = model.weight.clone()
        model.bias.copy_((model.bias-old @ (mean_x/scale_x))*scale_y+mean_y)
        model.weight.mul_(scale_y/scale_x)
    else:
        first, last = (model.layers[0], model.layers[-1]) if isinstance(model, GELUBridge) else (model.input, model.output)
        first.bias.sub_(first.weight @ (mean_x/scale_x))
        first.weight.div_(scale_x)
        last.weight.mul_(scale_y)
        last.bias.mul_(scale_y).add_(mean_y)
    return model.requires_grad_(False)


def train_bridge(factory, x_train, y_train, x_val, y_val, seed, lr, config):
    seed_everything(seed)
    model = factory().to(x_train.device)
    mean_x, mean_y = x_train.mean(0), y_train.mean(0)
    scale_x = (x_train-mean_x).square().mean().sqrt().clamp_min(1e-8)
    scale_y = (y_train-mean_y).square().mean().sqrt().clamp_min(1e-8)
    x, y = (x_train-mean_x)/scale_x, (y_train-mean_y)/scale_y
    xv, yv = (x_val-mean_x)/scale_x, (y_val-mean_y)/scale_y
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config["weight_decay"])
    best_loss, best_state, best_epoch = float("inf"), None, -1
    history = []
    generator = torch.Generator(device=x.device).manual_seed(seed)
    start = time.monotonic()
    for epoch in range(config["epochs"]):
        model.train()
        order = torch.randperm(len(x), device=x.device, generator=generator)
        squared_error = 0.0
        for indices in order.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x[indices])
            loss = nn.functional.mse_loss(prediction, y[indices])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            squared_error += loss.detach().item()*len(indices)
        model.eval()
        with torch.no_grad():
            validation_loss = nn.functional.mse_loss(model(xv), yv).item()
        history.append({"epoch": epoch, "train_normalized_mse": squared_error/len(x),
                        "validation_normalized_mse": validation_loss})
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch-best_epoch >= config["patience"]:
            break
    model.load_state_dict(best_state)
    folded = fold_normalization(model, mean_x, scale_x, mean_y, scale_y)
    with torch.no_grad():
        expected = model(xv)*scale_y+mean_y
        observed = folded(x_val)
        normalization_error = (expected-observed).abs().max().item()
        if not torch.allclose(expected, observed, rtol=1e-4, atol=1e-4):
            raise ValueError("Normalization folding changed predictions")
    return folded, {"seed": seed, "lr": lr, "best_epoch": best_epoch, "epochs_run": len(history),
                    "validation_normalized_mse": best_loss, "elapsed_seconds": time.monotonic()-start,
                    "normalization_fold_max_abs_error": normalization_error, "history": history}
