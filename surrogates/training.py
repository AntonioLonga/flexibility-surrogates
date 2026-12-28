"""Original weighted-Huber protocol, including validation-based restarts."""

from copy import deepcopy
import random

import numpy as np
import torch
from torch.nn import functional as F


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def loss(prediction, truth):
    if prediction.ndim == truth.ndim + 1:
        prediction = prediction.squeeze(-1)
    if not torch.isfinite(prediction).all():
        raise ValueError("Nonfinite prediction")
    weights = 1. + (truth.abs() > 1e-4).float()
    weights = weights / weights.mean()
    # Inactive nodes have zero targets and exactly zero predictions.
    return (F.huber_loss(prediction, truth, reduction="none", delta=.2) * weights).mean()


def run_epoch(model, loader, target, device, optimizer=None):
    model.train(optimizer is not None)
    total = 0.
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            batch = batch.to(device)
            if optimizer is not None:
                optimizer.zero_grad()
            prediction = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)[target]
            value = loss(prediction, batch.y[target])
            if optimizer is not None:
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            total += value.item()
    return total / len(loader)


@torch.no_grad()
def collapsed(model, loader, target, device):
    model.eval()
    values = []
    for batch in loader:
        batch = batch.to(device)
        prediction = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)[target]
        values.append(prediction[batch.non_zero_mask].reshape(-1).cpu())
    values = torch.cat(values)
    return values.numel() > 1 and values.std().item() < 1e-4


def fit(model, loaders, target, seed, device="cpu", epochs=2500):
    """Best of 3 noncollapsed restarts, at most 5 attempts, selected on validation.

    Test loss is logged each epoch as in the original code. Its loader iteration
    also consumes RNG; retaining it preserves historical minibatch/dropout RNG.
    """
    train, validation, test = loaders
    best = dict(val=float("inf"), test=float("inf"), epoch=-1, state=None)
    accepted = 0
    last = None
    for restart in range(5):
        if accepted == 3:
            break
        if restart:
            set_seed(seed + restart * 1000)
            # Retain the original recursive reset order, including GINE reset.
            for module in model.modules():
                if hasattr(module, "reset_parameters"):
                    module.reset_parameters()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=.90, patience=20, min_lr=5e-4)
        candidate = dict(val=float("inf"), test=float("inf"), epoch=-1, state=None)
        patience = 0
        for epoch in range(1, epochs + 1):
            train_loss = run_epoch(model, train, target, device, optimizer)
            val_loss = run_epoch(model, validation, target, device)
            test_loss = run_epoch(model, test, target, device)
            scheduler.step(val_loss)
            if val_loss < candidate["val"] - 1e-6:
                candidate = dict(val=val_loss, test=test_loss, epoch=epoch, state=deepcopy(model.state_dict()))
                patience = 0
            else:
                patience += 1
            print(f"seed={seed} restart={restart+1} epoch={epoch} "
                  f"train={train_loss:.7f} val={val_loss:.7f} test={test_loss:.7f}", flush=True)
            if patience >= 50:
                break
        model.load_state_dict(candidate["state"])
        last = candidate
        if collapsed(model, validation, target, device):
            print("Discarded constant-output restart", flush=True)
            continue
        accepted += 1
        if candidate["val"] < best["val"]:
            best = candidate
    if best["state"] is None:
        print("All restarts collapsed; retaining the last checkpoint (original fallback)", flush=True)
        best = last
    model.load_state_dict(best["state"])
    return {k: v for k, v in best.items() if k != "state"}
