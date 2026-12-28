"""Identity-checked saved results, active-bus metrics and checkpoint inference."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
from torch_geometric.loader import DataLoader

from . import ROOT, TARGETS, MODELS, SEEDS
from .data import load_dataset, feature_blocks, read_split
from .models import load_model

METRICS = ("global_mse", "global_r2", "global_corr")
IDENTITY = ("target", "active", "graph_file", "bus_id", "local_index")


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def save_arrays(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def metrics_from_arrays(target, prediction, active, local_index):
    """Global metrics pool active bus-hours; node metrics macro-average local indices."""
    target, prediction = np.asarray(target), np.asarray(prediction)
    active, local_index = np.asarray(active, dtype=bool), np.asarray(local_index)
    if target.shape != prediction.shape or target.ndim != 2:
        raise ValueError("Expected equal [bus, hour] target and prediction shapes")
    if active.shape != (len(target),) or local_index.shape != active.shape or not active.any():
        raise ValueError("Invalid or empty bus metadata")
    yt, yp = target[active].ravel(), prediction[active].ravel()
    if not np.isfinite(yt).all() or not np.isfinite(yp).all():
        raise ValueError("Nonfinite active targets or predictions")
    mse = float(np.mean((yp - yt) ** 2))
    node_mae, node_rmse = [], []
    for index in np.unique(local_index[active]):
        error = prediction[active & (local_index == index)] - target[active & (local_index == index)]
        node_mae.append(float(np.mean(np.abs(error))))
        node_rmse.append(float(np.sqrt(np.mean(error ** 2))))
    return dict(global_mse=mse, global_r2=float(r2_score(yt, yp)),
                global_corr=float(np.corrcoef(yt, yp)[0, 1]) if np.std(yt) > 0 and np.std(yp) > 0 else None,
                global_mae=float(np.mean(np.abs(yp - yt))), global_rmse=float(np.sqrt(mse)),
                node_mae=float(np.mean(node_mae)), node_rmse=float(np.mean(node_rmse)))


def validate(data, recorded, reference=None, field="prediction"):
    if reference is not None:
        for key in IDENTITY:
            np.testing.assert_array_equal(data[key], reference[key], err_msg=f"Observation mismatch: {key}")
    metrics = metrics_from_arrays(data["target"], data[field], data["active"], data["local_index"])
    for key, value in metrics.items():
        expected = recorded[key]
        if value is None or expected is None:
            if value is not None or expected is not None:
                raise ValueError(f"Undefined metric mismatch: {key}")
        else:
            np.testing.assert_allclose(value, expected, rtol=2e-6, atol=2e-7, err_msg=key)
    return metrics


def reference_arrays(graphs, metadata, target):
    values = np.concatenate([g.y[target].numpy() for g in graphs])
    return dict(target=values.reshape(len(values), -1), **metadata)


@torch.inference_mode()
def predict(model, graphs, target, device="cpu", batch_size=64):
    model.eval()
    chunks = []
    for batch in DataLoader(graphs, batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        values = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)[target]
        chunks.append(values.cpu().numpy())
    return np.concatenate(chunks)


def substitute(graphs, predictions):
    """Replace both FE blocks on clones; preserve all labels and bus ordering."""
    total = sum(g.num_nodes for g in graphs)
    for target in TARGETS:
        array = predictions[target + "_fe"]
        if array.shape != (total, 24) or not np.isfinite(array).all():
            raise ValueError(f"Invalid FirstEstimate predictions: {target}")
    blocks, replaced, row = feature_blocks(), [], 0
    for original in graphs:
        graph = original.clone()
        for name, target in (("fppfe", "flexibility_power_fe"), ("lmpfe", "loadability_margin_fe")):
            graph.x[:, blocks[name]] = torch.as_tensor(predictions[target][row:row+graph.num_nodes], dtype=graph.x.dtype)
        row += graph.num_nodes
        replaced.append(graph)
    return replaced


def require_seeds(frame, groups):
    for key, group in frame.groupby(list(groups), dropna=False):
        if sorted(group.seed.tolist()) != list(SEEDS):
            raise ValueError(f"Expected exactly seeds 1, 2, 3 for {key}")


def load_direct(folder=ROOT / "artifacts"):
    experiments, rows = {}, []
    for target in TARGETS:
        directory = Path(folder) / "direct" / target
        manifest = read_json(directory / "manifest.json")
        if manifest["split_files"] != read_split():
            raise ValueError("Direct results use another split")
        reference = load_arrays(directory / "predictions/FirstEstimate.npz")
        if sorted(set(reference["graph_file"])) != read_split()["test"]:
            raise ValueError("Test prediction filenames differ from split")
        predictions, records = {}, {}
        for name in ("FirstEstimate", *MODELS):
            predictions[name], records[name] = {}, {}
            for seed in ([0] if name == "FirstEstimate" else SEEDS):
                tag = name if seed == 0 else f"{name}_seed{seed}"
                record = read_json(directory / f"{tag}.json")
                data = load_arrays(directory / "predictions" / f"{tag}.npz")
                metrics = validate(data, record["metrics"], reference)
                rows.append(dict(target=target, model=name, seed=seed, **metrics))
                predictions[name][seed], records[name][seed] = data["prediction"], record
        experiments[target] = dict(reference=reference, predictions=predictions, records=records)
    require_seeds(pd.DataFrame(rows).query("model != 'FirstEstimate'"), ("target", "model"))
    return experiments, pd.DataFrame(rows)


def load_grid(folder=ROOT / "artifacts"):
    rows = []
    for path in sorted((Path(folder) / "grid").glob("grid_results_*.json")):
        record = read_json(path)
        cfg = record["cfg"]
        for seed, metrics in enumerate(record["metrics_per_run"], 1):
            rows.append(dict(target=cfg["target_key"], model=cfg["model_type"],
                             features=cfg["node_feat_set"], hours=cfg["seq_len"], seed=seed,
                             **metrics[cfg["target_key"]]))
    frame = pd.DataFrame(rows)
    expected = pd.MultiIndex.from_product([TARGETS, MODELS, ("full", "full-nofe", "reduced", "reduced-nofe"), (1, 24)],
                                          names=["target", "model", "features", "hours"])
    if frame.empty:
        raise ValueError("Missing ablation results")
    observed = pd.MultiIndex.from_frame(frame[expected.names].drop_duplicates())
    if len(expected.difference(observed)) or len(observed.difference(expected)):
        raise ValueError("Expected exactly the 32 paper ablation configurations")
    require_seeds(frame, expected.names)
    return frame


def load_cascade(folder=ROOT / "artifacts"):
    experiments, direct = load_direct(folder)
    upstream, cascade = [], []
    for target in TARGETS:
        ref = experiments[target]["reference"]
        upstream_ref = {**ref, "target": ref["prediction"]}
        for name in MODELS:
            directory = Path(folder) / "upstream" / (target + "_fe") / name
            manifest = read_json(directory / "manifest.json")
            if manifest["split_files"] != read_split() or manifest["node_features"] != ["fp", "top", "ap", "rp"]:
                raise ValueError("Upstream models must use the same split and neither FE profile")
            for seed in SEEDS:
                tag = f"{name}_seed{seed}"
                record = read_json(directory / f"seed{seed}.json")
                data = load_arrays(directory / "predictions" / f"seed{seed}_test.npz")
                metrics = validate(data, record["metrics"]["test"], upstream_ref)
                upstream.append(dict(target=target+"_fe", model=name, seed=seed, **metrics))
                directory_cascade = Path(folder) / "cascade"
                record = read_json(directory_cascade / f"{target}_{tag}.json")
                if not record["frozen_downstream"] or not record["original_predictions_verified"]:
                    raise ValueError("Expected verified frozen models")
                data = load_arrays(directory_cascade / "predictions" / f"{target}_{tag}.npz")
                np.testing.assert_allclose(data["computed_fe_prediction"], experiments[target]["predictions"][name][seed], rtol=2e-5, atol=5e-6)
                for route in ("computed_fe", "predicted_fe"):
                    metrics = validate(data, record[route], ref, route+"_prediction")
                    cascade.append(dict(target=target, model=name, seed=seed, inputs=route, **metrics))
    upstream, cascade = pd.DataFrame(upstream), pd.DataFrame(cascade)
    require_seeds(upstream, ("target", "model"))
    require_seeds(cascade, ("target", "model", "inputs"))
    return upstream, cascade


def summary(frame, groups=("target", "model"), metrics=METRICS):
    rows = []
    for key, group in frame.groupby(list(groups), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(groups, key), runs=len(group))
        for metric in metrics:
            row[metric + "_mean"] = float(group[metric].mean())
            row[metric + "_std"] = float(group[metric].std(ddof=0))
        rows.append(row)
    return pd.DataFrame(rows)


def table(frame, groups=("target", "model")):
    data = summary(frame, groups)
    for metric in METRICS:
        data[metric] = [f"{r[metric+'_mean']:.4f}" if r['runs'] == 1 else
                        f"{r[metric+'_mean']:.4f} ± {r[metric+'_std']:.4f}" for _, r in data.iterrows()]
    return data.set_index(list(groups))[list(METRICS)]


def representative(experiment, name):
    if name == "FirstEstimate":
        return experiment["predictions"][name][0], 0
    records = experiment["records"][name]
    ordered = sorted(SEEDS, key=lambda s: (records[s]["best_val"], s))
    seed = ordered[1]
    return experiment["predictions"][name][seed], seed


def compare_paper(direct, upstream, cascade):
    """PDF values are quoted for comparison, never used to replace measured metrics."""
    frames = [direct.assign(inputs="computed_fe"), upstream.assign(inputs="no_fe"),
              cascade.query("inputs == 'predicted_fe'")]
    actual = summary(pd.concat(frames, ignore_index=True), ("target", "model", "inputs"))
    reported = pd.read_csv(ROOT / "artifacts/paper_values.csv")
    result = reported.merge(actual, on=["target", "model", "inputs"], validate="one_to_one")
    result["MSE difference"] = result.global_mse_mean - result.paper_mse
    return result[["table", "target", "model", "inputs", "paper_mse", "global_mse_mean", "MSE difference"]]


def verify_inference(stage="direct", device="cpu", folder=ROOT / "artifacts"):
    """Re-run all 12 checkpoints per stage, and compare complete test arrays."""
    folder = Path(folder)
    features = "full" if stage == "direct" else "full-nofe"
    graphs, metadata = load_dataset("test", features)
    rows = []
    for target in TARGETS:
        key = target if stage == "direct" else target + "_fe"
        for name in MODELS:
            for seed in SEEDS:
                directory = folder / "direct" / target if stage == "direct" else folder / "upstream" / key / name
                tag = f"{name}_seed{seed}" if stage == "direct" else f"seed{seed}"
                model = load_model(directory / "models" / f"{tag}.pt", device)
                prediction = predict(model, graphs, key, device)
                saved = load_arrays(directory / "predictions" / (f"{tag}.npz" if stage == "direct" else f"{tag}_test.npz"))
                ref = reference_arrays(graphs, metadata, key)
                for field in IDENTITY:
                    np.testing.assert_array_equal(saved[field], ref[field])
                np.testing.assert_allclose(prediction, saved["prediction"], rtol=3e-4, atol=2e-5)
                rows.append(dict(target=key, model=name, seed=seed,
                                 max_abs_difference=float(np.max(np.abs(prediction-saved["prediction"])))))
    return pd.DataFrame(rows)
