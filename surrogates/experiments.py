"""Train paper configurations or evaluate a frozen cascade; run with --help."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
import torch_geometric

from . import ROOT, TARGETS, MODELS, SEEDS
from .data import FEATURES, make_loaders, load_dataset, read_split
from .models import build_model, load_model
from .training import fit, set_seed
from .results import (sha256, read_json, write_json, save_arrays, load_arrays, predict,
                      metrics_from_arrays, reference_arrays, substitute, IDENTITY)


def config(name, target, features="full", hours=24, epochs=2500):
    return dict(model_type=name, target_key=target, target="flexibility", node_feat_set=features,
                seq_len=hours, hidden_dim=128, num_gnn_layers=2 if name == "GNNOnly" else None,
                mlp_layers=3 if name == "MLPBasic" else 1, dropout=.3, clamp_spp=True,
                batch_size=64, num_epochs=epochs, lr=1e-3, early_stop_patience=50,
                conv_type="gine", readout_fun="mean", batch_norm=True)


def train_configuration(args, name, target, features, hours, stage):
    cfg = config(name, target, features, hours, args.epochs)
    if stage == "grid":
        tag = f"{name}_{target}_{features}_{cfg['mlp_layers']}_seq{hours}_clampTrue"
        directory = args.output / "grid" / "runs" / tag
    elif stage == "direct":
        directory = args.output / "direct" / target
    else:
        directory = args.output / "upstream" / target / name
    directory.mkdir(parents=True, exist_ok=True)
    provenance = read_json(ROOT / "artifacts/provenance.json")
    common = dict(split_files=read_split(), dataset_sha256=provenance["dataset_sha256"],
                  node_features=list(FEATURES[features]))
    if stage != "grid":
        path = directory / "manifest.json"
        if path.exists() and read_json(path) != common:
            raise ValueError(f"Incompatible experiment: {path}; choose a new --output")
        write_json(path, common)
    loaders = make_loaders(features, hours)
    train, validation, test = loaders
    metadata = {part: load_dataset(part, features, hours)[1] for part in ("val", "test")}
    sample = train.dataset[0]
    records = []
    for seed in args.seeds:
        tag_run = f"{name}_seed{seed}" if stage == "direct" else f"seed{seed}"
        record_path = directory / f"{tag_run}.json"
        checkpoint_path = directory / "models" / f"{tag_run}.pt"
        prediction_dir = directory / "predictions"
        invariant = dict(cfg=cfg, seed=seed, threads=args.threads, device=args.device,
                         python=platform.python_version(), torch=str(torch.__version__),
                         pyg=torch_geometric.__version__, **common,
                         source_sha256={p.name: sha256(p) for p in sorted((ROOT / "surrogates").glob("*.py"))})
        run_manifest = directory / f"{tag_run}_manifest.json"
        if run_manifest.exists() and read_json(run_manifest) != invariant:
            raise ValueError(f"Changed settings or source: {run_manifest}; choose a new --output")
        write_json(run_manifest, invariant)
        if record_path.exists():
            record = read_json(record_path)
            for file, digest in record["artifact_sha256"].items():
                if sha256(directory / file) != digest:
                    raise ValueError(f"Changed completed artifact: {file}")
            print(f"Reusing {stage}/{target}/{name}/seed{seed}", flush=True)
            records.append(record)
            continue
        checkpoint_path.parent.mkdir(exist_ok=True)
        prediction_dir.mkdir(exist_ok=True)
        (directory / "logs").mkdir(exist_ok=True)
        set_seed(seed)
        model = build_model(name, sample.x.shape[1], target, hours, args.device)
        print(f"Training {stage}/{target}/{name}/seed{seed}", flush=True)
        start = time.perf_counter()
        with (directory / "logs" / f"{tag_run}.log").open("w") as log, redirect_stdout(log):
            best = fit(model, loaders, target, seed, args.device, args.epochs)
        if args.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        checkpoint = dict(model_state_dict=model.state_dict(), cfg=cfg, seed=seed,
                          input_dim=sample.x.shape[1], edge_dim=3,
                          best_val=best["val"], best_epoch=best["epoch"])
        temporary = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(checkpoint_path)
        restored = load_model(checkpoint_path, args.device)
        metrics, artifacts = {}, [checkpoint_path]
        for part, loader in (("val", validation), ("test", test)):
            ref = reference_arrays(loader.dataset, metadata[part], target)
            prediction = predict(model, loader.dataset, target, args.device)
            np.testing.assert_allclose(prediction, predict(restored, loader.dataset, target, args.device), rtol=1e-5, atol=3e-6)
            metrics[part] = metrics_from_arrays(ref["target"], prediction, ref["active"], ref["local_index"])
            filename = f"{tag_run}.npz" if stage == "direct" and part == "test" else f"{tag_run}_{part}.npz"
            path = prediction_dir / filename
            save_arrays(path, prediction=prediction, **ref)
            artifacts.append(path)
        record = dict(model=name, target=target, seed=seed, cfg=cfg, best_val=best["val"],
                      best_epoch=best["epoch"], test_loss=best["test"], training_seconds=elapsed,
                      metrics=metrics["test"] if stage == "direct" else metrics,
                      checkpoint_reload_verified=True,
                      artifact_sha256={str(p.relative_to(directory)): sha256(p) for p in artifacts})
        write_json(record_path, record)
        records.append(record)
    if stage == "direct":
        ref = reference_arrays(test.dataset, metadata["test"], target)
        baseline = reference_arrays(test.dataset, metadata["test"], target+"_fe")["target"]
        save_arrays(directory / "predictions/FirstEstimate.npz", prediction=baseline, **ref)
        write_json(directory / "FirstEstimate.json", dict(model="FirstEstimate", target=target,
                   test_graphs=len(test.dataset), metrics=metrics_from_arrays(ref["target"], baseline, ref["active"], ref["local_index"])))
    if stage == "grid" and args.seeds == list(SEEDS):
        write_json(args.output / "grid" / f"grid_results_{tag}.json", dict(
            cfg=cfg, metrics_per_run=[{target: r["metrics"]["test"]} for r in records]))


def evaluate_cascade(source, output, models=MODELS, seeds=SEEDS, device="cpu"):
    """Predict both FE profiles from base+TD, then apply the original frozen heads."""
    source = Path(source)
    output = Path(output) if output is not None else None
    full, metadata = load_dataset("test", "full")
    base, base_metadata = load_dataset("test", "full-nofe")
    for key in ("graph_file", "bus_id", "local_index", "active"):
        np.testing.assert_array_equal(metadata[key], base_metadata[key])
    rows = []
    for name in models:
        for seed in seeds:
            estimates = {}
            for target in TARGETS:
                key = target + "_fe"
                directory = source / "upstream" / key / name
                model = load_model(directory / "models" / f"seed{seed}.pt", device)
                estimates[key] = predict(model, base, key, device)
                saved = load_arrays(directory / "predictions" / f"seed{seed}_test.npz")
                ref = reference_arrays(base, base_metadata, key)
                for field in IDENTITY:
                    np.testing.assert_array_equal(saved[field], ref[field])
                np.testing.assert_allclose(estimates[key], saved["prediction"], rtol=3e-4, atol=2e-5)
            replaced = substitute(full, estimates)
            for target in TARGETS:
                tag = f"{name}_seed{seed}"
                directory = source / "direct" / target
                checkpoint = directory / "models" / f"{tag}.pt"
                model = load_model(checkpoint, device)
                computed = predict(model, full, target, device)
                learned = predict(model, replaced, target, device)
                saved = load_arrays(directory / "predictions" / f"{tag}.npz")
                ref = reference_arrays(full, metadata, target)
                for field in IDENTITY:
                    np.testing.assert_array_equal(saved[field], ref[field])
                np.testing.assert_allclose(computed, saved["prediction"], rtol=3e-4, atol=2e-5)
                reference_file = source / "cascade/predictions" / f"{target}_{tag}.npz"
                difference = None
                if reference_file.exists():
                    expected = load_arrays(reference_file)["predicted_fe_prediction"]
                    np.testing.assert_allclose(learned, expected, rtol=5e-4, atol=5e-5)
                    difference = float(np.max(np.abs(learned - expected)))
                record = dict(model=name, target=target, seed=seed, frozen_downstream=True,
                              original_predictions_verified=True, downstream_sha256=sha256(checkpoint),
                              computed_fe=metrics_from_arrays(ref["target"], computed, ref["active"], ref["local_index"]),
                              predicted_fe=metrics_from_arrays(ref["target"], learned, ref["active"], ref["local_index"]))
                if output is not None:
                    destination = output / "cascade"
                    save_arrays(destination / "predictions" / f"{target}_{tag}.npz", **ref,
                                computed_fe_prediction=computed, predicted_fe_prediction=learned)
                    write_json(destination / f"{target}_{tag}.json", record)
                rows.append(dict(target=target, model=name, seed=seed,
                                 max_abs_difference=difference, **record["predicted_fe"]))
    import pandas as pd
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("direct", "upstream", "grid", "cascade", "all"))
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--source", type=Path, help="Frozen cascade checkpoints; default: --output")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=2500)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1 or len(args.seeds) != len(set(args.seeds)) or len(args.models) != len(set(args.models)):
        parser.error("Use positive epochs/threads and unique seeds/models")
    args.seeds = sorted(args.seeds)
    args.output = args.output.resolve()
    if args.output == ROOT / "artifacts" or ROOT / "artifacts" in args.output.parents:
        parser.error("Choose an output outside the supplied artifacts")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; use --device cpu")
    torch.set_num_threads(args.threads)
    if args.experiment in ("direct", "all"):
        for target in TARGETS:
            for name in args.models:
                train_configuration(args, name, target, "full", 24, "direct")
    if args.experiment in ("upstream", "all"):
        for target in TARGETS:
            for name in args.models:
                train_configuration(args, name, target+"_fe", "full-nofe", 24, "upstream")
    if args.experiment in ("grid", "all"):
        for target in TARGETS:
            for features in FEATURES:
                for hours in (1, 24):
                    for name in args.models:
                        train_configuration(args, name, target, features, hours, "grid")
    if args.experiment in ("cascade", "all"):
        source = args.source or args.output
        print(evaluate_cascade(source, args.output, args.models, args.seeds, args.device).to_string(index=False))


if __name__ == "__main__":
    main()
