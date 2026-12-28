"""Saved timing tables and an optional sequential neural inference benchmark."""

import argparse
import json
from pathlib import Path
import platform
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, Data

from . import ROOT, TARGETS, MODELS, SEEDS
from .data import load_dataset, feature_blocks, featurize, read_split
from .models import load_model
from .results import read_json, load_arrays, write_json, load_direct, load_cascade, summary, sha256


def timing_tables(folder=ROOT / "artifacts"):
    folder = Path(folder)
    directory = folder / "timings"
    neural = pd.read_csv(directory / "neural.csv")
    preprocessing = pd.read_csv(directory / "preprocessing.csv")
    physical = pd.read_csv(directory / "physical.csv")
    if len(physical) != 836 or physical.duplicated(["file", "mode"]).any() or not physical.status.eq("optimal").all():
        raise ValueError("Expected both optimal physical runs on all 418 graphs")
    for mode in ("first_estimate", "full"):
        if set(physical.loc[physical["mode"] == mode, "file"]) != set(read_split()["test"]):
            raise ValueError("Physical test graphs differ")
    neural["ms_per_graph"] = neural.total_s / neural.n_graphs * 1000
    inference = neural.groupby(["experiment", "model", "device", "batch_size"]).ms_per_graph.mean()
    prep = preprocessing.groupby("feature_set").total_s.mean() * 1000
    physical_ms = physical.groupby("mode").function_wall_s.mean() * 1000
    rows = [dict(method="LinearDistflow", physical_ms=physical_ms["full"], preprocessing_ms=0., inference_ms=0.),
            dict(method="Physical FirstEstimate", physical_ms=physical_ms["first_estimate"], preprocessing_ms=0., inference_ms=0.)]
    for name in MODELS:
        short = name.replace("Basic", "").replace("Only", "")
        for route in ("direct_joint", "pipeline"):
            cascade = route == "pipeline"
            rows.append(dict(method=f"{short} cascade" if cascade else f"Hybrid {short}",
                             physical_ms=0. if cascade else physical_ms["first_estimate"],
                             preprocessing_ms=prep["full-nofe" if cascade else "full"],
                             inference_ms=inference.loc[route, name, "cpu", 1]))
    costs = pd.DataFrame(rows)
    costs["total_ms"] = costs[["physical_ms", "preprocessing_ms", "inference_ms"]].sum(axis=1)
    costs["ratio_vs_full"] = physical_ms["full"] / costs.total_ms
    costs["sum_of_stages"] = costs.method.str.startswith("Hybrid") | costs.method.str.endswith("cascade")
    _, direct = load_direct(folder)
    _, cascade = load_cascade(folder)
    baseline = direct.query("model == 'FirstEstimate'").copy()
    baseline["method"] = "Physical FirstEstimate"
    neural_accuracy = cascade.copy()
    neural_accuracy["method"] = [
        ("Hybrid " + n.replace("Basic", "").replace("Only", "")) if route == "computed_fe" else
        (n.replace("Basic", "").replace("Only", "") + " cascade") for n, route in zip(cascade.model, cascade.inputs)]
    accuracy = summary(pd.concat([baseline, neural_accuracy]), ("target", "method"))
    return costs, accuracy, inference, read_json(directory / "metadata.json")


def make_predictor(source, name, seed, route, device):
    direct = {t: load_model(source / "direct" / t / "models" / f"{name}_seed{seed}.pt", device) for t in TARGETS}
    blocks = feature_blocks()
    index = torch.tensor([i for f in ("fp", "top", "ap", "rp") for i in range(blocks[f].start, blocks[f].stop)], device=device)
    upstream = {t: load_model(source / "upstream" / (t+"_fe") / name / "models" / f"seed{seed}.pt", device)
                for t in TARGETS} if route == "pipeline" else {}

    def predict(batch):
        x = batch.x
        if upstream:
            inputs = x.index_select(1, index)
            estimates = {t: model(inputs, batch.edge_index, batch.edge_attr, batch.batch)[t+"_fe"]
                         for t, model in upstream.items()}
            x = x.clone()
            x[:, blocks["fppfe"]] = estimates["flexibility_power"]
            x[:, blocks["lmpfe"]] = estimates["loadability_margin"]
        return {t: model(x, batch.edge_index, batch.edge_attr, batch.batch)[t] for t, model in direct.items()}
    return predict


@torch.inference_mode()
def benchmark(output, device="cpu", repeats=5, batch_sizes=(1, 64), source=ROOT / "artifacts"):
    """Measure resident models sequentially, excluding model loading and CSV writes."""
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new timing output: {output}")
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()
    graphs, _ = load_dataset()
    graphs = [Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr) for g in graphs]
    blocks = feature_blocks()
    pipeline = [g.clone() for g in graphs]
    for g in pipeline:
        g.x[:, blocks["fppfe"]] = 0
        g.x[:, blocks["lmpfe"]] = 0
    prep_rows = []
    # ZIP read/decompression is included here; differs from original loose-file IO.
    with ZipFile(ROOT / "data/networks.zip") as archive:
        for features in ("full", "full-nofe"):
            for repeat in range(repeats):
                for name in read_split()["test"]:
                    start = time.perf_counter()
                    raw = json.loads(archive.read(name))
                    featurize(raw, features)
                    prep_rows.append(dict(graph_file=name, feature_set=features, repeat=repeat, total_s=time.perf_counter()-start))
    pd.DataFrame(prep_rows).to_csv(output / "preprocessing.csv", index=False)
    rows = []
    for name in MODELS:
        for seed in SEEDS:
            for route in ("direct_joint", "pipeline"):
                print(f"Timing {route}/{name}/seed{seed} on {device}", flush=True)
                predict = make_predictor(source, name, seed, route, device)
                dataset = pipeline if route == "pipeline" else graphs
                actual = {t: [] for t in TARGETS}
                for start in range(0, len(dataset), 64):
                    values = predict(Batch.from_data_list(dataset[start:start+64]).to(device))
                    for t in TARGETS:
                        actual[t].append(values[t].cpu().numpy())
                for t in TARGETS:
                    tag = f"{name}_seed{seed}"
                    path = source / "cascade/predictions" / f"{t}_{tag}.npz" if route == "pipeline" else source / "direct" / t / "predictions" / f"{tag}.npz"
                    field = "predicted_fe_prediction" if route == "pipeline" else "prediction"
                    np.testing.assert_allclose(np.concatenate(actual[t]), load_arrays(path)[field], rtol=5e-4, atol=5e-5)
                for size in batch_sizes:
                    warmup = Batch.from_data_list(dataset[:size]).to(device)
                    for _ in range(5):
                        predict(warmup)
                    sync()
                    for repeat in range(repeats):
                        sync()
                        start = time.perf_counter()
                        for first in range(0, len(dataset), size):
                            batch = Batch.from_data_list(dataset[first:first+size]).to(device)
                            sync()
                            values = predict(batch)
                            sync()
                            values = {t: v.cpu() for t, v in values.items()}
                            sync()
                            del batch, values
                        rows.append(dict(experiment=route, model=name, seed=seed, device=device,
                                         batch_size=size, repeat=repeat, n_graphs=len(dataset), total_s=time.perf_counter()-start))
                pd.DataFrame(rows).to_csv(output / "neural.csv", index=False)
    write_json(output / "metadata.json", dict(status="complete", python=platform.python_version(),
               torch=str(torch.__version__), device=device, repeats=repeats, threads=1,
               test_graphs=read_split()["test"], source=str(source.resolve()),
               checkpoint_sha256={str(p.relative_to(source)): sha256(p) for p in sorted(source.rglob("*.pt"))},
               method="Sequential; batch collation/transfers/forward/output included; model loading excluded. Both targets per request. ZIP preprocessing measured separately. No physical costs added."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 64])
    args = parser.parse_args()
    if min(args.repeats, *args.batch_sizes) < 1:
        parser.error("Use positive repeat and batch counts")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    benchmark(args.output, args.device, args.repeats, args.batch_sizes, args.source)


if __name__ == "__main__":
    main()
