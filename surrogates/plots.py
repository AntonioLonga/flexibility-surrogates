"""Small plotting functions shared by the four notebooks."""

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

from . import TARGETS, MODELS
from .results import representative, summary

LABELS = {"FirstEstimate": "Physical FirstEstimate", "MLPBasic": "Hybrid MLP", "GNNOnly": "Hybrid GNN"}
TARGET_LABELS = {"flexibility_power": "Flexibility power", "loadability_margin": "Loadability margin"}
FEATURE_LABELS = {"reduced-nofe": "Base", "full-nofe": "Base + TD", "reduced": "Base + FE", "full": "Base + TD + FE"}
COLORS = {"FirstEstimate": "#2E8B57", "MLPBasic": "#D48225", "GNNOnly": "#007AA8"}


def accuracy(experiments, graph_file=None, bus_id=None, percentile=.9):
    """Representative seeds use median validation loss; profiles use reference peaks."""
    if (graph_file is None) != (bus_id is None) or not 0 <= percentile <= 1:
        raise ValueError("Supply both graph_file and bus_id, or a percentile in [0, 1]")
    fig, axes = plt.subplots(2, 4, figsize=(15, 6), width_ratios=[1, 1, 1, 1.8], layout="constrained")
    selections, artists = [], []
    for row, target in enumerate(TARGETS):
        exp = experiments[target]
        ref, selected = exp["reference"], {name: representative(exp, name) for name in LABELS}
        active = ref["active"].astype(bool)
        truth = ref["target"][active].ravel()
        low = min(0., float(truth.min()), *(float(v[0][active].min()) for v in selected.values()))
        high = max(float(truth.max()), *(float(v[0][active].max()) for v in selected.values()))
        pad = max(high-low, 1e-6) * .04
        limits = (low-pad, high+pad)
        for col, (name, (prediction, seed)) in enumerate(selected.items()):
            ax = axes[row, col]
            artists.append(ax.hexbin(truth, prediction[active].ravel(), gridsize=40,
                                     extent=(*limits, *limits), mincnt=1, cmap="viridis", norm=LogNorm(vmin=1)))
            ax.plot(limits, limits, "--", color="gray", lw=.8)
            ax.set(xlim=limits, ylim=limits, aspect="equal", title=LABELS[name], xlabel="LinearDistflow ([unit])")
            if col == 0:
                ax.set_ylabel(f"{TARGET_LABELS[target]}\nPrediction ([unit])")
        if graph_file is None:
            eligible = np.flatnonzero(active & (ref["target"].max(axis=1) > 1e-4))
            ordered = eligible[np.argsort(ref["target"][eligible].max(axis=1), kind="stable")]
            index = int(ordered[int(percentile*(len(ordered)-1))])
        else:
            found = np.flatnonzero((ref["graph_file"] == graph_file) & (ref["bus_id"] == bus_id) & active)
            if len(found) != 1:
                raise ValueError(f"Expected one active test bus: {graph_file}/{bus_id}")
            index = int(found[0])
        ax = axes[row, 3]
        for name, (prediction, seed) in selected.items():
            ax.plot(range(1, 25), prediction[index], color=COLORS[name],
                    linestyle="--" if name == "FirstEstimate" else "-", label=LABELS[name])
        ax.plot(range(1, 25), ref["target"][index], "ko-", markersize=3, markerfacecolor="white", label="LinearDistflow")
        ax.set(title=TARGET_LABELS[target], xlabel="Hour", ylabel="[unit]", xlim=(1, 24), xticks=[1, 6, 12, 18, 24])
        ax.grid(axis="y", alpha=.2)
        selections.append(dict(target=target, graph_file=ref["graph_file"][index], bus_id=ref["bus_id"][index],
                               **{name+"_seed": seed for name, (_, seed) in selected.items()}))
    maximum = max(2., *(float(a.get_array().max()) for a in artists))
    for artist in artists:
        artist.set_clim(1, maximum)
    fig.colorbar(artists[0], ax=list(axes[:, :3].ravel()), shrink=.8, label="Active bus-hour observations per bin")
    axes[0, 3].legend(fontsize=8, frameon=False)
    return fig, pd.DataFrame(selections)


def ablation(runs):
    means = summary(runs, ("target", "model", "features", "hours"))
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharey="row", layout="constrained")
    for row, target in enumerate(TARGETS):
        for col, model in enumerate(MODELS):
            ax = axes[row, col]
            for hours, shift, marker in [(1, -.06, "o"), (24, .06, "s")]:
                values = means[(means.target == target) & (means.model == model) & (means.hours == hours)]
                values = values.set_index("features").reindex(FEATURE_LABELS)
                ax.errorbar(np.arange(4)+shift, values.global_mse_mean, yerr=values.global_mse_std,
                            fmt=marker+"-", capsize=3, label=f"{hours} hour(s)")
            ax.set_xticks(np.arange(4), FEATURE_LABELS.values(), rotation=15, ha="right")
            ax.set(title=f"{TARGET_LABELS[target]} · {model.replace('Basic', '').replace('Only', '')}", ylabel="Test MSE")
            ax.grid(axis="y", alpha=.2)
            ax.legend()
    return fig


def substitution(runs):
    means = summary(runs, ("target", "model", "inputs"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for ax, target in zip(axes, TARGETS):
        for model in MODELS:
            values = means[(means.target == target) & (means.model == model)].set_index("inputs")
            values = values.reindex(["computed_fe", "predicted_fe"])
            ax.errorbar([0, 1], values.global_mse_mean, yerr=values.global_mse_std,
                        fmt="o-", capsize=4, color=COLORS[model], label=model.replace("Basic", "").replace("Only", ""))
        ax.set_xticks([0, 1], ["Physical FE", "Learned FE"])
        ax.set(title=TARGET_LABELS[target], ylabel="Test MSE", xlim=(-.2, 1.2))
        ax.grid(axis="y", alpha=.2)
        ax.legend()
    return fig


def time_accuracy(costs, runs):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    colors = {"Physical FirstEstimate": "#777777", "Hybrid MLP": COLORS["MLPBasic"],
              "Hybrid GNN": COLORS["GNNOnly"], "MLP cascade": "#8C5AA8", "GNN cascade": "#009E73"}
    for ax, target in zip(axes, TARGETS):
        frame = runs[runs.target == target].merge(costs, on="method", validate="many_to_one")
        for i, r in enumerate(frame.itertuples()):
            ax.errorbar(r.total_ms, r.global_mse_mean, yerr=r.global_mse_std, fmt="o", capsize=3,
                        color=colors[r.method])
            # Hybrid times are nearly equal; label them above/below their points.
            offset = (8, -18) if r.method in ("Hybrid GNN", "GNN cascade") else (8, 9)
            ax.annotate(r.method, (r.total_ms, r.global_mse_mean), xytext=offset, textcoords="offset points", fontsize=9)
        full = float(costs.set_index("method").loc["LinearDistflow", "total_ms"])
        ax.axvline(full, color="gray", linestyle=":", label=f"LinearDistflow: {full/1000:.2f} s")
        ax.set(xscale="log", xlim=(.8, full*2), ylim=(0, float((frame.global_mse_mean+frame.global_mse_std).max())*1.3),
               xlabel="Mean time [ms/network]", ylabel="Test MSE", title=TARGET_LABELS[target])
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    return fig
