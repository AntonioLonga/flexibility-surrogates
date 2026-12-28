"""Original JSON profiles → daily or hourly PyG graphs. No feature scaling."""

import hashlib
import json
from functools import lru_cache
from zipfile import ZipFile

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from . import ROOT, TARGETS

FEATURES = {
    "full": ("fp", "top", "lmpfe", "fppfe", "ap", "rp"),
    "full-nofe": ("fp", "top", "ap", "rp"),
    "reduced": ("fp", "lmpfe", "fppfe", "ap", "rp"),
    "reduced-nofe": ("fp", "ap", "rp"),
}
WIDTHS = {"fp": 1, "top": 5, "lmpfe": 24, "fppfe": 24, "ap": 24, "rp": 24}
FIELDS = dict(zip(TARGETS, ("flexibilityPowerProfile", "loadabilityMarginProfile")))


def read_split():
    split = json.loads((ROOT / "data/split.json").read_text())
    names = sum(split.values(), [])
    if set(split) != {"train", "val", "test"} or len(names) != len(set(names)):
        raise ValueError("Expected disjoint train/val/test graph names")
    return split


@lru_cache(maxsize=1)
def read_networks():
    """Keep original JSON bytes in a portable ZIP; verify the training dataset hash."""
    with ZipFile(ROOT / "data/networks.zip") as archive:
        names = sorted(archive.namelist())
        if names != sorted(sum(read_split().values(), [])):
            raise ValueError("Dataset files differ from the recorded split")
        digest, networks = hashlib.sha256(), {}
        for name in names:
            raw = archive.read(name)
            digest.update(name.encode())
            digest.update(raw)
            networks[name] = json.loads(raw)
    provenance = json.loads((ROOT / "artifacts/provenance.json").read_text())
    if digest.hexdigest() != provenance["dataset_sha256"]:
        raise ValueError("Dataset differs from the saved experiments")
    return networks


def feature_blocks(feature_set="full", hours=24):
    if hours not in (1, 24):
        raise ValueError("hours must be 1 or 24")
    blocks, offset = {}, 0
    for name in FEATURES[feature_set]:
        width = WIDTHS[name] if name in ("fp", "top") else hours
        blocks[name] = slice(offset, offset + width)
        offset += width
    return blocks


def featurize(raw, feature_set="full", hours=24):
    """Match NetworkX insertion order and the original feature-major layout."""
    feature_blocks(feature_set, hours)  # Validate settings before building tensors.
    buses = raw["bus"]
    ids = [bus["id"] for bus in buses]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected unique, nonempty bus IDs")
    graph = nx.Graph()
    graph.add_nodes_from(ids)
    for line in raw["line"]:
        graph.add_edge(line["busFrom"], line["busTo"], **{
            k: v for k, v in line.items() if k not in ("id", "busFrom", "busTo")})
    if set(graph) != set(ids):
        raise ValueError("Line references an unknown bus")
    depth = dict(nx.shortest_path_length(graph, source=ids[0]))
    max_depth = max(depth.values())
    centrality = nx.betweenness_centrality(graph, normalized=True) if "top" in FEATURES[feature_set] else {}
    active = np.array([bool(b["flexibilityPresent"]) for b in buses])
    profiles = {}
    for target, field in FIELDS.items():
        for suffix in ("", "_fe"):
            key = field + ("FirstEstimate" if suffix else "")
            values = [b.get(key, [0.] * 24) if a else [0.] * 24 for b, a in zip(buses, active)]
            profiles[target + suffix] = np.asarray(values, dtype=np.float32)
    mapping = {
        "fp": active.astype(np.float32)[:, None],
        "ap": np.abs(np.asarray([b["activePower"] for b in buses])),
        "rp": np.abs(np.asarray([b["reactivePower"] for b in buses])),
        "lmpfe": profiles["loadability_margin_fe"],
        "fppfe": profiles["flexibility_power_fe"],
    }
    if "top" in FEATURES[feature_set]:
        mapping["top"] = np.array([
            [graph.degree[n], float(n == ids[0]), float(graph.degree[n] == 1 and n != ids[0]),
             depth.get(n, 0) / max_depth if max_depth else 0., centrality[n]] for n in ids])
    positions = {name: i for i, name in enumerate(ids)}
    edges, attrs = [], []
    for u, v, values in graph.edges(data=True):
        edges.extend([(positions[u], positions[v]), (positions[v], positions[u])])
        attrs.extend([[values.get(k, 0.) for k in ("r", "x", "maxLoading")]] * 2)
    common = dict(edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
                  edge_attr=torch.tensor(attrs, dtype=torch.float32).reshape(-1, 3),
                  non_zero_mask=torch.from_numpy(active))
    samples = []
    for hour in (range(24) if hours == 1 else [None]):
        parts = [mapping[f] if f in ("fp", "top") or hour is None else mapping[f][:, hour:hour+1]
                 for f in FEATURES[feature_set]]
        x = torch.from_numpy(np.concatenate(parts, axis=1).astype(np.float32))
        y = {k: torch.from_numpy(v if hour is None else v[:, hour]) for k, v in profiles.items()}
        samples.append(Data(x=x, y=y, **common))
    return samples


def load_dataset(part="test", feature_set="full", hours=24):
    networks = read_networks()
    names = read_split()[part]
    graphs, files, bus_ids, indices = [], [], [], []
    for name in names:
        raw = networks[name]
        for sample in featurize(raw, feature_set, hours):
            graphs.append(sample)
            files.extend([name] * len(raw["bus"]))
            bus_ids.extend(str(b["id"]) for b in raw["bus"])
            indices.extend(range(len(raw["bus"])))
    metadata = dict(graph_file=np.asarray(files), bus_id=np.asarray(bus_ids),
                    local_index=np.asarray(indices),
                    active=np.concatenate([g.non_zero_mask.numpy() for g in graphs]))
    return graphs, metadata


def make_loaders(feature_set="full", hours=24):
    """Global training RNG intentionally matches the original training protocol."""
    return tuple(DataLoader(load_dataset(part, feature_set, hours)[0], batch_size=64,
                            shuffle=part == "train", num_workers=0, pin_memory=True)
                 for part in ("train", "val", "test"))
