"""Scientific contracts: observations, model behavior and supplied artifacts."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surrogates import ROOT
from surrogates.data import read_networks, read_split, featurize, feature_blocks
from surrogates.models import build_model
from surrogates.results import (metrics_from_arrays, validate, substitute, load_direct,
                                load_grid, load_cascade, read_json, sha256)
from surrogates.training import fit
from surrogates.benchmark import timing_tables


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.networks = read_networks()

    def test_supplied_files_match_recorded_hashes(self):
        provenance = read_json(ROOT / "artifacts/provenance.json")
        for name, record in provenance["source_files"].items():
            self.assertEqual(sha256(ROOT / name), record["sha256"], name)
        for name, digest in provenance["bundled_sha256"].items():
            self.assertEqual(sha256(ROOT / name), digest, name)

    def test_graph_split_hourly_features_and_fe_exclusion(self):
        split = read_split()
        self.assertEqual([len(split[k]) for k in ("train", "val", "test")], [1945, 417, 418])
        self.assertEqual(len(set(sum(split.values(), []))), 2780)
        raw = self.networks[split["test"][10]]
        daily = featurize(raw)[0]
        hourly = featurize(raw, hours=1)
        blocks = feature_blocks()
        base = featurize(raw, "full-nofe")[0]
        torch.testing.assert_close(base.x, torch.cat([daily.x[:, :6], daily.x[:, 54:]], dim=1))
        self.assertEqual(len(hourly), 24)
        for h, graph in enumerate(hourly):
            for name, sl in feature_blocks(hours=1).items():
                expected = daily.x[:, blocks[name]]
                if name not in ("fp", "top"):
                    expected = expected[:, h:h+1]
                torch.testing.assert_close(graph.x[:, sl], expected)
            torch.testing.assert_close(graph.y["flexibility_power"], daily.y["flexibility_power"][:, h])

    def test_metrics_ignore_inactive_and_reject_broadcast_and_reordered_buses(self):
        truth = np.array([[1., 3.], [0., 0.], [5., 7.], [2., 2.]])
        pred = np.array([[2., 1.], [99., 99.], [4., 9.], [2., 2.]])
        data = dict(target=truth, prediction=pred, active=np.array([True, False, True, True]),
                    local_index=np.array([0, 1, 0, 1]), graph_file=np.array(["a", "a", "b", "b"]),
                    bus_id=np.array(["1", "2", "3", "4"]))
        metrics = metrics_from_arrays(truth, pred, data["active"], data["local_index"])
        self.assertAlmostEqual(metrics["global_mse"], 10 / 6)
        self.assertAlmostEqual(metrics["node_mae"], .75)
        with self.assertRaises(ValueError):
            metrics_from_arrays(truth, pred[:, :1], data["active"], data["local_index"])
        with self.assertRaises(AssertionError):
            validate(data, metrics, {**data, "bus_id": data["bus_id"][::-1]})

    def test_graph_batching_permutation_and_inactive_mask(self):
        graph = featurize(next(r for r in self.networks.values() if any(b["flexibilityPresent"] for b in r["bus"])))[0]
        for name in ("MLPBasic", "GNNOnly"):
            model = build_model(name, 102, "flexibility_power").eval()
            with torch.no_grad():
                pred = model(graph.x, graph.edge_index, graph.edge_attr)["flexibility_power"]
                batch = Batch.from_data_list([graph, graph.clone()])
                batched = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)["flexibility_power"]
                torch.testing.assert_close(batched[:graph.num_nodes], pred)
                torch.testing.assert_close(batched[graph.num_nodes:], pred)
                permutation = torch.arange(graph.num_nodes - 1, -1, -1)
                inverse = torch.argsort(permutation)
                reordered = model(graph.x[permutation], inverse[graph.edge_index], graph.edge_attr)["flexibility_power"]
                torch.testing.assert_close(reordered, pred[permutation])
                self.assertTrue((pred >= 0).all())
                self.assertTrue((pred[~graph.non_zero_mask] == 0).all())

    def test_substitution_is_complete_and_preserves_inputs_and_targets(self):
        graph = featurize(next(iter(self.networks.values())))[0]
        before = graph.clone()
        values = {"flexibility_power_fe": np.full((graph.num_nodes, 24), 2.),
                  "loadability_margin_fe": np.full((graph.num_nodes, 24), 3.)}
        replaced = substitute([graph], values)[0]
        torch.testing.assert_close(graph.x, before.x)
        torch.testing.assert_close(replaced.x[:, :6], before.x[:, :6])
        torch.testing.assert_close(replaced.x[:, 54:], before.x[:, 54:])
        torch.testing.assert_close(replaced.y["flexibility_power"], before.y["flexibility_power"])
        self.assertTrue((replaced.x[:, 6:30] == 3.).all())
        self.assertTrue((replaced.x[:, 30:54] == 2.).all())
        values["flexibility_power_fe"] = np.zeros((graph.num_nodes+1, 24))
        with self.assertRaises(ValueError):
            substitute([graph], values)

    def test_validation_selects_restarts_even_if_test_prefers_another(self):
        model = torch.nn.Linear(1, 1)
        # Restart 1 wins on validation; restart 3 would win on test.
        losses = iter([.5, .1, 9., .4, .2, 2., .3, .3, 1.])
        with patch("surrogates.training.run_epoch", side_effect=lambda *a, **kw: next(losses)), \
             patch("surrogates.training.collapsed", return_value=False):
            result = fit(model, ([], [], []), "unused", 1, epochs=1)
        self.assertEqual(result, dict(val=.1, test=9., epoch=1))

    def test_complete_saved_results_and_runtime_shared_cost(self):
        experiments, direct = load_direct()
        self.assertEqual(len(direct), 14)
        self.assertEqual(int(experiments["flexibility_power"]["reference"]["active"].sum()), 581)
        self.assertEqual(len(load_grid()), 96)
        upstream, cascade = load_cascade()
        self.assertEqual((len(upstream), len(cascade)), (12, 24))
        costs, _, _, _ = timing_tables()
        costs = costs.set_index("method")
        for method in ("Hybrid MLP", "Hybrid GNN"):
            self.assertAlmostEqual(costs.loc[method, "physical_ms"], costs.loc["Physical FirstEstimate", "total_ms"])
        self.assertEqual(costs.loc["GNN cascade", "physical_ms"], 0.)
        self.assertAlmostEqual(costs.loc["LinearDistflow", "total_ms"], 22783.018469672346)


if __name__ == "__main__":
    unittest.main()
