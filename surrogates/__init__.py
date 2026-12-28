"""Reproduce the MLP/GNN flexibility experiments with saved or newly trained models."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("flexibility_power", "loadability_margin")
MODELS = ("MLPBasic", "GNNOnly")
SEEDS = (1, 2, 3)
