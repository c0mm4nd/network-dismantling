"""Reject a worse budget curve even when the selector already misses an optimum."""

import os
from pathlib import Path
import pytest

from benchmarks.check import read
from benchmarks.optima import measurements


def test_small_budget_curves():
    table = read(
        Path(__file__).parents[1] / "benchmarks/results/optima.csv",
        ["method", "graph", "budget"],
    )
    assert len(table) == 27
    replay = os.getenv("ND_RETRAIN_SHEAR") != "1"
    for method, graph, budget, measured, optimum in measurements(replay_shear=replay):
        row = table.pop((method, graph, str(budget)))
        assert optimum == pytest.approx(float(row["optimum"]), abs=1e-10)
        assert optimum - 1e-10 <= measured <= float(row["measured"]) + 1e-10, row
    assert not table
