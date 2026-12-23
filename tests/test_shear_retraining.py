"""Check a fresh short training run separately from fixed-weight regression."""

from math import comb
import os
from pathlib import Path

import networkx as nx
import pytest
import torch

from benchmarks import shear_fixture
from benchmarks.check import read
from benchmarks.optima import graphs


def test_ten_episode_training_and_budget_scores():
    model = shear_fixture.train()
    assert sum(after is None for _, _, _, after in model.memory) == 10
    updates = len(model.memory) - model.batch_size + 1
    assert updates > 0
    for module in (model.encoder, model.q_network):
        for parameter in module.parameters():
            assert torch.isfinite(parameter).all()
            assert model.optimizer.state[parameter]["step"].item() == updates

    table = read(
        shear_fixture.FIXTURE.with_name("optima.csv"), ["method", "graph", "budget"]
    )
    report = [
        "### SHEAR GraphSAGE after ten fresh episodes",
        "",
        "Lower ANC is better. The fixed-weight regression uses the recorded column.",
        "",
        "| Graph | Cuts | Fresh ANC | Recorded ANC | Difference |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, graph in graphs():
        order = model.select(graph, 3)
        assert len(order) == len(set(order)) == 3
        residual = graph.copy()
        total = 0
        for budget, edge in enumerate(order, 1):
            residual.remove_edge(*edge)
            total += sum(comb(len(c), 2) for c in nx.connected_components(residual))
            score = model.evaluate_attack_sequence(graph, order[:budget])
            assert score == pytest.approx(total / (budget * comb(len(graph), 2)))
            row = table["SHEARSelector", name, str(budget)]
            assert float(row["optimum"]) - 1e-10 <= score <= 1
            baseline = float(row["measured"])
            report.append(
                f"| {name} | {budget} | {score:.6f} | {baseline:.6f} | {score - baseline:+.6f} |"
            )

    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        with Path(path).open("a") as summary:
            print("\n".join(report), file=summary)
