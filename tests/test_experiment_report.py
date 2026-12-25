import csv
import json
import random
from statistics import stdev

import networkx as nx
import numpy as np
import pytest

from network_dismantling import NetworkDismantler, registry, EvaluationMetric
from network_dismantling.experiments import compare


def degree(seed):
    return NetworkDismantler(registry.create("Degree"))


def test_experiment_matrix_uses_fresh_models_and_independent_budgets():
    calls = []

    class BudgetDependent:
        element_kind = "node"

        def select(self, G, budget):
            calls.append((len(G), budget))
            return [1] if budget == 1 else [0, 2]

    seeds = []

    def factory(seed):
        seeds.append(seed)
        return NetworkDismantler(BudgetDependent())

    graphs = {"a": nx.path_graph(4), "b": nx.cycle_graph(5)}
    report = compare(
        graphs,
        {"dependent": factory, "degree": degree},
        budgets=iter([1, 2]),
        seeds=iter([4, 7]),
        metrics=iter(["nodes", "edges", "lcc"]),
        curve_metrics=iter(["components"]),
        sample_every=2,
    )
    assert len(report.trials) == 16
    assert seeds == [4, 7] * 4
    assert calls == [(n, b) for n in (4, 5) for b in (1, 2) for _ in range(2)]
    assert report.trials[0].removed == (1,) and report.trials[2].removed == (0, 2)
    assert report.trials[2].curve.steps == (0, 2)
    assert all("components" in trial.curve.metrics for trial in report.trials)
    assert all(
        trial.metrics["nodes"] == len(graphs[trial.graph]) - trial.budget
        for trial in report.trials
    )
    assert all(t.setup_seconds >= 0 and t.run_seconds >= 0 for t in report.trials)
    assert len(graphs["a"]) == 4 and len(graphs["b"]) == 5
    assert (
        len([row for row in report.summary() if row["measure"] == "metric.nodes"]) == 8
    )


def test_unreached_targets_and_statistics():
    class Chosen:
        element_kind = "node"

        def __init__(self, node):
            self.node = node

        def select(self, graph, budget):
            return [self.node]

    graph = nx.path_graph(5)
    nx.set_node_attributes(graph, 2, "cost")
    report = compare(
        {"g": graph},
        {"choice": lambda seed: NetworkDismantler(Chosen(seed))},
        budgets=[3],
        seeds=[0, 1, 2],
        target_fraction=0.5,
        cost_attr="cost",
    )
    rows = report.records()
    assert [r["target_count"] for r in rows] == [None, None, 1]
    assert [r["target_cost"] for r in rows] == [None, None, 2]
    assert [r["change.lcc"] for r in rows] == [-0.2, -0.4, -0.6]
    assert all(
        r["cuts"] == 1 and r["budget"] == 3 and r["initial.lcc"] == 5 for r in rows
    )
    stats = {row["measure"]: row for row in report.summary()}
    assert stats["target_reached"]["mean"] == pytest.approx(1 / 3)
    assert stats["target_count"]["observed"] == 1
    assert stats["target_count"]["stdev"] is None
    assert stats["metric.lcc"]["stdev"] == stdev([4, 3, 2])
    assert stats["metric.lcc"]["median"] == 3


def test_repeated_seeded_methods_and_early_stopping():
    methods = {
        "a": lambda seed: NetworkDismantler(
            registry.create("AcquaintanceImmunization", seed=seed)
        )
    }
    graph = nx.path_graph(9)
    state = random.getstate()

    def run():
        return compare({"p": graph}, methods, budgets=[3], seeds=[1, 2, 3])

    a, b = run(), run()
    assert random.getstate() == state
    assert [t.removed for t in a.trials] == [t.removed for t in b.trials]
    assert len({t.removed for t in a.trials}) > 1
    assert not a.curve_records()
    with pytest.raises(ValueError, match="No curves"):
        a.write_csv("unused", table="curves")


def test_export_with_mixed_graph_types_and_tuple_labels(tmp_path):
    graphs = {
        "路径,α": nx.path_graph([(0, 1), (1, 2), (2, 3)]),
        "directed": nx.DiGraph([(0, 1), (1, 2)]),
    }
    report = compare(
        graphs, {"degree": degree}, budgets=[0], seeds=[np.int64(2)], target_fraction=0
    )
    report.write_json(tmp_path / "data.json")
    data = json.loads((tmp_path / "data.json").read_text())
    assert data["trials"] == report.records()
    assert data["summary"] == report.summary()
    assert data["curves"] == report.curve_records()
    for table, rows in data.items():
        path = tmp_path / f"{table}.csv"
        report.write_csv(path, table=table)
        with path.open() as f:
            csv_rows = list(csv.DictReader(f))
        assert len(csv_rows) == len(rows)
        assert csv_rows[0]["graph"] == "路径,α"
        if table == "trials":
            assert csv_rows[0]["metric.gscc"] == ""
            assert csv_rows[1]["metric.lcc"] == ""
    assert all(
        r["observed"] == 0 and r["mean"] is None
        for r in report.summary()
        if r["measure"] == "target_count"
    )


def test_undefined_change_custom_metric_and_edge_cuts(tmp_path):
    class Flag(EvaluationMetric):
        name = "flag"

        def compute(self, G):
            return np.int64(not nx.is_connected(G))

    class Missing(EvaluationMetric):
        name = "missing"

        def compute(self, G):
            return float("nan")

    report = compare(
        {"p": nx.path_graph(4)},
        {"edge": lambda seed: NetworkDismantler(registry.create("GirvanNewman"))},
        budgets=[0, 1],
        metrics=[Flag(), Missing()],
        curve_metrics=[Missing()],
    )
    rows = report.records()
    assert rows[0]["change.flag"] == 0 and rows[1]["change.flag"] is None
    assert rows[1]["removed_nodes"] == 0 and rows[1]["removed_edges"] == 1
    assert rows[1]["element"] == "edge"
    assert rows[0]["metric.missing"] is None
    report.write_json(tmp_path / "data.json")
    assert "NaN" not in (tmp_path / "data.json").read_text()


@pytest.mark.parametrize(
    "options",
    [
        {"budgets": []},
        {"budgets": [-1]},
        {"budgets": [True]},
        {"budgets": [1, 1]},
        {"seeds": [1, 1]},
        {"seeds": []},
        {"seeds": [False]},
        {"target_fraction": 1.1},
        {"metrics": ["wrong"]},
        {"curve_metrics": ["wrong"]},
    ],
)
def test_invalid_design_rejected_before_first_run(options):
    def fail(seed):
        pytest.fail("factory should not have run")

    with pytest.raises((ValueError, TypeError)):
        compare({"p": nx.path_graph(3)}, {"bad": fail}, **{"budgets": [1], **options})
