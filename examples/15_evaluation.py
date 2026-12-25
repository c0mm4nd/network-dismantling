"""Compare degree and seeded acquaintance immunization at independent budgets.

Run with --output DIRECTORY to save trial, summary and sampled curve tables.
Only the core installation is needed.
"""

import argparse
from pathlib import Path

import networkx as nx

from network_dismantling import NetworkDismantler
from network_dismantling.evaluators import DistancePairsMetric
from network_dismantling.experiments import compare
from network_dismantling.node_selectors import AcquaintanceImmunization, Degree


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    graphs = {"karate": nx.karate_club_graph(), "barbell": nx.barbell_graph(6, 2)}
    for graph in graphs.values():
        # Illustrative costs are fixed on the original graph before any cuts.
        nx.set_node_attributes(graph, {v: 1 + d for v, d in graph.degree()}, "cost")

    report = compare(
        graphs,
        {
            "Degree": lambda seed: NetworkDismantler(Degree()),
            "Acquaintance": lambda seed: NetworkDismantler(
                AcquaintanceImmunization(seed=seed)
            ),
        },
        budgets=[2, 5],
        seeds=[0, 1, 2],
        metrics=["lcc", "connected_pairs", DistancePairsMetric(2)],
        target_fraction=0.5,
        cost_attr="cost",
        curve_metrics=["components", "efficiency"],
        sample_every=2,
    )
    print("Graph    Method         Budget   Mean LCC reduction   Reached half size")
    for row in report.summary():
        if row["measure"] != "change.lcc":
            continue
        group = [
            trial
            for trial in report.records()
            if all(trial[key] == row[key] for key in ("graph", "method", "budget"))
        ]
        hits = sum(trial["target_reached"] for trial in group)
        print(
            f"{row['graph']:<8} {row['method']:<14} {row['budget']:>6}"
            f" {-row['mean']:>20.1%}   {hits}/{len(group)}"
        )

    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        report.write_json(args.output / "evaluation.json")
        report.write_csv(args.output / "trials.csv")
        report.write_csv(args.output / "summary.csv", table="summary")
        report.write_csv(args.output / "curves.csv", table="curves")


if __name__ == "__main__":
    main()
