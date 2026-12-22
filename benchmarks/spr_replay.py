"""Replay the optional SPR reinsertion stage on independently trained CPU rankings."""

import ast
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
from pathlib import Path
from statistics import median
import sys

import networkx as nx

from network_dismantling.node_selectors import SPR
from network_dismantling.utils.removal_curve import reinsert, target_count
from . import tas
from .transport import load

SEEDS = (0, 1, 2, 40233139)
REVISION = "104e2b7aed0a787ec426d968deb79d4769f87a4e"


def release(cache):
    source = load(
        cache,
        "spr_104e2b7.py",
        f"https://raw.githubusercontent.com/zhouwn/spr/{REVISION}/train_realworld_big.py",
        "437a990d98f7a0210f95262b6b736e1ae64c68a47514ad397621efacacfcdc6a",
    )
    # Load just the two CPU functions without importing the GPU training stack.
    tree = ast.parse(source)
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"run_greedy", "reinsertion"}
    ]
    namespace = {"nx": nx, "copy": copy}
    exec(compile(tree, "train_realworld_big.py", "exec"), namespace)
    return namespace["reinsertion"]


def network(name):
    return nx.convert_node_labels_to_integers(tas.graph(name))


def train(job):
    name, seed = job
    g = network(name)
    return name, seed, SPR(seed=seed, **tas.CONFIG[name]).select(g, len(g))


def run(cache):
    reference = release(cache)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("graph", "seed", "order", "author", "refined"))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name, seed, order in pool.map(
            train, ((name, s) for name in tas.CONFIG for s in SEEDS)
        ):
            g = network(name)
            prefix = order[: target_count(g, order)]
            author = reference(g, prefix)
            improved = SPR.refine_order(g, order)
            cuts = improved[: target_count(g, improved)]
            writer.writerow(
                (name, seed, *(" ".join(map(str, v)) for v in (order, author, cuts)))
            )
            sys.stdout.flush()


def comparisons(root, read, expect):
    rows = read(root / "spr_replay.csv", ["graph", "seed"])
    expect(rows, ((name, str(s)) for name in tas.CONFIG for s in SEEDS))
    raw = read(root / "tas.csv", ["graph", "method"])
    for name in tas.CONFIG:
        g = network(name)
        baseline = raw[name, "SPR"]
        historical = list(map(float, baseline["values"].split()))
        legacy = []
        for seed in SEEDS:
            row = rows[name, str(seed)]
            order, author, refined = [
                list(map(int, row[field].split()))
                for field in ("order", "author", "refined")
            ]
            if len(order) != len(g) or set(order) != set(g):
                raise ValueError("Invalid SPR ranking")
            k = target_count(g, order)
            if seed < 3 and round(100 * k / len(g), 4) != historical[seed]:
                raise ValueError("Invalid SPR initial threshold")
            legacy.append(len(reinsert(g, order)))
            # Both networks have a nonintegral 1% threshold, so the author's
            # strict comparison and the framework's inclusive limit agree.
            if author != reinsert(g, order, graph_order=True):
                raise ValueError("Invalid SPR author trace")
            ranking = SPR.refine_order(g, order)
            if (
                refined != ranking[: target_count(g, ranking)]
                or len(refined) > legacy[-1]
            ):
                raise ValueError("Invalid SPR refinement")
            yield f"{name}-seed{seed}", "SPR-reinsertion-cost", len(refined), len(
                author
            )
        if round(100 * median(legacy[:3]) / len(g), 4) != float(
            baseline["reinserted_median"]
        ):
            raise ValueError("Invalid SPR reinsertion baseline")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
