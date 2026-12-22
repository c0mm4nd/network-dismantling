"""Collect full-run SHEAR validation curves, orders and inference weights."""

import csv
from math import isclose
from pathlib import Path
from statistics import mean
import sys

import numpy as np
import torch

from .check import read
from .extended import expect
from .shear import TARGETS, area
from .shear_full import INTERVAL, STEPS

SEEDS = range(3)
CHECKS = range(INTERVAL, STEPS + 1, INTERVAL)
CHECKPOINTS = ("latest", "best")


def archive_model(source, dest):
    state = torch.load(source, map_location="cpu", weights_only=True)
    if not state["config"]["paper"]:
        raise ValueError("Expected a SHEAR cost network")
    weights = {
        f"{module}.{k}": v.numpy()
        for module in ("encoder", "q_network")
        for k, v in state[module + "_state_dict"].items()
    }
    if not all(np.isfinite(v).all() for v in weights.values()):
        raise ValueError("Nonfinite SHEAR parameters")
    np.savez_compressed(dest, **weights)


def selected(rows):
    expect(rows, ((str(seed), str(step)) for seed in SEEDS for step in CHECKS))
    for row in rows.values():
        values = list(map(float, row["values"].split()))
        if (
            len(values) != 15
            or not all(0 <= v <= 1 for v in values)
            or not isclose(mean(values), float(row["mean"]), abs_tol=1e-12)
        ):
            raise ValueError("Invalid SHEAR validation history")
    return {
        str(seed): min(CHECKS, key=lambda t: float(rows[str(seed), str(t)]["mean"]))
        for seed in SEEDS
    }


def verify(root):
    steps = selected(read(root / "shear_full_validation.csv", ["seed", "step"]))
    results = read(root / "shear_full.csv", ["graph", "seed", "checkpoint"])
    expect(
        results,
        ((name, str(i), c) for name in TARGETS for i in SEEDS for c in CHECKPOINTS),
    )
    for (name, seed, checkpoint), row in results.items():
        if int(row["step"]) != (steps[seed] if checkpoint == "best" else STEPS):
            raise ValueError("Invalid SHEAR checkpoint selection")
        area(name, row)
    return steps


def collect(source, out):
    out.mkdir(parents=True, exist_ok=True)
    weights = out / "weights"
    weights.mkdir(exist_ok=True)
    history = out / "shear_full_validation.csv"
    with history.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", "step", "mean", "values"])
        for seed in SEEDS:
            with (source / str(seed) / "validation.csv").open() as inp:
                rows = csv.reader(inp)
                next(rows)
                writer.writerows(rows)
    steps = selected(read(history, ["seed", "step"]))
    with (out / "shear_full.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["graph", "seed", "checkpoint", "step", "anc", "cuts"])
        for seed in SEEDS:
            folder = source / str(seed)
            for checkpoint in CHECKPOINTS:
                archive_model(
                    folder / (checkpoint + ".pt"),
                    weights / f"shear-{seed}-{checkpoint}.npz",
                )
            with (folder / "results.csv").open() as inp:
                for row in csv.DictReader(inp):
                    if int(row["seed"]) != seed:
                        raise ValueError("Mismatched seed")
                    step = steps[str(seed)] if row["checkpoint"] == "best" else STEPS
                    writer.writerow(
                        [
                            row["graph"],
                            seed,
                            row["checkpoint"],
                            step,
                            row["anc"],
                            row["cuts"],
                        ]
                    )
    verify(out)


def summary(root, cache):
    """Median and validation-selected scores without tuning on test graphs."""
    from statistics import median
    from .shear_splits import scores

    steps = verify(root)
    history = read(root / "shear_full_validation.csv", ["seed", "step"])
    for checkpoint in CHECKPOINTS:
        pick = min(
            steps,
            key=lambda seed: float(
                history[seed, str(steps[seed] if checkpoint == "best" else STEPS)][
                    "mean"
                ]
            ),
        )
        by_graph = {name: {} for name in TARGETS}
        for name, seed, raw, grouped in scores(
            root, cache, read, expect, "shear_full.csv", checkpoint=checkpoint
        ):
            if grouped > raw:
                raise ValueError("Grouping increased pair connectivity")
            by_graph[name][seed] = (raw, grouped)
        for name, results in by_graph.items():
            yield (
                name,
                checkpoint,
                pick,
                median(x for x, y in results.values()),
                median(y for x, y in results.values()),
                *results[pick],
            )


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        print(
            "graph,checkpoint,selected_seed,median,median_grouped,selected,selected_grouped"
        )
        for row in summary(Path(sys.argv[2]), Path(sys.argv[3])):
            print(*row, sep=",")
    else:
        collect(Path(sys.argv[1]), Path(sys.argv[2]))
