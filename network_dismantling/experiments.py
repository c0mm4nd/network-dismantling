"""Compare independent dismantling runs over named graphs, budgets and seeds."""

import csv
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from itertools import product
from math import isfinite
from numbers import Integral
from operator import index
from pathlib import Path
from statistics import fmean, median, stdev
from time import perf_counter
from typing import Any, Literal

import networkx as nx

from ._api import validate_budget
from .dismantler import NetworkDismantler
from .evaluators import EvaluationMetric, RemovalCurve, evaluate_metrics
from .evaluators.metrics import _resolve_metrics

_Row = dict[str, Any]
_Metrics = Iterable[str | EvaluationMetric] | None


def _number(value: float) -> int | float | None:
    """Normalize scalar types for strict JSON and exclude nonfinite measurements."""
    if isinstance(value, Integral):
        return int(value)
    return float(value) if isfinite(value) else None


@dataclass(frozen=True)
class TrialResult:
    """A single independent trial. Keep its order without retaining graph copies."""

    graph: str
    method: str
    element: str
    budget: int
    seed: int
    removed: tuple[Any, ...]
    removed_nodes: int
    removed_edges: int
    initial: dict[str, float]
    metrics: dict[str, float]
    setup_seconds: float
    run_seconds: float
    curve: RemovalCurve | None

    def _group(self) -> _Row:
        return {
            "graph": self.graph,
            "method": self.method,
            "element": self.element,
            "budget": self.budget,
        }

    def _measurements(self, target_fraction: float | None, strict: bool) -> _Row:
        row: _Row = {
            "cuts": len(self.removed),
            "removed_nodes": self.removed_nodes,
            "removed_edges": self.removed_edges,
            "setup_seconds": self.setup_seconds,
            "run_seconds": self.run_seconds,
        }
        for name, value in self.metrics.items():
            before = _number(self.initial[name])
            after = _number(value)
            row[f"initial.{name}"] = before
            row[f"metric.{name}"] = after
            change = None
            if before is not None and after is not None:
                if before:
                    change = _number((after - before) / before)
                elif after == 0:
                    change = 0.0
            row[f"change.{name}"] = change
        curve = self.curve
        if curve is not None:
            row["auc"] = curve.auc()
            row["final_ratio"] = curve.lcc_ratio[-1]
            if curve.cost_attr is not None:
                row["cost"] = curve.cumulative_costs[-1]
                row["cost_auc"] = curve.auc(axis="cost")
            if target_fraction is not None:
                step = curve.target_count(target_fraction, strict=strict)
                row["target_reached"] = int(step is not None)
                row["target_count"] = step
                row["critical_fraction"] = (
                    None if step is None else step / (curve.capacity or 1)
                )
                if curve.cost_attr is not None:
                    row["target_cost"] = (
                        None if step is None else curve.cumulative_costs[step]
                    )
        return row


@dataclass(frozen=True)
class ExperimentReport:
    """In-memory trials with flat tables suitable for CSV, JSON or data frames."""

    trials: tuple[TrialResult, ...]
    target_fraction: float | None = None
    strict: bool = False

    def _context(self, trial: TrialResult) -> _Row:
        row = trial._group()
        if trial.curve is not None:
            row.update(
                connectivity=trial.curve.connectivity, cost_attr=trial.curve.cost_attr
            )
        if self.target_fraction is not None:
            row["target_fraction"] = self.target_fraction
            row["target_rule"] = "<" if self.strict else "<="
        return row

    def records(self) -> list[_Row]:
        """One row per run, including requested budget, actual cuts and seed."""
        return [
            {
                **self._context(trial),
                "seed": trial.seed,
                **trial._measurements(self.target_fraction, self.strict),
            }
            for trial in self.trials
        ]

    def curve_records(self) -> list[_Row]:
        """One row per sampled step per trial with a recorded curve."""
        return [
            {
                **self._context(trial),
                "seed": trial.seed,
                **{name: _number(value) for name, value in row.items()},
            }
            for trial in self.trials
            if trial.curve is not None
            for row in trial.curve.records()
        ]

    def summary(self) -> list[_Row]:
        """Aggregate across seeds with sample standard deviations and valid counts.

        Missing target counts and undefined changes are excluded from means.
        The mean of target_reached is the fraction of successful trials.
        """
        groups: dict[tuple[Any, ...], list[TrialResult]] = {}
        for trial in self.trials:
            groups.setdefault(tuple(self._context(trial).values()), []).append(trial)
        result = []
        for group in groups.values():
            rows = [
                trial._measurements(self.target_fraction, self.strict)
                for trial in group
            ]
            for name in rows[0]:
                values = [row[name] for row in rows if row[name] is not None]
                result.append(
                    {
                        **self._context(group[0]),
                        "measure": name,
                        "trials": len(group),
                        "observed": len(values),
                        "mean": fmean(values) if values else None,
                        "median": median(values) if values else None,
                        "stdev": stdev(values) if len(values) > 1 else None,
                        "min": min(values, default=None),
                        "max": max(values, default=None),
                    }
                )
        return result

    def write_csv(
        self,
        path: str | Path,
        *,
        table: Literal["trials", "summary", "curves"] = "trials",
    ) -> None:
        """Write a flat table with a union of columns for heterogeneous graphs."""
        tables = {
            "trials": self.records,
            "summary": self.summary,
            "curves": self.curve_records,
        }
        if table not in tables:
            raise ValueError("Expected trials, summary or curves")
        rows = tables[table]()
        if not rows:
            raise ValueError(f"No {table} rows to export")
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with Path(path).open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)

    def write_json(self, path: str | Path) -> None:
        """Write all three tables as strict JSON. Node labels stay in memory."""
        tables = {
            "trials": self.records(),
            "summary": self.summary(),
            "curves": self.curve_records(),
        }
        Path(path).write_text(
            json.dumps(tables, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )


def _materialize(metrics: _Metrics) -> _Metrics:
    if metrics is None or isinstance(metrics, str):
        return metrics
    return tuple(metrics)


def _seed(value: int) -> int:
    if isinstance(value, bool):
        raise TypeError("Expected integer seeds")
    return index(value)


def compare(
    graphs: Mapping[str, nx.Graph],
    methods: Mapping[str, Callable[[int], NetworkDismantler]],
    *,
    budgets: Iterable[int],
    seeds: Iterable[int] = (0,),
    metrics: _Metrics = None,
    target_fraction: float | None = None,
    strict: bool = False,
    record_curve: bool = False,
    cost_attr: str | None = None,
    connectivity: Literal["connected", "strong", "weak"] | None = None,
    curve_metrics: _Metrics = None,
    sample_every: int | None = None,
) -> ExperimentReport:
    """Run a fresh model for each graph, method, budget and seed.

    Each factory receives an integer seed. It controls how to seed the model.
    The runner leaves global random generators alone. Setup time measures the
    factory call and run time includes removal and evaluation. Graph copying
    for trial isolation and the original baseline are outside both timers.

    Supplying target_fraction records the first prefix at or below that
    fraction of the original vertex count. Choose strict=True to exclude
    equality. Other curve options follow run(). The auc column always uses
    post-cut rectangles over the observed span, including partial orders.
    """
    limits = tuple(map(validate_budget, budgets))
    repeats = tuple(map(_seed, seeds))
    if not graphs or not methods or not limits or not repeats:
        raise ValueError("Provide graphs, methods, budgets and seeds")
    if len(set(limits)) != len(limits) or len(set(repeats)) != len(repeats):
        raise ValueError("Duplicate budgets or seeds")
    if strict and target_fraction is None:
        raise ValueError("strict requires target_fraction")
    if target_fraction is not None:
        if not 0 <= target_fraction <= 1:
            raise ValueError("target_fraction must be in [0, 1]")
        target_fraction = float(target_fraction)
    metrics, curve_metrics = _materialize(metrics), _materialize(curve_metrics)
    initial = {}
    for name, graph in graphs.items():
        if curve_metrics is not None:
            _resolve_metrics(graph.is_directed(), curve_metrics)
        initial[name] = evaluate_metrics(graph, metrics)
    trials = []
    for (name, graph), (label, factory), budget, seed in product(
        graphs.items(), methods.items(), limits, repeats
    ):
        working = graph.copy()
        start = perf_counter()
        model = factory(seed)
        setup = perf_counter() - start
        if not isinstance(model, NetworkDismantler):
            raise TypeError(f"{label!r} must return a NetworkDismantler")
        start = perf_counter()
        result = model.run(
            working,
            budget,
            metrics=metrics,
            record_curve=record_curve or target_fraction is not None,
            cost_attr=cost_attr,
            connectivity=connectivity,
            curve_metrics=curve_metrics,
            sample_every=sample_every,
        )
        elapsed = perf_counter() - start
        trials.append(
            TrialResult(
                graph=name,
                method=label,
                element=getattr(model.selector, "element_kind", None)
                or getattr(model.operator, "element_kind", None)
                or "custom",
                budget=budget,
                seed=seed,
                removed=tuple(result.removed),
                removed_nodes=result.removed_nodes,
                removed_edges=result.removed_edges,
                initial=initial[name].copy(),
                metrics=result.metrics,
                setup_seconds=setup,
                run_seconds=elapsed,
                curve=result.curve,
            )
        )
    return ExperimentReport(tuple(trials), target_fraction, strict)
