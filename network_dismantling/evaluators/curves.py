"""Measure connectivity along one observed removal order."""

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from itertools import accumulate
from math import comb, fsum, isfinite
from numbers import Real
from operator import index
from typing import Any, Literal

import networkx as nx

from .evaluator import EvaluationMetric
from .lcc_size import LCCSizeMetric
from .metrics import _resolve_metrics
from .objectives import ConnectedPairsMetric, PairConnectivityMetric
from .structure import GSCCSizeMetric, GWCCSizeMetric, StronglyConnectedPairsMetric

_Samples = tuple[tuple[str, tuple[float, ...]], ...]


@dataclass(frozen=True)
class RemovalCurve:
    """One entry per prefix, starting with the untouched graph.

    Sizes count vertices. Pairs count unordered vertex pairs in the same
    component. Both series include isolates in the graph at each step.
    """

    element: Literal["node", "edge"]
    connectivity: Literal["connected", "strong", "weak"]
    original_nodes: int
    original_edges: int
    sizes: tuple[int, ...]
    pairs: tuple[int, ...]
    cost_attr: str | None = None
    costs: tuple[float, ...] = ()
    _total_cost: float | None = None
    sample_every: int = 1
    _samples: _Samples = ()

    @property
    def steps(self) -> tuple[int, ...]:
        """Sampled cut counts, always including the original and last state."""
        return _steps(len(self.sizes) - 1, self.sample_every)

    @property
    def metrics(self) -> dict[str, tuple[float, ...]]:
        """Additional metric series aligned to steps. Connectivity stays full resolution."""
        return dict(self._samples)

    def records(self) -> list[dict[str, float]]:
        """Return sampled rows with metric keys prefixed by 'metric.'."""
        costs = self.cumulative_costs
        ratios = self.lcc_ratio
        return [
            {
                "step": step,
                "cost": costs[step],
                "size": self.sizes[step],
                "lcc_ratio": ratios[step],
                "pairs": self.pairs[step],
                **{f"metric.{key}": values[i] for key, values in self._samples},
            }
            for i, step in enumerate(self.steps)
        ]

    @property
    def total_cost(self) -> float:
        """Cost of all original elements, including those outside the supplied order."""
        return float(self.capacity) if self._total_cost is None else self._total_cost

    @property
    def cumulative_costs(self) -> tuple[float, ...]:
        """Cost paid through each prefix, including zero before the first cut."""
        if self.cost_attr is None:
            return tuple(map(float, range(len(self.sizes))))
        return tuple(accumulate(self.costs, initial=0.0))

    @property
    def capacity(self) -> int:
        """Number of elements in a complete order."""
        return self.original_nodes if self.element == "node" else self.original_edges

    @property
    def lcc_ratio(self) -> tuple[float, ...]:
        """Largest component sizes relative to the original vertex count."""
        return tuple(s / (self.original_nodes or 1) for s in self.sizes)

    def target_count(
        self,
        target_fraction: float,
        *,
        strict: bool = False,
        relative_to: Literal["nodes", "initial"] = "nodes",
    ) -> int | None:
        """First prefix with ratio <= target_fraction (or < if strict).

        Use the original vertex count or the initial largest component as
        denominator. Return None if the observed order never reaches the target.
        """
        if not 0 <= target_fraction <= 1:
            raise ValueError("target_fraction must be in [0, 1]")
        if relative_to not in ("nodes", "initial"):
            raise ValueError("Expected nodes or initial")
        base = self.original_nodes if relative_to == "nodes" else self.sizes[0]
        for i, size in enumerate(self.sizes):
            ratio = size / (base or 1)
            if ratio < target_fraction or (not strict and ratio == target_fraction):
                return i
        return None

    def critical_fraction(
        self,
        target_fraction: float,
        *,
        strict: bool = False,
        relative_to: Literal["nodes", "initial"] = "nodes",
    ) -> float | None:
        """First qualifying cut count divided by the original number of nodes or edges.

        Use strict=True for the edge threshold in Wu et al. (CEP), Eq. 1.
        A missed target returns None even for a complete order.
        """
        step = self.target_count(
            target_fraction, strict=strict, relative_to=relative_to
        )
        return None if step is None else step / (self.capacity or 1)

    def target_cost(
        self,
        target_fraction: float,
        *,
        strict: bool = False,
        relative_to: Literal["nodes", "initial"] = "nodes",
    ) -> float | None:
        """Cumulative cost at the first qualifying cut, or None if unreached."""
        step = self.target_count(
            target_fraction, strict=strict, relative_to=relative_to
        )
        return None if step is None else self.cumulative_costs[step]

    def auc(
        self,
        *,
        rule: Literal["right", "left", "trapezoid"] = "right",
        axis: Literal["count", "cost"] = "count",
    ) -> float:
        """Integrate the largest component fraction over count or cost fraction."""
        if rule not in ("right", "left", "trapezoid"):
            raise ValueError("Expected right, left or trapezoid")
        if axis not in ("count", "cost"):
            raise ValueError("Expected count or cost")
        if axis == "cost" and self.cost_attr is not None:
            if not self.total_cost:
                return 0.0

            def height(i: int) -> float:
                if rule == "left":
                    return self.sizes[i]
                if rule == "right":
                    return self.sizes[i + 1]
                return (self.sizes[i] + self.sizes[i + 1]) / 2

            return fsum(
                (cost / self.total_cost) * (height(i) / self.original_nodes)
                for i, cost in enumerate(self.costs)
            )
        total: float = sum(self.sizes[1:])
        delta = self.sizes[0] - self.sizes[-1]
        if rule == "left":
            total += delta
        elif rule == "trapezoid":
            total += delta / 2
        return total / (self.capacity * self.original_nodes or 1)

    def aoc(
        self,
        *,
        rule: Literal["right", "left", "trapezoid"] = "right",
        axis: Literal["count", "cost"] = "count",
    ) -> float:
        """Area above the curve up to the observed count or cost fraction."""
        span = (len(self.sizes) - 1) / (self.capacity or 1)
        if axis == "cost" and self.cost_attr is not None:
            span = fsum(self.costs) / (self.total_cost or 1)
        return span - self.auc(rule=rule, axis=axis)

    def simpson_auc(self, target_fraction: float = 0.1) -> float | None:
        """Normalized area for the LGD-NA College Messages protocol.

        Integrate post-cut LCC/N at spacing 1/N through the first strict
        crossing. Omit the intact graph. Return None if the target is missed.
        Zero or one post-cut sample spans no interval and gives zero.
        """
        if self.element != "node" or self.connectivity != "connected":
            raise ValueError("Simpson LCC replay requires an undirected node order")
        step = self.target_count(target_fraction, strict=True)
        if step is None:
            return None
        if step < 2:
            return 0.0
        from scipy.integrate import simpson

        return float(simpson(self.sizes[1 : step + 1], dx=1) / self.original_nodes**2)

    def tad_auc(self) -> float:
        """TAD author protocol, mean pre-cut GSCC fraction over a complete node order."""
        if (
            self.element != "node"
            or self.connectivity != "strong"
            or len(self.sizes) != self.original_nodes + 1
        ):
            raise ValueError(
                "TAD AUC requires a complete directed node order with strong connectivity"
            )
        return self.auc(rule="left")

    def schneider_r(self) -> float:
        """Mean post-removal LCC fraction for a complete undirected node order."""
        self._require_full("node")
        return self.auc()

    def anc(self) -> float:
        """Mean remaining pair fraction after each edge cut, normalized by initial pairs."""
        self._require_full("edge")
        return sum(self.pairs[1:]) / (self.pairs[0] * self.capacity or 1)

    def _require_full(self, element: str) -> None:
        if (
            self.connectivity != "connected"
            or self.element != element
            or len(self.sizes) != self.capacity + 1
        ):
            raise ValueError(f"Expected a complete undirected {element} order")


def _undirected(
    G: nx.Graph, order: list[Any], element: str, removed: set[Hashable]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    # Restore elements in reverse, tracking each newly connected pair once.
    active = set(G)
    if element == "node":
        active.difference_update(removed)
    parts = nx.utils.UnionFind(active)
    largest = int(bool(active))
    pairs = 0

    def merge(u: Hashable, v: Hashable) -> None:
        nonlocal largest, pairs
        a, b = parts[u], parts[v]
        if a != b:
            pairs += parts.weights[a] * parts.weights[b]
            parts.union(a, b)
            largest = max(largest, parts.weights[parts[a]])

    for u, v in G.edges:
        if element == "node":
            if u in active and v in active:
                merge(u, v)
        elif frozenset((u, v)) not in removed:
            merge(u, v)

    sizes, counts = [largest], [pairs]
    for item in reversed(order):
        if element == "edge":
            merge(*item)
        else:
            active.add(item)
            largest = max(largest, 1)
            for v in G[item]:
                if v in active:
                    merge(item, v)
        sizes.append(largest)
        counts.append(pairs)
    return tuple(reversed(sizes)), tuple(reversed(counts))


def _directed(
    G: nx.DiGraph, order: list[Any], element: str, connectivity: str
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    components = (
        nx.strongly_connected_components
        if connectivity == "strong"
        else nx.weakly_connected_components
    )
    graph = G.copy()
    sizes, counts = [], []
    for i in range(len(order) + 1):
        if i:
            if element == "node":
                graph.remove_node(order[i - 1])
            else:
                graph.remove_edge(*order[i - 1])
        groups = [len(c) for c in components(graph)]
        sizes.append(max(groups, default=0))
        counts.append(sum(comb(s, 2) for s in groups))
    return tuple(sizes), tuple(counts)


def _steps(last: int, stride: int) -> tuple[int, ...]:
    return (*range(0, last, stride), last)


def _sample_metrics(
    G: nx.Graph,
    order: list[Any],
    element: str,
    connectivity: str,
    metrics: dict[str, EvaluationMetric],
    stride: int,
    sizes: tuple[int, ...],
    pairs: tuple[int, ...],
) -> _Samples:
    if not metrics:
        return ()
    steps = _steps(len(order), stride)
    # Reuse the full trace when an objective is already known. In particular a
    # request for LCC alone should retain reverse union-find performance.
    cached: dict[type, tuple[int, ...]] = {}
    if connectivity == "connected":
        cached = {LCCSizeMetric: sizes, ConnectedPairsMetric: pairs}
    elif connectivity == "strong":
        cached = {GSCCSizeMetric: sizes, StronglyConnectedPairsMetric: pairs}
    else:
        cached = {GWCCSizeMetric: sizes}
    values: dict[str, list[float]] = {key: [] for key in metrics}
    pending = {}
    for key, metric in metrics.items():
        if type(metric) is PairConnectivityMetric and connectivity == "connected":
            for step in steps:
                remaining = len(G) - step if element == "node" else len(G)
                denominator = comb(remaining, 2)
                values[key].append(pairs[step] / denominator if denominator else 0.0)
            continue
        series = cached.get(type(metric))
        if series is None:
            pending[key] = metric
        else:
            values[key].extend(series[i] for i in steps)
    if pending:
        graph = G.copy()
        remove = (
            graph.remove_nodes_from if element == "node" else graph.remove_edges_from
        )
        previous = 0
        for step in steps:
            remove(order[previous:step])
            previous = step
            for key, metric in pending.items():
                values[key].append(metric.compute(graph))
    return tuple((key, tuple(series)) for key, series in values.items())


def removal_curve(
    G: nx.Graph,
    removed: Iterable[Any],
    *,
    element: Literal["node", "edge"] = "node",
    connectivity: Literal["connected", "strong", "weak"] | None = None,
    cost_attr: str | None = None,
    metrics: Iterable[str | EvaluationMetric] = (),
    sample_every: int = 1,
) -> RemovalCurve:
    """Evaluate one partial or complete order without running a selector.

    Use reverse union-find for undirected graphs. On directed graphs recompute
    strong (default) or weak components after each cut, preserving orientation.
    Supply cost_attr for nonnegative costs on all original nodes or edges.
    The default is unit cost. Parallel edges require keyed cuts and are unsupported.
    Additional metrics are computed at zero, every sample_every cuts and the
    final cut, including when the order stops early.
    """
    return _CurvePlan(
        G, element, connectivity, cost_attr, metrics, sample_every
    ).evaluate(removed)


def _cost(value: Any, attr: str, item: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or value < 0
    ):
        raise ValueError(f"Expected a finite nonnegative {attr!r} cost on {item!r}")
    return float(value)


class _CurvePlan:
    """Validate graph options before calling a potentially expensive selector."""

    def __init__(
        self,
        G: nx.Graph,
        element: Literal["node", "edge"],
        connectivity: Literal["connected", "strong", "weak"] | None,
        cost_attr: str | None,
        metrics: Iterable[str | EvaluationMetric],
        sample_every: int,
    ) -> None:
        if isinstance(sample_every, bool) or index(sample_every) < 1:
            raise ValueError("sample_every must be a positive integer")
        self.stride = index(sample_every)
        self.metrics = _resolve_metrics(G.is_directed(), metrics)
        if G.is_multigraph():
            raise nx.NetworkXNotImplemented("Removal curves require a simple graph")
        if element not in ("node", "edge"):
            raise ValueError("Expected node or edge")
        if connectivity is None:
            connectivity = "strong" if G.is_directed() else "connected"
        if G.is_directed():
            if connectivity not in ("strong", "weak"):
                raise ValueError("Use strong or weak connectivity for directed graphs")
        elif connectivity != "connected":
            raise ValueError("Use connected for undirected graphs")
        self.G = G
        self.element = element
        self.connectivity = connectivity
        self.cost_attr = cost_attr
        self.total: float | None = None
        if cost_attr is not None:
            items = G.nodes if element == "node" else G.edges
            try:
                self.total = fsum(
                    _cost(items[item].get(cost_attr), cost_attr, item) for item in items
                )
            except OverflowError as exc:
                raise ValueError("Total cost must be finite") from exc
            if items and not self.total:
                raise ValueError(
                    "Total cost must be positive on a nonempty set of elements"
                )

    def evaluate(self, removed: Iterable[Any]) -> RemovalCurve:
        G, element = self.G, self.element
        costs = []
        order = list(removed)
        seen: set[Hashable] = set()
        for item in order:
            if element == "node":
                if item not in G:
                    raise ValueError(f"Unknown node {item!r}")
                key = item
            else:
                if (
                    not isinstance(item, (list, tuple))
                    or len(item) != 2
                    or not G.has_edge(*item)
                ):
                    raise ValueError(f"Expected an existing edge pair, got {item!r}")
                key = tuple(item) if G.is_directed() else frozenset(item)
            if key in seen:
                raise ValueError(f"Repeated {element} {item!r}")
            seen.add(key)
            if self.cost_attr is not None:
                data = G.nodes[item] if element == "node" else G.edges[tuple(item)]
                costs.append(float(data[self.cost_attr]))
        if G.is_directed():
            sizes, pairs = _directed(G, order, element, self.connectivity)
        else:
            sizes, pairs = _undirected(G, order, element, seen)
        return RemovalCurve(
            element,
            self.connectivity,
            len(G),
            G.number_of_edges(),
            sizes,
            pairs,
            cost_attr=self.cost_attr,
            costs=tuple(costs),
            _total_cost=self.total,
            sample_every=self.stride,
            _samples=_sample_metrics(
                G,
                order,
                element,
                self.connectivity,
                self.metrics,
                self.stride,
                sizes,
                pairs,
            ),
        )
