"""Braunstein et al. (2016), three-stage dismantling, Appendix C."""

from collections.abc import Hashable
from functools import wraps

import networkx as nx
import numpy as np

from .._api import legacy_attribute, renamed_keywords, selection, validate_budget
from ..utils.common import require_simple_undirected
from ..utils.removal_curve import reinsert
from ..utils.trees import split_forest
from .gnd import CoreHD
from .node_selector import NodeSelector


def _update(cost, src, dst, reverse, h0, h1):
    """One parallel update of C10–C19. Rows are oriented edges, columns are times."""
    # Before time t, use h0. At t use h0, and strictly later use h1.
    early = np.minimum.accumulate(h0, axis=1)[:, :-1]
    later = np.minimum.accumulate(h1[:, :0:-1], axis=1)[:, ::-1]
    late = h0.copy()
    late[:, :-1] = np.minimum(late[:, :-1], later)
    incoming = np.column_stack((late[:, 0], early))
    base = cost.copy()
    np.add.at(base, dst, incoming)

    # At most one other neighbour may remain. Keep two minima to handle
    # excluding the recipient, including when two neighbours tie.
    delta = late[:, 1:] - early
    first = np.zeros_like(cost[:, 1:])
    np.minimum.at(first, dst, delta)
    best = delta == first[dst]
    count = np.zeros_like(first, dtype=int)
    np.add.at(count, dst, best)
    second = np.zeros_like(first)
    np.minimum.at(second, dst, np.where(best, 0, delta))

    new0 = base[src] - incoming[reverse]
    new1 = new0.copy()
    new1[:, 1:] += np.where(best[reverse] & (count[src] == 1), second[src], first[src])
    base[:, 1:] += first
    # A common additive offset leaves all choices invariant.
    offset = new1.min(1, keepdims=True)
    return new0 - offset, new1 - offset, base - base.min(1, keepdims=True)


def _legacy_order(select):
    """Only an omitted budget or a v0.1.0 zero requests the complete order."""

    @wraps(select)
    def call(self, G, *args, **kwargs):
        if not args and not kwargs:
            return self.dismantling_set(G)
        if len(args) == 1 and not kwargs and validate_budget(args[0]) == 0:
            return self.dismantling_set(G)
        if (
            not args
            and kwargs.keys() == {"num_nodes"}
            and validate_budget(kwargs["num_nodes"]) == 0
        ):
            return self.dismantling_set(G)
        return select(self, G, *args, **kwargs)

    return call


class MinSum(NodeSelector):
    """Time-indexed min-sum, tree splitting and optional greedy reinsertion.

    The time horizon T bounds activation times. The two absolute component
    size limits C1 and C2 are tree_break_size and reinsertion_size.
    Use dismantling_set(G) for the complete variable-size order.
    A positive budget truncates the set or fills it by degree for compatibility.
    """

    T = legacy_attribute("time_horizon")
    max_iter = legacy_attribute("max_iterations")
    C1 = legacy_attribute("tree_break_size")
    C2 = legacy_attribute("reinsertion_size")

    @renamed_keywords(
        T="time_horizon",
        max_iter="max_iterations",
        tree_break_threshold_C="tree_break_size",
        rg_target_C="reinsertion_size",
    )
    def __init__(
        self,
        time_horizon: int = 35,
        max_iterations: int = 100,
        tolerance: float = 1e-5,
        damping_factor: float = 0.5,
        tree_break_size: int = 100,
        reinsertion_size: int = 100,
        enable_rg: bool = True,
        *,
        reinforcement: float = 1e-3,
        seed: int = 42,
    ):
        if (
            min(time_horizon, max_iterations, tree_break_size, reinsertion_size) < 1
            or not 0 < damping_factor <= 1
        ):
            raise ValueError(
                "Expected positive time, iteration and size limits and damping in (0, 1]"
            )
        self.time_horizon = time_horizon
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.damping_factor = damping_factor
        self.tree_break_size = tree_break_size
        self.reinsertion_size = reinsertion_size
        self.enable_rg = enable_rg
        self.reinforcement = reinforcement
        self.seed = seed

    def _messages(self, g):
        nodes = list(g)
        idx = {v: i for i, v in enumerate(nodes)}
        arcs = np.array([(idx[u], idx[v]) for u, v in g.edges], dtype=int)
        src, dst = np.vstack([arcs, arcs[:, ::-1]]).T
        reverse = (np.arange(len(src)) + len(arcs)) % len(src)
        noise = np.random.default_rng(self.seed).uniform(
            0, 1e-6, (len(g), self.time_horizon + 1)
        )
        noise[:, 0] += 1
        h0 = np.zeros((len(src), self.time_horizon + 1))
        h1 = np.zeros_like(h0)
        field = np.zeros_like(noise)
        for step in range(self.max_iterations):
            cost = noise + self.reinforcement * step * field
            a, b, field = _update(cost, src, dst, reverse, h0, h1)
            da, db = a - h0, b - h1
            h0 += self.damping_factor * da
            h1 += self.damping_factor * db
            if max(np.abs(da).max(), np.abs(db).max()) < self.tolerance:
                break
        return [nodes[i] for i in np.flatnonzero(field.argmin(axis=1) == 0)]

    def _stage1_min_sum_decycling(self, g):
        # Pendant trees need no decycling. Loopy message passing can fail to
        # converge within the budget. Complete only the unresolved core.
        core = nx.k_core(g, 2)
        if not core:
            return []
        cuts = self._messages(core)
        core.remove_nodes_from(cuts)
        return cuts + CoreHD(self.seed).decycle(core)

    def dismantling_set(self, G: nx.Graph) -> list[Hashable]:
        """Decycle, split trees and optionally reinsert up to the absolute size limit."""
        require_simple_undirected(G)
        if not G:
            return []
        order = self._stage1_min_sum_decycling(G)
        forest = G.copy()
        forest.remove_nodes_from(order)
        limit = (
            min(self.tree_break_size, self.reinsertion_size)
            if self.enable_rg
            else self.tree_break_size
        )
        order.extend(split_forest(forest, len(forest), limit))
        if self.enable_rg:
            order = reinsert(
                G, order + list(forest), min(1, self.reinsertion_size / len(G))
            )
        return order

    @_legacy_order
    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget nodes in dismantling order, filling by degree.

        Explicit budget=0 returns an empty list. Positional zero and the old
        num_nodes=0 keyword retain the complete order during migration.
        """
        order = self.dismantling_set(G)
        if budget > len(order):
            removed = set(order)
            remaining = sorted(
                (v for v in G if v not in removed),
                key=G.degree.__getitem__,
                reverse=True,
            )
            order.extend(remaining[: budget - len(order)])
        return order[:budget]
