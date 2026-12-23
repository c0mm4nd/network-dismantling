"""Sampled Shapley values for k-core minimization, Medya et al., AAMAS 2020."""

import random
from collections.abc import Iterable
from typing import Any

import networkx as nx

from ..utils.common import require_simple_undirected
from .edge_selector import EdgeSelector


class ShapleyCoreCut(EdgeSelector):
    """Estimate edge contributions to k-core collapse by random permutations."""

    def __init__(
        self,
        k: int = 2,
        samples: int = 100,
        seed: int = 0,
        *,
        candidates: Iterable[tuple[Any, Any]] | None = None,
    ):
        if k < 1 or samples < 1:
            raise ValueError("k and samples must be positive")
        self.candidates = None if candidates is None else tuple(candidates)
        self.k = k
        self.samples = samples
        self.seed = seed

    def scores(self, G: nx.Graph) -> dict[tuple[Any, Any], float]:
        require_simple_undirected(G)
        core = nx.k_core(G, k=self.k) if G else G
        # Gamma limits which edges participate in the game. Other edges
        # still support the core and must stay in every trial graph.
        edges = core.edges if self.candidates is None else self.candidates
        total = {}
        for u, v in edges:
            if not core.has_edge(u, v) or (v, u) in total or (u, v) in total:
                raise ValueError(
                    "Expected distinct candidate edges inside the initial k-core"
                )
            total[u, v] = 0
        if not total:
            return {}
        order = list(total)
        adjacency = {v: set(core[v]) for v in core}
        rng = random.Random(self.seed)
        for _ in range(self.samples):
            rng.shuffle(order)
            trial = {v: neighbors.copy() for v, neighbors in adjacency.items()}
            for u, v in order:
                if u not in trial or v not in trial:
                    continue
                size = len(trial)
                self._peel(trial, u, v)
                total[u, v] += size - len(trial)
                if not trial:
                    break
        return {edge: gain / self.samples for edge, gain in total.items()}

    def _peel(self, trial, u, v):
        trial[u].remove(v)
        trial[v].remove(u)
        pending = [u, v]
        while pending:
            x = pending.pop()
            if x in trial and len(trial[x]) < self.k:
                for w in trial.pop(x):
                    trial[w].remove(x)
                    pending.append(w)

    def select(self, G: nx.Graph, num_edges: int) -> list[tuple[Any, Any]]:
        """Algorithm 2 returns the top b edges of one sampled ranking.

        By default Gamma contains all initial core edges. Pass candidates to
        restrict the game as in Table 3. Ties retain candidate order.
        """
        if num_edges <= 0:
            return []
        scores = self.scores(G)
        return sorted(scores, key=scores.get, reverse=True)[:num_edges]
