"""Sampled Shapley values for k-core minimization, Medya et al., AAMAS 2020."""

import random
from typing import Any

import networkx as nx

from ..utils.common import require_simple_undirected
from .edge_selector import EdgeSelector


class ShapleyCoreCut(EdgeSelector):
    """Estimate edge contributions to k-core collapse by random permutations."""

    def __init__(
        self, k: int = 2, samples: int = 100, seed: int = 0, *, adaptive: bool = False
    ):
        if k < 1 or samples < 1:
            raise ValueError("k and samples must be positive")
        self.k = k
        self.samples = samples
        self.seed = seed
        self.adaptive = adaptive

    def scores(self, G: nx.Graph) -> dict[tuple[Any, Any], float]:
        require_simple_undirected(G)
        core = nx.k_core(G, k=self.k) if G else G
        total = dict.fromkeys(core.edges, 0)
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
                trial[u].remove(v)
                trial[v].remove(u)
                # Only endpoints and neighbors of newly peeled vertices can
                # fall below k. Charge the entire cascade to the current cut.
                pending = [u, v]
                while pending:
                    x = pending.pop()
                    if x in trial and len(trial[x]) < self.k:
                        for w in trial.pop(x):
                            trial[w].remove(x)
                            pending.append(w)
                total[u, v] += size - len(trial)
                if not trial:
                    break
        return {edge: gain / self.samples for edge, gain in total.items()}

    def select(self, G: nx.Graph, num_edges: int) -> list[tuple[Any, Any]]:
        """Use Algorithm 2 by default, or resample the remaining core after each cut."""
        if num_edges <= 0:
            return []
        if self.adaptive:
            h = G.copy()
            cuts = []
            for _ in range(num_edges):
                scores = self.scores(h)
                if not scores:
                    break
                edge = max(scores, key=scores.get)
                h.remove_edge(*edge)
                cuts.append(edge)
            return cuts
        scores = self.scores(G)
        return sorted(scores, key=scores.get, reverse=True)[:num_edges]
