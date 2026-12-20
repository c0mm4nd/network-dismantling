"""Sampled Shapley values for k-core minimization, Medya et al., AAMAS 2020."""

import random
from typing import Any

import networkx as nx

from ..utils.common import require_simple_undirected
from .edge_selector import EdgeSelector


class ShapleyCoreCut(EdgeSelector):
    """Estimate edge contributions to k-core collapse by random permutations."""

    def __init__(self, k: int = 2, samples: int = 100, seed: int = 0):
        if k < 1 or samples < 1:
            raise ValueError("k and samples must be positive")
        self.k = k
        self.samples = samples
        self.seed = seed

    def scores(self, G: nx.Graph) -> dict[tuple[Any, Any], float]:
        require_simple_undirected(G)
        core = nx.k_core(G, k=self.k) if G else G
        total = dict.fromkeys(core.edges, 0)
        order = list(total)
        rng = random.Random(self.seed)
        for _ in range(self.samples):
            rng.shuffle(order)
            trial = core.copy()
            for edge in order:
                # Peeled edges have zero marginal contribution thereafter.
                if not trial.has_edge(*edge):
                    continue
                size = len(trial)
                trial.remove_edge(*edge)
                trial = nx.k_core(trial, k=self.k)
                total[edge] += size - len(trial)
                if not trial:
                    break
        return {edge: gain / self.samples for edge, gain in total.items()}

    def select(self, G: nx.Graph, num_edges: int) -> list[tuple[Any, Any]]:
        if num_edges <= 0:
            return []
        scores = self.scores(G)
        return sorted(scores, key=scores.get, reverse=True)[:num_edges]
