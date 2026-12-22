"""Sampled Shapley values for k-core minimization, Medya et al., AAMAS 2020."""

import random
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
        adaptive: bool = False,
        beam_width: int = 0,
    ):
        if k < 1 or samples < 1:
            raise ValueError("k and samples must be positive")
        if not isinstance(beam_width, int) or beam_width < 0:
            raise ValueError("beam_width must be a nonnegative integer")
        self.beam_width = beam_width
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

    def _beam(self, graph, ranking, baseline):
        """Search distinct residual cores while protecting the baseline curve."""
        core = nx.k_core(graph, self.k)
        original = {v: set(core[v]) for v in core}
        # States contain the chosen edge ranks, residual graph and sum of core sizes.
        frontier = [((), original, 0)]
        bound = {v: adj.copy() for v, adj in original.items()}
        for a, b in baseline:
            if a in bound and b in bound[a]:
                self._peel(bound, a, b)
            candidates = {}
            for indices, adj, area in frontier:
                for rank, (u, v) in enumerate(ranking):
                    if u not in adj or v not in adj[u]:
                        continue
                    trial = {x: nbrs.copy() for x, nbrs in adj.items()}
                    self._peel(trial, u, v)
                    if len(trial) > len(bound):
                        continue
                    # Distinct surviving edge sets identify distinct k-cores.
                    if not trial:
                        return [ranking[j] for j in (*indices, rank)]
                    key = tuple(
                        j
                        for j, (x, y) in enumerate(ranking)
                        if x in trial and y in trial[x]
                    )
                    new_area = area + len(trial)
                    priority = (len(trial), len(key), new_area, sum(indices) + rank)
                    if key in candidates and candidates[key][0] <= priority:
                        continue
                    candidates[key] = (priority, (*indices, rank), trial, new_area)
                    if len(candidates) > self.beam_width:
                        del candidates[max(candidates, key=lambda k: candidates[k][0])]
            if not candidates:
                # A promising branch may be unable to match a later baseline cut.
                return baseline
            frontier = [
                item[1:]
                for item in sorted(candidates.values(), key=lambda item: item[0])
            ]
        return [ranking[i] for i in frontier[0][0]]

    def select(self, G: nx.Graph, num_edges: int) -> list[tuple[Any, Any]]:
        """Rank once (Algorithm 2) or resample after each cut with adaptive=True.

        Positive beam_width adds a local search for small graphs. Every prefix
        must leave at most the original core size at that budget. The selected
        sequence can depend on the requested budget and stops on collapse.
        """
        if num_edges <= 0:
            return []
        scores = self.scores(G)
        if not scores:
            return []
        ranking = sorted(scores, key=scores.get, reverse=True)
        if self.adaptive:
            h = G.copy()
            cuts = []
            while scores and len(cuts) < num_edges:
                edge = max(scores, key=scores.get)
                h.remove_edge(*edge)
                cuts.append(edge)
                if len(cuts) < num_edges:
                    scores = self.scores(h)
        else:
            cuts = ranking[:num_edges]
        return self._beam(G, ranking, cuts) if self.beam_width else cuts
