import random
from collections.abc import Hashable
from math import sqrt

import networkx as nx

from .._api import legacy_attribute, renamed_keywords, selection
from .node_selector import NodeSelector


class CollectiveInfluence(NodeSelector):
    """
    Dismantling strategy that removes nodes based on their collective influence.

    This dismantling strategy removes nodes based on their collective influence, which is a measure of the influence of a node on its neighbors.
    The nodes with the highest collective influence are removed first.
    """

    def __init__(self, l=2):  # noqa: E741
        """
        Initialize the dismantling strategy.

        :param l: The radius of the ball to consider when computing the collective influence.
        """
        self.l = l  # Ball radius

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Recompute collective influence on the residual graph after each removal.
        """
        nodes_to_remove: list[Hashable] = []
        working_graph = G.copy()

        while len(nodes_to_remove) < budget:
            ci_scores = self.compute_collective_influence(working_graph)
            if not ci_scores:
                break
            node_to_remove = max(ci_scores, key=ci_scores.get)
            nodes_to_remove.append(node_to_remove)
            working_graph.remove_node(node_to_remove)

        return nodes_to_remove

    def compute_collective_influence(self, G):
        """
        Compute the collective influence of each node in the graph.

        :param G: The graph.
        :return: A dictionary with the collective influence scores of each node.
        """
        ci_scores = {}
        for node in G.nodes():
            ki = G.degree(node)
            ball = nx.single_source_shortest_path_length(G, node, cutoff=self.l)
            ball_boundary = [n for n in ball if ball[n] == self.l]
            ci = (ki - 1) * sum(G.degree(v) - 1 for v in ball_boundary)
            ci_scores[node] = ci
        return ci_scores


class ExplosiveImmunization(NodeSelector):
    """Clusella et al. (2016), inverse construction by cluster merging.

    Use strategy="reverse" for Eqs. 1–3. Legacy fixed-budget experiments
    use the pair-disconnection heuristic and its batch size q. The legacy iteration limit is
    retained for compatibility. Identical deterministic trials are evaluated once.
    """

    num_iterations = legacy_attribute("max_iterations")

    @renamed_keywords(num_iterations="max_iterations")
    def __init__(
        self,
        q=0.1,
        max_iterations=10,
        *,
        strategy="pairs",
        candidates=1000,
        hub_cutoff=6,
        seed=0,
    ):
        if strategy not in ("reverse", "pairs") or candidates < 1 or hub_cutoff < 2:
            raise ValueError(
                "Expected a known strategy, positive sample and hub cutoff >= 2"
            )
        self.strategy = strategy
        self.candidates = candidates
        self.hub_cutoff = hub_cutoff
        self.seed = seed
        if not 0 < q <= 1 or max_iterations < 1:
            raise ValueError("q must be in (0,1] and max_iterations positive")
        self.q = q  # Fraction of nodes to remove in each iteration
        self.max_iterations = max_iterations

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Use reverse insertion or the configured adaptive immunization heuristic.
        """
        if self.strategy == "reverse":
            return self._reverse(G)[: budget]
        nodes_to_remove: list[Hashable] = []
        working_graph = G.copy()

        while len(nodes_to_remove) < budget:
            scores = self.compute_ei_scores(working_graph)
            if not scores:
                break
            candidates = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            num_to_remove = min(
                max(1, int(self.q * len(working_graph))), budget - len(nodes_to_remove)
            )
            for node, _ in candidates[:num_to_remove]:
                nodes_to_remove.append(node)
                working_graph.remove_node(node)

        return nodes_to_remove

    def compute_ei_scores(self, G):
        """
        Compute the explosive immunization score of each node in the graph.

        :param G: The graph.
        :return: A dictionary with the explosive immunization scores of each node.
        """
        # This local proxy maximizes disconnected ordered pairs.
        # The per-candidate calculation is deterministic, so repeating the
        # same trial max_iterations times would not change its average.
        scores = {}
        for component in nx.connected_components(G):
            if len(component) > 1:
                subgraph = G.subgraph(component)
                possible = (len(component) - 1) * (len(component) - 2)
                for node in subgraph:
                    scores[node] = possible - self.compute_s(subgraph, node)
        return scores

    def compute_s(self, G, node):
        """
        Compute the explosive immunization score of a node.

        :param G: The graph.
        :param node: The node.
        :return: The explosive immunization score of the node.
        """
        working_graph = G.copy()
        working_graph.remove_node(node)
        new_components = list(nx.connected_components(working_graph))
        return sum(len(c) * (len(c) - 1) for c in new_components)

    def _effective_degree(self, g):
        # Eq. 2, asynchronous updates as specified in Appendix B.
        # Switching a hub flag strictly decreases the binary potential
        # sum_{(u,v)} h_u h_v - sum_v (base_v-K+0.5) h_v.
        base = {v: sum(g.degree[u] > 1 for u in g[v]) for v in g}
        values = base.copy()
        while True:
            changed = False
            for v in g:
                new = base[v] - sum(values[u] >= self.hub_cutoff for u in g[v])
                changed |= values[v] != new
                values[v] = new
            if not changed:
                return values

    def _reverse(self, g):
        from ..utils.common import require_simple_undirected

        require_simple_undirected(g)
        rng = random.Random(self.seed)
        degree = self._effective_degree(g)
        pending = dict.fromkeys(g)
        active = set()
        sets = nx.utils.UnionFind()
        largest = 0
        order = []
        while pending:
            pool = list(pending)
            if len(pool) > self.candidates:
                pool = rng.sample(pool, self.candidates)

            def score(v):
                roots = {sets[u] for u in g[v] if u in active}
                sizes = sorted((sets.weights[r] for r in roots), reverse=True)
                if largest < sqrt(len(g)):
                    return (degree[v] + sum(sqrt(n) - 1 for n in sizes),)
                # Lexicographic comparison implements the infinitesimal
                # coefficient on the second-largest neighboring cluster.
                if sizes and sizes[0] == largest:
                    return (0, len(sizes), sizes[1] if len(sizes) > 1 else 0)
                return (1,)

            # If no sampled candidate touches a giant cluster, take the
            # first tied candidate, including in disconnected networks.
            v = min(pool, key=score)
            sets.union(v, *(w for w in g[v] if w in active))
            largest = max(largest, sets.weights[sets[v]])
            del pending[v]
            active.add(v)
            order.append(v)
        return order[::-1]
