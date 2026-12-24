"""Wu et al. (2025), Algorithms 1 and 2, doi:10.1088/2632-072X/adfff1."""

import random
from collections.abc import Hashable

import networkx as nx

from .._api import legacy_attribute, renamed_keywords, selection
from ..utils.common import require_simple_undirected
from .node_selector import NodeSelector


def _objective(graph):
    """Compile the topology once, then evaluate Eq. 1 by reverse insertion."""
    nodes = list(graph)
    ids = {v: i for i, v in enumerate(nodes)}
    adj = [[ids[u] for u in graph[v]] for v in nodes]
    n = len(nodes)

    def evaluate(order):
        # Negative parent entries represent roots and store negated sizes.
        parent = [None] * n
        largest = area = 0
        for v in reversed(order):
            area += largest
            root = v
            parent[v] = -1
            for u in adj[v]:
                if parent[u] is None:
                    continue
                while parent[u] >= 0:
                    u = parent[u]
                if root == u:
                    continue
                if parent[u] < parent[root]:
                    root, u = u, root
                parent[root] += parent[u]
                parent[u] = root
            largest = max(largest, -parent[root])
        return area / (n * n) if n else 0.0

    return nodes, evaluate


class _Search(NodeSelector):
    random_state = legacy_attribute("seed")
    action_space = ("swap", "shift", "reverse")

    def __init__(self, max_iterations, seed):
        self.max_iterations = max_iterations
        self.seed = seed
        self._rng = random.Random(seed)

    def _apply_operator(self, pi, action):
        result = pi.copy()
        if len(result) < 2:
            return result
        i, j = self._rng.sample(range(len(result)), 2)
        if action == 0:
            result[i], result[j] = result[j], result[i]
        elif action == 1:
            result.insert(j, result.pop(i))
        else:
            i, j = sorted((i, j))
            result[i : j + 1] = reversed(result[i : j + 1])
        return result

    @selection("num_nodes")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Search full permutations on a simple undirected graph and return the best
        prefix.
        """
        if not G:
            return []
        require_simple_undirected(G)
        nodes, cost = _objective(G)
        self._rng = random.Random(self.seed)
        self._reset()
        # The neighborhood covers the complete permutation even for small budgets.
        current = sorted(range(len(nodes)), key=lambda i: -G.degree[nodes[i]])
        value = cost(current)
        for _ in range(self.max_iterations):
            action = self._choose()
            proposal = self._apply_operator(current, action)
            score = cost(proposal)
            self._observe(action, value, score)
            if score < value:
                current, value = proposal, score
        order = [nodes[i] for i in current]
        return order[:budget]


class MHRL(_Search):
    """Q-learning over sequence operators. State uses the last proposal.

    For the Table 6 ablations, pass a nonempty subset of ("swap", "shift",
    "reverse") as operators. Action IDs are stable across all subsets.
    """

    Q_table = legacy_attribute("q_table")

    @renamed_keywords(random_state="seed")
    def __init__(
        self,
        max_iterations=4000,
        alpha=0.1,
        gamma=0.9,
        epsilon=0.3,
        seed=None,
        sigma=0.7,
        *,
        operators=None,
    ):
        super().__init__(max_iterations, seed)
        names = self.action_space if operators is None else tuple(operators)
        if (
            not names
            or len(set(names)) != len(names)
            or not set(names) <= set(self.action_space)
        ):
            raise ValueError("Expected distinct operators from swap, shift, reverse")
        self._actions = tuple(
            i for i, name in enumerate(self.action_space) if name in names
        )
        self.action_space = tuple(self.action_space[i] for i in self._actions)
        self.alpha, self.gamma, self.epsilon, self.sigma = alpha, gamma, epsilon, sigma
        self._reset()

    def _reset(self):
        self.state = 2
        self.q_table = {s: dict.fromkeys(self._actions, 0.0) for s in range(3)}

    def _choose(self):
        values = self.q_table[self.state]
        if self._rng.random() < self.epsilon:
            return self._rng.choice(self._actions)
        best = max(values.values())
        return self._rng.choice([a for a in values if values[a] == best])

    def _observe(self, action, value, score):
        ratio = value / score if score else 1.0
        following = 0 if ratio < self.sigma else 1 if ratio < 1 else 2
        old = self.q_table[self.state][action]
        reward = value - score
        future = max(self.q_table[following].values())
        self.q_table[self.state][action] += self.alpha * (
            reward + self.gamma * future - old
        )
        self.state = following


class AMH(_Search):
    """Select moves by relative success frequency (Algorithm 1)."""

    @renamed_keywords(random_state="seed")
    def __init__(self, max_iterations=2000, seed=None):
        super().__init__(max_iterations, seed)
        self._reset()

    def _reset(self):
        self.success_counts = [0] * 3
        self.failure_counts = [0] * 3

    def _choose(self):
        weights = [
            s / (s + f) if s + f else 1 / 3
            for s, f in zip(self.success_counts, self.failure_counts)
        ]
        return self._rng.choices(range(3), weights=weights if sum(weights) else None)[0]

    def _observe(self, action, value, score):
        counts = self.success_counts if score < value else self.failure_counts
        counts[action] += 1
