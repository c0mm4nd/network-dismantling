"""
Meta-Heuristic with Reinforcement Learning (MHRL) Algorithm

Implementation based on:
Wu, M., Shi, W., Guo, F., Dai, B., Mou, J., Tan, S., Lu, X., & Ou, C. (2025).
A reinforcement learning-enhanced meta-heuristic framework for network dismantling.
Journal of Physics: Complexity, 6, 035012.

This algorithm integrates Q-learning into a meta-heuristic framework to automatically
select optimal neighborhood operations for network dismantling.

Key Features:
- First integration of reinforcement learning with meta-heuristics for dismantling
- Three neighborhood operators: Swap, Shift, Reverse
- Q-learning for adaptive operator selection
- Topology-independent approach (less reliant on specific network features)
- Low correlation with existing methods (novel strategy)

Limitations:
- Best suited for small-medium networks (tested up to N≤1133)
- Requires 4000 iterations (computationally intensive)
- Performance varies by network topology (best on ER-like networks)
"""

import networkx as nx
import numpy as np
from typing import List, Tuple, Dict
from tqdm import tqdm
from .node_selector import NodeSelector


class MHRL(NodeSelector):
    """
    Meta-Heuristic with Reinforcement Learning (MHRL) node selector.

    Uses Q-learning to dynamically select among three neighborhood operators
    (Swap, Shift, Reverse) based on evolving network state.

    Parameters
    ----------
    max_iterations : int, optional (default=4000)
        Maximum number of iterations
    alpha : float, optional (default=0.1)
        Q-learning learning rate
    gamma : float, optional (default=0.9)
        Q-learning discount factor
    epsilon : float, optional (default=0.3)
        ε-greedy exploration probability
    random_state : int, optional (default=None)
        Random seed for reproducibility

    Attributes
    ----------
    Q_table : Dict[int, Dict[int, float]]
        Q-values for state-action pairs
    action_space : List[str]
        Available actions: ['swap', 'shift', 'reverse']

    Examples
    --------
    >>> from network_dismantling.node_selectors import MHRL
    >>> import networkx as nx
    >>>
    >>> # Create network
    >>> G = nx.karate_club_graph()
    >>>
    >>> # Initialize MHRL
    >>> selector = MHRL(max_iterations=1000, random_state=42)
    >>>
    >>> # Select nodes
    >>> nodes = selector.select(G, num_nodes=10)

    References
    ----------
    .. [1] Min Wu, Wu Shi, Fengwei Guo, et al.
           "A reinforcement learning-enhanced meta-heuristic framework
           for network dismantling."
           J. Phys. Complex. 6 (2025) 035012.
    """

    def __init__(
        self,
        max_iterations: int = 4000,
        alpha: float = 0.1,
        gamma: float = 0.9,
        epsilon: float = 0.3,
        random_state: int = None
    ):
        super().__init__()
        self.max_iterations = max_iterations
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.random_state = random_state

        # Q-learning components
        self.Q_table: Dict[int, Dict[int, float]] = {}
        self.action_space = ['swap', 'shift', 'reverse']

        # Set random seed
        if random_state is not None:
            np.random.seed(random_state)

    def select(self, G: nx.Graph, num_nodes: int) -> List[int]:
        """
        Select nodes using MHRL algorithm.

        Parameters
        ----------
        G : nx.Graph
            Input graph (undirected)
        num_nodes : int
            Number of nodes to select

        Returns
        -------
        List[int]
            Ordered list of nodes to remove
        """
        if G.number_of_nodes() == 0 or num_nodes == 0:
            return []

        # Initialize Q-table
        self._initialize_q_table()

        # Initialize solution: sort nodes by degree (descending)
        degrees = dict(G.degree())
        pi_current = sorted(degrees.keys(), key=lambda x: degrees[x], reverse=True)
        pi_current = pi_current[:num_nodes]  # Only keep top num_nodes

        # Pad if needed
        if len(pi_current) < num_nodes:
            remaining = [n for n in G.nodes() if n not in pi_current]
            pi_current.extend(remaining[:num_nodes - len(pi_current)])

        # Initialize best solution
        pi_best = pi_current.copy()
        R_best = self._compute_schneider_r(G, pi_best)

        # MHRL iterations
        for iteration in tqdm(range(self.max_iterations), desc="MHRL"):
            # Observe current state
            R_current = self._compute_schneider_r(G, pi_current)
            state = self._get_state(R_current, R_best)

            # Select action using ε-greedy policy
            action = self._select_action(state)

            # Generate neighbor solution
            pi_neighbor = self._apply_operator(pi_current, action)

            # Compute reward
            R_neighbor = self._compute_schneider_r(G, pi_neighbor)
            reward = R_current - R_neighbor

            # Update Q-table
            self._update_q_table(state, action, reward, R_neighbor, R_best)

            # Accept if improved
            if R_neighbor < R_current:
                pi_current = pi_neighbor
                R_current = R_neighbor

                # Update best if better
                if R_current < R_best:
                    pi_best = pi_current.copy()
                    R_best = R_current

        return pi_best

    def _initialize_q_table(self):
        """Initialize Q-table with zeros."""
        # States: 0, 1, 2 based on R ratio
        # Actions: 0 (swap), 1 (shift), 2 (reverse)
        for state in range(3):
            self.Q_table[state] = {action_idx: 0.0 for action_idx in range(len(self.action_space))}

    def _get_state(self, R_current: float, R_best: float) -> int:
        """
        Get discrete state based on R ratio.

        State encoding:
        - State 0: R_neighbor / R_current < 0.9 (significant improvement)
        - State 1: 0.9 ≤ R_neighbor / R_current < 1.0 (moderate improvement)
        - State 2: R_neighbor / R_current ≥ 1.0 (no improvement/worse)

        Parameters
        ----------
        R_current : float
            Current R value
        R_best : float
            Best R value so far

        Returns
        -------
        int
            State index (0, 1, or 2)
        """
        if R_best == 0:
            return 0

        ratio = R_current / R_best

        if ratio < 0.9:
            return 0
        elif ratio < 1.0:
            return 1
        else:
            return 2

    def _select_action(self, state: int) -> int:
        """
        Select action using ε-greedy policy.

        Parameters
        ----------
        state : int
            Current state

        Returns
        -------
        int
            Action index
        """
        if np.random.rand() < self.epsilon:
            # Explore: random action
            return np.random.randint(0, len(self.action_space))
        else:
            # Exploit: best action
            q_values = self.Q_table[state]
            return max(q_values, key=q_values.get)

    def _update_q_table(
        self,
        state: int,
        action: int,
        reward: float,
        R_neighbor: float,
        R_best: float
    ):
        """
        Update Q-table using Q-learning formula.

        Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') - Q(s,a)]

        Parameters
        ----------
        state : int
            Current state
        action : int
            Taken action
        reward : float
            Received reward
        R_neighbor : float
            R value after action
        R_best : float
            Best R value
        """
        # Next state
        next_state = self._get_state(R_neighbor, R_best)

        # Current Q-value
        q_current = self.Q_table[state][action]

        # Max Q-value for next state
        q_next_max = max(self.Q_table[next_state].values())

        # Update Q-value
        q_new = q_current + self.alpha * (reward + self.gamma * q_next_max - q_current)
        self.Q_table[state][action] = q_new

    def _apply_operator(self, pi: List[int], action: int) -> List[int]:
        """
        Apply neighborhood operator to solution.

        Parameters
        ----------
        pi : List[int]
            Current solution (node sequence)
        action : int
            Action index (0: swap, 1: shift, 2: reverse)

        Returns
        -------
        List[int]
            New solution after applying operator
        """
        pi_new = pi.copy()
        n = len(pi_new)

        if n < 2:
            return pi_new

        if action == 0:
            # Swap: exchange positions of two random nodes
            i, j = np.random.choice(n, size=2, replace=False)
            pi_new[i], pi_new[j] = pi_new[j], pi_new[i]

        elif action == 1:
            # Shift: move a node from one position to another
            i = np.random.randint(0, n)
            j = np.random.randint(0, n)
            if i != j:
                node = pi_new.pop(i)
                pi_new.insert(j, node)

        elif action == 2:
            # Reverse: reverse order of a random segment
            if n >= 2:
                i = np.random.randint(0, n - 1)
                j = np.random.randint(i + 1, n + 1)
                pi_new[i:j] = reversed(pi_new[i:j])

        return pi_new

    def _compute_schneider_r(self, G: nx.Graph, pi: List[int]) -> float:
        """
        Compute Schneider R metric for a removal sequence.

        R(π) = Σ_{i=1}^{m} S(i) / m

        where S(i) is the size of largest connected component after
        removing first i nodes from sequence π.

        Parameters
        ----------
        G : nx.Graph
            Original graph
        pi : List[int]
            Node removal sequence

        Returns
        -------
        float
            Schneider R value (lower is better)
        """
        if len(pi) == 0:
            return float(G.number_of_nodes())

        G_temp = G.copy()
        total_lcc = 0.0
        m = len(pi)

        for i, node in enumerate(pi):
            # Remove node if it exists
            if G_temp.has_node(node):
                G_temp.remove_node(node)

            # Compute LCC size
            if G_temp.number_of_nodes() > 0:
                lcc_size = len(max(nx.connected_components(G_temp), key=len))
            else:
                lcc_size = 0

            total_lcc += lcc_size

        R = total_lcc / m if m > 0 else 0.0
        return R


class AMH(NodeSelector):
    """
    Adaptive Meta-Heuristic (AMH) without reinforcement learning.

    Simpler variant of MHRL that uses adaptive probabilities for operator
    selection based on success/failure counts instead of Q-learning.

    Parameters
    ----------
    max_iterations : int, optional (default=2000)
        Maximum number of iterations
    random_state : int, optional (default=None)
        Random seed for reproducibility

    Examples
    --------
    >>> from network_dismantling.node_selectors import AMH
    >>> import networkx as nx
    >>>
    >>> G = nx.karate_club_graph()
    >>> selector = AMH(max_iterations=1000)
    >>> nodes = selector.select(G, num_nodes=10)
    """

    def __init__(self, max_iterations: int = 2000, random_state: int = None):
        super().__init__()
        self.max_iterations = max_iterations
        self.random_state = random_state

        self.action_space = ['swap', 'shift', 'reverse']
        self.success_counts = [0, 0, 0]
        self.failure_counts = [0, 0, 0]

        if random_state is not None:
            np.random.seed(random_state)

    def select(self, G: nx.Graph, num_nodes: int) -> List[int]:
        """Select nodes using adaptive meta-heuristic."""
        if G.number_of_nodes() == 0 or num_nodes == 0:
            return []

        # Initialize solution: degree-based
        degrees = dict(G.degree())
        pi_current = sorted(degrees.keys(), key=lambda x: degrees[x], reverse=True)
        pi_current = pi_current[:num_nodes]

        if len(pi_current) < num_nodes:
            remaining = [n for n in G.nodes() if n not in pi_current]
            pi_current.extend(remaining[:num_nodes - len(pi_current)])

        pi_best = pi_current.copy()
        R_best = self._compute_schneider_r(G, pi_best)

        # Reset counts
        self.success_counts = [1, 1, 1]  # Start with small positive values
        self.failure_counts = [1, 1, 1]

        for iteration in tqdm(range(self.max_iterations), desc="AMH"):
            # Select action based on adaptive probabilities
            action = self._select_action_adaptive()

            # Generate neighbor
            pi_neighbor = self._apply_operator(pi_current, action)

            # Evaluate
            R_neighbor = self._compute_schneider_r(G, pi_neighbor)

            # Accept if improved
            if R_neighbor < self._compute_schneider_r(G, pi_current):
                pi_current = pi_neighbor
                self.success_counts[action] += 1

                if R_neighbor < R_best:
                    pi_best = pi_current.copy()
                    R_best = R_neighbor
            else:
                self.failure_counts[action] += 1

        return pi_best

    def _select_action_adaptive(self) -> int:
        """Select action based on success/failure ratio."""
        # Calculate adaptive probabilities
        probs = []
        total_success = sum(self.success_counts)
        total_failure = sum(self.failure_counts)

        for s, f in zip(self.success_counts, self.failure_counts):
            # Higher success ratio = higher probability
            ratio = s / (s + f) if (s + f) > 0 else 0.33
            probs.append(ratio)

        # Normalize
        total = sum(probs)
        if total > 0:
            probs = [p / total for p in probs]
        else:
            probs = [1/3, 1/3, 1/3]

        # Sample action
        return np.random.choice(len(self.action_space), p=probs)

    def _apply_operator(self, pi: List[int], action: int) -> List[int]:
        """Apply neighborhood operator."""
        pi_new = pi.copy()
        n = len(pi_new)

        if n < 2:
            return pi_new

        if action == 0:  # Swap
            i, j = np.random.choice(n, size=2, replace=False)
            pi_new[i], pi_new[j] = pi_new[j], pi_new[i]
        elif action == 1:  # Shift
            i = np.random.randint(0, n)
            j = np.random.randint(0, n)
            if i != j:
                node = pi_new.pop(i)
                pi_new.insert(j, node)
        elif action == 2:  # Reverse
            if n >= 2:
                i = np.random.randint(0, n - 1)
                j = np.random.randint(i + 1, n + 1)
                pi_new[i:j] = reversed(pi_new[i:j])

        return pi_new

    def _compute_schneider_r(self, G: nx.Graph, pi: List[int]) -> float:
        """Compute Schneider R metric."""
        if len(pi) == 0:
            return float(G.number_of_nodes())

        G_temp = G.copy()
        total_lcc = 0.0
        m = len(pi)

        for node in pi:
            if G_temp.has_node(node):
                G_temp.remove_node(node)

            if G_temp.number_of_nodes() > 0:
                lcc_size = len(max(nx.connected_components(G_temp), key=len))
            else:
                lcc_size = 0

            total_lcc += lcc_size

        return total_lcc / m if m > 0 else 0.0
