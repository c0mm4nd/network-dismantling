"""
Community-based Edge Percolation (CEP) Algorithm

This module implements the CEP algorithm from:
"Network dismantling with community-based edge percolation"
by Min Wu, Bitao Dai, Wu Shi, et al. (2026)

The CEP algorithm combines community detection with explosive percolation to
identify critical edges for network dismantling. It operates in two stages:

1. **Cluster Partitioning**: Detect communities and remove inter-community edges
2. **Cluster Dismantling**: Apply explosive percolation within each community

Key Innovation: Reinterprets network-level dismantling as cluster-level dismantling,
achieving state-of-the-art performance with improvements up to 67% in Schneider R.

Time Complexity: O(N²/K log(N/K)) to O(N² log N) where K = number of communities
"""

from collections import defaultdict
from collections.abc import Hashable
from heapq import heappop, heappush
from typing import Any, Optional

import networkx as nx

from .._api import legacy_attribute, renamed_keywords, selection
from .edge_selector import EdgeSelector


class CEP(EdgeSelector):
    """
    Community-based Edge Percolation (CEP) algorithm for edge-based network dismantling.

    The divide-and-conquer procedure follows Wu et al. [1]_.

    1. Detect communities using Louvain algorithm
    2. Remove all inter-community edges (rapid fragmentation)
    3. Apply explosive percolation within each community

    The explosive percolation uses a gravitational force metric to select
    component pairs to merge, identifying minimal edge sets for dismantling.

    Parameters
    ----------
    target_fraction : float, optional (default=0.01)
        Target relative size of largest connected component (γN)
    use_reordering : bool, optional (default=True)
        Whether to apply importance-based edge reordering heuristic
    community_algorithm : str, optional (default='louvain')
        Community detection algorithm: 'louvain', 'leiden', or 'infomap'
    seed : int, optional (default=None)
        Random seed for reproducibility

    Attributes
    ----------
    ``communities_`` : dict
        Mapping of nodes to community IDs after detection
    ``inter_community_edges_`` : list
        Inter-community edges removed in Stage 1
    ``intra_community_edges_`` : dict
        Intra-community edges removed in Stage 2 per community

    Examples
    --------
    >>> from network_dismantling.edge_selectors import CEP
    >>> import networkx as nx
    >>>
    >>> # Create a network with community structure
    >>> G = nx.karate_club_graph()
    >>>
    >>> # Initialize CEP selector
    >>> selector = CEP(target_fraction=0.01)
    >>>
    >>> # Select critical edges for removal
    >>> edges_to_remove = selector.select(G, budget=10)
    >>>
    >>> # Remove edges and measure fragmentation
    >>> G_dismantled = G.copy()
    >>> G_dismantled.remove_edges_from(edges_to_remove)
    >>> lcc_size = len(max(nx.connected_components(G_dismantled), key=len))
    >>> assert len(edges_to_remove) == 10 and lcc_size <= len(G)

    References
    ----------
    .. [1] Min Wu, Bitao Dai, Wu Shi, Jianhong Mou, Suoyi Tan, Stefano Boccaletti,
           Xin Lu. "Network dismantling with community-based edge percolation."
           Information Processing and Management, Volume 63 (2026), Article 104295.
           DOI: 10.1016/j.ipm.2025.104295
    """

    random_state = legacy_attribute("seed")
    dismantling_threshold = legacy_attribute("target_fraction")

    @renamed_keywords(random_state="seed", dismantling_threshold="target_fraction")
    def __init__(
        self,
        target_fraction: float = 0.01,
        use_reordering: bool = True,
        community_algorithm: str = "louvain",
        seed: Optional[int] = None,
    ):
        self.target_fraction = target_fraction
        self.use_reordering = use_reordering
        self.community_algorithm = community_algorithm
        self.seed = seed

        # Internal state
        self.communities_ = None
        self.inter_community_edges_ = []
        self.intra_community_edges_ = defaultdict(list)

    @selection("num_edges", edges=True)
    def select(self, G: nx.Graph, budget: int) -> list[tuple[Hashable, Hashable]]:
        """Return up to budget edge pairs in removal order.

        Cut intercommunity edges first. Split communities larger than
        target_fraction times the original number of vertices.
        """
        if G.is_directed():
            raise ValueError("CEP algorithm only supports undirected graphs")

        if not 0 < self.target_fraction <= 1:
            raise ValueError("Expected a threshold in (0, 1]")
        if not G.number_of_edges():
            return []
        self.communities_ = self._detect_communities(G)
        self.inter_community_edges_ = self._get_inter_community_edges(G)
        self.intra_community_edges_ = {}
        limit = self.target_fraction * len(G)
        cuts = list(self.inter_community_edges_)
        for key, part in self._get_community_subgraphs(G).items():
            if len(part) > limit:
                edges = self._explosive_percolation(part, max(1, limit))
                if self.use_reordering:
                    edges = self._reorder_edges(part, edges)
                self.intra_community_edges_[key] = edges
                cuts.extend(edges)
        return cuts[:budget]

    def _detect_communities(self, G: nx.Graph) -> dict[Hashable, int]:
        """
        Detect communities in the graph using specified algorithm.

        Parameters
        ----------
        G : nx.Graph
            Input graph

        Returns
        -------
        dict[Hashable, int]
            Mapping of node to community ID
        """
        if self.community_algorithm.lower() == "louvain":
            return self._louvain_communities(G)
        elif self.community_algorithm.lower() == "leiden":
            return self._leiden_communities(G)
        elif self.community_algorithm.lower() == "infomap":
            return self._infomap_communities(G)
        else:
            raise ValueError(
                f"Unknown community algorithm: {self.community_algorithm}. "
                f"Supported: 'louvain', 'leiden', 'infomap'"
            )

    def _louvain_communities(self, G: nx.Graph) -> dict[Hashable, int]:
        """Detect communities using Louvain algorithm."""
        groups = nx.community.louvain_communities(
            G, weight=None, seed=self.seed
        )
        return {v: i for i, group in enumerate(groups) for v in group}

    def _leiden_communities(self, G: nx.Graph) -> dict[Hashable, int]:
        """Detect communities using Leiden algorithm."""
        try:
            import igraph as ig
            import leidenalg
        except ImportError:
            raise ImportError(
                "Leiden algorithm requires leidenalg and igraph packages. "
                "Install with: pip install leidenalg python-igraph"
            )

        # Convert NetworkX to igraph
        mapping = {node: i for i, node in enumerate(G.nodes())}
        reverse_mapping = {i: node for node, i in mapping.items()}

        edges = [(mapping[u], mapping[v]) for u, v in G.edges()]
        ig_graph = ig.Graph(edges=edges)

        # Run Leiden algorithm
        partition = leidenalg.find_partition(
            ig_graph, leidenalg.ModularityVertexPartition, seed=self.seed
        )

        # Convert back to NetworkX node IDs
        communities = {}
        for comm_id, members in enumerate(partition):
            for node_idx in members:
                communities[reverse_mapping[node_idx]] = comm_id

        return communities

    def _infomap_communities(self, G: nx.Graph) -> dict[Hashable, int]:
        """Detect communities using Infomap algorithm."""
        try:
            from infomap import Infomap
        except ImportError:
            raise ImportError(
                "Infomap algorithm requires infomap package. "
                "Install with: pip install infomap"
            )

        # Create Infomap instance
        im = Infomap(silent=True)
        if self.seed is not None:
            im.seed = self.seed

        # Add edges to Infomap
        mapping = {node: i for i, node in enumerate(G.nodes())}
        reverse_mapping = {i: node for node, i in mapping.items()}

        for u, v in G.edges():
            im.add_link(mapping[u], mapping[v])

        # Run Infomap
        im.run()

        # Extract communities
        communities = {}
        for node_id in im.tree:
            if node_id.is_leaf:
                node_idx = node_id.node_id
                comm_id = node_id.module_id
                communities[reverse_mapping[node_idx]] = comm_id

        return communities

    def _get_inter_community_edges(self, G: nx.Graph) -> list[tuple[Hashable, Hashable]]:
        """
        Get all edges connecting different communities.

        Parameters
        ----------
        G : nx.Graph
            Input graph

        Returns
        -------
        list[tuple[Hashable, Hashable]]
            Inter-community edges
        """
        inter_edges = []
        for u, v in G.edges():
            if self.communities_[u] != self.communities_[v]:
                inter_edges.append((u, v))
        return inter_edges

    def _get_community_subgraphs(self, G: nx.Graph) -> dict[int, nx.Graph]:
        """
        Extract subgraph for each community.

        Parameters
        ----------
        G : nx.Graph
            Input graph

        Returns
        -------
        dict[int, nx.Graph]
            Mapping of community ID to subgraph
        """
        communities_dict = defaultdict(list)
        for node, comm_id in self.communities_.items():
            communities_dict[comm_id].append(node)

        subgraphs = {}
        for comm_id, nodes in communities_dict.items():
            subgraphs[comm_id] = G.subgraph(nodes).copy()

        return subgraphs

    @staticmethod
    def _explosive_percolation(graph, limit):
        """Algorithm 1, lines 10–29. Discard stale component pairs lazily."""
        nodes = list(graph)
        ids = {v: i for i, v in enumerate(nodes)}
        adj = {i: {ids[v]: 1 for v in graph[u]} for i, u in enumerate(nodes)}
        sizes = [1] * len(nodes)
        parent = list(range(len(nodes)))
        queue = []

        def enqueue(i, j):
            count = adj[i][j]
            heappush(
                queue, (sizes[i] * sizes[j] / count, count, i, j, sizes[i], sizes[j])
            )

        for i, neighbors in adj.items():
            for j in neighbors:
                if i < j:
                    enqueue(i, j)
        while queue:
            _, count, i, j, ni, nj = heappop(queue)
            if i not in adj or j not in adj or ni != sizes[i] or nj != sizes[j]:
                continue
            if ni + nj > limit:
                break
            if ni < nj:
                i, j = j, i
            parent[j] = i
            sizes[i] += sizes[j]
            del adj[i][j]
            del adj[j][i]
            for v, weight in adj.pop(j).items():
                del adj[v][j]
                adj[v][i] = adj[i][v] = adj[i].get(v, 0) + weight
            for v in adj[i]:
                enqueue(i, v)

        def root(node):
            v = ids[node]
            while parent[v] != v:
                v = parent[v]
            return v

        return [(u, v) for u, v in graph.edges if root(u) != root(v)]

    @staticmethod
    def _reorder_edges(graph, cuts):
        """Eq. 8. Process shared edges with the highest-scoring component."""
        residual = graph.copy()
        residual.remove_edges_from(cuts)
        components = list(nx.connected_components(residual))
        labels = {v: i for i, c in enumerate(components) for v in c}
        incident = defaultdict(list)
        for i, (u, v) in enumerate(cuts):
            incident[labels[u]].append(i)
            if labels[u] != labels[v]:
                incident[labels[v]].append(i)
        priority = sorted(
            incident, key=lambda i: len(components[i]) / len(incident[i]), reverse=True
        )
        indices = dict.fromkeys(j for i in priority for j in incident[i])
        return [cuts[j] for j in indices]

    def get_community_statistics(self) -> dict[str, Any]:
        """
        Get statistics about detected communities and edge removal.

        Returns
        -------
        dict[str, Any]
            Dictionary containing:
            - num_communities: Number of detected communities
            - inter_community_edges: Number of inter-community edges
            - intra_community_edges: Number of intra-community edges per community
            - modularity: Network modularity if communities are detected
        """
        if self.communities_ is None:
            return {"error": "No communities detected yet. Run select() first."}

        stats = {
            "num_communities": len(set(self.communities_.values())),
            "inter_community_edges": len(self.inter_community_edges_),
            "intra_community_edges": {
                comm_id: len(edges)
                for comm_id, edges in self.intra_community_edges_.items()
            },
        }

        return stats
