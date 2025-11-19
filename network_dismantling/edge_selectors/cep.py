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

import networkx as nx
import numpy as np
from typing import List, Tuple, Any, Set, Optional, Dict
from collections import defaultdict
from .edge_selector import EdgeSelector


class CEP(EdgeSelector):
    """
    Community-based Edge Percolation (CEP) algorithm for edge-based network dismantling.

    This algorithm uses a divide-and-conquer approach:
    1. Detect communities using Louvain algorithm
    2. Remove all inter-community edges (rapid fragmentation)
    3. Apply explosive percolation within each community

    The explosive percolation uses a gravitational force metric to select
    component pairs to merge, identifying minimal edge sets for dismantling.

    Parameters
    ----------
    dismantling_threshold : float, optional (default=0.01)
        Target relative size of largest connected component (γN)
    use_reordering : bool, optional (default=True)
        Whether to apply importance-based edge reordering heuristic
    community_algorithm : str, optional (default='louvain')
        Community detection algorithm: 'louvain', 'leiden', or 'infomap'
    random_state : int, optional (default=None)
        Random seed for reproducibility

    Attributes
    ----------
    communities_ : dict
        Mapping of nodes to community IDs after detection
    inter_community_edges_ : list
        Inter-community edges removed in Stage 1
    intra_community_edges_ : dict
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
    >>> selector = CEP(dismantling_threshold=0.01)
    >>>
    >>> # Select critical edges for removal
    >>> edges_to_remove = selector.select(G, num_edges=10)
    >>>
    >>> # Remove edges and measure fragmentation
    >>> G_dismantled = G.copy()
    >>> G_dismantled.remove_edges_from(edges_to_remove)
    >>> lcc_size = len(max(nx.connected_components(G_dismantled), key=len))
    >>> print(f"LCC size after removing {len(edges_to_remove)} edges: {lcc_size}")

    References
    ----------
    .. [1] Min Wu, Bitao Dai, Wu Shi, Jianhong Mou, Suoyi Tan, Stefano Boccaletti,
           Xin Lu. "Network dismantling with community-based edge percolation."
           Information Processing and Management, Volume 63 (2026), Article 104295.
           DOI: 10.1016/j.ipm.2025.104295
    """

    def __init__(
        self,
        dismantling_threshold: float = 0.01,
        use_reordering: bool = True,
        community_algorithm: str = 'louvain',
        random_state: Optional[int] = None
    ):
        self.dismantling_threshold = dismantling_threshold
        self.use_reordering = use_reordering
        self.community_algorithm = community_algorithm
        self.random_state = random_state

        # Internal state
        self.communities_ = None
        self.inter_community_edges_ = []
        self.intra_community_edges_ = defaultdict(list)

    def select(self, G: nx.Graph, num_edges: int) -> List[Tuple[Any, Any]]:
        """
        Select edges using Community-based Edge Percolation algorithm.

        Parameters
        ----------
        G : nx.Graph
            Input graph (undirected)
        num_edges : int
            Number of edges to select for removal

        Returns
        -------
        List[Tuple[Any, Any]]
            List of selected edges
        """
        if G.is_directed():
            raise ValueError("CEP algorithm only supports undirected graphs")

        if num_edges <= 0:
            return []

        # Reset internal state
        self.communities_ = None
        self.inter_community_edges_ = []
        self.intra_community_edges_ = defaultdict(list)

        # Phase 1: Cluster Partitioning
        self.communities_ = self._detect_communities(G)
        inter_edges = self._get_inter_community_edges(G)
        self.inter_community_edges_ = inter_edges

        # If we have enough inter-community edges, we're done
        if len(inter_edges) >= num_edges:
            return inter_edges[:num_edges]

        # Phase 2: Cluster Dismantling - apply explosive percolation to each community
        removal_set = list(inter_edges)  # Start with all inter-community edges
        remaining_budget = num_edges - len(removal_set)

        if remaining_budget <= 0:
            return removal_set

        # Get subgraphs for each community
        communities_dict = self._get_community_subgraphs(G)

        # Target threshold for each community
        gamma_N = self.dismantling_threshold * G.number_of_nodes()

        # Apply explosive percolation to each community
        for comm_id, subgraph in communities_dict.items():
            if remaining_budget <= 0:
                break

            # Skip trivial communities
            if subgraph.number_of_nodes() <= 2:
                continue

            comm_edges = self._explosive_percolation(
                subgraph,
                target_lcc_size=gamma_N,
                max_edges=remaining_budget
            )

            self.intra_community_edges_[comm_id] = comm_edges
            removal_set.extend(comm_edges)
            remaining_budget -= len(comm_edges)

        # Phase 3: Optional Reordering
        if self.use_reordering and len(removal_set) > num_edges:
            removal_set = self._reorder_edges(G, removal_set)

        return removal_set[:num_edges]

    def _detect_communities(self, G: nx.Graph) -> Dict[Any, int]:
        """
        Detect communities in the graph using specified algorithm.

        Parameters
        ----------
        G : nx.Graph
            Input graph

        Returns
        -------
        Dict[Any, int]
            Mapping of node to community ID
        """
        if self.community_algorithm.lower() == 'louvain':
            return self._louvain_communities(G)
        elif self.community_algorithm.lower() == 'leiden':
            return self._leiden_communities(G)
        elif self.community_algorithm.lower() == 'infomap':
            return self._infomap_communities(G)
        else:
            raise ValueError(
                f"Unknown community algorithm: {self.community_algorithm}. "
                f"Supported: 'louvain', 'leiden', 'infomap'"
            )

    def _louvain_communities(self, G: nx.Graph) -> Dict[Any, int]:
        """Detect communities using Louvain algorithm."""
        try:
            import community as community_louvain
        except ImportError:
            try:
                from community import community_louvain
            except ImportError:
                # Try python-louvain
                try:
                    import community.community_louvain as community_louvain
                except ImportError:
                    # Fallback to NetworkX's built-in community detection
                    print("Warning: python-louvain not available, using NetworkX greedy modularity")
                    return self._networkx_greedy_modularity(G)

        partition = community_louvain.best_partition(G, random_state=self.random_state)
        return partition

    def _networkx_greedy_modularity(self, G: nx.Graph) -> Dict[Any, int]:
        """Fallback: use NetworkX's greedy modularity communities."""
        from networkx.algorithms import community as nx_comm

        # Use greedy modularity communities
        communities_list = list(nx_comm.greedy_modularity_communities(G))

        # Convert to dict format
        partition = {}
        for comm_id, comm in enumerate(communities_list):
            for node in comm:
                partition[node] = comm_id

        return partition

    def _leiden_communities(self, G: nx.Graph) -> Dict[Any, int]:
        """Detect communities using Leiden algorithm."""
        try:
            import leidenalg
            import igraph as ig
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
            ig_graph,
            leidenalg.ModularityVertexPartition,
            seed=self.random_state
        )

        # Convert back to NetworkX node IDs
        communities = {}
        for comm_id, members in enumerate(partition):
            for node_idx in members:
                communities[reverse_mapping[node_idx]] = comm_id

        return communities

    def _infomap_communities(self, G: nx.Graph) -> Dict[Any, int]:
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
        if self.random_state is not None:
            im.seed = self.random_state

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

    def _get_inter_community_edges(self, G: nx.Graph) -> List[Tuple[Any, Any]]:
        """
        Get all edges connecting different communities.

        Parameters
        ----------
        G : nx.Graph
            Input graph

        Returns
        -------
        List[Tuple[Any, Any]]
            Inter-community edges
        """
        inter_edges = []
        for u, v in G.edges():
            if self.communities_[u] != self.communities_[v]:
                inter_edges.append((u, v))
        return inter_edges

    def _get_community_subgraphs(self, G: nx.Graph) -> Dict[int, nx.Graph]:
        """
        Extract subgraph for each community.

        Parameters
        ----------
        G : nx.Graph
            Input graph

        Returns
        -------
        Dict[int, nx.Graph]
            Mapping of community ID to subgraph
        """
        communities_dict = defaultdict(list)
        for node, comm_id in self.communities_.items():
            communities_dict[comm_id].append(node)

        subgraphs = {}
        for comm_id, nodes in communities_dict.items():
            subgraphs[comm_id] = G.subgraph(nodes).copy()

        return subgraphs

    def _explosive_percolation(
        self,
        G: nx.Graph,
        target_lcc_size: float,
        max_edges: int
    ) -> List[Tuple[Any, Any]]:
        """
        Apply explosive percolation to identify critical edges within a community.

        Uses gravitational force metric to select component pairs for merging:
        F(CCi, CCj) = |CCi| × |CCj| / |E(CCi, CCj)|

        Secondary criterion for ties: minimum edge count E(CCi, CCj)

        Parameters
        ----------
        G : nx.Graph
            Community subgraph
        target_lcc_size : float
            Target largest connected component size (γN for full graph)
        max_edges : int
            Maximum number of edges to remove

        Returns
        -------
        List[Tuple[Any, Any]]
            Edges to remove from this community
        """
        # Initialize: create edgeless graph with all nodes
        C_prime = nx.Graph()
        C_prime.add_nodes_from(G.nodes())

        removal_set = []
        all_edges = list(G.edges())

        # Build initial connected components (all isolated nodes)
        components = [{node} for node in G.nodes()]
        component_map = {node: i for i, comp in enumerate(components) for node in comp}

        # Iteratively merge components until target LCC size reached
        while len(removal_set) < max_edges:
            # Check current LCC size
            current_lcc = max((len(c) for c in components), default=0)
            if current_lcc > target_lcc_size:
                # Target reached, undo last merge if any
                if removal_set:
                    # Keep edges that were added before target was exceeded
                    pass
                break

            # Find best component pair to merge
            best_pair = None
            best_force = float('inf')
            best_edge_count = float('inf')
            best_edges = None

            for u, v in all_edges:
                # Skip if already in C_prime
                if C_prime.has_edge(u, v):
                    continue

                comp_u = component_map[u]
                comp_v = component_map[v]

                # Skip if in same component
                if comp_u == comp_v:
                    continue

                # Calculate gravitational force
                size_u = len(components[comp_u])
                size_v = len(components[comp_v])

                # Find all edges between these two components
                bridging_edges = []
                for edge in all_edges:
                    e_u, e_v = edge
                    if (component_map[e_u] == comp_u and component_map[e_v] == comp_v) or \
                       (component_map[e_u] == comp_v and component_map[e_v] == comp_u):
                        if not C_prime.has_edge(e_u, e_v):
                            bridging_edges.append(edge)

                if not bridging_edges:
                    continue

                edge_count = len(bridging_edges)
                force = (size_u * size_v) / edge_count

                # Select pair with minimum force (primary criterion)
                # If tied, use minimum edge count (secondary criterion)
                if force < best_force or (force == best_force and edge_count < best_edge_count):
                    best_force = force
                    best_edge_count = edge_count
                    best_pair = (comp_u, comp_v)
                    best_edges = bridging_edges

            # No more pairs to merge
            if best_pair is None:
                break

            # Merge the selected component pair
            comp_u, comp_v = best_pair

            # Add bridging edges to C_prime
            for edge in best_edges:
                C_prime.add_edge(*edge)
                removal_set.append(edge)

            # Merge components
            merged_comp = components[comp_u] | components[comp_v]
            new_comp_id = min(comp_u, comp_v)
            old_comp_id = max(comp_u, comp_v)

            # Update component map
            for node in merged_comp:
                component_map[node] = new_comp_id

            # Update components list
            components[new_comp_id] = merged_comp
            if old_comp_id < len(components):
                components[old_comp_id] = set()  # Empty the old component

        return removal_set

    def _reorder_edges(
        self,
        G: nx.Graph,
        edges: List[Tuple[Any, Any]]
    ) -> List[Tuple[Any, Any]]:
        """
        Reorder edges based on importance score heuristic.

        Importance score for a component: S(CC) = |CC| / |e(CC)|
        where |CC| is component size and |e(CC)| is number of edges in component.

        Parameters
        ----------
        G : nx.Graph
            Original graph
        edges : List[Tuple[Any, Any]]
            Edges to reorder

        Returns
        -------
        List[Tuple[Any, Any]]
            Reordered edges
        """
        # Create graph with edges removed
        G_temp = G.copy()
        G_temp.remove_edges_from(edges)

        # Calculate importance score for each edge
        edge_scores = []

        for edge in edges:
            # Temporarily add edge back
            G_temp.add_edge(*edge)

            # Find components connected by this edge
            u, v = edge
            try:
                # Check if edge connects different components
                if nx.has_path(G_temp, u, v):
                    # Find the component containing this edge
                    component = nx.node_connected_component(G_temp, u)
                    comp_size = len(component)
                    comp_edges = G_temp.subgraph(component).number_of_edges()

                    if comp_edges > 0:
                        importance = comp_size / comp_edges
                    else:
                        importance = 0.0
                else:
                    importance = 0.0
            except:
                importance = 0.0

            edge_scores.append((edge, importance))

            # Remove edge again
            G_temp.remove_edge(*edge)

        # Sort edges by importance (descending order)
        edge_scores.sort(key=lambda x: x[1], reverse=True)

        return [edge for edge, _ in edge_scores]

    def get_community_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about detected communities and edge removal.

        Returns
        -------
        Dict[str, Any]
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
