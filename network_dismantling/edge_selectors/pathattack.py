"""
PATHATTACK Linear Programming Edge Selector Implementation.

This module implements the Linear Programming-based PATHATTACK algorithm 
for edge selection in network dismantling tasks. The algorithm identifies 
edges to cut to make a desired path the shortest path between two nodes.

Reference:
Miller, Benjamin A., et al. "Attacking shortest paths by cutting edges." 
ACM Transactions on Knowledge Discovery from Data 18.2 (2023): 1-42.
"""

import networkx as nx
import numpy as np
import time
from typing import List, Tuple, Any, Optional, Dict, cast

from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from network_dismantling.utils.common import ensure_graph_attributes, get_edges, get_path_length, randomized_rounding

from .edge_selector import EdgeSelector

class PathAttackLPSelector(EdgeSelector):
    """
    Linear Programming-based PATHATTACK edge selector.
    
    This selector uses linear programming to find the optimal set of edges
    to cut such that a desired path becomes the shortest path between
    source and target nodes.
    """
    
    def __init__(self, source: Any, target: Any, desired_path: List[Any], 
                 batch_size: int = 1, verbose: bool = False):
        """
        Initialize the PathAttack LP selector.
        
        Args:
            source: Source node of the path
            target: Target node of the path
            desired_path: List of nodes representing the desired path
            batch_size: Number of shortest paths to add before retrying optimization
            verbose: Whether to print debug information
        """
        self.source = source
        self.target = target
        self.desired_path = desired_path
        self.batch_size = batch_size
        self.verbose = verbose
        
        # Validate desired path
        if not (desired_path[0] == source and desired_path[-1] == target):
            raise ValueError("Desired path must start at source and end at target")
        
        if len(desired_path) != len(np.unique(desired_path)):
            raise ValueError("Desired path cannot contain cycles")
    
    def select(self, G: nx.Graph, num_edges: int) -> List[Tuple[Any, Any]]:
        """
        Select edges to cut using the LP-based PATHATTACK algorithm.
        
        Args:
            G: Input graph
            num_edges: Maximum cut prefix to return
            
        Returns:
            List of selected edges to cut
        """
        # Ensure graph has required attributes
        G = ensure_graph_attributes(G)
        
        # Validate that desired path exists in graph
        path_edges = get_edges(self.desired_path, directed=False)
        for edge in path_edges:
            if not (G.has_edge(*edge) or G.has_edge(edge[1], edge[0])):
                raise ValueError(f"Edge {edge} from desired path not found in graph")
        
        return self._pathattack_lp(G)[:max(0,num_edges)] if num_edges>0 else []
    
    def _pathattack_lp(self, G: nx.Graph) -> List[Tuple[Any, Any]]:
        """
        Run the linear-programming-based PATHATTACK algorithm.
        
        Args:
            G: NetworkX graph with weights and costs on each edge
            
        Returns:
            List of edges to cut
        """
        start_time = time.time()
        
        # Setup
        E = list(G.edges())  # List of edges
        M = len(E)           # Number of edges
        
        # Create a map from edges to indices in E
        eInd = {}
        for i in range(len(E)):
            # Edges are undirected, so map pairs in both orders
            eInd[E[i]] = i
            eInd[(E[i][1], E[i][0])] = i  # Fixed: Added tuple parentheses
        
        # Make the desired path vector
        xp = np.zeros(len(E))
        for i in range(len(self.desired_path) - 1):
            edge_key = (self.desired_path[i], self.desired_path[i + 1])
            if edge_key in eInd:
                xp[eInd[edge_key]] = 1
            else:
                # Try reverse direction
                edge_key = (self.desired_path[i + 1], self.desired_path[i])
                if edge_key in eInd:
                    xp[eInd[edge_key]] = 1
        
        # Get weights and costs
        weights = nx.get_edge_attributes(G, "weight")
        w = np.array([weights.get(e, 1.0) for e in E])  # Fixed: Added default value
        
        costs = nx.get_edge_attributes(G, "cost")
        c = np.array([costs.get(e, 1.0) for e in E])  # Fixed: Added default value
        
        max_length = np.dot(w, xp)
        bounds = list(zip(np.zeros(M), 1-xp))
        constraints = []
        nConst = 0
        while True:
            result = linprog(
                c,
                A_ub=csr_matrix(constraints) if constraints else None,
                b_ub=-np.ones(nConst) if nConst else None,
                bounds=bounds,
                method="highs",
            )
            if not result.success:
                raise RuntimeError(result.message)
            deltaHat = result.x
            Gtemp = G.copy()
            
            # Remove edges where delta = 1
            for i in np.where(deltaHat >= 0.999999)[0]:  # Fixed: Use threshold instead of exact equality
                Gtemp.remove_edge(E[i][0], E[i][1])
            
            # Find shortest paths
            try:
                P = nx.shortest_simple_paths(Gtemp, self.source, self.target, weight='weight')
            except nx.NetworkXNoPath:
                if self.verbose:
                    print("No path exists after cutting edges")
                break
            
            ctr = 0
            pConst = []  # List to hold new constraints
            
            while ctr < self.batch_size:
                try:
                    p = next(P)
                except StopIteration:
                    if self.verbose:
                        print('No more paths')
                    break
                
                cut = 0     # Accumulated cut vector values along path
                length = 0  # Path length
                
                # Loop over edges on the path
                for i in range(len(p) - 1):
                    edge_key = (p[i], p[i + 1])
                    if edge_key in eInd:
                        ind = eInd[edge_key]
                    else:
                        # Try reverse direction
                        edge_key = (p[i + 1], p[i])
                        ind = eInd[edge_key]
                    
                    cut += deltaHat[ind]
                    length += w[ind]
                
                # If path is too long, stop
                if length > max_length:
                    break
                elif p == self.desired_path:
                    if self.verbose:
                        print('Found desired path, continuing...')
                    continue
                elif cut <= 0.999999:  # Allow for rounding error
                    pConst.append(p)
                    ctr += 1
                
                if self.verbose:
                    print(f'Path {p}: cut={cut:.6f}, length={length:.3f}')
            
            if len(pConst) == 0:
                break
            else:
                # Add new constraints
                for p in pConst:
                    xHat = np.zeros(M)
                    for i in range(len(p) - 1):
                        edge_key = (p[i], p[i + 1])
                        if edge_key in eInd:
                            ind = eInd[edge_key]
                        else:
                            edge_key = (p[i + 1], p[i])
                            ind = eInd[edge_key]
                        xHat[ind] = 1
                    
                    nConst += 1
                    constraints.append(-xHat)
        
        # Randomized rounding
        if not nConst:
            return []
        cutEdges, entropy, nTries = randomized_rounding(
            G, self.source, self.target, E, deltaHat, nConst, 
            self.desired_path, max_length
        )
        
        if self.verbose:
            algorithm_time = time.time() - start_time
            print(f"Algorithm completed in {algorithm_time:.2f} seconds")
            print(f"Constraints added: {nConst}")
            print(f"Edges cut: {len(cutEdges)}")
            print(f"Randomized rounding tries: {nTries}")
        
        return cutEdges


class PathAttackGreedySelector(EdgeSelector):
    """
    Greedy-based PATHATTACK edge selector.
    
    This selector uses a greedy approach to iteratively select edges
    that cut the most alternative paths per unit cost, making the
    desired path the shortest path between source and target.
    """
    
    def __init__(self, source: Any, target: Any, desired_path: List[Any], 
                 batch_size: int = 1, verbose: bool = False):
        """
        Initialize the PathAttack Greedy selector.
        
        Args:
            source: Source node of the path
            target: Target node of the path
            desired_path: List of nodes representing the desired path
            batch_size: Number of shortest paths to consider in each iteration
            verbose: Whether to print debug information
        """
        self.source = source
        self.target = target
        self.desired_path = desired_path
        self.batch_size = batch_size
        self.verbose = verbose
        
        # Validate desired path
        if not (desired_path[0] == source and desired_path[-1] == target):
            raise ValueError("Desired path must start at source and end at target")
        
        if len(desired_path) != len(np.unique(desired_path)):
            raise ValueError("Desired path cannot contain cycles")
    
    def select(self, G: nx.Graph, num_edges: int) -> List[Tuple[Any, Any]]:
        """
        Select edges to cut using the Greedy PATHATTACK algorithm.
        
        Args:
            G: Input graph
            num_edges: Maximum cut prefix to return
            
        Returns:
            List of selected edges to cut
        """
        # Ensure graph has required attributes
        G = ensure_graph_attributes(G)
        
        # Validate that desired path exists in graph
        path_edges = get_edges(self.desired_path, directed=False)
        for edge in path_edges:
            if not (G.has_edge(*edge) or G.has_edge(edge[1], edge[0])):
                raise ValueError(f"Edge {edge} from desired path not found in graph")
        
        return self._pathattack_greedy(G)[:max(0,num_edges)] if num_edges>0 else []
    
    def _normalize_edge(self, edge: Tuple[Any, Any]) -> Tuple[Any, Any]:
        """Normalize edge representation for undirected graphs."""
        u, v = edge
        return (u, v) if u < v else (v, u)
    
    def _pathattack_greedy(self, G: nx.Graph) -> List[Tuple[Any, Any]]:
        """Grow the constraint set and recompute its weighted greedy cover."""
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        protected = {self._normalize_edge(e) for e in nx.utils.pairwise(self.desired_path)}
        bound = nx.path_weight(G, self.desired_path, weight="weight")
        incidence = {}
        paths = set()
        cuts = []
        while True:
            residual = G.copy()
            residual.remove_edges_from(cuts)
            added = 0
            for route in nx.shortest_simple_paths(
                residual, self.source, self.target, weight="weight"
            ):
                if nx.path_weight(G, route, weight="weight") > bound:
                    break
                if route == self.desired_path:
                    continue
                key = tuple(route)
                paths.add(key)
                for pair in nx.utils.pairwise(route):
                    edge = self._normalize_edge(pair)
                    if edge not in protected:
                        incidence.setdefault(edge, set()).add(key)
                added += 1
                if added == self.batch_size:
                    break
            if added == 0:
                return cuts

            # A newly discovered route can make a shared edge preferable to
            # several earlier cuts. Only the constraints persist across rounds.
            uncovered = paths.copy()
            cuts = []
            while uncovered:
                def gain(edge):
                    count = len(incidence[edge] & uncovered)
                    if not count:
                        return 0
                    cost = G.edges[edge]["cost"]
                    return count / cost if cost else float("inf")

                best = max(incidence, key=gain)
                if gain(best) <= 0:
                    raise ValueError("No feasible cut for competing paths")
                cuts.append(best)
                uncovered.difference_update(incidence[best])
            if self.verbose:
                print(f"Covering {len(paths)} routes with {len(cuts)} cuts")
