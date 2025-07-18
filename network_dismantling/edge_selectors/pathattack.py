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

import gurobipy as gp
from gurobipy import GRB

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
            num_edges: Number of edges to select (not used in this algorithm)
            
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
        
        return self._pathattack_lp(G)
    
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
        
        # Setup optimization
        zeros = np.zeros(M)
        ones = np.ones(M)
        max_length = np.dot(w, xp)  # Length of desired path
        
        # Create Gurobi model
        mod = gp.Model('pathattack_lp')
        if not self.verbose:
            mod.setParam('OutputFlag', 0)
        
        # Decision variables
        delta = mod.addMVar(shape=M, vtype=GRB.CONTINUOUS, name="delta")
        
        # Constraints
        mod.addConstr(delta <= ones, "deltaUpper")
        mod.addConstr(delta >= zeros, "deltaLower")
        mod.addConstr(xp @ delta == 0, "dontCutDesiredPath")
        
        # Objective: minimize cost
        mod.setObjective(delta @ c, GRB.MINIMIZE)
        
        # Iterative constraint generation
        done = False
        nConst = 0
        
        while not done:
            if self.verbose:
                print('Optimizing...')
            
            mod.optimize()
            
            if mod.status != GRB.OPTIMAL:
                if self.verbose:
                    print(f"Optimization failed with status {mod.status}")
                break
            
            deltaHat = np.array(delta.X)
            
            if self.verbose:
                print('Finding violating constraints...')
            
            # Find new shortest paths that are not sufficiently cut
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
                done = True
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
                    mod.addConstr(xHat @ delta >= 1, f"path_constraint_{nConst}")
        
        # Randomized rounding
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
            num_edges: Number of edges to select (not used in this algorithm)
            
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
        
        return self._pathattack_greedy(G)
    
    def _normalize_edge(self, edge: Tuple[Any, Any]) -> Tuple[Any, Any]:
        """Normalize edge representation for undirected graphs."""
        u, v = edge
        return (u, v) if u < v else (v, u)
    
    def _get_edge_weight(self, G: nx.Graph, u: Any, v: Any) -> float:
        """Get edge weight handling both directions."""
        if G.has_edge(u, v):
            return G.edges[(u, v)].get('weight', 1.0)
        elif G.has_edge(v, u):
            return G.edges[(v, u)].get('weight', 1.0)
        else:
            raise KeyError(f"Edge {(u, v)} not found in graph")
    
    def _pathattack_greedy(self, G: nx.Graph) -> List[Tuple[Any, Any]]:
        """
        Run the greedy PATHATTACK algorithm.
        
        Args:
            G: NetworkX graph with weights and costs on each edge
            
        Returns:
            List of edges to cut
        """
        start_time = time.time()
        
        # Get normalized edges from desired path
        desired_edges = set()
        for i in range(len(self.desired_path) - 1):
            edge = self._normalize_edge((self.desired_path[i], self.desired_path[i + 1]))
            desired_edges.add(edge)
        
        # Calculate minimum length (desired path length)
        min_length = 0
        for i in range(len(self.desired_path) - 1):
            min_length += self._get_edge_weight(G, self.desired_path[i], self.desired_path[i + 1])
        
        done = False
        edge_to_path = {}
        path_to_edge = {}
        all_cut_edges = []  # Fixed: Initialize outside the main loop
        
        while not done:
            if self.verbose:
                print(f'Total cut edges so far: {len(all_cut_edges)}')
            
            # Create temporary graph with current cuts
            cut_graph = G.copy()
            for e in all_cut_edges:
                if cut_graph.has_edge(e[0], e[1]):
                    cut_graph.remove_edge(e[0], e[1])
            
            # Clear mappings for this iteration
            edge_to_path.clear()
            path_to_edge.clear()
            
            # Find shortest paths that are not longer than desired path
            ctr = 0
            try:
                sps = nx.shortest_simple_paths(cut_graph, self.source, self.target, weight="weight")
            except nx.NetworkXNoPath:
                if self.verbose:
                    print("No path exists after cutting edges")
                break
            
            while ctr < self.batch_size:
                try:
                    path = next(sps)
                except StopIteration:
                    if self.verbose:
                        print("No more paths available")
                    if ctr == 0:
                        done = True
                    break
                
                # Calculate path length
                path_length = 0
                try:
                    for i in range(len(path) - 1):
                        path_length += self._get_edge_weight(cut_graph, path[i], path[i + 1])
                except KeyError:
                    continue
                
                if path_length > min_length:
                    if self.verbose:
                        print("All remaining paths are longer than desired path")
                    if ctr == 0:
                        done = True
                    break
                
                if path == self.desired_path:
                    if self.verbose:
                        print('Found desired path, skipping...')
                    continue
                
                # Convert path to hashable string
                path_str = str(path)
                if path_str in path_to_edge:
                    if self.verbose:
                        print(f"Path {path} already processed")
                    continue
                
                # Add edges to path mapping
                path_to_edge[path_str] = []
                for j in range(len(path) - 1):
                    e = self._normalize_edge((path[j], path[j + 1]))
                    
                    if e not in edge_to_path:
                        edge_to_path[e] = []
                    edge_to_path[e].append(path)
                    path_to_edge[path_str].append(e)
                
                ctr += 1
            
            if not edge_to_path:
                done = True
                continue
            
            # Calculate metrics for edge selection
            n_paths = {}
            paths_per_cost = {}
            edge_to_path_copy = {}
            
            for e in edge_to_path:
                n_paths[e] = len(edge_to_path[e])
                # Get cost handling both edge directions
                if G.has_edge(e[0], e[1]):
                    cost = G.edges[e]['cost']
                else:
                    cost = G.edges[(e[1], e[0])]['cost']
                paths_per_cost[e] = n_paths[e] / cost
                edge_to_path_copy[e] = edge_to_path[e].copy()
            
            # Select edges greedily by paths per cost, avoiding desired path edges
            iteration_cut_edges = []  # Fixed: Separate list for this iteration
            
            while True:
                max_edge = None
                for e, _ in sorted(paths_per_cost.items(), key=lambda item: item[1], reverse=True):
                    if e in desired_edges:
                        continue
                    if n_paths[e] > 0:
                        max_edge = e
                        break
                
                if max_edge is None:
                    break
                
                iteration_cut_edges.append(max_edge)
                paths_being_removed = edge_to_path_copy[max_edge].copy()
                
                # Update counts for all affected edges
                for p in paths_being_removed:
                    for e in path_to_edge[str(p)]:
                        if e in n_paths:
                            n_paths[e] -= 1
                            if G.has_edge(e[0], e[1]):
                                cost = G.edges[e]['cost']
                            else:
                                cost = G.edges[(e[1], e[0])]['cost']
                            paths_per_cost[e] = n_paths[e] / cost if cost > 0 else 0
                            if p in edge_to_path_copy.get(e, []):
                                edge_to_path_copy[e].remove(p)
            
            # Add edges from this iteration to total
            all_cut_edges.extend(iteration_cut_edges)
        
        if self.verbose:
            algorithm_time = time.time() - start_time
            print(f"Algorithm completed in {algorithm_time:.2f} seconds")
            print(f"Edges cut: {len(all_cut_edges)}")
        
        return all_cut_edges

