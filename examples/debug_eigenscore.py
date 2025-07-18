#!/usr/bin/env python3
"""
Debug script for EigenScore selector behavior.
"""

import networkx as nx
import numpy as np
import sys
import os

# Add the parent directory to the path to import the framework
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from network_dismantling.edge_selectors import (
    PathAttackGreedySelector,
    EigenScoreCutSelector
)


def debug_eigenscore():
    """Debug EigenScore selector behavior."""
    print("=== Debugging EigenScore Selector ===\n")
    
    # Create Karate Club graph
    G = nx.karate_club_graph()
    
    # Set seed for reproducibility
    np.random.seed(42)
    
    # Add weights and costs
    for edge in G.edges():
        G.edges[edge]['weight'] = np.random.uniform(1, 3)
        G.edges[edge]['cost'] = np.random.uniform(1, 2)
    
    source = 0
    target = 33
    
    # Find multiple paths
    all_paths = list(nx.all_simple_paths(G, source, target, cutoff=4))
    print(f"Found {len(all_paths)} paths between {source} and {target}")
    
    # Use a specific path for consistency
    desired_path = [0, 1, 2, 9, 33]  # Same as in the test
    print(f"Desired path: {desired_path}")
    
    # Check initial shortest path
    initial_shortest = nx.shortest_path(G, source, target, weight='weight')
    initial_length = nx.shortest_path_length(G, source, target, weight='weight')
    print(f"Initial shortest path: {initial_shortest} (length: {initial_length:.2f})")
    
    # Calculate desired path length
    desired_length = sum(G.edges[desired_path[i], desired_path[i+1]]['weight'] 
                        for i in range(len(desired_path)-1))
    print(f"Desired path length: {desired_length:.2f}")
    
    print("\n--- Testing EigenScore Selector ---")
    
    # Test EigenScore selector with verbose output
    eigen_selector = EigenScoreCutSelector(source, target, desired_path, verbose=True)
    
    try:
        edges_to_cut = eigen_selector.select(G, 0)
        print(f"\nEigenScore selector cut {len(edges_to_cut)} edges: {edges_to_cut}")
        
        # Apply the cuts
        G_cut = G.copy()
        for edge in edges_to_cut:
            if G_cut.has_edge(*edge):
                G_cut.remove_edge(*edge)
        
        # Check the result
        try:
            new_shortest = nx.shortest_path(G_cut, source, target, weight='weight')
            new_length = nx.shortest_path_length(G_cut, source, target, weight='weight')
            print(f"New shortest path: {new_shortest} (length: {new_length:.2f})")
            
            if new_shortest == desired_path:
                print("✓ EigenScore selector SUCCESS")
            else:
                print("○ EigenScore selector PARTIAL (path changed but not to desired)")
                
                # Find all paths in the modified graph
                all_paths_cut = list(nx.all_simple_paths(G_cut, source, target, cutoff=6))
                print(f"Available paths after cuts: {len(all_paths_cut)}")
                for i, path in enumerate(all_paths_cut[:5]):  # Show first 5 paths
                    path_len = sum(G_cut.edges[path[j], path[j+1]]['weight'] 
                                  for j in range(len(path)-1))
                    print(f"  Path {i+1}: {path} (length: {path_len:.2f})")
                
        except nx.NetworkXNoPath:
            print("✗ EigenScore selector FAILED (no path exists)")
            
    except Exception as e:
        print(f"✗ EigenScore selector ERROR: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n--- Comparing with Greedy Selector ---")
    
    # Test Greedy selector for comparison
    greedy_selector = PathAttackGreedySelector(source, target, desired_path, verbose=True)
    
    try:
        edges_to_cut_greedy = greedy_selector.select(G, 0)
        print(f"Greedy selector cut {len(edges_to_cut_greedy)} edges: {edges_to_cut_greedy}")
        
        # Apply the cuts
        G_cut_greedy = G.copy()
        for edge in edges_to_cut_greedy:
            if G_cut_greedy.has_edge(*edge):
                G_cut_greedy.remove_edge(*edge)
        
        # Check the result
        try:
            new_shortest_greedy = nx.shortest_path(G_cut_greedy, source, target, weight='weight')
            new_length_greedy = nx.shortest_path_length(G_cut_greedy, source, target, weight='weight')
            print(f"New shortest path: {new_shortest_greedy} (length: {new_length_greedy:.2f})")
            
            if new_shortest_greedy == desired_path:
                print("✓ Greedy selector SUCCESS")
            else:
                print("○ Greedy selector PARTIAL")
                
        except nx.NetworkXNoPath:
            print("✗ Greedy selector FAILED (no path exists)")
            
    except Exception as e:
        print(f"✗ Greedy selector ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    debug_eigenscore()
