#!/usr/bin/env python3
"""
Test script for PATHATTACK edge selectors.

This script tests the functionality of the PATHATTACK algorithms
to ensure they work correctly within the network dismantling framework.
"""

import networkx as nx
import numpy as np
import sys
import os

# Add the parent directory to the path to import the framework
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from network_dismantling.edge_selectors import (
    PathAttackGreedySelector,
    NaiveEdgeCutSelector,
    EigenScoreCutSelector
)

try:
    from network_dismantling.edge_selectors import PathAttackLPSelector
    LP_AVAILABLE = True
except ImportError:
    LP_AVAILABLE = False


def create_simple_test_graph():
    """Create a simple test graph for validation."""
    G = nx.Graph()
    
    # Create a diamond-like structure
    edges = [
        (0, 1, {'weight': 1, 'cost': 1}),
        (0, 2, {'weight': 3, 'cost': 1}),  # More expensive path
        (1, 3, {'weight': 1, 'cost': 1}),
        (2, 3, {'weight': 1, 'cost': 1}),
        (0, 3, {'weight': 5, 'cost': 1}),  # Direct but expensive
    ]
    
    G.add_edges_from(edges)
    return G


def test_pathattack_basic():
    """Test basic functionality of PATHATTACK selectors."""
    print("Testing basic PATHATTACK functionality...")
    
    G = create_simple_test_graph()
    source = 0
    target = 3
    desired_path = [0, 2, 3]  # Want this to be the shortest path
    
    # Current shortest path should be [0, 1, 3] with length 2
    current_shortest = nx.shortest_path(G, source, target, weight='weight')
    current_length = nx.shortest_path_length(G, source, target, weight='weight')
    
    print(f"Current shortest: {current_shortest} (length: {current_length})")
    print(f"Desired path: {desired_path} (length: {sum(G.edges[desired_path[i], desired_path[i+1]]['weight'] for i in range(len(desired_path)-1))})")
    
    # Test Greedy selector
    selector = PathAttackGreedySelector(source, target, desired_path, verbose=False)
    try:
        edges_to_cut = selector.select(G, 0)
        print(f"Greedy selector cut edges: {edges_to_cut}")
        
        # Test the result
        G_cut = G.copy()
        for edge in edges_to_cut:
            G_cut.remove_edge(*edge)
        
        new_shortest = nx.shortest_path(G_cut, source, target, weight='weight')
        print(f"New shortest path: {new_shortest}")
        
        if new_shortest == desired_path:
            print("✓ Greedy selector SUCCESS")
        else:
            print("✗ Greedy selector FAILED")
            
    except Exception as e:
        print(f"✗ Greedy selector ERROR: {e}")
    
    # Test Naive selector
    selector = NaiveEdgeCutSelector(source, target, desired_path, verbose=False)
    try:
        edges_to_cut = selector.select(G, 0)
        print(f"Naive selector cut edges: {edges_to_cut}")
        
        # Test the result
        G_cut = G.copy()
        for edge in edges_to_cut:
            G_cut.remove_edge(*edge)
        
        new_shortest = nx.shortest_path(G_cut, source, target, weight='weight')
        print(f"New shortest path: {new_shortest}")
        
        if new_shortest == desired_path:
            print("✓ Naive selector SUCCESS")
        else:
            print("✗ Naive selector FAILED")
            
    except Exception as e:
        print(f"✗ Naive selector ERROR: {e}")
    
    print()


def test_pathattack_with_karate_club():
    """Test PATHATTACK with Karate Club graph."""
    print("Testing PATHATTACK with Karate Club graph...")
    
    G = nx.karate_club_graph()
    
    # Add weights and costs
    for edge in G.edges():
        G.edges[edge]['weight'] = np.random.uniform(1, 3)
        G.edges[edge]['cost'] = np.random.uniform(1, 2)
    
    source = 0
    target = 33
    
    # Find a path that's not the shortest
    all_paths = list(nx.all_simple_paths(G, source, target, cutoff=4))
    if len(all_paths) > 1:
        desired_path = all_paths[1]  # Take the second path
    else:
        desired_path = all_paths[0]  # Fallback to first path
    
    print(f"Using desired path: {desired_path}")
    
    # Test with each selector
    selectors = [
        ("Greedy", PathAttackGreedySelector(source, target, desired_path, verbose=False)),
        ("Naive", NaiveEdgeCutSelector(source, target, desired_path, verbose=False)),
    ]
    
    # Add EigenScore if scipy is available
    try:
        import scipy.sparse
        selectors.append(("EigenScore", EigenScoreCutSelector(source, target, desired_path, verbose=False)))
    except ImportError:
        pass
    
    for name, selector in selectors:
        try:
            edges_to_cut = selector.select(G, 0)
            print(f"{name} selector cut {len(edges_to_cut)} edges")
            
            # Verify result
            G_cut = G.copy()
            for edge in edges_to_cut:
                if G_cut.has_edge(*edge):
                    G_cut.remove_edge(*edge)
            
            try:
                new_shortest = nx.shortest_path(G_cut, source, target, weight='weight')
                if new_shortest == desired_path:
                    print(f"✓ {name} selector SUCCESS")
                else:
                    print(f"○ {name} selector PARTIAL (path changed but not to desired)")
            except nx.NetworkXNoPath:
                print(f"✗ {name} selector FAILED (no path exists)")
                
        except Exception as e:
            print(f"✗ {name} selector ERROR: {e}")
    
    print()


def test_edge_cases():
    """Test edge cases and error conditions."""
    print("Testing edge cases...")
    
    # Test with invalid desired path
    G = create_simple_test_graph()
    source = 0
    target = 3
    invalid_path = [0, 4, 3]  # Node 4 doesn't exist
    
    try:
        selector = PathAttackGreedySelector(source, target, invalid_path)
        edges_to_cut = selector.select(G, 0)
        print("✗ Should have failed with invalid path")
    except Exception as e:
        print(f"✓ Correctly caught invalid path: {e}")
    
    # Test with path that doesn't start/end correctly
    try:
        selector = PathAttackGreedySelector(source, target, [1, 2, 3])  # Doesn't start at source
        print("✗ Should have failed with incorrect start/end")
    except Exception as e:
        print(f"✓ Correctly caught incorrect path: {e}")
    
    # Test with cyclic path
    try:
        selector = PathAttackGreedySelector(source, target, [0, 1, 0, 3])  # Contains cycle
        print("✗ Should have failed with cyclic path")
    except Exception as e:
        print(f"✓ Correctly caught cyclic path: {e}")
    
    print()


def test_graph_without_attributes():
    """Test with graph that doesn't have weight/cost attributes."""
    print("Testing graph without weight/cost attributes...")
    
    G = nx.Graph()
    G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
    
    source = 0
    target = 3
    desired_path = [0, 2, 3]
    
    try:
        selector = PathAttackGreedySelector(source, target, desired_path, verbose=False)
        edges_to_cut = selector.select(G, 0)
        print(f"✓ Successfully handled graph without attributes, cut {len(edges_to_cut)} edges")
    except Exception as e:
        print(f"✗ Failed with graph without attributes: {e}")
    
    print()


if __name__ == "__main__":
    print("=== PATHATTACK Edge Selectors Test Suite ===\n")
    
    test_pathattack_basic()
    test_pathattack_with_karate_club()
    test_edge_cases()
    test_graph_without_attributes()
    
    print("=== Test Suite Complete ===")
