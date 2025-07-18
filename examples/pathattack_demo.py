#!/usr/bin/env python3
"""
PATHATTACK Demo Script

This script demonstrates how to use the PATHATTACK edge selectors 
integrated into the network dismantling framework.

Example usage:
    python pathattack_demo.py
"""

import networkx as nx
import numpy as np
from network_dismantling.edge_selectors import (
    PathAttackGreedySelector, 
    NaiveEdgeCutSelector,
    EigenScoreCutSelector
)
from network_dismantling.operators import EdgeRemovalOperator
from network_dismantling.dismantler import NetworkDismantler
from network_dismantling.evaluators import DismantlingEvaluator, LCCSizeMetric, RelativeChangeStrategy

try:
    from network_dismantling.edge_selectors import PathAttackLPSelector
    LP_AVAILABLE = True
except ImportError:
    LP_AVAILABLE = False
    print("Warning: Gurobi not available, skipping LP-based PATHATTACK demo")


def create_test_graph():
    """Create a test graph with weights and costs."""
    # Create a simple graph
    G = nx.Graph()
    
    # Add nodes
    nodes = list(range(10))
    G.add_nodes_from(nodes)
    
    # Add edges with weights and costs
    edges = [
        (0, 1, {'weight': 1, 'cost': 1}),
        (0, 2, {'weight': 2, 'cost': 2}),
        (1, 2, {'weight': 1, 'cost': 1}),
        (1, 3, {'weight': 1, 'cost': 1}),
        (2, 3, {'weight': 3, 'cost': 1}),
        (2, 4, {'weight': 1, 'cost': 2}),
        (3, 4, {'weight': 1, 'cost': 1}),
        (3, 5, {'weight': 2, 'cost': 1}),
        (4, 5, {'weight': 1, 'cost': 1}),
        (4, 6, {'weight': 1, 'cost': 3}),
        (5, 6, {'weight': 2, 'cost': 2}),
        (5, 7, {'weight': 1, 'cost': 1}),
        (6, 7, {'weight': 1, 'cost': 1}),
        (6, 8, {'weight': 1, 'cost': 1}),
        (7, 8, {'weight': 1, 'cost': 1}),
        (7, 9, {'weight': 1, 'cost': 1}),
        (8, 9, {'weight': 1, 'cost': 1}),
        (0, 3, {'weight': 4, 'cost': 1}),  # Alternative longer path
        (1, 4, {'weight': 3, 'cost': 1}),  # Alternative longer path
        (2, 5, {'weight': 4, 'cost': 1}),  # Alternative longer path
    ]
    
    G.add_edges_from(edges)
    return G


def demo_pathattack_selectors():
    """Demonstrate PATHATTACK selector usage."""
    print("=== PATHATTACK Edge Selectors Demo ===\n")
    
    # Create test graph
    G = create_test_graph()
    print(f"Created test graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
    
    # Define source, target, and desired path
    source = 0
    target = 9
    desired_path = [0, 1, 3, 5, 7, 9]  # A specific path we want to make shortest
    
    print(f"Source: {source}, Target: {target}")
    print(f"Desired path: {desired_path}")
    
    # Find current shortest path
    current_shortest = nx.shortest_path(G, source, target, weight='weight')
    current_length = nx.shortest_path_length(G, source, target, weight='weight')
    print(f"Current shortest path: {current_shortest}")
    print(f"Current shortest path length: {current_length}")
    
    # Calculate desired path length
    desired_length = sum(G.edges[desired_path[i], desired_path[i+1]]['weight'] 
                        for i in range(len(desired_path)-1))
    print(f"Desired path length: {desired_length}\n")
    
    # Test selectors
    selectors = [
        ("Greedy PATHATTACK", PathAttackGreedySelector(source, target, desired_path, verbose=True)),
        ("Naive Edge Cut", NaiveEdgeCutSelector(source, target, desired_path, verbose=True)),
    ]
    
    # Only test EigenScoreCut if scipy is available
    try:
        import scipy.sparse
        selectors.append(("Eigen Score Cut", EigenScoreCutSelector(source, target, desired_path, verbose=True)))
    except ImportError:
        print("Warning: SciPy not available, skipping Eigen Score Cut demo")
    
    # Only test LP if Gurobi is available
    if LP_AVAILABLE:
        selectors.append(("LP PATHATTACK", PathAttackLPSelector(source, target, desired_path, verbose=True)))
    
    # Test each selector
    for name, selector in selectors:
        print(f"\n{'='*50}")
        print(f"Testing {name}")
        print(f"{'='*50}")
        
        try:
            # Select edges to cut
            edges_to_cut = selector.select(G, num_edges=0)  # num_edges not used
            print(f"Selected {len(edges_to_cut)} edges to cut: {edges_to_cut}")
            
            # Create a copy of the graph and remove selected edges
            G_cut = G.copy()
            for edge in edges_to_cut:
                if G_cut.has_edge(*edge):
                    G_cut.remove_edge(*edge)
            
            # Check if desired path is now shortest
            try:
                new_shortest = nx.shortest_path(G_cut, source, target, weight='weight')
                new_length = nx.shortest_path_length(G_cut, source, target, weight='weight')
                print(f"New shortest path: {new_shortest}")
                print(f"New shortest path length: {new_length}")
                
                if new_shortest == desired_path:
                    print("SUCCESS: Desired path is now the shortest path!")
                else:
                    print("PARTIAL SUCCESS: Desired path is not the shortest, but graph structure changed")
                    
            except nx.NetworkXNoPath:
                print("WARNING: No path exists after cutting edges")
                
        except Exception as e:
            print(f"ERROR: {e}")
    
    print(f"\n{'='*50}")
    print("Demo completed!")


def demo_framework_integration():
    """Demonstrate integration with the network dismantling framework."""
    print("\n=== Framework Integration Demo ===\n")
    
    # Create test graph
    G = create_test_graph()
    
    # Define parameters
    source = 0
    target = 9
    desired_path = [0, 1, 3, 5, 7, 9]
    
    print(f"Testing framework integration with Greedy PATHATTACK...")
    
    # Create selector and operator
    selector = PathAttackGreedySelector(source, target, desired_path, verbose=False)
    operator = EdgeRemovalOperator()
    
    # Create dismantler
    dismantler = NetworkDismantler(selector=selector, operator=operator)
    
    # Run dismantling
    print("Running dismantling process...")
    result_graph, removed_elements = dismantler.dismantle(G, num_elements=0)
    
    print(f"Removed {len(removed_elements)} edges: {removed_elements}")
    print(f"Result graph has {result_graph.number_of_edges()} edges")
    
    # Evaluate result
    evaluator = DismantlingEvaluator([LCCSizeMetric()], RelativeChangeStrategy())
    evaluation = evaluator.evaluate(G, result_graph)
    
    print(f"Evaluation results: {evaluation}")
    
    # Check if desired path is shortest
    try:
        new_shortest = nx.shortest_path(result_graph, source, target, weight='weight')
        if new_shortest == desired_path:
            print("SUCCESS: Framework integration successful - desired path is shortest!")
        else:
            print(f"Result: New shortest path is {new_shortest}")
    except nx.NetworkXNoPath:
        print("WARNING: No path exists after dismantling")


if __name__ == "__main__":
    demo_pathattack_selectors()
    demo_framework_integration()
