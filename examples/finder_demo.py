#!/usr/bin/env python3
"""
FINDER (FInding key players in complex Networks through DEep Reinforcement learning)
Algorithm Comprehensive Example and Performance Demonstration.

This script demonstrates the usage of the FINDER algorithm:
- FINDER: Deep reinforcement learning approach using DQN for network dismantling

The algorithm uses Deep Q-Networks to learn optimal node selection policies
through interaction with network environments and compares its performance 
with traditional dismantling strategies.
"""

import networkx as nx
import time
import sys
import os

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from network_dismantling.node_selectors import (
    FINDER,
    Degree,
    Betweenness,
    CollectiveInfluence,
)
from network_dismantling.dismantler import NetworkDismantler
from network_dismantling.operators import NodeRemovalOperator
from network_dismantling.evaluators import DismantlingEvaluator, LCCSizeMetric


def create_test_graphs():
    """Create various test graphs for comprehensive evaluation."""
    graphs = {
        "Karate Club": nx.karate_club_graph(),
        "Small World": nx.watts_strogatz_graph(50, 6, 0.3),
        "Random Graph": nx.erdos_renyi_graph(100, 0.1),
        "Scale-Free": nx.barabasi_albert_graph(80, 3),
        "Grid": nx.grid_2d_graph(10, 10),
    }

    # Convert grid graph to have integer node labels
    grid = graphs["Grid"]
    mapping = {node: i for i, node in enumerate(grid.nodes())}
    graphs["Grid"] = nx.relabel_nodes(grid, mapping)

    return graphs


def benchmark_selectors(graph, graph_name, num_nodes=10):
    """Benchmark different node selectors on a given graph."""

    print(f"\n{'='*60}")
    print(f"Benchmarking on {graph_name}")
    print(f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    print(f"{'='*60}")

    selectors = {
        "FINDER": FINDER(training_episodes=100, hidden_dim=64),  # Reduced for demo
        "Degree": Degree(),
        "Betweenness": Betweenness(),
        "CollectiveInfluence": CollectiveInfluence(l=2),
    }

    results = {}

    for name, selector in selectors.items():
        try:
            start_time = time.time()
            selected_nodes = selector.select(graph, num_nodes)
            execution_time = time.time() - start_time

            # Evaluate effectiveness using LCC size reduction
            dismantler = NetworkDismantler(selector, NodeRemovalOperator())
            dismantled_graph, _ = dismantler.dismantle(graph, num_nodes)

            original_lcc = len(max(nx.connected_components(graph), key=len))
            dismantled_lcc = (
                len(max(nx.connected_components(dismantled_graph), key=len))
                if dismantled_graph.number_of_nodes() > 0
                else 0
            )
            lcc_reduction = (original_lcc - dismantled_lcc) / original_lcc * 100

            results[name] = {
                "selected_nodes": selected_nodes,
                "execution_time": execution_time,
                "lcc_reduction": lcc_reduction,
                "remaining_nodes": dismantled_graph.number_of_nodes(),
                "remaining_edges": dismantled_graph.number_of_edges(),
            }

            print(
                f"{name:20} | Time: {execution_time:.4f}s | LCC Reduction: {lcc_reduction:.1f}% | Selected: {selected_nodes[:5]}{'...' if len(selected_nodes) > 5 else ''}"
            )

        except Exception as e:
            print(f"{name:20} | ERROR: {e}")
            results[name] = {"error": str(e)}

    return results


def demonstrate_finder_training():
    """Demonstrate FINDER initialization and usage."""
    print("\n" + "="*60)
    print("FINDER Initialization and Usage Demonstration")
    print("="*60)
    
    # Create a simple graph for training
    G = nx.karate_club_graph()
    
    print(f"Using Karate Club graph ({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)")
    
    # Create FINDER with training parameters
    # Note: FINDER trains internally during initialization
    finder = FINDER(
        training_episodes=50,  # Reduced for demo
        hidden_dim=64,
        learning_rate=0.001,
        memory_size=10000
    )
    
    print("FINDER initialized with DQN architecture...")
    
    # Test the model
    print("Testing FINDER node selection...")
    start_time = time.time()
    selected_nodes = finder.select(G, num_nodes=5)
    execution_time = time.time() - start_time
    
    print(f"FINDER selected nodes: {selected_nodes}")
    print(f"Selection completed in {execution_time:.4f} seconds")
    
    return finder


def performance_scaling_demo():
    """Demonstrate performance scaling with different graph sizes."""
    print("\n" + "="*60)
    print("Performance Scaling Demonstration")
    print("="*60)
    
    sizes = [20, 50, 100]
    
    print(f"{'Graph Size':>12} | {'FINDER Time':>12} | {'Degree Time':>12}")
    print("-" * 50)
    
    for size in sizes:
        # Create test graph
        G = nx.barabasi_albert_graph(size, 3)
        
        # Test FINDER (with minimal training for demo)
        finder = FINDER(training_episodes=10, hidden_dim=32)
        
        start_time = time.time()
        finder_nodes = finder.select(G, num_nodes=5)
        finder_time = time.time() - start_time
        
        # Test Degree centrality
        degree_selector = Degree()
        start_time = time.time()
        degree_nodes = degree_selector.select(G, num_nodes=5)
        degree_time = time.time() - start_time
        
        print(f"{size:>12} | {finder_time:>9.4f}s | {degree_time:>9.4f}s")


def demonstrate_finder_parameters():
    """Demonstrate the impact of different FINDER parameters."""
    print("\n" + "="*60)
    print("FINDER Parameter Impact Demonstration")
    print("="*60)
    
    G = nx.karate_club_graph()
    
    configurations = [
        {"hidden_dim": 32, "learning_rate": 0.01, "desc": "Small network, high LR"},
        {"hidden_dim": 64, "learning_rate": 0.001, "desc": "Medium network, medium LR"},
        {"hidden_dim": 128, "learning_rate": 0.0001, "desc": "Large network, low LR"},
    ]
    
    for config in configurations:
        print(f"\nTesting configuration: {config['desc']}")
        
        finder = FINDER(
            training_episodes=20,  # Reduced for demo
            hidden_dim=config["hidden_dim"],
            learning_rate=config["learning_rate"]
        )
        
        start_time = time.time()
        selected_nodes = finder.select(G, num_nodes=5)
        execution_time = time.time() - start_time
        
        print(f"  Selected nodes: {selected_nodes}")
        print(f"  Execution time: {execution_time:.4f}s")


def print_algorithm_information():
    """Print comprehensive information about FINDER algorithm."""
    print("\n" + "="*60)
    print("FINDER Algorithm Information")
    print("="*60)
    
    print("\nAlgorithm Overview:")
    print("   • FINDER: Deep Q-Network based reinforcement learning for network dismantling")
    print("   • Uses neural networks to learn optimal node selection policies")
    print("   • Trains on multiple graph topologies to generalize across different networks")
    
    print("\nKey Features:")
    print("   • Deep reinforcement learning approach")
    print("   • Customizable network architectures")
    print("   • Support for pre-training and model saving/loading")
    print("   • Adaptive to various graph types and sizes")
    
    print("\nRecommended Usage:")
    print("• Small graphs (< 100 nodes): Use with moderate training episodes")
    print("• Medium graphs (100-1000 nodes): Use FINDER with extended training")
    print("• Large graphs (> 1000 nodes): Consider pre-training on similar graph types")
    print("• Research applications: Use FINDER for state-of-the-art results")
    print("• Production applications: Consider training time vs. performance trade-offs")
    
    print("\nParameter Guidelines:")
    print("• training_episodes: 100-1000 (more for better convergence)")
    print("• hidden_dim: 64-256 (larger for complex graphs)")
    print("• learning_rate: 0.001-0.01 (lower for stable training)")
    print("• memory_size: 10000-100000 (larger for diverse experience)")


def main():
    """Main demonstration function."""
    print("FINDER Algorithm Comprehensive Demonstration")
    print("=" * 60)
    
    # Print algorithm information
    print_algorithm_information()
    
    # Create test graphs
    graphs = create_test_graphs()
    
    # Benchmark on different graph types
    all_results = {}
    for graph_name, graph in graphs.items():
        if graph.number_of_nodes() <= 100:  # Skip large graphs for demo
            results = benchmark_selectors(graph, graph_name, num_nodes=5)
            all_results[graph_name] = results
    
    # Demonstrate FINDER initialization and usage
    try:
        demonstrate_finder_training()
    except Exception as e:
        print(f"FINDER demonstration error: {e}")
    
    # Performance scaling demonstration
    try:
        performance_scaling_demo()
    except Exception as e:
        print(f"Performance scaling demonstration error: {e}")
    
    # Parameter tuning demonstration
    try:
        demonstrate_finder_parameters()
    except Exception as e:
        print(f"Parameter demonstration error: {e}")
    
    print("\n" + "="*60)
    print("Demonstration completed!")
    print("="*60)


if __name__ == "__main__":
    main()
