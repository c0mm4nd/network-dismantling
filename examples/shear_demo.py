#!/usr/bin/env python3
"""
SHEAR Algorithm Demo Script

This script demonstrates how to use the SHEAR (Searching High-value Edges Attack 
sequence through deep Reinforcement learning) algorithm for network dismantling.

The SHEAR algorithm uses deep reinforcement learning to identify high-value edges
for removal in network dismantling tasks.
"""

import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Any
import time
import warnings
warnings.filterwarnings('ignore')

try:
    from network_dismantling.edge_selectors import SHEARSelector
    from network_dismantling.operators import EdgeRemovalOperator
    from network_dismantling import NetworkDismantler
    from network_dismantling.evaluators import DismantlingEvaluator, LCCSize
    HAS_SHEAR = True
except ImportError as e:
    print(f"Warning: Could not import SHEAR algorithm: {e}")
    HAS_SHEAR = False


def create_test_graphs() -> Dict[str, nx.Graph]:
    """Create various test graphs for demonstration."""
    graphs = {}
    
    # Karate Club Graph
    graphs["Karate Club"] = nx.karate_club_graph()
    
    # Small Barabási-Albert graph
    graphs["BA Graph (30)"] = nx.barabasi_albert_graph(30, 3)
    
    # Small Erdős-Rényi graph
    graphs["ER Graph (30)"] = nx.erdos_renyi_graph(30, 0.1)
    
    # Small Watts-Strogatz graph
    graphs["WS Graph (30)"] = nx.watts_strogatz_graph(30, 4, 0.3)
    
    return graphs


def train_shear_model(selector: 'SHEARSelector', num_episodes: int = 500) -> None:
    """Train the SHEAR model."""
    print("Training SHEAR model...")
    start_time = time.time()
    
    # Train the model
    selector.train(num_episodes=num_episodes, update_interval=50)
    
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds")


def evaluate_shear_performance(G: nx.Graph, selector: 'SHEARSelector', 
                              graph_name: str) -> Dict[str, Any]:
    """Evaluate SHEAR performance on a graph."""
    print(f"\nEvaluating SHEAR on {graph_name}...")
    
    # Basic graph information
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    
    print(f"Graph: {n_nodes} nodes, {n_edges} edges")
    
    # Get attack sequence
    start_time = time.time()
    attack_sequence = selector.get_attack_sequence(G)
    selection_time = time.time() - start_time
    
    # Evaluate ANC (Average Normalized Connectivity)
    anc_value = selector.evaluate_attack_sequence(G, attack_sequence)
    
    # Simulate the attack and track LCC size
    G_copy = G.copy()
    lcc_sizes = [max(len(c) for c in nx.connected_components(G_copy))]
    
    for edge in attack_sequence:
        if G_copy.has_edge(*edge):
            G_copy.remove_edge(*edge)
            if G_copy.number_of_edges() > 0:
                lcc_size = max(len(c) for c in nx.connected_components(G_copy))
            else:
                lcc_size = 1
            lcc_sizes.append(lcc_size)
    
    results = {
        'graph_name': graph_name,
        'n_nodes': n_nodes,
        'n_edges': n_edges,
        'attack_sequence_length': len(attack_sequence),
        'anc_value': anc_value,
        'selection_time': selection_time,
        'lcc_sizes': lcc_sizes,
        'final_lcc_size': lcc_sizes[-1] if lcc_sizes else 0
    }
    
    print(f"Attack sequence length: {len(attack_sequence)}")
    print(f"ANC value: {anc_value:.4f}")
    print(f"Selection time: {selection_time:.4f} seconds")
    print(f"Final LCC size: {lcc_sizes[-1] if lcc_sizes else 0}")
    
    return results


def compare_with_random_baseline(G: nx.Graph, selector: 'SHEARSelector',
                                graph_name: str) -> Dict[str, Any]:
    """Compare SHEAR with random edge selection baseline."""
    print(f"\nComparing SHEAR vs Random on {graph_name}...")
    
    # SHEAR performance
    shear_sequence = selector.get_attack_sequence(G)
    shear_anc = selector.evaluate_attack_sequence(G, shear_sequence)
    
    # Random baseline
    edges = list(G.edges())
    random_sequence = edges.copy()
    np.random.shuffle(random_sequence)
    random_anc = selector.evaluate_attack_sequence(G, random_sequence)
    
    # Performance comparison
    improvement = (random_anc - shear_anc) / random_anc * 100 if random_anc > 0 else 0
    
    results = {
        'graph_name': graph_name,
        'shear_anc': shear_anc,
        'random_anc': random_anc,
        'improvement_percent': improvement
    }
    
    print(f"SHEAR ANC: {shear_anc:.4f}")
    print(f"Random ANC: {random_anc:.4f}")
    print(f"Improvement: {improvement:.2f}%")
    
    return results


def visualize_attack_progress(results: Dict[str, Any]) -> None:
    """Visualize the attack progress."""
    lcc_sizes = results['lcc_sizes']
    graph_name = results['graph_name']
    
    plt.figure(figsize=(10, 6))
    
    # Plot LCC size progression
    plt.subplot(1, 2, 1)
    plt.plot(range(len(lcc_sizes)), lcc_sizes, 'b-', linewidth=2, label='LCC Size')
    plt.xlabel('Edges Removed')
    plt.ylabel('LCC Size')
    plt.title(f'LCC Size vs Edges Removed\n{graph_name}')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot normalized LCC size
    plt.subplot(1, 2, 2)
    initial_lcc = lcc_sizes[0] if lcc_sizes else 1
    normalized_lcc = [size / initial_lcc for size in lcc_sizes]
    plt.plot(range(len(normalized_lcc)), normalized_lcc, 'r-', linewidth=2, 
             label='Normalized LCC Size')
    plt.xlabel('Edges Removed')
    plt.ylabel('Normalized LCC Size')
    plt.title(f'Normalized LCC Size vs Edges Removed\n{graph_name}')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.show()


def main():
    """Main demonstration function."""
    if not HAS_SHEAR:
        print("SHEAR algorithm is not available. Please install torch-geometric:")
        print("pip install torch-geometric")
        return
    
    print("SHEAR Algorithm Demonstration")
    print("=" * 50)
    
    # Create test graphs
    graphs = create_test_graphs()
    
    # Initialize SHEAR selector
    print("Initializing SHEAR selector...")
    selector = SHEARSelector(
        node_feature_dim=32,
        hidden_dim=64,
        learning_rate=3e-5,
        gamma=0.99,
        epsilon=0.1
    )
    
    # Train the model
    train_shear_model(selector, num_episodes=300)
    
    # Evaluate on different graphs
    all_results = []
    comparison_results = []
    
    for graph_name, G in graphs.items():
        # Evaluate SHEAR performance
        results = evaluate_shear_performance(G, selector, graph_name)
        all_results.append(results)
        
        # Compare with random baseline
        comparison = compare_with_random_baseline(G, selector, graph_name)
        comparison_results.append(comparison)
        
        # Visualize results for the first graph
        if graph_name == "Karate Club":
            visualize_attack_progress(results)
    
    # Summary
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    
    print("\nPerformance Results:")
    for result in all_results:
        print(f"{result['graph_name']}: ANC = {result['anc_value']:.4f}, "
              f"Time = {result['selection_time']:.4f}s")
    
    print("\nComparison with Random Baseline:")
    for comp in comparison_results:
        print(f"{comp['graph_name']}: {comp['improvement_percent']:.2f}% improvement")
    
    print("\nDemo completed successfully!")


if __name__ == "__main__":
    main()
