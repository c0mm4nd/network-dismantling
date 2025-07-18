#!/usr/bin/env python3
"""
Simple SHEAR Algorithm Test Script

This script provides a basic test of the SHEAR algorithm without heavy dependencies.
"""

import networkx as nx
import numpy as np
import time
import warnings
warnings.filterwarnings('ignore')

try:
    from network_dismantling.edge_selectors import SHEARSelector
    HAS_SHEAR = True
except ImportError as e:
    print(f"Warning: Could not import SHEAR algorithm: {e}")
    print("Please install torch-geometric: pip install torch-geometric")
    HAS_SHEAR = False


def simple_shear_test():
    """Simple test of SHEAR algorithm."""
    if not HAS_SHEAR:
        return
    
    print("SHEAR Algorithm Simple Test")
    print("=" * 40)
    
    # Create a small test graph
    G = nx.karate_club_graph()
    print(f"Test graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # Initialize SHEAR selector
    print("\nInitializing SHEAR selector...")
    selector = SHEARSelector(
        node_feature_dim=16,
        hidden_dim=32,
        learning_rate=1e-4,
        gamma=0.95,
        epsilon=0.2
    )
    
    # Quick training (reduced episodes for fast testing)
    print("\nQuick training (100 episodes)...")
    start_time = time.time()
    selector.train(num_episodes=100, update_interval=25)
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds")
    
    # Test edge selection
    print("\nTesting edge selection...")
    start_time = time.time()
    selected_edges = selector.select(G, 5)
    selection_time = time.time() - start_time
    
    print(f"Selected {len(selected_edges)} edges in {selection_time:.4f} seconds")
    print(f"Selected edges: {selected_edges}")
    
    # Test full attack sequence
    print("\nTesting full attack sequence...")
    start_time = time.time()
    attack_sequence = selector.get_attack_sequence(G)
    sequence_time = time.time() - start_time
    
    print(f"Generated attack sequence of {len(attack_sequence)} edges in {sequence_time:.4f} seconds")
    
    # Evaluate attack effectiveness
    print("\nEvaluating attack effectiveness...")
    anc_value = selector.evaluate_attack_sequence(G, attack_sequence)
    print(f"ANC value: {anc_value:.4f}")
    
    # Compare with random selection
    print("\nComparing with random selection...")
    edges = list(G.edges())
    random_sequence = edges.copy()
    np.random.shuffle(random_sequence)
    random_anc = selector.evaluate_attack_sequence(G, random_sequence)
    
    improvement = (random_anc - anc_value) / random_anc * 100 if random_anc > 0 else 0
    print(f"Random ANC: {random_anc:.4f}")
    print(f"SHEAR ANC: {anc_value:.4f}")
    print(f"Improvement: {improvement:.2f}%")
    
    # Test dismantling progression
    print("\nTesting dismantling progression...")
    G_copy = G.copy()
    initial_lcc = max(len(c) for c in nx.connected_components(G_copy))
    
    print(f"Initial LCC size: {initial_lcc}")
    
    # Remove first 10 edges and track LCC
    for i, edge in enumerate(attack_sequence[:10]):
        if G_copy.has_edge(*edge):
            G_copy.remove_edge(*edge)
            if G_copy.number_of_edges() > 0:
                lcc_size = max(len(c) for c in nx.connected_components(G_copy))
            else:
                lcc_size = 1
            print(f"After removing edge {i+1}: LCC size = {lcc_size}")
    
    print("\nTest completed successfully!")


if __name__ == "__main__":
    simple_shear_test()
