#!/usr/bin/env python3
"""
DCRS (Deep Collective Influence and Role-based Structural) Algorithm Demonstration.

This script demonstrates the usage of the DCRS algorithm, which combines:
- Deep Graph Diffusion Networks (GDN) for capturing diffusion patterns
- Graph Convolutional Networks (GCN) for role-based structural features
- Fusion mechanism for comprehensive node importance scoring

The DCRS algorithm uses deep learning to identify critical nodes by considering
both local diffusion patterns and global structural roles in networks.
"""

import networkx as nx
import numpy as np
import time
import sys
import os

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from network_dismantling.node_selectors import (
    DCRSSelector,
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
        "Random Graph": nx.erdos_renyi_graph(80, 0.1),
        "Scale-Free": nx.barabasi_albert_graph(60, 3),
    }
    
    return graphs


def demonstrate_dcrs_basic():
    """Basic demonstration of DCRS algorithm."""
    print("=" * 60)
    print("DCRS Basic Demonstration")
    print("=" * 60)
    
    # Create a test graph
    G = nx.karate_club_graph()
    print(f"Test Graph: Karate Club Network")
    print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    
    # Initialize DCRS selector with default parameters
    dcrs = DCRSSelector(
        fuse=0.4,        # Fusion parameter (0.4 for balanced fusion)
        nfeat=32,        # Feature dimension
        nhid=32,         # Hidden dimension
        gamma=1.0,       # Loss function balance parameter
        knn=5,           # Number of neighbors for role adjacency
        epochs=100,      # Training epochs (reduced for demo)
        lr=0.001,        # Learning rate
        weight_decay=1e-5  # Weight decay
    )
    
    # Select top 5 nodes
    num_nodes_to_select = 5
    print(f"\nSelecting top {num_nodes_to_select} nodes using DCRS...")
    
    start_time = time.time()
    selected_nodes = dcrs.select(G, num_nodes_to_select)
    end_time = time.time()
    
    print(f"Selected nodes: {selected_nodes}")
    print(f"Computation time: {end_time - start_time:.2f} seconds")
    
    return selected_nodes


def compare_with_baselines():
    """Compare DCRS with baseline methods."""
    print("\n" + "=" * 60)
    print("DCRS vs Baseline Methods Comparison")
    print("=" * 60)
    
    # Create test graph
    G = nx.karate_club_graph()
    num_nodes_to_select = 5
    
    # Initialize different selectors
    selectors = {
        "DCRS": DCRSSelector(
            fuse=0.4, 
            epochs=50,  # Reduced for faster demo
            lr=0.01     # Slightly higher lr for faster convergence
        ),
        "Degree": Degree(),
        "Betweenness": Betweenness(),
        "Collective Influence": CollectiveInfluence(l=2),
    }
    
    results = {}
    
    for name, selector in selectors.items():
        print(f"\nRunning {name}...")
        start_time = time.time()
        
        try:
            selected_nodes = selector.select(G, num_nodes_to_select)
            end_time = time.time()
            
            results[name] = {
                'nodes': selected_nodes,
                'time': end_time - start_time,
                'success': True
            }
            print(f"  Selected nodes: {selected_nodes}")
            print(f"  Time: {results[name]['time']:.2f}s")
            
        except Exception as e:
            print(f"  Error: {str(e)}")
            results[name] = {'success': False, 'error': str(e)}
    
    return results


def evaluate_dismantling_performance():
    """Evaluate dismantling performance using LCC size metric."""
    print("\n" + "=" * 60)
    print("Dismantling Performance Evaluation")
    print("=" * 60)
    
    # Create test graph
    G = nx.karate_club_graph()
    original_lcc_size = len(max(nx.connected_components(G), key=len))
    print(f"Original LCC size: {original_lcc_size}")
    
    # Initialize selectors
    selectors = {
        "DCRS": DCRSSelector(epochs=50, lr=0.01),
        "Degree": Degree(),
        "Collective Influence": CollectiveInfluence(l=2),
    }
    
    # Test different numbers of removed nodes
    removal_percentages = [10, 20, 30, 40, 50]
    results = {name: [] for name in selectors.keys()}
    
    for percentage in removal_percentages:
        num_remove = max(1, int(G.number_of_nodes() * percentage / 100))
        print(f"\nRemoving {percentage}% of nodes ({num_remove} nodes):")
        
        for name, selector in selectors.items():
            try:
                # Select nodes to remove
                selected_nodes = selector.select(G, num_remove)
                
                # Create a copy and remove selected nodes
                G_copy = G.copy()
                G_copy.remove_nodes_from(selected_nodes)
                
                # Calculate remaining LCC size
                if G_copy.number_of_nodes() > 0:
                    remaining_lcc_size = len(max(nx.connected_components(G_copy), key=len))
                else:
                    remaining_lcc_size = 0
                
                lcc_reduction = 1 - (remaining_lcc_size / original_lcc_size)
                results[name].append(lcc_reduction)
                
                print(f"  {name}: LCC reduction = {lcc_reduction:.3f}")
                
            except Exception as e:
                print(f"  {name}: Error - {str(e)}")
                results[name].append(0)
    
    return removal_percentages, results


def demonstrate_parameter_sensitivity():
    """Demonstrate the effect of different DCRS parameters."""
    print("\n" + "=" * 60)
    print("DCRS Parameter Sensitivity Analysis")
    print("=" * 60)
    
    G = nx.karate_club_graph()
    num_nodes_to_select = 5
    
    # Test different fusion parameters
    print("\n1. Fusion Parameter (fuse) Analysis:")
    print("   Controls balance between diffusion and role features")
    
    fuse_values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    
    for fuse in fuse_values:
        try:
            dcrs = DCRSSelector(fuse=fuse, epochs=30, lr=0.01)
            selected_nodes = dcrs.select(G, num_nodes_to_select)
            print(f"   fuse={fuse}: {selected_nodes}")
        except Exception as e:
            print(f"   fuse={fuse}: Error - {str(e)}")
    
    # Test different KNN values
    print("\n2. KNN Parameter Analysis:")
    print("   Controls neighborhood size for role adjacency matrix")
    
    knn_values = [3, 5, 7, 10]
    
    for knn in knn_values:
        try:
            dcrs = DCRSSelector(knn=knn, epochs=30, lr=0.01)
            selected_nodes = dcrs.select(G, num_nodes_to_select)
            print(f"   knn={knn}: {selected_nodes}")
        except Exception as e:
            print(f"   knn={knn}: Error - {str(e)}")


def test_on_different_networks():
    """Test DCRS on different types of networks."""
    print("\n" + "=" * 60)
    print("DCRS Performance on Different Network Types")
    print("=" * 60)
    
    graphs = create_test_graphs()
    
    for graph_name, G in graphs.items():
        print(f"\n{graph_name}:")
        print(f"  Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
        print(f"  Density: {nx.density(G):.4f}")
        
        try:
            # Adjust parameters based on network size
            epochs = min(50, max(20, 1000 // G.number_of_nodes()))
            
            dcrs = DCRSSelector(
                epochs=epochs,
                lr=0.01,
                fuse=0.4
            )
            
            num_select = min(5, G.number_of_nodes() // 10)
            if num_select == 0:
                num_select = 1
                
            start_time = time.time()
            selected_nodes = dcrs.select(G, num_select)
            end_time = time.time()
            
            print(f"  Selected {num_select} nodes: {selected_nodes}")
            print(f"  Time: {end_time - start_time:.2f}s")
            
        except Exception as e:
            print(f"  Error: {str(e)}")


def main():
    """Main demonstration function."""
    print("DCRS (Deep Collective Influence and Role-based Structural) Algorithm Demo")
    print("This demo showcases the DCRS algorithm for network dismantling tasks.\n")
    
    try:
        # Basic demonstration
        demonstrate_dcrs_basic()
        
        # Comparison with baselines
        compare_with_baselines()
        
        # Performance evaluation
        evaluate_dismantling_performance()
        
        # Parameter sensitivity
        demonstrate_parameter_sensitivity()
        
        # Different network types
        test_on_different_networks()
        
        print("\n" + "=" * 60)
        print("Demo completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nDemo failed with error: {str(e)}")
        print("This might be due to missing dependencies (PyTorch, torch_geometric)")
        print("Please install required packages:")
        print("  pip install torch torch_geometric scikit-learn")


if __name__ == "__main__":
    main()
