#!/usr/bin/env python3
"""
Simple DCRS Verification Script.

A minimal script to verify that the DCRS algorithm works correctly.
"""

import networkx as nx
import sys
import os

# Add the project root to the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from network_dismantling.node_selectors import DCRSSelector


def test_dcrs_basic():
    """Basic test of DCRS functionality."""
    print("Testing DCRS Algorithm")
    print("=" * 40)
    
    # Create a simple test graph
    G = nx.karate_club_graph()
    print(f"Test Graph: Karate Club ({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)")
    
    # Initialize DCRS with minimal parameters for quick testing
    dcrs = DCRSSelector(
        fuse=0.4,
        epochs=20,  # Reduced epochs for quick test
        lr=0.01,
        nfeat=16,   # Reduced feature dimension
        nhid=16     # Reduced hidden dimension
    )
    
    print("\nSelecting top 3 nodes...")
    
    try:
        selected_nodes = dcrs.select(G, 3)
        print(f"Success! Selected nodes: {selected_nodes}")
        
        # Verify the results
        if len(selected_nodes) == 3:
            print("✓ Correct number of nodes selected")
        else:
            print("✗ Incorrect number of nodes selected")
            
        if all(node in G.nodes() for node in selected_nodes):
            print("✓ All selected nodes exist in the graph")
        else:
            print("✗ Some selected nodes don't exist in the graph")
            
        if len(set(selected_nodes)) == len(selected_nodes):
            print("✓ No duplicate nodes selected")
        else:
            print("✗ Duplicate nodes detected")
            
        return True
        
    except Exception as e:
        print(f"✗ Error occurred: {str(e)}")
        return False


def test_dcrs_parameters():
    """Test DCRS with different parameters."""
    print("\n" + "=" * 40)
    print("Testing Different Parameters")
    print("=" * 40)
    
    G = nx.karate_club_graph()
    
    test_configs = [
        {"fuse": 0.0, "name": "Diffusion Only"},
        {"fuse": 1.0, "name": "Role Only"},
        {"fuse": 0.5, "name": "Balanced"},
    ]
    
    for config in test_configs:
        print(f"\nTesting {config['name']} (fuse={config['fuse']})...")
        
        try:
            dcrs = DCRSSelector(
                fuse=config['fuse'],
                epochs=10,  # Very quick test
                lr=0.01,
                nfeat=8,
                nhid=8
            )
            
            selected_nodes = dcrs.select(G, 2)
            print(f"  Selected: {selected_nodes}")
            
        except Exception as e:
            print(f"  Error: {str(e)}")


def test_different_graphs():
    """Test DCRS on different graph types."""
    print("\n" + "=" * 40)
    print("Testing Different Graph Types")
    print("=" * 40)
    
    graphs = {
        "Path Graph": nx.path_graph(10),
        "Complete Graph": nx.complete_graph(8),
        "Star Graph": nx.star_graph(9),
        "Cycle Graph": nx.cycle_graph(12),
    }
    
    for name, G in graphs.items():
        print(f"\nTesting {name} ({G.number_of_nodes()} nodes)...")
        
        try:
            dcrs = DCRSSelector(
                epochs=5,  # Very quick test
                lr=0.02,
                nfeat=4,
                nhid=4
            )
            
            num_select = min(2, G.number_of_nodes() - 1)
            selected_nodes = dcrs.select(G, num_select)
            print(f"  Selected {num_select} nodes: {selected_nodes}")
            
        except Exception as e:
            print(f"  Error: {str(e)}")


def main():
    """Main test function."""
    print("DCRS Algorithm Verification")
    print("=" * 50)
    
    # Check dependencies
    try:
        import torch
        import torch_geometric
        print("✓ PyTorch and PyTorch Geometric are available")
    except ImportError as e:
        print(f"✗ Missing dependencies: {e}")
        print("Please install: pip install torch torch_geometric scikit-learn")
        return
    
    # Run tests
    success = test_dcrs_basic()
    
    if success:
        test_dcrs_parameters()
        test_different_graphs()
        print("\n" + "=" * 50)
        print("All tests completed!")
    else:
        print("\n" + "=" * 50)
        print("Basic test failed. Please check the implementation.")


if __name__ == "__main__":
    main()
