"""
Basic Node Selection Examples
==============================

Demonstrates simple node selection algorithms for network dismantling.
Assumes: pip install network-dismantling
"""

import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import Degree, Betweenness, CoreHD
from network_dismantling.operators import NodeRemovalOperator


def example_degree_centrality():
    """Most basic approach: Remove highest degree nodes."""
    print("\n" + "="*60)
    print("Example 1: Degree Centrality (Simplest & Fastest)")
    print("="*60)

    # Create test network
    G = nx.karate_club_graph()
    print(f"Network: Karate Club (N={G.number_of_nodes()}, E={G.number_of_edges()})")

    # Create dismantler with Degree selector
    dismantler = NetworkDismantler(
        selector=Degree(),
        operator=NodeRemovalOperator()
    )

    # Remove 5 nodes
    G_dismantled, removed = dismantler.dismantle(G, num_elements=5)

    # Results
    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))

    print(f"Removed nodes: {removed}")
    print(f"LCC: {original_lcc} → {dismantled_lcc}")
    print(f"Components: 1 → {nx.number_connected_components(G_dismantled)}")


def example_betweenness_centrality():
    """Remove nodes with highest betweenness (bridge nodes)."""
    print("\n" + "="*60)
    print("Example 2: Betweenness Centrality (Targets Bridges)")
    print("="*60)

    G = nx.karate_club_graph()

    dismantler = NetworkDismantler(
        selector=Betweenness(),
        operator=NodeRemovalOperator()
    )

    G_dismantled, removed = dismantler.dismantle(G, num_elements=5)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))

    print(f"Removed nodes: {removed}")
    print(f"LCC: {original_lcc} → {dismantled_lcc}")


def example_corehd():
    """Fast heuristic based on 2-core decomposition."""
    print("\n" + "="*60)
    print("Example 3: CoreHD (Fast & Effective Heuristic)")
    print("="*60)

    G = nx.barabasi_albert_graph(100, 3, seed=42)
    print(f"Network: Barabási-Albert (N={G.number_of_nodes()}, m=3)")

    dismantler = NetworkDismantler(
        selector=CoreHD(),
        operator=NodeRemovalOperator()
    )

    G_dismantled, removed = dismantler.dismantle(G, num_elements=10)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed: {len(removed)} nodes")
    print(f"LCC: {original_lcc} → {dismantled_lcc} ({reduction:.1f}% reduction)")


if __name__ == "__main__":
    example_degree_centrality()
    example_betweenness_centrality()
    example_corehd()

    print("\n" + "="*60)
    print("✓ All basic node selection examples completed!")
    print("="*60)
