"""
Edge Selection Methods
=======================

Edge removal algorithms for network dismantling.
Assumes: pip install network-dismantling
"""

import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.edge_selectors import (
    EigenScoreCutSelector,
    NaiveEdgeCutSelector
)
from network_dismantling.operators import EdgeRemovalOperator


def example_edge_betweenness():
    """Edge Betweenness: Remove edges with highest betweenness."""
    print("\n" + "="*60)
    print("Example 1: Edge Betweenness Centrality")
    print("="*60)

    G = nx.karate_club_graph()
    print(f"Network: Karate Club (N={G.number_of_nodes()}, E={G.number_of_edges()})")
    print("Algorithm: Edge betweenness centrality")

    # Simple edge betweenness-based removal
    edge_betweenness = nx.edge_betweenness_centrality(G)
    sorted_edges = sorted(edge_betweenness.items(), key=lambda x: x[1], reverse=True)
    edges_to_remove = [edge for edge, _ in sorted_edges[:10]]

    G_dismantled = G.copy()
    G_dismantled.remove_edges_from(edges_to_remove)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed: {len(edges_to_remove)} edges")
    print(f"LCC: {original_lcc} → {dismantled_lcc} ({reduction:.1f}% reduction)")
    print("✓ Targets bridge edges")


def example_random_edges():
    """Random edge removal as baseline."""
    print("\n" + "="*60)
    print("Example 2: Random Edge Removal (Baseline)")
    print("="*60)

    G = nx.barabasi_albert_graph(80, 3, seed=42)
    print(f"Network: BA (N={G.number_of_nodes()}, E={G.number_of_edges()})")
    print("Algorithm: Random edge selection")

    # Random edge removal
    import random
    random.seed(42)
    edges_to_remove = random.sample(list(G.edges()), 15)

    G_dismantled = G.copy()
    G_dismantled.remove_edges_from(edges_to_remove)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed: {len(edges_to_remove)} edges")
    print(f"LCC reduction: {reduction:.1f}%")
    print("Baseline for comparison")


def example_high_degree_edges():
    """Remove edges connecting high-degree nodes."""
    print("\n" + "="*60)
    print("Example 3: High-Degree Edge Removal")
    print("="*60)

    G = nx.karate_club_graph()
    print(f"Network: Karate Club (E={G.number_of_edges()})")
    print("Algorithm: Remove edges with highest endpoint degrees")

    # Calculate edge scores based on endpoint degrees
    edge_scores = {}
    for u, v in G.edges():
        edge_scores[(u, v)] = G.degree(u) + G.degree(v)

    sorted_edges = sorted(edge_scores.items(), key=lambda x: x[1], reverse=True)
    edges_to_remove = [edge for edge, _ in sorted_edges[:10]]

    G_dismantled = G.copy()
    G_dismantled.remove_edges_from(edges_to_remove)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed: {len(edges_to_remove)} edges")
    print(f"LCC reduction: {reduction:.1f}%")
    print("Heuristic: target hub connections")


if __name__ == "__main__":
    example_edge_betweenness()
    example_random_edges()
    example_high_degree_edges()

    print("\n" + "="*60)
    print("✓ All edge selection examples completed!")
    print("="*60)
    print("\nNote: Edge removal is generally less effective than")
    print("node removal for network dismantling, but useful when")
    print("nodes cannot be removed (e.g., infrastructure networks).")
