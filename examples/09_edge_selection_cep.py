"""
Community-based Edge Percolation (CEP) Examples
================================================

Demonstrates state-of-the-art edge-based network dismantling using
community detection and explosive percolation.

Assumes: pip install network-dismantling
"""

import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.edge_selectors import CEP
from network_dismantling.operators import EdgeRemovalOperator


def example_basic_cep():
    """Most basic usage: CEP on Karate Club network."""
    print("\n" + "="*60)
    print("Example 1: Basic CEP (Community-based Edge Percolation)")
    print("="*60)

    # Create network with clear community structure
    G = nx.karate_club_graph()
    print(f"Network: Karate Club (N={G.number_of_nodes()}, E={G.number_of_edges()})")

    # Create dismantler with CEP selector
    dismantler = NetworkDismantler(
        selector=CEP(
            dismantling_threshold=0.01,
            use_reordering=True,
            community_algorithm='louvain'
        ),
        operator=EdgeRemovalOperator()
    )

    # Remove 10 edges
    G_dismantled, removed_edges = dismantler.dismantle(G, num_elements=10)

    # Results
    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed edges: {len(removed_edges)}")
    print(f"LCC: {original_lcc} → {dismantled_lcc} ({reduction:.1f}% reduction)")
    print(f"Components: 1 → {nx.number_connected_components(G_dismantled)}")


def example_community_structure():
    """CEP performance on network with strong communities."""
    print("\n" + "="*60)
    print("Example 2: CEP on Stochastic Block Model")
    print("="*60)

    # Create network with 4 communities
    sizes = [25, 25, 25, 25]
    probs = [[0.3, 0.02, 0.02, 0.02],
             [0.02, 0.3, 0.02, 0.02],
             [0.02, 0.02, 0.3, 0.02],
             [0.02, 0.02, 0.02, 0.3]]
    G = nx.stochastic_block_model(sizes, probs, seed=42)

    print(f"Network: SBM with 4 communities (N={G.number_of_nodes()}, E={G.number_of_edges()})")

    # Use CEP
    selector = CEP(dismantling_threshold=0.01, use_reordering=True)
    dismantler = NetworkDismantler(selector, EdgeRemovalOperator())

    G_dismantled, removed_edges = dismantler.dismantle(G, num_elements=20)

    # Get community statistics
    stats = selector.get_community_statistics()
    print(f"Communities detected: {stats['num_communities']}")
    print(f"Inter-community edges removed: {stats['inter_community_edges']}")

    # Results
    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))

    print(f"LCC: {original_lcc} → {dismantled_lcc}")
    print(f"Components: 1 → {nx.number_connected_components(G_dismantled)}")


def example_comparison_with_baselines():
    """Compare CEP with baseline edge dismantling methods."""
    print("\n" + "="*60)
    print("Example 3: CEP vs Baseline Edge Methods")
    print("="*60)

    # Create test network
    G = nx.karate_club_graph()
    num_edges = 10

    print(f"Network: Karate Club (removing {num_edges} edges)")

    # Method 1: CEP
    print("\n1. CEP (Community-based):")
    selector_cep = CEP(dismantling_threshold=0.01)
    dismantler_cep = NetworkDismantler(selector_cep, EdgeRemovalOperator())
    G_cep, _ = dismantler_cep.dismantle(G, num_elements=num_edges)
    lcc_cep = len(max(nx.connected_components(G_cep), key=len))
    print(f"   LCC size: {lcc_cep}")

    # Method 2: Edge Betweenness
    print("\n2. Edge Betweenness:")
    edge_betweenness = nx.edge_betweenness_centrality(G)
    edges_to_remove = sorted(edge_betweenness.items(),
                            key=lambda x: x[1], reverse=True)[:num_edges]
    G_bet = G.copy()
    G_bet.remove_edges_from([e for e, _ in edges_to_remove])
    lcc_bet = len(max(nx.connected_components(G_bet), key=len))
    print(f"   LCC size: {lcc_bet}")

    # Method 3: Random edges
    print("\n3. Random Edge Removal:")
    import random
    random.seed(42)
    random_edges = random.sample(list(G.edges()), num_edges)
    G_rand = G.copy()
    G_rand.remove_edges_from(random_edges)
    lcc_rand = len(max(nx.connected_components(G_rand), key=len))
    print(f"   LCC size: {lcc_rand}")

    # Summary
    print("\n" + "-"*60)
    print("Performance Ranking (Lower LCC = Better):")
    results = [("CEP", lcc_cep), ("Edge Betweenness", lcc_bet), ("Random", lcc_rand)]
    for rank, (method, lcc) in enumerate(sorted(results, key=lambda x: x[1]), 1):
        print(f"  {rank}. {method}: {lcc}")


def example_different_algorithms():
    """Test CEP with different community detection algorithms."""
    print("\n" + "="*60)
    print("Example 4: CEP with Different Community Algorithms")
    print("="*60)

    G = nx.karate_club_graph()
    num_edges = 8

    # Only test louvain since others require extra packages
    for algo in ['louvain']:  # Could add 'leiden', 'infomap' if installed
        print(f"\n--- Using {algo.upper()} ---")

        try:
            selector = CEP(
                dismantling_threshold=0.01,
                community_algorithm=algo
            )
            dismantler = NetworkDismantler(selector, EdgeRemovalOperator())
            G_dismantled, removed = dismantler.dismantle(G, num_elements=num_edges)

            stats = selector.get_community_statistics()
            lcc = len(max(nx.connected_components(G_dismantled), key=len))

            print(f"Communities: {stats['num_communities']}")
            print(f"LCC: {lcc}")

        except ImportError as e:
            print(f"Skipped (package not installed): {e}")


if __name__ == "__main__":
    example_basic_cep()
    example_community_structure()
    example_comparison_with_baselines()
    example_different_algorithms()

    print("\n" + "="*60)
    print("✓ All CEP examples completed!")
    print("="*60)
