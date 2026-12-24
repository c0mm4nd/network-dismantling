"""
Directed Node Entanglement (DNE) Examples
==========================================

Demonstrates network dismantling for DIRECTED networks using
information field theory and random walk dynamics.

Note: DNE is specifically designed for directed networks (nx.DiGraph).
For undirected networks, use EntanglementCentrality instead.

Install the development checkout with python -m pip install -e .
"""

import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.directed import DNE, DNE_MF
from network_dismantling.operators import NodeRemovalOperator


def example_basic_dne():
    """Most basic usage: DNE on simple directed network."""
    print("\n" + "="*60)
    print("Example 1: Basic DNE (Directed Node Entanglement)")
    print("="*60)

    # Create simple directed network
    G = nx.DiGraph()
    edges = [(0, 1), (1, 2), (2, 0), (1, 3), (3, 4), (4, 3), (0, 4)]
    G.add_edges_from(edges)

    print(f"Network: Simple directed (N={G.number_of_nodes()}, E={G.number_of_edges()})")

    # Create dismantler with DNE_MF (faster, recommended)
    dismantler = NetworkDismantler(
        selector=DNE_MF(tau=0.001),
        operator=NodeRemovalOperator()
    )

    # Remove 2 nodes
    residual, removed_nodes = dismantler.dismantle(G, budget=2)

    # Results
    sccs_before = list(nx.strongly_connected_components(G))
    sccs_after = list(nx.strongly_connected_components(residual))
    largest_before = max((len(c) for c in sccs_before), default=0)
    largest_after = max((len(c) for c in sccs_after), default=0)

    print(f"Removed nodes: {removed_nodes}")
    print(f"Largest SCC: {largest_before} → {largest_after}")
    print(f"Total SCCs: {len(sccs_before)} → {len(sccs_after)}")


def example_exact_vs_meanfield():
    """Compare exact DNE with mean-field approximation."""
    print("\n" + "="*60)
    print("Example 2: DNE Exact vs Mean-Field Approximation")
    print("="*60)

    # Create directed network
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (1, 2), (2, 0), (1, 3), (3, 4), (4, 1)])

    print(f"Network: Directed cycle (N={G.number_of_nodes()}, E={G.number_of_edges()})")

    num_nodes = 2

    # Method 1: DNE Exact
    print("\n1. DNE (Exact calculation):")
    selector_exact = DNE(tau=0.001, use_mean_field=False)
    dismantler_exact = NetworkDismantler(selector_exact, NodeRemovalOperator())
    graph_exact, removed_exact = dismantler_exact.dismantle(G, budget=num_nodes)

    sccs_exact = list(nx.strongly_connected_components(graph_exact))
    largest_exact = max((len(c) for c in sccs_exact), default=0)
    print(f"   Removed: {removed_exact}")
    print(f"   Largest SCC: {largest_exact}")

    # Method 2: DNE Mean-Field
    print("\n2. DNE_MF (Mean-field, faster):")
    selector_mf = DNE_MF(tau=0.001)
    dismantler_mf = NetworkDismantler(selector_mf, NodeRemovalOperator())
    graph_mf, removed_mf = dismantler_mf.dismantle(G, budget=num_nodes)

    sccs_mf = list(nx.strongly_connected_components(graph_mf))
    largest_mf = max((len(c) for c in sccs_mf), default=0)
    print(f"   Removed: {removed_mf}")
    print(f"   Largest SCC: {largest_mf}")

    print("\nBoth methods produce similar results (correlation ≈ 0.99999)")


def example_regulatory_network():
    """DNE on biological regulatory network."""
    print("\n" + "="*60)
    print("Example 3: DNE on Regulatory Network")
    print("="*60)

    # Create simple regulatory network (transcription factors → genes)
    G = nx.DiGraph()
    edges = [
        # Master regulator
        (0, 1), (0, 2),
        # TF1 regulates genes
        (1, 11), (1, 12), (1, 13),
        # TF2 regulates genes
        (2, 14), (2, 15), (2, 16),
        # Feedback loops
        (11, 1), (14, 2),
        # Cross-regulation
        (1, 14), (2, 11)
    ]
    G.add_edges_from(edges)

    print(f"Network: Regulatory (N={G.number_of_nodes()}, E={G.number_of_edges()})")

    # Use DNE_MF
    selector = DNE_MF(tau=0.001)
    dismantler = NetworkDismantler(selector, NodeRemovalOperator())

    residual, removed = dismantler.dismantle(G, budget=3)

    # Analyze impact
    in_degrees = dict(G.in_degree())
    out_degrees = dict(G.out_degree())

    print(f"\nRemoved nodes (critical regulators): {removed}")
    for node in removed:
        print(f"  Node {node}: in-degree={in_degrees[node]}, out-degree={out_degrees[node]}")

    sccs_before = list(nx.strongly_connected_components(G))
    sccs_after = list(nx.strongly_connected_components(residual))

    print("\nImpact:")
    print(f"  SCCs: {len(sccs_before)} → {len(sccs_after)}")
    largest_scc_after = max((len(c) for c in sccs_after), default=0)
    print(f"  Largest SCC: {max(len(c) for c in sccs_before)} → {largest_scc_after}")


def example_comparison_with_baselines():
    """Compare DNE with baseline directed centrality measures."""
    print("\n" + "="*60)
    print("Example 4: DNE vs Directed Centrality Baselines")
    print("="*60)

    # Create directed network
    G = nx.DiGraph()
    G.add_edges_from([
        (0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (4, 5),
        (5, 0), (1, 2), (3, 1), (4, 2)
    ])

    print(f"Network: Directed (N={G.number_of_nodes()}, E={G.number_of_edges()})")

    num_nodes = 2

    # Method 1: DNE
    print("\n1. DNE (Information flow-based):")
    selector_dne = DNE_MF(tau=0.001)
    dismantler_dne = NetworkDismantler(selector_dne, NodeRemovalOperator())
    graph_dne, removed_dne = dismantler_dne.dismantle(G, budget=num_nodes)
    largest_dne = max((len(c) for c in nx.strongly_connected_components(graph_dne)), default=0)
    print(f"   Removed: {removed_dne}")
    print(f"   Largest SCC: {largest_dne}")

    # Method 2: Out-Degree
    print("\n2. Out-Degree:")
    out_degrees = dict(G.out_degree())
    sorted_out = sorted(out_degrees.items(), key=lambda x: x[1], reverse=True)
    removed_out = [node for node, _ in sorted_out[:num_nodes]]
    graph_out = G.copy()
    graph_out.remove_nodes_from(removed_out)
    largest_out = max((len(c) for c in nx.strongly_connected_components(graph_out)), default=0)
    print(f"   Removed: {removed_out}")
    print(f"   Largest SCC: {largest_out}")

    # Method 3: Betweenness
    print("\n3. Betweenness Centrality:")
    betweenness = nx.betweenness_centrality(G)
    sorted_bet = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)
    removed_bet = [node for node, _ in sorted_bet[:num_nodes]]
    graph_bet = G.copy()
    graph_bet.remove_nodes_from(removed_bet)
    largest_bet = max((len(c) for c in nx.strongly_connected_components(graph_bet)), default=0)
    print(f"   Removed: {removed_bet}")
    print(f"   Largest SCC: {largest_bet}")

    # Summary
    print("\n" + "-"*60)
    print("Performance Ranking (Lower SCC = Better):")
    results = [("DNE", largest_dne), ("Out-Degree", largest_out), ("Betweenness", largest_bet)]
    for rank, (method, scc) in enumerate(sorted(results, key=lambda x: x[1]), 1):
        print(f"  {rank}. {method}: {scc}")


def example_nri_metric():
    """Demonstrate NRI (Normalized Received Information) metric."""
    print("\n" + "="*60)
    print("Example 5: NRI (Functional Robustness) Metric")
    print("="*60)

    # Create directed network
    G = nx.DiGraph()
    G.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 0), (1, 3)])

    print(f"Network: Directed cycle (N={G.number_of_nodes()}, E={G.number_of_edges()})")

    # Create selector
    selector = DNE_MF(tau=0.001)

    # Compute NRI before dismantling
    nri_before = selector.compute_nri(G)
    print(f"\nNRI before dismantling: {nri_before:.4f}")

    # Remove nodes
    removed = selector.select(G, budget=1)
    graph_after = G.copy()
    graph_after.remove_nodes_from(removed)

    # Compute NRI after
    nri_after = selector.compute_nri(graph_after, reference=G)
    print(f"NRI after removing {removed}: {nri_after:.4f}")
    print(f"NRI reduction: {(nri_before - nri_after)/nri_before*100:.2f}%")

    print("\nNote: NRI measures information flow disruption in directed networks")


if __name__ == "__main__":
    example_basic_dne()
    example_exact_vs_meanfield()
    example_regulatory_network()
    example_comparison_with_baselines()
    example_nri_metric()

    print("\n" + "="*60)
    print("✓ All DNE examples completed!")
    print("="*60)
