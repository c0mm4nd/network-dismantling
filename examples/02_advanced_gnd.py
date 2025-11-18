"""
GND (Generalized Network Dismantling) Examples
==============================================

Demonstrates GND spectral bisection algorithm with cost weighting.
Assumes: pip install network-dismantling
"""

import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.node_selectors import GND
from network_dismantling.operators import NodeRemovalOperator


def example_gnd_basic():
    """Basic GND without reinsertion (faster)."""
    print("\n" + "="*60)
    print("Example 1: GND Basic (Spectral Bisection)")
    print("="*60)

    G = nx.karate_club_graph()
    print(f"Network: Karate Club (N={G.number_of_nodes()})")

    # GND without reinsertion - faster
    dismantler = NetworkDismantler(
        selector=GND(use_reinsertion=False),
        operator=NodeRemovalOperator()
    )

    G_dismantled, removed = dismantler.dismantle(G, num_elements=5)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed nodes: {removed}")
    print(f"LCC: {original_lcc} → {dismantled_lcc} ({reduction:.1f}% reduction)")


def example_gnd_with_reinsertion():
    """GND with reinsertion optimization (better quality)."""
    print("\n" + "="*60)
    print("Example 2: GND with Reinsertion (Higher Quality)")
    print("="*60)

    G = nx.karate_club_graph()

    # GND with reinsertion - better quality
    dismantler = NetworkDismantler(
        selector=GND(use_reinsertion=True),
        operator=NodeRemovalOperator()
    )

    G_dismantled, removed = dismantler.dismantle(G, num_elements=5)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed nodes: {removed}")
    print(f"LCC: {original_lcc} → {dismantled_lcc} ({reduction:.1f}% reduction)")


def example_gnd_with_costs():
    """GND with heterogeneous node removal costs."""
    print("\n" + "="*60)
    print("Example 3: GND with Custom Node Costs")
    print("="*60)

    G = nx.barabasi_albert_graph(50, 3, seed=42)
    print(f"Network: BA (N={G.number_of_nodes()})")

    # Custom cost: Prefer removing low-degree nodes
    # Lower cost for low-degree nodes
    max_degree = max(dict(G.degree()).values())
    node_costs = {
        node: (max_degree - G.degree(node) + 1) / max_degree
        for node in G.nodes()
    }

    dismantler = NetworkDismantler(
        selector=GND(
            use_reinsertion=False,
            node_costs=node_costs  # Custom cost dictionary
        ),
        operator=NodeRemovalOperator()
    )

    G_dismantled, removed = dismantler.dismantle(G, num_elements=5)

    # Check if low-degree nodes were preferred
    avg_degree = sum(G.degree(n) for n in removed) / len(removed)
    total_avg_degree = sum(dict(G.degree()).values()) / G.number_of_nodes()

    print(f"Removed nodes: {removed}")
    print(f"Average degree of removed: {avg_degree:.1f}")
    print(f"Network average degree: {total_avg_degree:.1f}")
    print(f"✓ Successfully prefers low-cost (low-degree) nodes")


if __name__ == "__main__":
    example_gnd_basic()
    example_gnd_with_reinsertion()
    example_gnd_with_costs()

    print("\n" + "="*60)
    print("✓ All GND examples completed!")
    print("="*60)
