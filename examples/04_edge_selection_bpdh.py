"""
BPDH Edge Selection Examples
=============================

Higher-order structure dismantling (k-cores, triangles).
Assumes: pip install network-dismantling
"""

import networkx as nx
from network_dismantling import NetworkDismantler
from network_dismantling.edge_selectors import BPDH, BPDH_Accurate
from network_dismantling.operators import EdgeRemovalOperator


def count_triangles(G):
    """Count total triangles in graph."""
    return sum(nx.triangles(G).values()) // 3


def example_bpdh_fast():
    """Fast BPDH for targeting k-cores."""
    print("\n" + "="*60)
    print("Example 1: BPDH (Fast k-core Targeting)")
    print("="*60)

    G = nx.barabasi_albert_graph(100, 4, seed=42)
    print(f"Network: BA (N={G.number_of_nodes()}, E={G.number_of_edges()})")

    # Original structure
    original_triangles = count_triangles(G)
    original_2core = len(nx.k_core(G, k=2).nodes())

    print("\nOriginal:")
    print(f"  Triangles: {original_triangles}")
    print(f"  2-core size: {original_2core}")

    # BPDH targeting k=2
    dismantler = NetworkDismantler(
        selector=BPDH(target_k=2),
        operator=EdgeRemovalOperator()
    )

    G_dismantled, removed_edges = dismantler.dismantle(G, num_elements=20)

    # Results
    dismantled_triangles = count_triangles(G_dismantled)
    triangle_reduction = (1 - dismantled_triangles/original_triangles) * 100

    print(f"\nAfter removing {len(removed_edges)} edges:")
    print(f"  Triangles: {original_triangles} → {dismantled_triangles}")
    print(f"  Reduction: {triangle_reduction:.1f}%")


def example_bpdh_accurate():
    """Measure progress toward an empty 2-core with a limited edge budget."""
    print("\n" + "="*60)
    print("Example 2: BPDH_Accurate (50-edge budget)")
    print("="*60)

    G = nx.barabasi_albert_graph(80, 4, seed=42)
    print(f"Network: BA (N={G.number_of_nodes()}, E={G.number_of_edges()})")

    original_2core = len(nx.k_core(G, k=2).nodes())
    original_3core = len(nx.k_core(G, k=3).nodes())

    print("\nOriginal k-cores:")
    print(f"  2-core: {original_2core} nodes")
    print(f"  3-core: {original_3core} nodes")

    # This local variant stops at the forest target or the edge budget.
    dismantler = NetworkDismantler(
        selector=BPDH_Accurate(
            target_k=2,
            dismantling_targets={2: 0.0}  # Reduce to 0%
        ),
        operator=EdgeRemovalOperator()
    )

    G_dismantled, removed_edges = dismantler.dismantle(G, num_elements=50)

    dismantled_2core = len(nx.k_core(G_dismantled, k=2).nodes())
    dismantled_3core = len(nx.k_core(G_dismantled, k=3).nodes())

    print(f"\nAfter removing {len(removed_edges)} edges:")
    print(f"  2-core: {original_2core} → {dismantled_2core} nodes")
    print(f"  3-core: {original_3core} → {dismantled_3core} nodes")

    if dismantled_2core == 0:
        print("  The residual graph is a forest.")
    else:
        print("  Budget exhausted with a nonempty 2-core.")


def example_bpdh_triangle_elimination():
    """Measure triangle reduction."""
    print("\n" + "="*60)
    print("Example 3: Triangle Reduction with BPDH")
    print("="*60)

    G = nx.barabasi_albert_graph(100, 4, seed=42)

    original_triangles = count_triangles(G)
    print(f"Original triangles: {original_triangles}")

    dismantler = NetworkDismantler(
        selector=BPDH(target_k=2),
        operator=EdgeRemovalOperator()
    )

    G_dismantled, removed_edges = dismantler.dismantle(G, num_elements=15)

    dismantled_triangles = count_triangles(G_dismantled)
    reduction = (1 - dismantled_triangles/original_triangles) * 100

    print(f"\nWith just {len(removed_edges)} edges removed:")
    print(f"  Triangles: {original_triangles} → {dismantled_triangles}")
    print(f"  Reduction: {reduction:.1f}%")
    print(f"  Efficiency: {reduction/len(removed_edges):.1f}% per edge")


if __name__ == "__main__":
    example_bpdh_fast()
    example_bpdh_accurate()
    example_bpdh_triangle_elimination()

    print("\n" + "="*60)
    print("✓ All BPDH edge selection examples completed!")
    print("="*60)
