"""
Spatial Network Dismantling Examples
====================================

Algorithms for networks with geographic coordinates.
Assumes: pip install network-dismantling
"""

import networkx as nx
from network_dismantling.spatial import (
    DisintegrationCircleModel,
    RegionCentralityRSD,
    RegionCentralityRSE,
    GA_SNDHC,
    SpatialUtils,
)


def example_region_centrality_rsd():
    """Region-based dismantling using sum of degrees."""
    print("\n" + "="*60)
    print("Example 1: Region Centrality RSD (Adaptive Greedy)")
    print("="*60)

    # Create spatial network (nodes have 'pos' attribute)
    G = nx.random_geometric_graph(150, 0.12, seed=42)
    print(f"Network: Random Geometric (N={G.number_of_nodes()}, r=0.12)")

    # Region Centrality RSD
    selector = RegionCentralityRSD(
        num_circles=8,      # Number of circles to place
        radius=0.05,        # Circle radius
        grid_size=50        # Grid resolution
    )

    removed_nodes = selector.select_circles(G, seed=42)

    # Evaluate
    G_dismantled = G.copy()
    G_dismantled.remove_nodes_from(removed_nodes)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed: {len(removed_nodes)} nodes")
    print(f"LCC: {original_lcc} → {dismantled_lcc} ({reduction:.1f}% reduction)")


def example_circle_model_tabu():
    """Circle model with Tabu Search optimization."""
    print("\n" + "="*60)
    print("Example 2: Circle Model (Tabu Search Optimization)")
    print("="*60)

    G = nx.random_geometric_graph(100, 0.15, seed=42)
    print(f"Network: Random Geometric (N={G.number_of_nodes()})")

    # Circle Model with Tabu Search
    selector = DisintegrationCircleModel(
        num_circles=6,
        radius=0.05,
        grid_size=40,
        tabu_list_length=10,
        max_iterations=500,     # Reduced for demo
        num_candidates=50,
        performance_metric='lcc'
    )

    removed_nodes = selector.select_lcc(G, seed=42)

    # Evaluate
    G_dismantled = G.copy()
    G_dismantled.remove_nodes_from(removed_nodes)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed: {len(removed_nodes)} nodes")
    print(f"LCC reduction: {reduction:.1f}%")
    print("Tabu search is a heuristic. Other placements may yield a smaller LCC.")


def example_ga_sndhc():
    """Genetic Algorithm with heterogeneous costs."""
    print("\n" + "="*60)
    print("Example 3: GA-SNDHC (Cost-Constrained Genetic Algorithm)")
    print("="*60)

    G = nx.random_geometric_graph(100, 0.15, seed=42)
    print(f"Network: Random Geometric (N={G.number_of_nodes()})")

    # GA-SNDHC with cost constraints
    selector = GA_SNDHC(
        radius=0.04,
        grid_size=40,
        cost_parameter_p=1.0,       # Cost = degree^p
        cost_constraint_alpha=0.5,  # Budget = 50% of total cost
        population_size=10,
        num_generations=100,        # Reduced for demo
        performance_metric='lcc'
    )

    cells, removed_nodes = selector.optimize_regions(G, seed=42)

    # Evaluate
    G_dismantled = G.copy()
    G_dismantled.remove_nodes_from(removed_nodes)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    # Overlapping circles each incur the full cost of the nodes they cover.
    centers = SpatialUtils.create_grid_partition(1, 1, selector.grid_size)
    total_cost = sum(
        G.degree[v] ** selector.cost_parameter_p
        for cell in cells
        for v in SpatialUtils.get_nodes_in_circle(G, centers[cell], selector.radius)
    )
    max_cost = selector.cost_constraint_alpha * sum(
        G.degree[v] ** selector.cost_parameter_p for v in G
    )
    print(f"Selected {len(cells)} circles")

    print(f"Removed: {len(removed_nodes)} nodes")
    print(f"LCC reduction: {reduction:.1f}%")
    print(f"Total cost: {total_cost:.0f} (budget: {max_cost:.0f})")
    assert total_cost <= max_cost


def example_region_centrality_rse():
    """Region-based using sum of edges."""
    print("\n" + "="*60)
    print("Example 4: Region Centrality RSE (Edge-Based)")
    print("="*60)

    G = nx.random_geometric_graph(120, 0.13, seed=42)
    print(f"Network: Random Geometric (N={G.number_of_nodes()})")

    # Region Centrality RSE (sum of edges)
    selector = RegionCentralityRSE(
        num_circles=6,
        radius=0.05,
        grid_size=40
    )

    removed_edges = selector.select_edges(G, seed=42)

    G_dismantled = G.copy()
    G_dismantled.remove_edges_from(removed_edges)

    original_lcc = len(max(nx.connected_components(G), key=len))
    dismantled_lcc = len(max(nx.connected_components(G_dismantled), key=len))
    reduction = (1 - dismantled_lcc/original_lcc) * 100

    print(f"Removed: {len(removed_edges)} edges")
    print(f"LCC reduction: {reduction:.1f}%")
    print("Targets regions with high edge density")


if __name__ == "__main__":
    example_region_centrality_rsd()
    example_circle_model_tabu()
    example_ga_sndhc()
    example_region_centrality_rse()

    print("\n" + "="*60)
    print("✓ All spatial network examples completed!")
    print("="*60)
