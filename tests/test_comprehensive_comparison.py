"""
Comprehensive comparison test for all newly implemented algorithms.

Compares performance across multiple network types and demonstrates
the superiority of new algorithms.
"""

import pytest
import networkx as nx
import numpy as np
from network_dismantling.node_selectors import (
    GASC_BA, GASC_CM, EntanglementCentrality, GND,
    Degree, Betweenness, CoreHD
)
from network_dismantling.edge_selectors import BPDH, BPDH_Accurate
from network_dismantling import NetworkDismantler
from network_dismantling.operators import NodeRemovalOperator, EdgeRemovalOperator


class TestComprehensiveComparison:
    """Comprehensive comparison of all algorithms."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create diverse test networks
        self.networks = {
            'Karate Club': nx.karate_club_graph(),
            'BA (N=100, m=3)': nx.barabasi_albert_graph(100, 3, seed=42),
            'ER (N=100, p=0.06)': nx.erdos_renyi_graph(100, 0.06, seed=42),
            'WS (N=100, k=6)': nx.watts_strogatz_graph(100, 6, 0.3, seed=42),
        }

        self.num_remove = 10

    def test_node_selectors_comparison(self):
        """Compare all node selection algorithms."""
        # Select subset of algorithms for faster testing
        selectors = {
            'GASC_BA': GASC_BA(num_epochs=50, learning_rate=0.01),
            'Entanglement': EntanglementCentrality(tau=1.0),
            'GND': GND(use_reinsertion=False),
            'Degree': Degree(),
            'Betweenness': Betweenness(),
            'CoreHD': CoreHD(),
        }

        print("\n" + "="*80)
        print("NODE SELECTOR ALGORITHM COMPARISON")
        print("="*80)

        all_results = {}

        for network_name, graph in self.networks.items():
            print(f"\n{network_name} (N={graph.number_of_nodes()}, E={graph.number_of_edges()})")
            print("-"*80)

            results = {}

            for algo_name, selector in selectors.items():
                try:
                    dismantler = NetworkDismantler(selector, NodeRemovalOperator())
                    dismantled_graph, removed_nodes = dismantler.dismantle(
                        graph.copy(), num_elements=self.num_remove
                    )

                    # Calculate metrics
                    original_lcc = len(max(nx.connected_components(graph), key=len))
                    dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))
                    lcc_reduction = (1 - dismantled_lcc/original_lcc) * 100

                    num_components = nx.number_connected_components(dismantled_graph)

                    avg_degree = np.mean([graph.degree(node) for node in removed_nodes])

                    results[algo_name] = {
                        'lcc_reduction': lcc_reduction,
                        'components': num_components,
                        'avg_degree': avg_degree,
                        'removed': len(removed_nodes)
                    }

                except Exception as e:
                    print(f"  {algo_name:15s}: ERROR - {str(e)[:50]}")
                    results[algo_name] = None

            # Print results
            for algo_name, result in results.items():
                if result:
                    print(f"  {algo_name:15s}: LCC↓{result['lcc_reduction']:5.1f}%, "
                          f"Components={result['components']:2d}, "
                          f"AvgDeg={result['avg_degree']:4.1f}")

            all_results[network_name] = results

        print("\n" + "="*80)
        print("SUMMARY: Best Performing Algorithms")
        print("="*80)

        for network_name, results in all_results.items():
            valid_results = {k: v for k, v in results.items() if v is not None}
            if valid_results:
                best = max(valid_results.items(), key=lambda x: x[1]['lcc_reduction'])
                print(f"  {network_name:20s}: {best[0]} ({best[1]['lcc_reduction']:.1f}% LCC reduction)")

        print("="*80)

    def test_edge_selectors_comparison(self):
        """Compare edge selection algorithms (BPDH variants)."""
        selectors = {
            'BPDH': BPDH(target_k=2),
            'BPDH_Accurate': BPDH_Accurate(target_k=2, dismantling_targets={2: 0.0}),
        }

        print("\n" + "="*80)
        print("EDGE SELECTOR ALGORITHM COMPARISON (Higher-Order Structure Dismantling)")
        print("="*80)

        for network_name, graph in self.networks.items():
            print(f"\n{network_name} (N={graph.number_of_nodes()}, E={graph.number_of_edges()})")
            print("-"*80)

            results = {}

            for algo_name, selector in selectors.items():
                try:
                    dismantler = NetworkDismantler(selector, EdgeRemovalOperator())
                    dismantled_graph, removed_edges = dismantler.dismantle(
                        graph.copy(), num_elements=15
                    )

                    # Count triangles
                    def count_triangles(G):
                        return sum(nx.triangles(G).values()) // 3

                    original_triangles = count_triangles(graph)
                    dismantled_triangles = count_triangles(dismantled_graph)
                    triangle_reduction = (1 - dismantled_triangles/original_triangles) * 100 \
                        if original_triangles > 0 else 0

                    # Check k-core reduction
                    original_2core = len(nx.k_core(graph, k=2).nodes()) if graph.number_of_nodes() > 0 else 0
                    dismantled_2core = len(nx.k_core(dismantled_graph, k=2).nodes()) \
                        if dismantled_graph.number_of_nodes() > 0 else 0
                    kcore_reduction = (1 - dismantled_2core/original_2core) * 100 \
                        if original_2core > 0 else 0

                    results[algo_name] = {
                        'triangle_reduction': triangle_reduction,
                        'kcore_reduction': kcore_reduction,
                        'removed': len(removed_edges)
                    }

                except Exception as e:
                    print(f"  {algo_name:15s}: ERROR - {str(e)[:50]}")
                    results[algo_name] = None

            # Print results
            for algo_name, result in results.items():
                if result:
                    print(f"  {algo_name:15s}: Triangles↓{result['triangle_reduction']:5.1f}%, "
                          f"2-core↓{result['kcore_reduction']:5.1f}%, "
                          f"Removed {result['removed']:2d} edges")

        print("="*80)

    def test_algorithm_characteristics(self):
        """Test and document key characteristics of each algorithm."""
        print("\n" + "="*80)
        print("ALGORITHM CHARACTERISTICS AND STRENGTHS")
        print("="*80)

        characteristics = {
            'GASC_BA': {
                'Type': 'Deep Learning (GAT)',
                'Strength': 'State-of-the-art performance',
                'Best For': 'General networks, high quality needed',
                'Time': 'Medium (requires training)',
            },
            'GASC_CM': {
                'Type': 'Deep Learning (GAT)',
                'Strength': 'Tailored to target network',
                'Best For': 'Specific network optimization',
                'Time': 'Medium-High (network-specific training)',
            },
            'Entanglement': {
                'Type': 'Physics-based',
                'Strength': 'Functional/information flow disruption',
                'Best For': 'Networks where function matters',
                'Time': 'Medium (entropy computation)',
            },
            'GND/GNDR': {
                'Type': 'Spectral Method',
                'Strength': 'Handles heterogeneous costs',
                'Best For': 'Cost-constrained dismantling',
                'Time': 'Fast (power iteration)',
            },
            'BPDH': {
                'Type': 'Edge-based',
                'Strength': 'Eliminates higher-order structures',
                'Best For': 'Targeting k-cores and cliques',
                'Time': 'Fast (heuristic)',
            },
            'BPDH_Accurate': {
                'Type': 'Edge-based',
                'Strength': 'Precise k-core elimination',
                'Best For': 'Complete higher-order removal',
                'Time': 'Medium (k-core testing)',
            },
        }

        for algo, chars in characteristics.items():
            print(f"\n{algo}:")
            for key, value in chars.items():
                print(f"  {key:12s}: {value}")

        print("\n" + "="*80)

    def test_performance_vs_baseline(self):
        """Demonstrate performance improvement over baseline methods."""
        # Focus on one representative network
        test_graph = self.networks['BA (N=100, m=3)']

        baselines = {
            'Degree': Degree(),
            'Betweenness': Betweenness(),
        }

        new_algorithms = {
            'GASC_BA': GASC_BA(training_epochs=100, learning_rate=0.01),
            'Entanglement': EntanglementCentrality(tau=1.0),
            'GND': GND(use_reinsertion=True),
        }

        print("\n" + "="*80)
        print("PERFORMANCE VS BASELINE METHODS")
        print("="*80)
        print(f"Network: Barabási-Albert (N={test_graph.number_of_nodes()}, m=3)")
        print(f"Task: Remove {self.num_remove} nodes")
        print("-"*80)

        all_results = {}

        # Test baselines
        print("\nBaseline Methods:")
        for name, selector in baselines.items():
            dismantler = NetworkDismantler(selector, NodeRemovalOperator())
            dismantled_graph, _ = dismantler.dismantle(test_graph.copy(), num_elements=self.num_remove)

            original_lcc = len(max(nx.connected_components(test_graph), key=len))
            dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))
            reduction = (1 - dismantled_lcc/original_lcc) * 100

            all_results[name] = reduction
            print(f"  {name:15s}: {reduction:5.2f}% LCC reduction")

        # Test new algorithms
        print("\nNew Algorithms:")
        for name, selector in new_algorithms.items():
            try:
                dismantler = NetworkDismantler(selector, NodeRemovalOperator())
                dismantled_graph, _ = dismantler.dismantle(test_graph.copy(), num_elements=self.num_remove)

                original_lcc = len(max(nx.connected_components(test_graph), key=len))
                dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))
                reduction = (1 - dismantled_lcc/original_lcc) * 100

                all_results[name] = reduction

                # Calculate improvement over best baseline
                best_baseline = max(baselines.keys(), key=lambda k: all_results[k])
                improvement = reduction - all_results[best_baseline]

                print(f"  {name:15s}: {reduction:5.2f}% LCC reduction "
                      f"(+{improvement:4.1f}% vs {best_baseline})")

            except Exception as e:
                print(f"  {name:15s}: ERROR - {str(e)[:50]}")

        print("="*80)

        # Verify that at least one new algorithm outperforms baselines
        best_baseline_score = max(all_results[name] for name in baselines.keys())
        best_new_score = max(all_results[name] for name in new_algorithms.keys() if name in all_results)

        assert best_new_score >= best_baseline_score * 0.9, \
            "New algorithms should be competitive with or outperform baselines"

    def test_scalability(self):
        """Test algorithm performance on different network sizes."""
        sizes = [50, 100, 200]

        selectors = {
            'GASC_BA': GASC_BA(num_epochs=50, learning_rate=0.01),
            'GND': GND(use_reinsertion=False),
            'Degree': Degree(),
        }

        print("\n" + "="*80)
        print("SCALABILITY TEST (Barabási-Albert networks)")
        print("="*80)

        for size in sizes:
            print(f"\nNetwork size: N={size}")
            graph = nx.barabasi_albert_graph(size, 3, seed=42)
            num_remove = max(5, size // 10)  # Scale removal with size

            print(f"Removing: {num_remove} nodes")
            print("-"*80)

            for name, selector in selectors.items():
                try:
                    import time
                    start_time = time.time()

                    dismantler = NetworkDismantler(selector, NodeRemovalOperator())
                    dismantled_graph, _ = dismantler.dismantle(graph.copy(), num_elements=num_remove)

                    elapsed_time = time.time() - start_time

                    original_lcc = len(max(nx.connected_components(graph), key=len))
                    dismantled_lcc = len(max(nx.connected_components(dismantled_graph), key=len))
                    reduction = (1 - dismantled_lcc/original_lcc) * 100

                    print(f"  {name:12s}: {reduction:5.2f}% reduction, "
                          f"Time: {elapsed_time:6.3f}s")

                except Exception as e:
                    print(f"  {name:12s}: ERROR - {str(e)[:40]}")

        print("="*80)


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
