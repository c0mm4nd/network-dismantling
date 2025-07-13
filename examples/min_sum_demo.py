"""
Min-Sum Algorithm Demo

This script demonstrates the usage of the Min-Sum network dismantling algorithms
implemented in the network dismantling framework.
"""

import networkx as nx
import numpy as np
from network_dismantling.node_selectors import MinSum, Degree
from network_dismantling.operators import NodeRemovalOperator
from network_dismantling.dismantler import NetworkDismantler
from network_dismantling.evaluators import DismantlingEvaluator, LCCSizeMetric, RelativeChangeStrategy


def create_test_networks():
    """Create various test networks for demonstration."""
    networks = {}
    
    # Karate Club graph
    networks['karate'] = nx.karate_club_graph()
    
    # Small Erdős-Rényi random graph
    networks['erdos_renyi_small'] = nx.erdos_renyi_graph(50, 0.1, seed=42)
    
    # Medium Erdős-Rényi random graph with higher connectivity
    networks['erdos_renyi_medium'] = nx.erdos_renyi_graph(100, 0.05, seed=42)
    
    # Barabási-Albert preferential attachment graph
    networks['barabasi_albert'] = nx.barabasi_albert_graph(80, 3, seed=42)
    
    # Small-world network
    networks['watts_strogatz'] = nx.watts_strogatz_graph(60, 6, 0.3, seed=42)
    
    # A more connected small graph for better Min-Sum demonstration
    networks['dense_small'] = nx.erdos_renyi_graph(30, 0.2, seed=123)
    
    return networks


def compare_selectors(G, num_nodes_to_remove=5):
    """Compare different selectors on a given graph."""
    
    # 为Min-Sum算法调整参数，特别是针对小网络
    # 提高psi_0的成本，降低树分解和重构的阈值
    min_sum_selector = MinSum(
        T=15,  # 减少最大激活时间以加快计算
        max_iter=30,  # 减少最大迭代次数
        tree_break_threshold_C=max(3, G.number_of_nodes() // 15),  # 动态设置树分解阈值
        rg_target_C=max(2, G.number_of_nodes() // 20),  # 动态设置重构目标
        enable_rg=True,
        tolerance=1e-3,  # 放宽收敛条件
        damping_factor=0.7  # 增加阻尼以帮助收敛
    )
    
    # 重新设置psi_0成本，使其更倾向于移除节点
    min_sum_selector.psi_0_cost = 0.5  # 显著降低移除节点的成本
    
    selectors = {
        'MinSum': min_sum_selector,
        'Degree': Degree()
    }
    
    results = {}
    
    print(f"Comparing selectors on graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
    print(f"Target nodes to remove: {num_nodes_to_remove}\n")
    
    # Create evaluator
    operator = NodeRemovalOperator()
    evaluator = DismantlingEvaluator([LCCSizeMetric()], RelativeChangeStrategy())
    
    for name, selector in selectors.items():
        print(f"Testing {name}...")
        
        # Create dismantler
        dismantler = NetworkDismantler(selector, operator)
        
        # Perform dismantling
        try:
            G_copy = G.copy()
            
            if name == 'MinSum':
                # Min-Sum算法不使用num_nodes_to_remove参数，它自己决定移除多少节点
                result_graph, removed_nodes = dismantler.dismantle(G_copy, 0)  # 传入0忽略
            else:
                # 其他算法使用指定的节点数量
                result_graph, removed_nodes = dismantler.dismantle(G_copy, num_nodes_to_remove)
            
            # Evaluate results
            evaluation_results = evaluator.evaluate(G, result_graph)
            
            # Calculate largest connected component size
            if result_graph.number_of_nodes() > 0:
                lcc_size = len(max(nx.connected_components(result_graph), key=len))
            else:
                lcc_size = 0
                
            results[name] = {
                'removed_nodes': removed_nodes,
                'lcc_size': lcc_size,
                'evaluation': evaluation_results,
                'efficiency': lcc_size / G.number_of_nodes() if G.number_of_nodes() > 0 else 0
            }
            
            print(f"  Removed nodes: {removed_nodes}")
            print(f"  Number of nodes removed: {len(removed_nodes)}")
            print(f"  LCC size after dismantling: {lcc_size}")
            print(f"  Dismantling efficiency: {results[name]['efficiency']:.3f}")
            
            # 如果是Min-Sum且没有移除任何节点，给出解释
            if name == 'MinSum' and len(removed_nodes) == 0:
                print(f"  Note: Min-Sum determined that no nodes need to be removed")
                print(f"        to achieve its optimization objective for this network.")
            
        except Exception as e:
            print(f"  Error: {e}")
            results[name] = None
        
        print()
    
    return results

def main():
    """Main demonstration function."""
    
    print("Min-Sum Network Dismantling Algorithm Demo")
    print("=" * 50)
    print()
    
    # Test networks
    networks = create_test_networks()
    
    print("=== Network Comparison Results ===\n")
    
    for net_name, G in networks.items():
        print(f"--- {net_name.upper()} NETWORK ---")
        num_remove = min(5, G.number_of_nodes() // 5)  # Remove up to 20% of nodes
        if num_remove > 0:
            results = compare_selectors(G, num_remove)
        else:
            print("Network too small for testing")
        print("-" * 50)
        print()
    

if __name__ == "__main__":
    main()
