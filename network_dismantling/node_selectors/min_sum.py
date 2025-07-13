import networkx as nx
import numpy as np
from tqdm import tqdm  # type: ignore
from typing import List, Dict, Set, Tuple

from network_dismantling.node_selectors.node_selector import NodeSelector

class MinSum(NodeSelector):
    """
    忠实实现 Braunstein et al. (2016) "Network Dismantling" 论文中的三阶段算法。
    
    该算法旨在找到一个近似最优的节点集，其移除可以将网络分解为
    许多小的连通分量。它与简单的启发式方法有根本不同。

    该算法的 `select` 方法可以接受 `num_nodes` 参数：
    - 如果 `num_nodes` 为 0，则返回算法优化得到的完整结果集
    - 如果 `num_nodes` > 0，则返回前 `num_nodes` 个结果，不足时用其他节点填充
    
    警告：此算法计算量极大，在大型网络上可能需要数小时或更长时间。
    """
    def __init__(
        self,
        T: int = 35,
        max_iter: int = 100,
        tolerance: float = 1e-5,
        damping_factor: float = 0.5,
        tree_break_threshold_C: int = 100,
        rg_target_C: int = 100,
        enable_rg: bool = True
    ):
        """
        初始化算法参数。

        :param T: Min-Sum算法中的最大激活时间。论文中使用 T=35。
        :param max_iter: Min-Sum消息传递的最大迭代次数。
        :param tolerance: Min-Sum消息传递的收敛阈值。
        :param damping_factor: 消息更新的阻尼因子，用于帮助在有环图上收敛。
        :param tree_break_threshold_C: 阶段二中，树需要被分解的目标尺寸阈值。
        :param rg_target_C: 阶段三中，重新引入节点时LCC允许的最大尺寸。
        :param enable_rg: 是否启用第三阶段（贪婪重构）。对于真实网络建议开启。
        """
        self.T = T  # Max activation time
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.damping_factor = damping_factor
        self.C1 = tree_break_threshold_C # C in paper's notation
        self.C2 = rg_target_C # C' in paper's notation
        self.enable_rg = enable_rg
        
        # 成本函数 psi(t_i)。t_i=0表示被移除，成本为1+epsilon。t_i>0表示激活时间，成本为0。
        # epsilon 是一个微小的随机噪声，用于打破对称性。
        self.psi_0_cost = 1.0 
        self.psi_t_cost = 0.0

    def select(self, G: nx.Graph, num_nodes: int = 0) -> List[int]:
        """
        执行完整的三阶段网络拆解算法。
        
        :param G: 输入网络图
        :param num_nodes: 如果为0，则由算法决定返回的节点数量；
                         否则返回前num_nodes个结果，不足时用其他节点填充
        :return: 选中的节点列表
        """
        print("--- 阶段 1: Min-Sum 消息传递去环 ---")
        decycling_set = self._stage1_min_sum_decycling(G)
        print(f"找到 {len(decycling_set)} 个节点用于去环。")

        print("\n--- 阶段 2: 贪婪地分解树 ---")
        remaining_nodes = set(G.nodes()) - decycling_set
        G_forest = G.subgraph(remaining_nodes).copy()
        
        tree_breaking_nodes = self._stage2_greedy_tree_breaking(G_forest, self.C1)
        print(f"找到 {len(tree_breaking_nodes)} 个额外节点用于分解大树。")

        # 初始的完整拆解集
        initial_dismantling_set = decycling_set.union(tree_breaking_nodes)
        print(f"\n初始拆解集大小: {len(initial_dismantling_set)}")
        
        if not self.enable_rg:
            print("\n未启用阶段 3。")
            final_dismantling_set = initial_dismantling_set
        else:
            print("\n--- 阶段 3: 贪婪地重新引入节点 (RG) ---")
            final_dismantling_set = self._stage3_greedy_reintroduction(G, initial_dismantling_set, self.C2)
            print(f"优化后最终拆解集大小: {len(final_dismantling_set)}")

        # 如果num_nodes为0，由算法决定返回的节点数量
        if num_nodes == 0:
            return list(final_dismantling_set)
        
        # 否则返回前num_nodes个结果
        final_list = list(final_dismantling_set)
        
        if len(final_list) >= num_nodes:
            # 如果结果足够，返回前num_nodes个
            return final_list[:num_nodes]
        else:
            # 如果结果不足，用其他节点填充
            all_nodes = set(G.nodes())
            unused_nodes = list(all_nodes - final_dismantling_set)
            
            # 按节点度数降序排序，优先选择度数高的节点
            # 度数高的节点对网络连通性影响更大，是更好的候选节点
            unused_nodes.sort(key=lambda node: len(list(G.neighbors(node))), reverse=True)
            
            # 填充到num_nodes个节点
            needed_nodes = num_nodes - len(final_list)
            final_list.extend(unused_nodes[:needed_nodes])
            
            print(f"结果不足，从剩余 {len(unused_nodes)} 个节点中按度数降序选择 {needed_nodes} 个节点填充。")
            return final_list

    def _stage1_min_sum_decycling(self, G: nx.Graph) -> Set[int]:
        """实现论文中的Min-Sum消息传递算法以找到近似最优的去环集。"""
        nodes = list(G.nodes())
        adj = G.adj
        
        # 为每个节点的 psi_0 成本添加微小随机噪声以打破对称性
        np.random.seed(42)  # 为了可重现性
        psi_costs = {i: self.psi_0_cost + 1e-6 * np.random.rand() for i in nodes}

        # 初始化L和R消息：L[k][i] 是从节点k发送到节点i的L消息，R同理
        L_messages = {k: {i: np.zeros(self.T + 1) for i in adj[k]} for k in nodes}
        R_messages = {k: {i: np.zeros(self.T + 1) for i in adj[k]} for k in nodes}

        for iteration in tqdm(range(self.max_iter), desc="Min-Sum Iterations"):
            max_change = 0.0
            new_L_messages = {k: {i: np.zeros(self.T + 1) for i in adj[k]} for k in nodes}
            new_R_messages = {k: {i: np.zeros(self.T + 1) for i in adj[k]} for k in nodes}

            for k in nodes:
                for i in adj[k]:
                    # 计算从 k 发送到 i 的消息（在cavity图中去掉边k-i）
                    other_neighbors = [j for j in adj[k] if j != i]
                    
                    # 计算新的L消息: L_{k->i}(t_k)
                    new_L_ki = np.zeros(self.T + 1)
                    
                    # 对 t_k = 0: L_{k->i}(0) = psi_k(0)
                    new_L_ki[0] = psi_costs[k]
                    
                    # 对 t_k > 0: L_{k->i}(t_k) = psi_k(t_k) + sum_{j in neighbors\i} L_{j->k}(t_k)
                    for t_k in range(1, self.T + 1):
                        cost = self.psi_t_cost  # psi_k(t_k) = 0 for t_k > 0
                        for j in other_neighbors:
                            cost += L_messages[j][k][t_k] if t_k < len(L_messages[j][k]) else L_messages[j][k][-1]
                        new_L_ki[t_k] = cost
                    
                    # 计算新的R消息: R_{k->i}(t_k)
                    new_R_ki = np.zeros(self.T + 1)
                    
                    for t_k in range(self.T + 1):
                        # R_{k->i}(t_k) = min(L_{k->i}(t_k), min_{t'_k > t_k} L_{k->i}(t'_k))
                        current_L = new_L_ki[t_k]
                        if t_k < self.T:
                            future_min = np.min(new_L_ki[t_k+1:])
                            new_R_ki[t_k] = min(current_L, future_min)
                        else:
                            new_R_ki[t_k] = current_L
                    
                    new_L_messages[k][i] = new_L_ki
                    new_R_messages[k][i] = new_R_ki

            # 阻尼更新和收敛检查
            for k in nodes:
                for i in adj[k]:
                    # L消息更新
                    old_L = L_messages[k][i]
                    new_L = new_L_messages[k][i]
                    change_L = np.max(np.abs(new_L - old_L))
                    if change_L > max_change:
                        max_change = change_L
                    L_messages[k][i] = (1 - self.damping_factor) * old_L + self.damping_factor * new_L
                    
                    # R消息更新
                    old_R = R_messages[k][i]
                    new_R = new_R_messages[k][i]
                    change_R = np.max(np.abs(new_R - old_R))
                    if change_R > max_change:
                        max_change = change_R
                    R_messages[k][i] = (1 - self.damping_factor) * old_R + self.damping_factor * new_R

            if max_change < self.tolerance:
                print(f"\n在第 {iteration + 1} 次迭代后收敛。")
                break
        
        # 迭代结束，计算最终决策
        decycling_set = set()
        for i in nodes:
            neighbors = list(adj[i])
            
            # 计算局部场 h_i(t_i)
            h_i = np.zeros(self.T + 1)
            
            # 对 t_i = 0
            h_i[0] = psi_costs[i]
            
            # 对 t_i > 0
            for t_i in range(1, self.T + 1):
                cost = self.psi_t_cost  # psi_i(t_i) = 0 for t_i > 0
                
                # 添加来自所有邻居的消息贡献
                for j in neighbors:
                    # 添加max(0, R_{j->i}(t_i) - L_{j->i})
                    L_j_i_min = np.min(L_messages[j][i])  # L_{j->i} = min_t L_{j->i}(t)
                    R_j_i_ti = R_messages[j][i][t_i] if t_i < len(R_messages[j][i]) else R_messages[j][i][-1]
                    cost += max(0, R_j_i_ti - L_j_i_min)
                
                h_i[t_i] = cost

            # 找到成本最小的激活时间
            best_t = np.argmin(h_i)
            if best_t == 0:
                decycling_set.add(i)
                
        return decycling_set

    def _stage2_greedy_tree_breaking(self, G_forest: nx.Graph, C: int) -> Set[int]:
        """对于森林中的每棵尺寸 > C 的树，贪婪地移除节点以将其分解。"""
        breaking_nodes = set()
        # 找出所有连通分量（即森林中的树）
        components = [comp for comp in nx.connected_components(G_forest) if len(comp) > C]

        for comp_nodes in tqdm(components, desc="Breaking large trees"):
            tree = G_forest.subgraph(comp_nodes).copy()
            
            while tree.number_of_nodes() > C:
                best_node_to_remove = -1
                min_largest_subtree_size = float('inf')

                # 寻找最优的移除节点
                for node in tree.nodes():
                    # 模拟移除该节点
                    temp_tree = tree.copy()
                    temp_tree.remove_node(node)
                    
                    if temp_tree.number_of_nodes() == 0:
                        largest_subtree_size = 0
                    else:
                        largest_subtree_size = max(len(c) for c in nx.connected_components(temp_tree))
                    
                    if largest_subtree_size < min_largest_subtree_size:
                        min_largest_subtree_size = largest_subtree_size
                        best_node_to_remove = node

                if best_node_to_remove != -1:
                    breaking_nodes.add(best_node_to_remove)
                    tree.remove_node(best_node_to_remove)
                else:
                    # 如果找不到节点，则退出（理论上不应发生）
                    break
                    
        return breaking_nodes
        
    def _stage3_greedy_reintroduction(self, G: nx.Graph, initial_dismantling_set: Set[int], C_target: int) -> Set[int]:
        """贪婪地将已移除的节点放回，只要LCC大小不超过C_target。"""
        current_removed_set = list(initial_dismantling_set)
        
        while True:
            nodes_in_graph = set(G.nodes()) - set(current_removed_set)
            
            best_node_to_readd = -1
            smallest_new_lcc = float('inf')

            # 寻找最优的重构节点
            progress_bar = tqdm(current_removed_set, desc="Trying to reintroduce nodes", leave=False)
            for node in progress_bar:
                # 模拟将节点放回
                potential_nodes = nodes_in_graph.union({node})
                temp_G = G.subgraph(potential_nodes)
                
                if temp_G.number_of_nodes() == 0:
                    new_lcc_size = 0
                else:
                    new_lcc_size = max(len(c) for c in nx.connected_components(temp_G))
                
                if new_lcc_size < smallest_new_lcc:
                    smallest_new_lcc = new_lcc_size
                    best_node_to_readd = node
            
            # 检查是否可以执行重构
            if best_node_to_readd != -1 and smallest_new_lcc <= C_target:
                print(f"  Reintroducing node {best_node_to_readd}, new LCC size: {smallest_new_lcc}")
                current_removed_set.remove(best_node_to_readd)
            else:
                # 如果没有节点可以被有利地放回，则结束
                print("  No more nodes can be reintroduced.")
                break
                
        return set(current_removed_set)
