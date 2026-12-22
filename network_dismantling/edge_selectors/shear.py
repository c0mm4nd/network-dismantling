"""SHEAR Edge Selector Implementation.

This module implements the SHEAR (Searching High-value Edges Attack sequence 
through deep Reinforcement learning) algorithm for edge selection in network 
dismantling tasks.

Reference:
Chen, L., Wang, L., Zeng, C., Liu, H., & Chen, J. (2023). Searching High-value 
Edges Attack sequence through deep Reinforcement learning. Knowledge-Based 
Systems, 272, 110562.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
import networkx as nx
from typing import List, Tuple, Any, Optional, Dict
import pickle
import os

from .edge_selector import EdgeSelector

from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx


class GraphEncoder(nn.Module):
    """Graph encoder using GraphSAGE to obtain edge embeddings."""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 2):
        super(GraphEncoder, self).__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        
        # Initial layer
        self.W1 = nn.Linear(input_dim, hidden_dim)
        
        # GraphSAGE layers
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            in_dim = hidden_dim if i > 0 else hidden_dim
            self.convs.append(SAGEConv(in_dim, hidden_dim))
        
        self.W2 = nn.Linear(hidden_dim, hidden_dim)
        self.W3 = nn.Linear(hidden_dim, hidden_dim)
        # Output layer to handle concatenated features
        self.output_layer = nn.Linear(hidden_dim * 2, hidden_dim)
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass through the graph encoder."""
        # Initial node embedding
        h = F.relu(self.W1(x))
        h = F.normalize(h, p=2, dim=1)
        
        # GraphSAGE aggregation
        for i, conv in enumerate(self.convs):
            h_neighbors = conv(h, edge_index)
            
            # Apply separate transformations before concatenation
            h_self = self.W2(h)
            h_neigh = self.W3(h_neighbors)
            
            # Concatenate and apply output layer - avoid inplace operations
            h_concat = torch.cat([h_self, h_neigh], dim=1)
            h_new = F.relu(self.output_layer(h_concat))
            h = F.normalize(h_new, p=2, dim=1)  # Create new tensor instead of inplace
        
        return h
    
    def get_edge_embedding(self, node_embeddings: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Get edge embeddings using Hadamard product."""
        edge_embeddings = []
        for i in range(edge_index.shape[1]):
            u, v = edge_index[:, i]
            # Hadamard product
            edge_emb = node_embeddings[u] * node_embeddings[v]
            edge_emb = F.normalize(edge_emb, p=2, dim=0)
            edge_embeddings.append(edge_emb)
        
        if edge_embeddings:
            return torch.stack(edge_embeddings)
        else:
            return torch.empty(0, node_embeddings.shape[1])


class QNetwork(nn.Module):
    """Q-network for evaluating edge removal actions."""
    
    def __init__(self, edge_dim: int, hidden_dim: int = 128):
        super(QNetwork, self).__init__()
        self.W4 = nn.Linear(edge_dim * 2, hidden_dim)
        self.W5 = nn.Linear(hidden_dim, 1)
        
    def forward(self, edge_embeddings: List[torch.Tensor], graph_embedding: torch.Tensor) -> torch.Tensor:
        """Forward pass through the Q-network."""
        # Stack edge embeddings into a single tensor
        if not edge_embeddings:
            return torch.tensor([])
        
        edge_tensor = torch.stack(edge_embeddings)  # [num_edges, edge_dim]
        
        # Expand graph embedding to match batch size
        batch_size = edge_tensor.size(0)
        graph_expanded = graph_embedding.unsqueeze(0).expand(batch_size, -1)  # [num_edges, graph_dim]
        
        # Combine edge embeddings and graph embedding
        combined = torch.cat([edge_tensor, graph_expanded], dim=1)  # [num_edges, edge_dim + graph_dim]
        
        # Apply MLP
        h = F.relu(self.W4(combined))
        q_values = self.W5(h).squeeze(1)  # [num_edges]
        
        return q_values


class SHEARSelector(EdgeSelector):
    """SHEAR edge selector implementation.
    
    This class implements the SHEAR algorithm for selecting high-value edges
    in network dismantling tasks using deep reinforcement learning.
    """
    
    def __init__(self, 
                 node_feature_dim: int = 32,
                 hidden_dim: int = 64,
                 learning_rate: float = 3e-5,
                 gamma: float = 0.99,
                 epsilon: float = 0.1,
                 buffer_size: int = 20000,
                 batch_size: int = 32,
                 model_path: Optional[str] = None,
                 *, paper: bool = False):
        """Initialize SHEAR selector.
        
        Args:
            node_feature_dim: Dimension of node features
            hidden_dim: Hidden dimension for neural networks
            learning_rate: Learning rate for optimization
            gamma: Discount factor for Q-learning
            epsilon: Epsilon for epsilon-greedy policy
            buffer_size: Size of experience replay buffer
            batch_size: Batch size for training
            model_path: Path to saved model
            paper: Use three sum aggregation rounds and minimize expected ANC (optional)
        """
        self.node_feature_dim = node_feature_dim
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.model_path = model_path
        
        # Initialize networks
        self.paper = paper
        if paper:
            from .shear_dqn import SumEncoder, CostNetwork
            self.encoder = SumEncoder(node_feature_dim, hidden_dim)
            self.q_network = CostNetwork(hidden_dim)
            self.target_q_network = CostNetwork(hidden_dim)
        else:
            self.encoder = GraphEncoder(node_feature_dim, hidden_dim, hidden_dim)
            self.q_network = QNetwork(hidden_dim, hidden_dim)
            self.target_q_network = QNetwork(hidden_dim, hidden_dim)
        
        # Copy parameters to target network
        self.target_q_network.load_state_dict(self.q_network.state_dict())
        
        # Optimizer
        self.optimizer = optim.Adam(
            list(self.encoder.parameters()) + list(self.q_network.parameters()),
            lr=learning_rate
        )
        
        # Experience replay buffer
        self.memory = deque(maxlen=buffer_size)
        
        # Load pre-trained model if available
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    @classmethod
    def from_pretrained(cls, seed: int, *, checkpoint: str = "best"):
        """Load a bundled cost model for inference, without optimizer state.

        Each seed has a validation-selected model and a final 250k-step model
        ("latest"). These are local reproductions trained on synthetic graphs.
        """
        if type(seed) is not int or seed not in range(3) or checkpoint not in ("best", "latest"):
            raise ValueError("Expected seed 0–2 and checkpoint 'best' or 'latest'")
        path = Path(__file__).with_name("weights") / f"shear-{seed}-{checkpoint}.npz"
        with torch.random.fork_rng(devices=[]):
            model = cls(paper=True)
        with np.load(path, allow_pickle=False) as archive:
            for prefix, module in (("encoder", model.encoder), ("q_network", model.q_network)):
                state = {
                    key: torch.from_numpy(archive[f"{prefix}.{key}"])
                    for key in module.state_dict()
                }
                module.load_state_dict(state)
                module.eval()
        model.update_target_network()
        return model

    def get_node_features(self, G: nx.Graph) -> torch.Tensor:
        """Get node features using degree as primary feature."""
        features = []
        node_list = list(G.nodes())
        
        for node in node_list:
            degree = len(list(G.neighbors(node)))  # Simple way to get degree
            # Create feature vector: [degree, 1, 1, ..., 1]
            feat = np.ones(self.node_feature_dim)
            feat[0] = degree
            features.append(feat)
        
        # Convert to numpy array first, then to tensor
        features_array = np.array(features)
        return torch.FloatTensor(features_array)
    
    def graph_to_torch(self, G: nx.Graph) -> Data:
        """Convert NetworkX graph to PyTorch Geometric data."""
        # Get node features
        x = self.get_node_features(G)
        
        # Get edge indices
        edge_list = list(G.edges())
        if not edge_list:
            return Data(x=x, edge_index=torch.empty((2, 0), dtype=torch.long))
        
        # Map nodes to indices
        node_to_idx = {node: i for i, node in enumerate(G.nodes())}
        edge_index = torch.LongTensor([[node_to_idx[u], node_to_idx[v]] for u, v in edge_list]).t()
        
        # Add reverse edges (for undirected graph)
        edge_index = torch.cat([edge_index, edge_index[[1, 0]]], dim=1)
        
        return Data(x=x, edge_index=edge_index)
    
    def get_state(self, G: nx.Graph) -> Tuple[List[torch.Tensor], torch.Tensor, List[Tuple[Any, Any]]]:
        """Get current graph state representation."""
        # Convert graph data
        data = self.graph_to_torch(G)
        
        if data.edge_index is None or data.edge_index.shape[1] == 0:
            return [], torch.zeros(self.hidden_dim), []
        
        # Get node embeddings - allow gradients for training
        node_embeddings = self.encoder(data.x, data.edge_index)
        
        # Get edge embeddings
        edges = list(G.edges())
        # The first half of edge_index follows G.edges(), before reverse arcs.
        src, dst = data.edge_index[:, :len(edges)]
        pairs = node_embeddings[src] * node_embeddings[dst]
        edge_embeddings = list(F.normalize(pairs, p=2, dim=1).unbind())

        # Graph embedding (sum of all node embeddings)
        graph_embedding = torch.sum(node_embeddings, dim=0)
        
        return edge_embeddings, graph_embedding, edges
    
    @torch.no_grad()
    def select_action(self, G: nx.Graph, training: bool = True) -> Optional[Tuple[Any, Any]]:
        """Select edge to remove using epsilon-greedy policy."""
        if len(G.edges()) == 0:
            return None
        
        edge_embeddings, graph_embedding, edges = self.get_state(G)
        
        if not edges:
            return None
        
        # Epsilon-greedy policy
        if training and random.random() < self.epsilon:
            return random.choice(edges)
        
        # Calculate Q-values
        with torch.no_grad():
            q_values = self.q_network(edge_embeddings, graph_embedding)
            if q_values.numel() == 0:
                return random.choice(edges)
            best_edge_idx = int(q_values.argmin() if self.paper else q_values.argmax())  # Convert to int
        
        return edges[best_edge_idx]
    
    def calculate_reward(self, G_before: nx.Graph, G_after: nx.Graph) -> float:
        """Calculate reward based on connectivity reduction."""
        def pairwise_connectivity(G):
            if len(G.nodes()) == 0:
                return 0
            total = 0
            for component in nx.connected_components(G):
                size = len(component)
                total += size * (size - 1) / 2
            return total
        
        conn_before = pairwise_connectivity(G_before)
        conn_after = pairwise_connectivity(G_after)
        
        # Normalized reward
        if conn_before > 0:
            reward = (conn_before - conn_after) / conn_before
        else:
            reward = 0
        
        return reward
    
    def remember(self, graph: nx.Graph, action: Tuple[Any, Any], reward: float, next_graph: Optional[nx.Graph]):
        """Store experience in replay buffer."""
        if self.paper:
            raise ValueError("Use train_steps for batched cost replay")
        # Store graph objects instead of computed states to avoid gradient issues
        self.memory.append((graph.copy(), action, reward, next_graph.copy() if next_graph else None))
    
    def replay(self):
        """Experience replay for training."""
        if self.paper:
            raise ValueError("Use train_steps for batched cost replay")
        if len(self.memory) < self.batch_size:
            return
        
        # Sample a single experience to avoid gradient computation issues
        graph, action, reward, next_graph = random.choice(self.memory)
        
        # Get current state
        edge_embeddings, graph_embedding, edges = self.get_state(graph)
        
        if action not in edges:
            return
            
        action_idx = edges.index(action)
        
        # Current Q-values for all edges
        q_values = self.q_network(edge_embeddings, graph_embedding)
        if q_values.numel() == 0:
            return
            
        q_value = q_values[action_idx]
        
        # Target Q-value calculation
        if next_graph is None:  # Terminal state
            target = reward
        else:
            next_edge_embs, next_graph_emb, _ = self.get_state(next_graph)
            if next_edge_embs:
                with torch.no_grad():
                    next_q_values = self.target_q_network(next_edge_embs, next_graph_emb)
                    if next_q_values.numel() > 0:
                        target = reward + self.gamma * torch.max(next_q_values).item()
                    else:
                        target = reward
            else:
                target = reward
        
        # Calculate loss - make sure target has no gradient
        target_tensor = torch.tensor(target, dtype=torch.float32, requires_grad=False)
        loss = F.mse_loss(q_value, target_tensor)
        
        # Backpropagation with gradient clearing
        self.optimizer.zero_grad()
        loss.backward(retain_graph=False)
        self.optimizer.step()
    
    def update_target_network(self):
        """Update target network."""
        self.target_q_network.load_state_dict(self.q_network.state_dict())
    
    def train_steps(self, steps=250000, *, sync_interval=1000, beta=0.001, callback=None):
        """Use the published cost-minimizing DQN configuration with paper=True."""
        from .shear_dqn import train
        if not self.paper:
            raise ValueError("train_steps requires paper=True")
        train(self, steps, sync_interval, beta, callback)

    def train(self, num_episodes: int = 1000, update_interval: int = 100, *, anc_reward=False):
        """Train with relative improvements or the negative per-cut ANC contribution.

        With anc_reward=True each original edge has equal cost. Undiscounted
        rewards then sum to minus the ANC of the entire deletion sequence.
        """
        if self.paper:
            raise ValueError("Use train_steps for the cost-minimizing model")
        for episode in range(num_episodes):
            # Generate random graph (30-50 nodes BA network)
            n_nodes = random.randint(30, 50)
            G = nx.barabasi_albert_graph(n_nodes, 2)
            
            normalizer = self._calculate_connectivity(G) * G.size() if anc_reward else None
            episode_reward = 0
            
            while len(G.edges()) > 0:
                # Select action
                edge = self.select_action(G, training=True)
                if edge is None:
                    break
                
                # Execute action on a copy to avoid modifying the original
                G_next = G.copy()
                if G_next.has_edge(*edge):
                    G_next.remove_edge(*edge)
                
                # Calculate reward
                if anc_reward:
                    reward = -self._calculate_connectivity(G_next) / normalizer
                else:
                    reward = self.calculate_reward(G, G_next)
                episode_reward += reward
                
                # Store experience with graph objects
                next_graph = G_next if len(G_next.edges()) > 0 else None
                self.remember(G, edge, reward, next_graph)
                
                # Update graph
                G = G_next
                
                # Experience replay
                if len(self.memory) >= self.batch_size:
                    self.replay()
            
            # Update target network periodically
            if episode % update_interval == 0:
                self.update_target_network()
                print(f"Episode {episode}, Average Reward: {episode_reward:.4f}")
    
    def select(self, G: nx.Graph, num_edges: int) -> List[Tuple[Any, Any]]:
        """Select edges for removal using trained SHEAR model.
        
        Args:
            G: Input graph
            num_edges: Number of edges to select
            
        Returns:
            List of selected edges
        """
        G_copy = G.copy()
        selected_edges = []
        
        for _ in range(min(num_edges, len(G_copy.edges()))):
            edge = self.select_action(G_copy, training=False)
            if edge is None:
                break
            
            selected_edges.append(edge)
            G_copy.remove_edge(*edge)
        
        return selected_edges
    
    def get_attack_sequence(self, G: nx.Graph) -> List[Tuple[Any, Any]]:
        """Get complete attack sequence for the graph."""
        return self.select(G, len(G.edges()))
    
    @staticmethod
    def group_split_edges(G: nx.Graph, order: List[Tuple[Any, Any]]) -> List[Tuple[Any, Any]]:
        """Move each edge to the first split separating its endpoints.

        A local postprocessing option for a complete order on a simple graph.
        Each split needs all edges between its two children removed. Moving
        internal cuts later cannot delay that split and preserves all earlier
        ones. Thus every prefix has at most the original connected pair count.
        """
        from ..utils.common import require_simple_undirected

        require_simple_undirected(G)
        edges = list(order)
        position = {frozenset(e): i for i, e in enumerate(edges)}
        if len(edges) != G.size() or len(position) != len(edges) or any(
            frozenset(e) not in position for e in G.edges
        ):
            raise ValueError("Expected a permutation of all graph edges")

        # Undo deletions. At each merge, collect all original edges across
        # the split. Each vertex moves to a larger tree at most log2(n) times.
        tree = {v: {v} for v in G}
        groups = []
        for u, v in reversed(edges):
            small, large = tree[u], tree[v]
            if small is large:
                continue
            if len(small) > len(large):
                small, large = large, small
            cross = sorted(
                position[frozenset((x, y))]
                for x in small for y in G[x] if y in large
            )
            groups.append(cross)
            large.update(small)
            for x in small:
                tree[x] = large
        return [edges[i] for group in reversed(groups) for i in group]

    def evaluate_attack_sequence(self, G: nx.Graph, sequence: List[Tuple[Any, Any]]) -> float:
        """Evaluate attack sequence using ANC (Average Normalized Connectivity) metric."""
        G_copy = G.copy()
        initial_conn = self._calculate_connectivity(G_copy)
        
        if initial_conn == 0:
            return 0
        
        anc_sum = 0
        for i, edge in enumerate(sequence):
            if G_copy.has_edge(*edge):
                G_copy.remove_edge(*edge)
            conn = self._calculate_connectivity(G_copy)
            anc_sum += conn / initial_conn
        
        return anc_sum / len(sequence) if sequence else 0
    
    def _calculate_connectivity(self, G: nx.Graph) -> float:
        """Calculate graph connectivity (pairwise connectivity)."""
        total = 0
        for component in nx.connected_components(G):
            size = len(component)
            total += size * (size - 1) / 2
        return total
    
    def save_model(self, path: str):
        """Save trained model."""
        torch.save({
            'encoder_state_dict': self.encoder.state_dict(),
            'q_network_state_dict': self.q_network.state_dict(),
            'target_q_network_state_dict': self.target_q_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': {
                'paper': self.paper,
                'node_feature_dim': self.node_feature_dim,
                'hidden_dim': self.hidden_dim,
                'gamma': self.gamma,
                'epsilon': self.epsilon,
                'batch_size': self.batch_size
            }
        }, path)
    
    def load_model(self, path: str):
        """Load trained model."""
        checkpoint = torch.load(path, map_location='cpu')
        if checkpoint.get('config', {}).get('paper', False) != self.paper:
            raise ValueError("The SHEAR checkpoint requires a matching paper setting")
        self.encoder.load_state_dict(checkpoint['encoder_state_dict'])
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_q_network.load_state_dict(checkpoint['target_q_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Update config if available
        if 'config' in checkpoint:
            config = checkpoint['config']
            self.node_feature_dim = config.get('node_feature_dim', self.node_feature_dim)
            self.hidden_dim = config.get('hidden_dim', self.hidden_dim)
            self.gamma = config.get('gamma', self.gamma)
            self.epsilon = config.get('epsilon', self.epsilon)
            self.batch_size = config.get('batch_size', self.batch_size)
