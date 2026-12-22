"""
FINDER (FInding key players in complex Networks through DEep Reinforcement learning) Algorithm.

FINDER is a deep reinforcement learning approach for network dismantling that learns
to identify critical nodes through interaction with network environments. The algorithm
uses Deep Q-Networks (DQN) to learn optimal node selection policies.

The algorithm works by:
1. Modeling network dismantling as a Markov Decision Process (MDP)
2. Using Deep Q-Networks to learn value functions for node selection
3. Training on various network topologies to generalize across different graphs
4. Selecting nodes based on learned Q-values in a greedy manner

Key Components:
- State: Current network topology features (degree, centrality measures, etc.)
- Action: Selection of a node to remove
- Reward: Improvement in dismantling effectiveness (e.g., LCC size reduction)
- Policy: Deep neural network that maps states to Q-values

References:
- Fan, C., et al. "Finding key players in complex networks through deep reinforcement learning"
- Based on Deep Q-Network (DQN) framework for network dismantling
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
from typing import List, Dict, Optional, Tuple
from collections import deque
import random

from .node_selector import NodeSelector


class DQNNetwork(nn.Module):
    """
    Deep Q-Network for learning node selection policies in network dismantling.
    
    This network takes graph state features as input and outputs Q-values for each node,
    representing the expected future reward of selecting that node for removal.
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 3):
        """
        Initialize the DQN.
        
        :param input_dim: Dimension of input state features
        :param hidden_dim: Hidden layer dimension
        :param num_layers: Number of hidden layers
        """
        super().__init__()
        
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
        
        # Output layer: one value per node (will be masked for removed nodes)
        layers.append(nn.Linear(hidden_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        :param x: Input state features [batch_size, input_dim]
        :return: Q-values [batch_size, 1]
        """
        return self.network(x)


class NetworkEnvironment:
    """
    Network dismantling environment for reinforcement learning.
    
    This environment models network dismantling as an MDP where:
    - State: Current network structure and node features
    - Action: Selection of a node to remove
    - Reward: Improvement in dismantling effectiveness
    """
    
    def __init__(self, graph: nx.Graph, target_lcc_ratio: float = 0.1):
        """
        Initialize the environment.
        
        :param graph: Input graph to dismantle
        :param target_lcc_ratio: Target ratio of largest connected component
        """
        self.original_graph = graph.copy()
        self.current_graph = graph.copy()
        self.target_lcc_ratio = target_lcc_ratio
        self.removed_nodes = set()
        
        # Cache original metrics
        self.original_lcc_size = len(max(nx.connected_components(self.original_graph), key=len))
        self.target_lcc_size = int(self.original_lcc_size * target_lcc_ratio)
        
    def reset(self) -> Dict:
        """Reset environment to initial state."""
        self.current_graph = self.original_graph.copy()
        self.removed_nodes = set()
        return self.get_state()
    
    def get_state(self) -> Dict:
        """
        Get current state representation.
        
        :return: Dictionary containing state information
        """
        if self.current_graph.number_of_nodes() == 0:
            return {"node_features": np.array([]), "adjacency": np.array([]),
                    "node_list": [], "lcc_size": 0, "done": True}
        
        # Node features: [degree, betweenness, closeness, clustering]
        node_features = []
        nodes = list(self.current_graph.nodes())
        
        if len(nodes) == 0:
            return {"node_features": np.array([]), "adjacency": np.array([]),
                    "node_list": [], "lcc_size": 0, "done": True}
        
        # Compute centrality measures
        try:
            betweenness = nx.betweenness_centrality(self.current_graph)
            closeness = nx.closeness_centrality(self.current_graph)
            clustering = nx.clustering(self.current_graph)
        except:
            # Handle edge cases (empty graph, etc.)
            betweenness = {node: 0.0 for node in nodes}
            closeness = {node: 0.0 for node in nodes}
            clustering = {node: 0.0 for node in nodes}
        
        # Compute node degrees correctly
        try:
            degrees = {node: len(list(self.current_graph.neighbors(node))) for node in nodes}
        except:
            degrees = {node: 0 for node in nodes}
        
        for node in nodes:
            degree_val = degrees.get(node, 0)  # Get degree value correctly
            features = [
                degree_val / max(1, self.current_graph.number_of_nodes()),  # Normalized degree
                betweenness.get(node, 0.0),
                closeness.get(node, 0.0),
                clustering.get(node, 0.0) if isinstance(clustering, dict) else 0.0
            ]
            node_features.append(features)
        
        # Check if episode is done
        current_lcc_size = self._get_lcc_size()
        done = current_lcc_size <= self.target_lcc_size
        
        return {
            "node_features": np.array(node_features),
            "node_list": nodes,
            "done": done,
            "lcc_size": current_lcc_size
        }
    
    def step(self, action: int) -> Tuple[Dict, float, bool]:
        """
        Take an action in the environment.
        
        :param action: Node index to remove
        :return: (next_state, reward, done)
        """
        state = self.get_state()
        
        if state["done"] or len(state["node_list"]) == 0:
            return state, 0.0, True
        
        if action >= len(state["node_list"]):
            # Invalid action, give negative reward
            return state, -1.0, state["done"]
        
        # Get the actual node ID
        node_to_remove = state["node_list"][action]
        
        # Record LCC size before removal
        lcc_before = self._get_lcc_size()
        
        # Remove the node
        self.current_graph.remove_node(node_to_remove)
        self.removed_nodes.add(node_to_remove)
        
        # Get new state and calculate reward
        new_state = self.get_state()
        lcc_after = new_state["lcc_size"]
        
        # Reward based on LCC size reduction
        lcc_reduction = lcc_before - lcc_after
        reward = lcc_reduction / max(1, self.original_lcc_size)  # Normalize reward
        
        # Bonus for reaching target
        if new_state["done"]:
            reward += 1.0
        
        return new_state, reward, new_state["done"]
    
    def _get_lcc_size(self) -> int:
        """Get size of largest connected component."""
        if self.current_graph.number_of_nodes() == 0:
            return 0
        
        try:
            components = list(nx.connected_components(self.current_graph))
            if components:
                return len(max(components, key=len))
            return 0
        except:
            return 0


class ReplayBuffer:
    """Experience replay buffer for DQN training."""
    
    def __init__(self, capacity: int = 10000):
        """
        Initialize replay buffer.
        
        :param capacity: Maximum number of experiences to store
        """
        self.buffer = deque(maxlen=capacity)
    
    def push(self, experience: Tuple):
        """Add experience to buffer."""
        self.buffer.append(experience)
    
    def sample(self, batch_size: int) -> List[Tuple]:
        """Sample batch of experiences."""
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))
    
    def __len__(self) -> int:
        return len(self.buffer)


class FINDER(NodeSelector):
    """
    FINDER: Deep Reinforcement Learning approach for network dismantling.
    
    This implementation uses Deep Q-Networks (DQN) to learn optimal node selection
    policies for network dismantling tasks.
    """
    
    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 3,
        learning_rate: float = 0.001,
        epsilon: float = 0.1,
        gamma: float = 0.99,
        batch_size: int = 32,
        memory_size: int = 10000,
        target_update_freq: int = 100,
        training_episodes: int = 1000,
        pre_trained: bool = False,
        model_path: Optional[str] = None,
        *,
        checkpoint: Optional[str] = None
    ):
        """
        Initialize FINDER algorithm.
        
        :param hidden_dim: Hidden layer dimension for DQN
        :param num_layers: Number of hidden layers
        :param learning_rate: Learning rate for training
        :param epsilon: Epsilon for epsilon-greedy exploration
        :param gamma: Discount factor
        :param batch_size: Batch size for training
        :param memory_size: Replay buffer size
        :param target_update_freq: Frequency to update target network
        :param training_episodes: Number of training episodes
        :param pre_trained: Whether to use a pre-trained model
        :param model_path: Local feature-based DQN weights
        :param checkpoint: Original FINDER_ND 78000 data shard for inference
        """
        super().__init__()
        
        self._released = None
        if checkpoint is not None:
            from .finder_nd import ReleasedPolicy

            if pre_trained or model_path is not None:
                raise ValueError("Choose either a local DQN or a FINDER_ND checkpoint")
            self._released = ReleasedPolicy(checkpoint)
            self.is_trained = True
            return

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.learning_rate = learning_rate
        self.epsilon = epsilon
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.training_episodes = training_episodes
        
        # Input dimension: 4 features per node (degree, betweenness, closeness, clustering)
        self.input_dim = 4
        
        # Initialize networks
        self.q_network = DQNNetwork(self.input_dim, hidden_dim, num_layers)
        self.target_network = DQNNetwork(self.input_dim, hidden_dim, num_layers)
        
        # Copy weights to target network
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Optimizer and replay buffer
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.memory = ReplayBuffer(memory_size)
        
        # Training tracking
        self.training_step = 0
        self.is_trained = False
        
        if pre_trained and model_path:
            self.load_model(model_path)
            self.is_trained = True
    
    def select(self, G: nx.Graph, num_nodes: int) -> List[int]:
        """
        Select nodes using trained FINDER policy.
        
        :param G: Input graph
        :param num_nodes: Number of nodes to select
        :return: List of selected node IDs
        """
        if num_nodes <= 0:
            return []
        
        if not G:
            return []
        
        if self._released is not None:
            # testReal.py uses a batch size of 1% of the original graph.
            return self._released.select(G, num_nodes, step=max(1, len(G) // 100))

        # Train the model if not already trained
        if not self.is_trained:
            self._train_on_synthetic_graphs()
        
        # Dropout is only used while training, including for full-budget requests.
        self.q_network.eval()
        selected_nodes = []
        env = NetworkEnvironment(G, target_lcc_ratio=0.1)
        state = env.reset()
        
        while len(selected_nodes) < num_nodes and not state["done"]:
            if len(state["node_list"]) == 0:
                break
                
            # Get Q-values for all nodes
            node_features = state["node_features"]
            if len(node_features) == 0:
                break
                
            q_values = []
            for features in node_features:
                features_tensor = torch.FloatTensor(features).unsqueeze(0)
                with torch.no_grad():
                    q_val = self.q_network(features_tensor).item()
                q_values.append(q_val)
            
            # Select node with highest Q-value
            best_action = int(np.argmax(q_values))
            best_node = state["node_list"][best_action]
            
            # Add to selected nodes and take step
            selected_nodes.append(best_node)
            state, _, _ = env.step(best_action)
        
        if num_nodes >= len(G):
            # Preserve a full permutation after the policy reaches its target.
            selected_nodes.extend(env.current_graph)
        return selected_nodes
    
    def _train_on_synthetic_graphs(self, num_graphs: int = 50):
        """
        Train the DQN on synthetic graphs.
        
        :param num_graphs: Number of synthetic graphs to train on
        """
        print("Training FINDER model on synthetic graphs...")
        
        # Generate diverse synthetic graphs
        training_graphs = self._generate_training_graphs(num_graphs)
        
        for episode in range(self.training_episodes):
            # Randomly select a graph
            G = random.choice(training_graphs)
            
            # Initialize environment
            env = NetworkEnvironment(G, target_lcc_ratio=0.1)
            state = env.reset()
            
            total_reward = 0
            steps = 0
            max_steps = min(50, G.number_of_nodes() // 2)  # Limit episode length
            
            while not state["done"] and steps < max_steps:
                if len(state["node_list"]) == 0:
                    break
                
                # Epsilon-greedy action selection
                if random.random() < self.epsilon:
                    action = random.randint(0, len(state["node_list"]) - 1)
                else:
                    action = self._select_action(state)
                
                # Take step
                next_state, reward, done = env.step(action)
                total_reward += reward
                
                # Store experience
                self.memory.push((state, action, reward, next_state, done))
                
                # Train if we have enough experiences
                if len(self.memory) >= self.batch_size:
                    self._train_step()
                
                state = next_state
                steps += 1
            
            # Update target network periodically
            if episode % self.target_update_freq == 0:
                self.target_network.load_state_dict(self.q_network.state_dict())
            
            # Decay epsilon
            self.epsilon = max(0.01, self.epsilon * 0.995)
            
            if episode % 100 == 0:
                print(f"Episode {episode}, Reward: {total_reward:.3f}, Epsilon: {self.epsilon:.3f}")
        
        self.is_trained = True
        print("Training completed!")
    
    def _select_action(self, state: Dict) -> int:
        """Select action using current Q-network."""
        node_features = state["node_features"]
        if len(node_features) == 0:
            return 0
        
        q_values = []
        for features in node_features:
            features_tensor = torch.FloatTensor(features).unsqueeze(0)
            with torch.no_grad():
                q_val = self.q_network(features_tensor).item()
            q_values.append(q_val)
        
        return int(np.argmax(q_values))
    
    def _train_step(self):
        """Perform one training step."""
        if len(self.memory) < self.batch_size:
            return
        
        # Sample batch from memory
        batch = self.memory.sample(self.batch_size)
        
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Convert to tensors and compute loss
        losses = []
        
        for i in range(len(batch)):
            state = states[i]
            action = actions[i]
            reward = rewards[i]
            next_state = next_states[i]
            done = dones[i]
            
            if len(state["node_list"]) == 0 or action >= len(state["node_list"]):
                continue
            
            # Current Q-value
            current_features = torch.FloatTensor(state["node_features"][action]).unsqueeze(0)
            current_q = self.q_network(current_features)
            
            # Target Q-value
            if done or len(next_state["node_list"]) == 0:
                target_q = reward
            else:
                # Get max Q-value for next state
                next_q_values = []
                for features in next_state["node_features"]:
                    features_tensor = torch.FloatTensor(features).unsqueeze(0)
                    with torch.no_grad():
                        q_val = self.target_network(features_tensor).item()
                    next_q_values.append(q_val)
                
                max_next_q = max(next_q_values) if next_q_values else 0
                target_q = reward + self.gamma * max_next_q
            
            # Compute loss
            target_tensor = torch.FloatTensor([target_q]).unsqueeze(0)
            loss = F.mse_loss(current_q, target_tensor)
            losses.append(loss)
        
        if losses:
            # Compute total loss and backpropagate
            total_loss = torch.stack(losses).mean()
            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()
            
            self.training_step += 1
    
    def _generate_training_graphs(self, num_graphs: int) -> List[nx.Graph]:
        """Generate diverse synthetic graphs for training."""
        graphs = []
        
        for _ in range(num_graphs):
            graph_type = random.choice(['erdos_renyi', 'barabasi_albert', 'watts_strogatz', 'powerlaw'])
            n = random.randint(20, 100)  # Graph size
            
            try:
                if graph_type == 'erdos_renyi':
                    p = random.uniform(0.1, 0.3)
                    G = nx.erdos_renyi_graph(n, p)
                elif graph_type == 'barabasi_albert':
                    m = random.randint(2, min(5, n//2))
                    G = nx.barabasi_albert_graph(n, m)
                elif graph_type == 'watts_strogatz':
                    k = random.randint(4, min(10, n//2))
                    p = random.uniform(0.1, 0.5)
                    G = nx.watts_strogatz_graph(n, k, p)
                else:  # powerlaw
                    G = nx.powerlaw_cluster_graph(n, random.randint(2, 5), random.uniform(0.1, 0.5))
                
                # Only keep graphs with nodes and edges
                if G.number_of_nodes() > 10 and G.number_of_edges() > 0:
                    # Ensure connectivity
                    if nx.is_connected(G):
                        graphs.append(G)
            except:
                # Skip invalid graphs
                continue
        
        # If we don't have enough graphs, add some simple ones
        while len(graphs) < num_graphs // 2:
            n = random.randint(20, 50)
            G = nx.erdos_renyi_graph(n, 0.2)
            if G.number_of_nodes() > 10 and G.number_of_edges() > 0 and nx.is_connected(G):
                graphs.append(G)
        
        return graphs
    
    def save_model(self, path: str):
        """Save trained model."""
        if self._released is not None:
            raise ValueError("FINDER_ND is inference-only")
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'hyperparameters': {
                'hidden_dim': self.hidden_dim,
                'num_layers': self.num_layers,
                'learning_rate': self.learning_rate,
                'input_dim': self.input_dim
            }
        }, path)
    
    def load_model(self, path: str):
        """Load pre-trained model."""
        if self._released is not None:
            raise ValueError("FINDER_ND is inference-only")
        checkpoint = torch.load(path, map_location='cpu')
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.is_trained = True
