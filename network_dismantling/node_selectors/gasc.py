"""
GASC (Graph Attention network integrated with Shortcut Connections mechanism)

Implementation based on:
Hong, L., Xu, M., Liu, Y., Zhang, X., & Fan, C. (2025).
A deep learning dismantling approach for understanding the structural vulnerability
of complex networks. Chaos, Solitons and Fractals, 194, 116148.
DOI: 10.1016/j.chaos.2025.116148
"""

import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx
import numpy as np
from typing import List, Optional
from tqdm import tqdm

from network_dismantling.utils.early_stopper import EarlyStopper
from .node_selector import NodeSelector


class ShortcutGATLayer(nn.Module):
    """
    GAT layer with shortcut connection mechanism.

    Implements: H(f) = ELU(F(f, wi) + f • ws)
    where F is the GAT operation and ws is the shortcut weight.
    """

    def __init__(self, in_channels, out_channels, heads=4):
        super().__init__()
        self.gat = GATConv(in_channels, out_channels, heads=heads, concat=True)
        self.shortcut = nn.Linear(in_channels, out_channels * heads)
        self.out_channels = out_channels
        self.heads = heads

    def forward(self, x, edge_index):
        # GAT operation
        gat_out = self.gat(x, edge_index)
        # Shortcut connection
        shortcut_out = self.shortcut(x)
        # Combine with ELU activation
        return F.elu(gat_out + shortcut_out)


class GASCModel(nn.Module):
    """
    GASC neural network model with 4 GAT layers + shortcut connections + MLP.

    Architecture:
    - 4 GAT layers with multi-head attention (4 heads)
    - Shortcut connections between layers (ResNet-inspired)
    - MLP with 4 layers: [64, 32, 16, 8]
    - Output: Dismantling score for each node
    """

    def __init__(self, input_dim=2, hidden_dim=64, num_gat_layers=4, heads=4):
        """
        Initialize GASC model.

        Args:
            input_dim: Dimension of input features (degree + betweenness)
            hidden_dim: Hidden dimension for embeddings
            num_gat_layers: Number of GAT layers (default: 4)
            heads: Number of attention heads (default: 4)
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_gat_layers = num_gat_layers
        self.heads = heads

        # GAT layers with shortcut connections
        self.gat_layers = nn.ModuleList()

        # First layer: input_dim -> hidden_dim
        self.gat_layers.append(
            ShortcutGATLayer(input_dim, hidden_dim, heads=heads)
        )

        # Middle layers: (hidden_dim * heads) -> hidden_dim
        for _ in range(num_gat_layers - 1):
            self.gat_layers.append(
                ShortcutGATLayer(hidden_dim * heads, hidden_dim, heads=heads)
            )

        # MLP regressor: [64, 32, 16, 8] -> 1
        mlp_input_dim = hidden_dim * heads
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, 64),
            nn.ELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ELU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ELU(),
            nn.Dropout(0.2),
            nn.Linear(16, 8),
            nn.ELU(),
            nn.Linear(8, 1),
            nn.Sigmoid()  # Output in [0, 1]
        )

    def forward(self, data):
        """
        Forward pass.

        Args:
            data: PyG Data object with x (features) and edge_index

        Returns:
            Tensor of dismantling scores for each node
        """
        x, edge_index = data.x, data.edge_index

        # Pass through GAT layers with shortcut connections
        for gat_layer in self.gat_layers:
            x = gat_layer(x, edge_index)

        # Pass through MLP to get dismantling scores
        scores = self.mlp(x).squeeze(-1)

        return scores


class UnsupervisedLoss(nn.Module):
    """
    Unsupervised loss function for GASC.

    Loss = Loss1 + Loss2
    where:
    - Loss1 = Expected number of unaffected nodes (considers cascade effects)
    - Loss2 = Expected number of attacked nodes (regularization)
    """

    def __init__(self):
        super().__init__()

    def forward(self, scores, edge_index, num_nodes):
        """
        Compute unsupervised loss.

        Args:
            scores: Dismantling scores for each node
            edge_index: Edge connectivity
            num_nodes: Total number of nodes

        Returns:
            Total loss value
        """
        # Loss2: Expected number of attacked nodes
        loss2 = torch.sum(scores)

        # Loss1: Expected number of unaffected nodes (cascade effect)
        # For each node, compute product over neighbors of (1 / (1 + score_neighbor))
        loss1 = 0.0
        for node in range(num_nodes):
            # Find neighbors
            neighbors_mask = edge_index[0] == node
            neighbor_indices = edge_index[1][neighbors_mask]

            if len(neighbor_indices) > 0:
                # Product over neighbors
                neighbor_scores = scores[neighbor_indices]
                product = torch.prod(1.0 / (1.0 + neighbor_scores))
                loss1 += product
            else:
                # Isolated node
                loss1 += 1.0

        return loss1 + loss2


class GASC_BA(NodeSelector):
    """
    GASC-BA: GASC trained on Barabási-Albert networks.

    Fast and efficient variant trained on BA synthetic networks.
    Recommended when efficiency is prioritized.

    Reference:
    Hong, L., et al. (2025). A deep learning dismantling approach for
    understanding the structural vulnerability of complex networks.
    Chaos, Solitons and Fractals, 194, 116148.
    """

    def __init__(
        self,
        hidden_dim=64,
        num_gat_layers=4,
        heads=4,
        num_training_networks=10000,
        training_epochs=300,
        batch_size=128,
        learning_rate=1e-4,
        early_stopper: Optional[EarlyStopper] = None,
    ):
        """
        Initialize GASC-BA.

        Args:
            hidden_dim: Hidden dimension for GAT layers (default: 64)
            num_gat_layers: Number of GAT layers (default: 4)
            heads: Number of attention heads (default: 4)
            num_training_networks: Number of synthetic networks for training (default: 10000)
            training_epochs: Maximum training epochs (default: 300)
            batch_size: Training batch size (default: 128)
            learning_rate: Learning rate (default: 1e-4)
            early_stopper: Optional early stopping mechanism
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_gat_layers = num_gat_layers
        self.heads = heads
        self.num_training_networks = num_training_networks
        self.training_epochs = training_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.early_stopper = early_stopper

        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Train the model
        self.train_model()

    def train_model(self):
        """Train GASC model on BA synthetic networks."""
        print(f"Generating {self.num_training_networks} BA training networks...")

        # Generate BA synthetic networks (30-50 nodes)
        train_networks = []
        for _ in tqdm(range(self.num_training_networks), desc="Generating BA networks"):
            num_nodes = np.random.randint(30, 51)
            m = np.random.randint(2, 5)  # Number of edges to attach
            G = nx.barabasi_albert_graph(num_nodes, m)
            train_networks.append(G)

        # Initialize model
        self.model = GASCModel(
            input_dim=2,  # degree + betweenness
            hidden_dim=self.hidden_dim,
            num_gat_layers=self.num_gat_layers,
            heads=self.heads
        ).to(self.device)

        # Optimizer with weight decay
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-5
        )

        # Loss function
        criterion = UnsupervisedLoss()

        print(f"Training GASC-BA model for {self.training_epochs} epochs...")

        for epoch in tqdm(range(self.training_epochs), desc="Training GASC-BA"):
            self.model.train()
            total_loss = 0
            num_batches = 0

            # Shuffle networks for each epoch
            np.random.shuffle(train_networks)

            # Process in batches
            for i in range(0, len(train_networks), self.batch_size):
                batch_networks = train_networks[i:i + self.batch_size]
                batch_loss = 0

                for G in batch_networks:
                    # Extract features
                    data = self._prepare_data(G).to(self.device)

                    # Forward pass
                    scores = self.model(data)

                    # Compute loss
                    loss = criterion(scores, data.edge_index, G.number_of_nodes())
                    batch_loss += loss

                # Backward pass
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()

                total_loss += batch_loss.item()
                num_batches += 1

            avg_loss = total_loss / num_batches

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{self.training_epochs}, Loss: {avg_loss:.4f}")

            # Early stopping
            if self.early_stopper is not None and self.early_stopper.should_stop(avg_loss):
                print(f"Early stopping at epoch {epoch + 1}")
                break

    def select(self, G: nx.Graph, num_nodes: int) -> List[int]:
        """
        Select nodes to remove using trained GASC-BA model.

        Args:
            G: Graph to dismantle
            num_nodes: Number of nodes to select

        Returns:
            List of node indices to remove
        """
        self.model.eval()

        # Prepare data
        data = self._prepare_data(G).to(self.device)

        # Get dismantling scores
        with torch.no_grad():
            scores = self.model(data).cpu().numpy()

        # Sort nodes by score (descending)
        node_score_pairs = [(node, scores[i]) for i, node in enumerate(G.nodes())]
        node_score_pairs.sort(key=lambda x: x[1], reverse=True)

        # Select top num_nodes
        selected_nodes = [node for node, _ in node_score_pairs[:num_nodes]]

        return selected_nodes

    def _prepare_data(self, G: nx.Graph) -> Data:
        """
        Prepare PyG Data object from NetworkX graph.

        Features: degree centrality, betweenness centrality
        """
        # Compute features
        degrees = dict(G.degree())
        betweenness = nx.betweenness_centrality(G)

        # Create feature matrix
        features = []
        for node in G.nodes():
            features.append([
                degrees[node],
                betweenness[node]
            ])

        x = torch.tensor(features, dtype=torch.float32)

        # Convert to PyG Data
        data = from_networkx(G)
        data.x = x

        return data


class GASC_CM(GASC_BA):
    """
    GASC-CM: GASC with Configuration Model tailored to target network.

    Trains on synthetic networks generated using Configuration Model
    to preserve degree distribution of target network.
    Recommended when effectiveness is prioritized.

    Reference:
    Hong, L., et al. (2025). A deep learning dismantling approach for
    understanding the structural vulnerability of complex networks.
    Chaos, Solitons and Fractals, 194, 116148.
    """

    def __init__(
        self,
        target_graph: nx.Graph,
        hidden_dim=64,
        num_gat_layers=4,
        heads=4,
        num_training_networks=10000,
        training_epochs=300,
        batch_size=128,
        learning_rate=1e-4,
        early_stopper: Optional[EarlyStopper] = None,
    ):
        """
        Initialize GASC-CM with target graph for network tailoring.

        Args:
            target_graph: Target graph to tailor training networks to
            hidden_dim: Hidden dimension for GAT layers (default: 64)
            num_gat_layers: Number of GAT layers (default: 4)
            heads: Number of attention heads (default: 4)
            num_training_networks: Number of synthetic networks for training (default: 10000)
            training_epochs: Maximum training epochs (default: 300)
            batch_size: Training batch size (default: 128)
            learning_rate: Learning rate (default: 1e-4)
            early_stopper: Optional early stopping mechanism
        """
        self.target_graph = target_graph

        # Call parent constructor (which will call train_model)
        super().__init__(
            hidden_dim=hidden_dim,
            num_gat_layers=num_gat_layers,
            heads=heads,
            num_training_networks=num_training_networks,
            training_epochs=training_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            early_stopper=early_stopper,
        )

    def train_model(self):
        """Train GASC model on Configuration Model networks tailored to target."""
        print(f"Generating {self.num_training_networks} Configuration Model networks...")
        print("Tailoring to target graph's degree distribution...")

        # Calculate degree distribution of target graph
        target_degrees = [d for n, d in self.target_graph.degree()]
        target_avg_degree = np.mean(target_degrees)

        print(f"Target graph: {self.target_graph.number_of_nodes()} nodes, "
              f"avg degree: {target_avg_degree:.2f}")

        # Generate Configuration Model networks
        train_networks = []
        for _ in tqdm(range(self.num_training_networks), desc="Generating CM networks"):
            # Sample network size
            num_nodes = np.random.randint(30, 51)

            # Sample degrees using roulette wheel selection (50 iterations)
            sampled_degrees = []
            for _ in range(num_nodes):
                # Roulette wheel selection from target degree distribution
                degree = np.random.choice(target_degrees)
                sampled_degrees.append(degree)

            # Ensure sum of degrees is even for Configuration Model
            if sum(sampled_degrees) % 2 != 0:
                sampled_degrees[0] += 1

            # Generate graph using Configuration Model
            try:
                G = nx.configuration_model(sampled_degrees)
                G = nx.Graph(G)  # Remove multi-edges and self-loops
                G.remove_edges_from(nx.selfloop_edges(G))

                # Only keep if connected
                if nx.is_connected(G):
                    train_networks.append(G)
            except:
                # If configuration model fails, fall back to BA
                m = max(2, int(target_avg_degree / 2))
                G = nx.barabasi_albert_graph(num_nodes, m)
                train_networks.append(G)

        print(f"Successfully generated {len(train_networks)} training networks")

        # Initialize model
        self.model = GASCModel(
            input_dim=2,  # degree + betweenness
            hidden_dim=self.hidden_dim,
            num_gat_layers=self.num_gat_layers,
            heads=self.heads
        ).to(self.device)

        # Optimizer with weight decay
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-5
        )

        # Loss function
        criterion = UnsupervisedLoss()

        print(f"Training GASC-CM model for {self.training_epochs} epochs...")

        for epoch in tqdm(range(self.training_epochs), desc="Training GASC-CM"):
            self.model.train()
            total_loss = 0
            num_batches = 0

            # Shuffle networks for each epoch
            np.random.shuffle(train_networks)

            # Process in batches
            for i in range(0, len(train_networks), self.batch_size):
                batch_networks = train_networks[i:i + self.batch_size]
                batch_loss = 0

                for G in batch_networks:
                    # Extract features
                    data = self._prepare_data(G).to(self.device)

                    # Forward pass
                    scores = self.model(data)

                    # Compute loss
                    loss = criterion(scores, data.edge_index, G.number_of_nodes())
                    batch_loss += loss

                # Backward pass
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()

                total_loss += batch_loss.item()
                num_batches += 1

            avg_loss = total_loss / num_batches

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{self.training_epochs}, Loss: {avg_loss:.4f}")

            # Early stopping
            if self.early_stopper is not None and self.early_stopper.should_stop(avg_loss):
                print(f"Early stopping at epoch {epoch + 1}")
                break
