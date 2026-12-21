"""Inference for Grassia et al. (2021) with an external PyG checkpoint."""

from pathlib import Path
import hashlib

import networkx as nx
import torch
from torch import nn
from torch_geometric.nn import GATConv

from ..utils.common import require_simple_undirected

REVISION = "e5b351dfd9a0fcc1baf75125298a5ac1d178c1a8"
WEIGHTS = (
    f"https://raw.githubusercontent.com/hallofstairs/network-dismantling/{REVISION}/"
    "network_dismantling/GDM/out/models_newpg/synth_train_NEW/t_0.18/GAT_Model/"
    "Fchi_degree_clustering_coefficient_degree_kcore_CL5_5_5_5_H10_10_10_10_FL100_1_"
    "CTrue_True_True_True_NS0.2_0.2_0.2_0.2_D0.3_0.3_0.3_0.3_BTrue_True_True_True_"
    "S0_L0.003_WD1e-05_E50_SNone.h5"
)
DIGEST = "4ead420a2541d36a31dae1f335dd9574cabff806463e7eacb6a203df40c2b072"


def features(g):
    """Training order follows the sorted feature names in the checkpoint."""
    degree = torch.tensor([g.degree[v] for v in g], dtype=torch.float64)
    degree /= degree.max().clamp_min(1)
    avg = degree.mean()
    chi = (degree - avg).square() / avg if avg else degree
    clustering = nx.clustering(g)
    cores = nx.core_number(g)
    scale = max(1, max(cores.values()))
    return torch.stack(
        (
            chi,
            torch.tensor([clustering[v] for v in g]),
            degree,
            torch.tensor([cores[v] / scale for v in g]),
        ),
        1,
    ).float()


class GrassiaGAT(nn.Module):
    def __init__(self):
        super().__init__()
        widths = [4, 50, 50, 50]
        self.convolutional_layers = nn.ModuleList(
            GATConv(dim, 5, heads=10, dropout=0.3) for dim in widths
        )
        self.linear_layers = nn.ModuleList(nn.Linear(dim, 50) for dim in widths)
        self.fullyconnected_layers = nn.ModuleList(
            [nn.Linear(50, 100), nn.Linear(100, 1)]
        )

    @classmethod
    def load(cls, checkpoint):
        from io import BytesIO

        payload = Path(checkpoint).read_bytes()
        if hashlib.sha256(payload).hexdigest() != DIGEST:
            raise ValueError("Expected the published four-layer GDM checkpoint")
        state = torch.load(BytesIO(payload), weights_only=True, map_location="cpu")
        # Older PyG named the shared projection and source/destination parameters differently.
        names = {
            k.replace(".lin_l.", ".lin.")
            .replace(".att_l", ".att_src")
            .replace(".att_r", ".att_dst"): v
            for k, v in state.items()
        }
        with torch.random.fork_rng(devices=[]):
            model = cls()
        model.load_state_dict(names, strict=True)
        return model.eval()

    @torch.inference_mode()
    def scores(self, g):
        require_simple_undirected(g)
        if not g:
            return {}
        index = {v: i for i, v in enumerate(g)}
        arcs = [(index[u], index[v]) for u in g for v in g[u]]
        edges = torch.tensor(arcs, dtype=torch.long).reshape(-1, 2).T.contiguous()
        h = features(g)
        for attention, skip in zip(self.convolutional_layers, self.linear_layers):
            h = nn.functional.elu(attention(h, edges) + skip(h))
        for layer in self.fullyconnected_layers:
            h = nn.functional.elu(layer(h))
        return dict(zip(g, h.flatten().sigmoid().tolist()))
