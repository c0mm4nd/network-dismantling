"""Inference for Grassia et al. (2021) with an external PyG checkpoint."""

from pathlib import Path
import hashlib

import networkx as nx
import torch
from torch import nn
from torch_geometric.nn import GATConv
from torch_geometric.utils import add_self_loops, softmax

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


class SourceAttention(GATConv):
    """The released GDM layer normalizes over outgoing arcs (edge_index_j)."""

    def forward(self, x, edges):
        z = self.lin(x).view(len(x), self.heads, self.out_channels)
        src, dst = edges
        a = (z * self.att_src).sum(-1)[src] + (z * self.att_dst).sum(-1)[dst]
        weights = softmax(
            nn.functional.leaky_relu(a, self.negative_slope), src, num_nodes=len(x)
        )
        messages = z[src] * weights.unsqueeze(-1)
        return torch.zeros_like(z).index_add_(0, dst, messages).flatten(1) + self.bias


class GrassiaGAT(nn.Module):
    def __init__(self, layers=((10, 5),) * 4, dense=(100, 1)):
        super().__init__()
        self.release_flow = False
        self.convolutional_layers = nn.ModuleList()
        self.linear_layers = nn.ModuleList()
        self.fullyconnected_layers = nn.ModuleList()
        dim = 4
        for heads, width in layers:
            self.convolutional_layers.append(SourceAttention(dim, width, heads=heads))
            self.linear_layers.append(nn.Linear(dim, heads * width))
            dim = heads * width
        for width in dense:
            self.fullyconnected_layers.append(nn.Linear(dim, width))
            dim = width

    @classmethod
    def load(cls, checkpoint, *, digest=DIGEST, release_flow=False):
        from io import BytesIO

        payload = Path(checkpoint).read_bytes()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("Unexpected GDM checkpoint digest")
        state = torch.load(BytesIO(payload), weights_only=True, map_location="cpu")
        # Older PyG named the shared projection and source/destination parameters differently.
        # In the authors' target_to_source layer PyG lifts tuple entry 1
        # to the sender and entry 0 to the receiver. Both projections
        # share weights, but the two attention vectors are distinct.
        left, right = ("att_dst", "att_src") if release_flow else ("att_src", "att_dst")
        names = {
            k.replace(".lin_l.", ".lin.")
            .replace(".att_l", "." + left)
            .replace(".att_r", "." + right): v
            for k, v in state.items()
        }
        with torch.random.fork_rng(devices=[]):
            layers = [
                names[f"convolutional_layers.{i}.att_src"].shape[1:]
                for i in range(sum(k.endswith(".att_src") for k in names))
            ]
            dense = [
                len(names[f"fullyconnected_layers.{i}.bias"])
                for i in range(
                    sum(
                        k.startswith("fullyconnected_layers.") and k.endswith(".bias")
                        for k in names
                    )
                )
            ]
            model = cls(layers, dense)
        model.release_flow = release_flow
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
        edges, _ = add_self_loops(edges, num_nodes=len(g))
        if self.release_flow:
            edges = edges.flip(0)
        h = features(g)
        for attention, skip in zip(self.convolutional_layers, self.linear_layers):
            h = nn.functional.elu(attention(h, edges) + skip(h))
        for layer in self.fullyconnected_layers:
            h = nn.functional.elu(layer(h))
        return dict(zip(g, h.flatten().sigmoid().tolist()))
