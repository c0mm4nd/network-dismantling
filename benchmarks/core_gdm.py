"""CoreGDM on cyclic inputs with the released GAT and forest splitter."""

from hashlib import sha256
from math import ceil
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import networkx as nx
import numpy as np
import torch
from network_dismantling.node_selectors import CoreGDM
from network_dismantling.node_selectors.grassia import REVISION, DIGEST
from .baselines import checkpoint
from .transport import load

FILES = {
    "GDM/models/layers/gat_conv.py": "2040d4812c1f068080bafc3b4484a82915ac4511821a48ebb467771120f41521",
    "GDM/models/GAT.py": "c7678ff38394df527ed7f03c3ef158161637b02059694de9a61680a788743bd6",
    "CoreGDM/treebreaker.py": "3ce84fbe3750faa7bc568cbddab3b8fe637ca79e6966aa94a3e20998c3bd648b",
}


def cases():
    for name, g in [
        ("Karate", nx.karate_club_graph()),
        ("Florentine", nx.florentine_families_graph()),
        ("LesMis", nx.les_miserables_graph()),
        ("Davis", nx.davis_southern_women_graph()),
        *[
            (f"ER100-{i}", nx.fast_gnp_random_graph(100, 3 / 99, seed=i))
            for i in range(3)
        ],
        *[(f"BA100-{i}", nx.barabasi_albert_graph(100, 2, seed=i)) for i in range(3)],
    ]:
        yield name, nx.convert_node_labels_to_integers(g), ceil(len(g) * 0.10)


def release(cache, weights):
    """Use the released dense-edge-index path. Adapt only package imports."""
    base = f"https://raw.githubusercontent.com/NetworkDismantling/review/{REVISION}/network_dismantling/"
    layer, model, tree = [
        load(cache, Path(p).name, base + p, digest).decode()
        for p, digest in FILES.items()
    ]
    module = ModuleType("_review_core_gdm")
    sys.modules[module.__name__] = module
    # No compiled sparse tensors or training/CLI utilities are used here.
    layer = layer.replace(
        "from torch_sparse import SparseTensor, set_diag",
        "from torch_geometric.typing import SparseTensor",
    )
    model = model.replace(
        "from network_dismantling.GDM.models.base import BaseModel",
        "from torch.nn import Module as BaseModel",
    )
    model = "\n".join(
        line
        for line in model.splitlines()
        if not line.startswith("from network_dismantling.GDM.")
    )
    for src in (layer, model, tree):
        exec(src, module.__dict__)
    args = SimpleNamespace(
        features=range(4),
        conv_layers=[5] * 4,
        heads=[10] * 4,
        fc_layers=[100, 1],
        concat=[True] * 4,
        negative_slope=[0.2] * 4,
        dropout=[0.3] * 4,
        bias=[True] * 4,
        seed_train=0,
    )
    if sha256(weights.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected GDM weights")
    gat = module.GAT_Model(args)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    # lin_l and lin_r alias the same projection in the original layer.
    for k in list(state):
        if ".lin_l." in k:
            state[k.replace(".lin_l.", ".lin_r.")] = state[k]
    gat.load_state_dict(state)
    return gat.eval(), module


def peel(graph):
    g = graph.copy()
    while leaves := [v for v, d in g.degree if d < 2]:
        g.remove_nodes_from(leaves)
    return g


@torch.no_grad()
def predictions(g, model):
    degree = np.array([d for _, d in g.degree], dtype=float)
    degree /= degree.max()
    chi = (degree - degree.mean()) ** 2 / degree.mean()
    clustering = nx.clustering(g)
    core = nx.core_number(g)
    scale = max(core.values())
    x = torch.tensor(
        np.column_stack(
            [chi, [clustering[v] for v in g], degree, [core[v] / scale for v in g]]
        ),
        dtype=torch.float32,
    )
    ix = {v: i for i, v in enumerate(g)}
    edges = torch.tensor(
        [(ix[v], ix[w]) for v in g for w in g[v]], dtype=torch.long
    ).T.contiguous()
    return dict(zip(g, model(x, edges).tolist(), strict=True))


def largest(g):
    return max(map(len, nx.connected_components(g)), default=0)


def reference(g, limit, model, tree):
    h = g.copy()
    core = peel(h)
    scores = predictions(core, model)
    cuts = []
    while core and largest(h) > limit:
        part = max(nx.connected_components(core), key=len)
        v = max((i for i in core if i in part), key=scores.get)
        cuts.append(v)
        h.remove_node(v)
        core = peel(h)
    count = len(cuts)
    if largest(h) > limit:
        forest = tree.Graph()
        for u, v in h.edges:
            forest.add_edge(u + 1, v + 1)
        for node in tree.tree_breaker(forest, limit):
            h.remove_node(node - 1)
            cuts.append(node - 1)
            if largest(h) <= limit:
                break
    return scores, count, cuts


def prefix(g, limit, cuts):
    h = g.copy()
    for i, v in enumerate(cuts, 1):
        if v not in h:
            raise ValueError("Invalid CoreGDM cut")
        h.remove_node(v)
        if largest(h) <= limit:
            return i
    raise ValueError("Invalid CoreGDM threshold")


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    weights = checkpoint(cache)
    model, tree = release(cache / "coregdm", weights)
    ours = CoreGDM(checkpoint=weights)
    print("graph,limit,core_steps,scores,reference,cuts")
    for name, g, limit in cases():
        scores, count, order = reference(g, limit, model, tree)
        trace = ours.select(g, len(g))
        trace = trace[: prefix(g, limit, trace)]
        print(
            name,
            limit,
            count,
            " ".join(f"{k}:{v}" for k, v in scores.items()),
            " ".join(map(str, order)),
            " ".join(map(str, trace)),
            sep=",",
            flush=True,
        )


def unpack(row, g):
    scores = {}
    for pair in row["scores"].split():
        k, v = pair.split(":")
        if int(k) in scores or not 0 <= float(v) <= 1:
            raise ValueError("Invalid CoreGDM scores")
        scores[int(k)] = float(v)
    if scores.keys() != set(peel(g)):
        raise ValueError("Invalid CoreGDM initial core")
    return scores


def comparisons(root, read, expect):
    rows = read(root / "core_gdm.csv", ["graph"])
    expect(rows, ((name,) for name, _, _ in cases()))
    for name, g, limit in cases():
        row = rows[name,]
        scores = unpack(row, g)
        order = list(map(int, row["reference"].split()))
        actual = list(map(int, row["cuts"].split()))
        count = int(row["core_steps"])
        if (
            int(row["limit"]) != limit
            or not 0 < count <= len(order)
            or actual != order
            or prefix(g, limit, order) != len(order)
        ):
            raise ValueError("Invalid CoreGDM sequence")
        h = g.copy()
        for i, cut in enumerate(order):
            core = peel(h)
            if i < count:
                if not core:
                    raise ValueError("Invalid CoreGDM stage")
                component = max(nx.connected_components(core), key=len)
                if cut != max((v for v in core if v in component), key=scores.get):
                    raise ValueError("Invalid CoreGDM core cut")
            elif core:
                raise ValueError("Invalid CoreGDM tree stage")
            h.remove_node(cut)
        yield name + "-10pct", "CoreGDM-sequence-cost", prefix(g, limit, actual), len(
            order
        )
