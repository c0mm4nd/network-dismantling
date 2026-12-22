"""SHEAR sum aggregation and batched cost learning, CN115169555A §§91–150."""

from copy import deepcopy
import random

import networkx as nx
import torch
from torch import nn
from torch.nn import functional as F


class SumEncoder(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        if width % 2:
            raise ValueError("The concatenated SHEAR embedding needs an even width")
        self.initial = nn.Linear(inputs, width, bias=False)
        self.own = nn.Linear(width, width // 2, bias=False)
        self.neighbors = nn.Linear(width, width // 2, bias=False)

    def forward(self, x, edge_index):
        h = F.normalize(self.initial(x).relu(), dim=1)
        src, dst = edge_index
        for _ in range(3):
            pooled = torch.zeros_like(h).index_add_(0, dst, h[src])
            h = torch.cat([self.own(h), self.neighbors(pooled)], dim=1).relu()
        return h


class CostNetwork(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.W4 = nn.Linear(width, width, bias=False)
        self.W5 = nn.Linear(width, 1, bias=False)

    def forward(self, edges, graph):
        # b^T h W4 is the edge embedding scaled by a graph projection.
        if isinstance(edges, list):
            edges = torch.stack(edges)
        return self.W5((edges * self.W4(graph)).relu()).flatten()


def batch_values(encoder, decoder, states):
    """Separate graph and edge pooling for a disjoint batch of nonterminal states."""
    sizes = torch.tensor([x.size(0) for x, _ in states])
    counts = torch.tensor([edges.size(1) for _, edges in states])
    batch = torch.arange(len(states))
    vs = torch.repeat_interleave(batch, sizes)
    es = torch.repeat_interleave(batch, counts)
    u, v = torch.cat([e for _, e in states], dim=1) + (sizes.cumsum(0) - sizes)[es]
    arcs = torch.stack([torch.cat([u, v]), torch.cat([v, u])])
    h = encoder(torch.cat([x for x, _ in states]), arcs)
    graphs = h.new_zeros((len(states), h.size(1))).index_add_(0, vs, h)
    edges = F.normalize(h[u] * h[v], dim=1)
    costs = decoder(edges, graphs[es])
    penalty = (h[u] - h[v]).square().sum()
    return costs, counts, penalty


def update(model, target_encoder, samples, beta):
    states, choices, rewards, following = zip(*samples)
    costs, counts, penalty = batch_values(model.encoder, model.q_network, states)
    predictions = costs[counts.cumsum(0) - counts + torch.tensor(choices)]
    with torch.no_grad():
        target = torch.tensor(rewards, dtype=predictions.dtype)
        active = [i for i, state in enumerate(following) if state is not None]
        if active:
            values, lengths, _ = batch_values(
                target_encoder, model.target_q_network, [following[i] for i in active]
            )
            target[active] += model.gamma * torch.segment_reduce(
                values, "min", lengths=lengths
            )
    loss = (predictions - target).square().sum() + beta * penalty
    model.optimizer.zero_grad()
    loss.backward()
    model.optimizer.step()
    return loss.item()


def train(model, steps, sync_interval, beta, callback):
    """Fill the replay memory first, then count optimizer steps, not episodes."""
    if (
        not isinstance(steps, int)
        or steps < 1
        or beta < 0
        or sync_interval < 1
        or not 1 <= model.batch_size <= model.memory.maxlen
    ):
        raise ValueError("Invalid SHEAR training budget or replay configuration")
    target_encoder = deepcopy(model.encoder).requires_grad_(False)
    model.update_target_network()
    model.memory.clear()
    step = 0
    while step < steps:
        g = nx.barabasi_albert_graph(random.randint(30, 50), 2)
        denominator = model._calculate_connectivity(g) * g.size()
        state = pack(model, g)
        while state is not None:
            _, edges = state
            if random.random() < model.epsilon:
                choice = random.randrange(edges.size(1))
            else:
                with torch.no_grad():
                    values, _, _ = batch_values(model.encoder, model.q_network, [state])
                    choice = int(values.argmin())
            g.remove_edge(*edges[:, choice].tolist())
            following = pack(model, g) if g.size() else None
            model.memory.append(
                (
                    state,
                    choice,
                    model._calculate_connectivity(g) / denominator,
                    following,
                )
            )
            state = following
            if len(model.memory) < model.memory.maxlen:
                continue
            update(
                model,
                target_encoder,
                random.sample(model.memory, model.batch_size),
                beta,
            )
            step += 1
            if step % sync_interval == 0:
                model.update_target_network()
                target_encoder.load_state_dict(model.encoder.state_dict())
            if callback is not None:
                callback(step, model)
            if step == steps:
                return


def pack(model, g):
    """Training graphs have consecutive integer labels."""
    return model.get_node_features(g), torch.tensor(list(g.edges), dtype=torch.long).T
