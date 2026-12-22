"""Certify bidirected Karate optima using Salemi and Buchanan's five-hop bounds."""

from itertools import combinations
import networkx as nx

from network_dismantling.directed import StrongPairGreedy
from .distance import CASES


# Feasible witnesses for the unrestricted objective, independent of greedy output.
WITNESSES = {
    5: [0, 1, 2, 32, 33],
    10: [0, 1, 2, 3, 5, 6, 23, 31, 32, 33],
    15: [0, 1, 2, 3, 5, 6, 10, 23, 24, 25, 26, 30, 31, 32, 33],
}


def count(g, cuts, budget):
    if not len(set(cuts)) == len(cuts) <= budget or not set(cuts) <= set(g):
        raise ValueError("Invalid strong pair cuts")
    h = g.copy()
    h.remove_nodes_from(cuts)
    tc = nx.transitive_closure(h)
    return sum(tc.has_edge(v, w) and tc.has_edge(w, v) for v, w in combinations(h, 2))


def compare():
    g = nx.karate_club_graph().to_directed()
    for cutoff, budget, lower in CASES:
        if cutoff != 5:
            continue
        # Every undirected pair at distance <=5 is mutually reachable. The
        # published minimum is therefore a lower bound. Equality for one
        # witness proves the optimum over all paths on the bidirected graph.
        if count(g, WITNESSES[budget], budget) != lower:
            raise ValueError("Strong pair optimum lacks a matching upper bound")
        cuts = StrongPairGreedy().select(g, budget)
        yield f"Karate-bidirected-b{budget}", "StrongPairGreedy-pairs", count(
            g, cuts, budget
        ), lower
