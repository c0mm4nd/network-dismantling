"""Live comparisons against labels stated in captions or text."""

import networkx as nx
from network_dismantling.edge_selectors import GirvanNewman
from network_dismantling.node_selectors import FitnessCentrality


def misclassified():
    # Girvan & Newman Fig. 4. The text uses 1-based member IDs.
    g = nx.karate_club_graph()
    for e in GirvanNewman().select(g, g.size()):
        g.remove_edge(*e)
        if not nx.is_connected(g):
            team = nx.node_connected_component(g, 0)
            return {v + 1 for v in g if (v in team) != (g.nodes[v]["club"] == "Mr. Hi")}
    raise ValueError("No split")


def chain_maxima():
    # Servedio et al. Fig. 3. Both maxima must be tied.
    scores = FitnessCentrality().scores(nx.path_graph(100))
    return {v + 1 for v, s in scores.items() if s == max(scores.values())}
