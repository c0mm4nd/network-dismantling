"""Live comparisons against labels stated in captions or text."""

import networkx as nx
from network_dismantling.edge_selectors import GirvanNewman
from network_dismantling.node_selectors import FitnessCentrality


# Girvan & Newman Fig. 4(a), instructor's faction (squares). Member 9
# is drawn as a circle but marked "Mr. Hi" in the NetworkX data.
INSTRUCTOR = {1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 17, 18, 20, 22}


def first_split():
    g = nx.karate_club_graph()
    for e in GirvanNewman().select(g, g.size()):
        g.remove_edge(*e)
        if not nx.is_connected(g):
            return {v + 1 for v in nx.node_connected_component(g, 0)}
    raise ValueError("No split")


def misclassified():
    return first_split() ^ INSTRUCTOR


def chain_maxima():
    # Servedio et al. Fig. 3. Both maxima must be tied.
    scores = FitnessCentrality().scores(nx.path_graph(100))
    return {v + 1 for v, s in scores.items() if s == max(scores.values())}
