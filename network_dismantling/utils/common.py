import numpy as np
import networkx as nx
from numpy import random as rand
from typing import List, Tuple, Dict, Any


def get_path_length(
    graph: nx.Graph, path_list: List[List[Any]], directed: bool = False
) -> List[float]:
    """
    Returns lengths of a list of paths.

    Args:
        graph: NetworkX graph object
        path_list: List of paths (each path is a list of nodes)
        directed: Whether to treat the graph as directed

    Returns:
        List of path lengths
    """
    length_list = []

    # Iterate over all paths
    for path in path_list:
        length = 0
        # Add weights of each edge along the path
        for edge in get_edges(path, directed):
            length = length + graph.edges[edge]["weight"]
        length_list.append(length)

    return length_list


def get_shortest_paths(
    graph: nx.Graph,
    source: Any,
    target: Any,
    num_paths: int,
    desired_path: List[Any] = [],
) -> List[List[Any]]:
    """
    Gets shortest simple paths up to a fixed number of paths or till a particular path is reached.
    Uses networkx's nx.shortest_simple_paths.

    Args:
        graph: NetworkX graph object
        source: Source node
        target: Target node
        num_paths: Number of paths to iterate
        desired_path: The desired path to iterate till (optional)

    Returns:
        List of shortest paths
    """
    paths = []
    X = nx.shortest_simple_paths(graph, source, target, weight="weight")
    k = num_paths

    if not desired_path:
        # Iterate over num_paths
        for counter, path in enumerate(X):
            paths.append(path)
            if counter == k - 1:
                break
        return paths
    else:
        # Keep iterating till desired_path is found
        for counter, path in enumerate(X):
            paths.append(path)
            if path == desired_path:
                break
        return paths


def get_edges(path: List[Any], directed: bool = False) -> List[Tuple[Any, Any]]:
    """
    Returns a list of edges from a path.

    Args:
        path: List of nodes forming a path
        directed: Whether to treat edges as directed

    Returns:
        List of edges
    """
    edge_list = []
    for i in range(len(path)):
        if i + 1 < len(path):
            if directed == False:
                lower_node = min(path[i : i + 2])
                upper_node = max(path[i : i + 2])
                edge_list.append((lower_node, upper_node))
            else:
                edge_list.append(tuple(path[i : i + 2]))

    return edge_list


def sort_dict(
    in_dict: Dict[Any, float], reverse: bool = False
) -> List[Tuple[Any, float]]:
    """
    Returns a dictionary sorted by values.

    Args:
        in_dict: Dictionary to sort
        reverse: Whether to sort in descending order

    Returns:
        List of (key, value) tuples sorted by value
    """
    return sorted(in_dict.items(), key=lambda kv: kv[1], reverse=reverse)


def randomized_rounding(
    G: nx.Graph,
    s: Any,
    t: Any,
    E: List[Tuple[Any, Any]],
    delta: np.ndarray,
    nPaths: int,
    pStar: List[Any],
    min_length: float,
) -> Tuple[List[Tuple[Any, Any]], float, int]:
    """
    Performs randomized rounding on the solution of the linear program.

    Args:
        G: NetworkX graph
        s: Source node
        t: Target node
        E: List of edges
        delta: Solution vector from LP
        nPaths: Number of paths found
        pStar: Desired path
        min_length: Minimum path length threshold

    Returns:
        Tuple of (cut_edges, entropy, num_tries)
    """
    uniqueVals = np.unique(delta)
    # Calculate entropy safely, handling zeros properly
    # For x=0: x*log2(x) should be 0 (limit as x->0)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_delta = np.log2(delta)
        entropy_terms = delta * log_delta
        # Set 0*(-inf) = 0 and any other invalid values to 0
        entropy_terms = np.where(np.isfinite(entropy_terms), entropy_terms, 0)
        entropy = -np.sum(entropy_terms, dtype=np.float64)
    m = len(E)

    nSamples = np.ceil(np.log(4 * nPaths))
    sample = np.zeros(delta.shape)
    numTries = 1

    for ii in range(int(nSamples)):
        r = rand.rand(m)
        sample = np.logical_or(sample, [(r[ii] < delta[ii]) for ii in range(m)])

    cutEdges = [E[i] for i in np.where(sample)[0]]
    cutGraph = G.copy()
    for e in cutEdges:
        cutGraph.remove_edge(*e)

    sps = nx.shortest_simple_paths(cutGraph, source=s, target=t, weight="weight")
    shortest_path = next(sps)
    if shortest_path == pStar:
        try:
            shortest_path = next(sps)
            spl = get_path_length(cutGraph, [shortest_path])[0]
        except:
            spl = np.inf
    else:
        spl = get_path_length(cutGraph, [shortest_path])[0]

    while spl <= min_length:
        numTries += 1
        if numTries > 100:
            print("failed after 100 tries, using all edges with nonzero probability")
            cutEdges = [E[i] for i in np.flatnonzero(delta > 0)]
            break
        else:
            sample = np.zeros(delta.shape)
            for ii in range(int(nSamples)):
                r = rand.rand(m)
                sample = np.logical_or(sample, [(r[ii] < delta[ii]) for ii in range(m)])

        cutEdges = [E[i] for i in np.where(sample)[0]]
        cutGraph = G.copy()
        for e in cutEdges:
            cutGraph.remove_edge(*e)

        sps = nx.shortest_simple_paths(cutGraph, source=s, target=t, weight="weight")
        shortest_path = next(sps)
        if shortest_path == pStar:
            try:
                shortest_path = next(sps)
                spl = get_path_length(cutGraph, [shortest_path])[0]
            except:
                spl = np.inf
        else:
            spl = get_path_length(cutGraph, [shortest_path])[0]

    return cutEdges, entropy, numTries


def ensure_graph_attributes(G: nx.Graph) -> nx.Graph:
    """
    Ensures that the graph has the required 'weight' and 'cost' attributes.
    If not present, assigns default values.

    Args:
        G: NetworkX graph

    Returns:
        Graph with required attributes
    """
    G_copy = G.copy()

    # Ensure weight attribute exists
    if not nx.is_weighted(G_copy):
        for edge in G_copy.edges():
            G_copy.edges[edge]["weight"] = 1.0

    # Ensure cost attribute exists
    costs = nx.get_edge_attributes(G_copy, "cost")
    if not costs:
        for edge in G_copy.edges():
            G_copy.edges[edge]["cost"] = 1.0

    return G_copy


def require_simple_undirected(G: nx.Graph) -> None:
    """Check assumptions of selectors defined for simple undirected graphs."""
    if G.is_directed() or G.is_multigraph() or nx.number_of_selfloops(G):
        raise nx.NetworkXNotImplemented("Expected a simple undirected graph without loops")
