import numpy as np
import networkx as nx
from itertools import pairwise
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
    return [
        sum(graph.edges[edge]["weight"] for edge in get_edges(path, directed))
        for path in path_list
    ]


def get_shortest_paths(
    graph: nx.Graph,
    source: Any,
    target: Any,
    num_paths: int,
    desired_path: List[Any] | None = None,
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
    for path in nx.shortest_simple_paths(graph, source, target, weight="weight"):
        paths.append(path)
        if desired_path:
            if path == desired_path:
                break
        elif len(paths) == num_paths:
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
    if directed:
        return list(pairwise(path))
    return [(min(u, v), max(u, v)) for u, v in pairwise(path)]


def validate_desired_path(source: Any, target: Any, path: List[Any]) -> None:
    """Check the endpoints and simplicity of the protected path."""
    if path[0] != source or path[-1] != target:
        raise ValueError("Desired path must start at source and end at target")
    if len(path) != len(np.unique(path)):
        raise ValueError("Desired path cannot contain cycles")


def prepare_path_graph(G: nx.Graph, path: List[Any]) -> nx.Graph:
    """Copy the graph, supply default edge attributes and check the path."""
    graph = ensure_graph_attributes(G)
    for u, v in get_edges(path):
        if not (graph.has_edge(u, v) or graph.has_edge(v, u)):
            raise ValueError(f"Edge {(u, v)} from desired path not found in graph")
    return graph


def shortest_alternative(
    graph: nx.Graph, source: Any, target: Any, desired_path: List[Any]
) -> List[Any] | None:
    """Find the shortest competing route, including ties with the protected path."""
    paths = nx.shortest_simple_paths(graph, source, target, weight="weight")
    return next((path for path in paths if path != desired_path), None)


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
    # Zero probabilities contribute zero to the entropy.
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = delta * np.log2(delta)
        entropy = -np.sum(np.where(np.isfinite(terms), terms, 0), dtype=np.float64)

    samples = int(np.ceil(np.log(4 * nPaths)))
    max_tries = 100
    for attempt in range(1, max_tries + 1):
        selected = np.zeros(delta.shape, dtype=bool)
        for _ in range(samples):
            selected |= rand.rand(len(E)) < delta

        cut_edges = [E[i] for i in np.flatnonzero(selected)]
        residual = G.copy()
        residual.remove_edges_from(cut_edges)
        alternative = shortest_alternative(residual, s, t, pStar)
        if (
            alternative is None
            or get_path_length(residual, [alternative])[0] > min_length
        ):
            return cut_edges, entropy, attempt

    # The fallback counts as an additional attempt in the reported statistics.
    print(f"failed after {max_tries} tries, using all edges with nonzero probability")
    return [E[i] for i in np.flatnonzero(delta > 0)], entropy, max_tries + 1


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
        raise nx.NetworkXNotImplemented(
            "Expected a simple undirected graph without loops"
        )
