from collections.abc import Hashable
from itertools import pairwise

import networkx as nx
import numpy as np
from numpy import random as rand

from .._api import renamed_keywords


def get_path_length(
    graph: nx.Graph, path_list: list[list[Hashable]], directed: bool = False
) -> list[float]:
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
    source: Hashable,
    target: Hashable,
    num_paths: int,
    desired_path: list[Hashable] | None = None,
) -> list[list[Hashable]]:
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


def get_edges(path: list[Hashable], directed: bool = False) -> list[tuple[Hashable, Hashable]]:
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


def validate_desired_path(source: Hashable, target: Hashable, path: list[Hashable]) -> None:
    """Check the endpoints and simplicity of the protected path."""
    if path[0] != source or path[-1] != target:
        raise ValueError("Desired path must start at source and end at target")
    if len(path) != len(np.unique(path)):
        raise ValueError("Desired path cannot contain cycles")


def prepare_path_graph(G: nx.Graph, path: list[Hashable]) -> nx.Graph:
    """Copy the graph, supply default edge attributes and check the path."""
    graph = ensure_graph_attributes(G)
    for u, v in get_edges(path):
        if not (graph.has_edge(u, v) or graph.has_edge(v, u)):
            raise ValueError(f"Edge {(u, v)} from desired path not found in graph")
    return graph


def shortest_alternative(
    graph: nx.Graph, source: Hashable, target: Hashable, desired_path: list[Hashable]
) -> list[Hashable] | None:
    """Find the shortest competing route, including ties with the protected path."""
    paths = nx.shortest_simple_paths(graph, source, target, weight="weight")
    return next((path for path in paths if path != desired_path), None)


def sort_dict(
    in_dict: dict[Hashable, float], reverse: bool = False
) -> list[tuple[Hashable, float]]:
    """
    Returns a dictionary sorted by values.

    Args:
        in_dict: Dictionary to sort
        reverse: Whether to sort in descending order

    Returns:
        List of (key, value) tuples sorted by value
    """
    return sorted(in_dict.items(), key=lambda kv: kv[1], reverse=reverse)


@renamed_keywords(E="edges", nPaths="num_paths", pStar="desired_path")
def randomized_rounding(
    G: nx.Graph,
    s: Hashable,
    t: Hashable,
    edges: list[tuple[Hashable, Hashable]],
    delta: np.ndarray,
    num_paths: int,
    desired_path: list[Hashable],
    min_length: float,
) -> tuple[list[tuple[Hashable, Hashable]], float, int]:
    """
    Performs randomized rounding on the solution of the linear program.

    Args:
        G: NetworkX graph
        s: Source node
        t: Target node
        edges: List of edges
        delta: Solution vector from LP
        num_paths: Number of paths found
        desired_path: Desired path
        min_length: Minimum path length threshold

    Returns:
        Tuple of (cut_edges, entropy, num_tries)
    """
    # Zero probabilities contribute zero to the entropy.
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = delta * np.log2(delta)
        entropy = -np.sum(np.where(np.isfinite(terms), terms, 0), dtype=np.float64)

    samples = int(np.ceil(np.log(4 * num_paths)))
    max_tries = 100
    for attempt in range(1, max_tries + 1):
        selected = np.zeros(delta.shape, dtype=bool)
        for _ in range(samples):
            selected |= rand.rand(len(edges)) < delta

        cut_edges = [edges[i] for i in np.flatnonzero(selected)]
        residual = G.copy()
        residual.remove_edges_from(cut_edges)
        alternative = shortest_alternative(residual, s, t, desired_path)
        if (
            alternative is None
            or get_path_length(residual, [alternative])[0] > min_length
        ):
            return cut_edges, entropy, attempt

    # The fallback counts as an additional attempt in the reported statistics.
    print(f"failed after {max_tries} tries, using all edges with nonzero probability")
    return [edges[i] for i in np.flatnonzero(delta > 0)], entropy, max_tries + 1


def ensure_graph_attributes(G: nx.Graph) -> nx.Graph:
    """
    Ensures that the graph has the required 'weight' and 'cost' attributes.
    If not present, assigns default values.

    Args:
        G: NetworkX graph

    Returns:
        Graph with required attributes
    """
    prepared = G.copy()

    # Ensure weight attribute exists
    if not nx.is_weighted(prepared):
        for edge in prepared.edges():
            prepared.edges[edge]["weight"] = 1.0

    # Ensure cost attribute exists
    costs = nx.get_edge_attributes(prepared, "cost")
    if not costs:
        for edge in prepared.edges():
            prepared.edges[edge]["cost"] = 1.0

    return prepared


def require_simple_undirected(G: nx.Graph) -> None:
    """Check assumptions of selectors defined for simple undirected graphs."""
    if G.is_directed() or G.is_multigraph() or nx.number_of_selfloops(G):
        raise nx.NetworkXNotImplemented(
            "Expected a simple undirected graph without loops"
        )
