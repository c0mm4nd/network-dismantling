from collections import deque
from collections.abc import Hashable

import networkx as nx

from network_dismantling.operators.operator import DismantlingOperator


class NodeRemovalOperator(DismantlingOperator):
    """
    Dismantling operator that removes nodes from the graph.

    This dismantling operator removes nodes from the graph.
    """

    element_kind = "node"

    def operate(self, G: nx.Graph, elements: list[Hashable]) -> nx.Graph:
        """
        Remove nodes from the graph.

        :param G: The input graph
        :param elements: Nodes to remove
        :return: A modified copy of the graph
        """
        residual = G.copy()
        residual.remove_nodes_from(elements)
        return residual


class TemporalNodeNeighborEdgesRemovalOperator(DismantlingOperator):
    """Remove outgoing interactions of the specified vertices on a MultiDiGraph."""

    element_kind = "node"

    def operate(self, G: nx.Graph, elements: list[Hashable]) -> nx.Graph:
        """
        Remove the selected vertices’ outgoing interactions from a copy.

        :param G: The input graph
        :param elements: Nodes to remove
        :return: A modified copy of the graph
        """
        return self.dismantling_from_nodes(G, elements)

    # cannot use the original data, because the original data does not have the message, time, and message_type attributes
    @staticmethod
    def dismantling_from_nodes(
        G,
        nodes,
        message_type_label="message_type",
        time_label="time",
        message_label="message",
    ):
        residual = G.copy()

        queue = deque(nodes)
        processed_nodes = set()

        for node in nodes:
            # add neighbors to the queue
            for neighbor in G.neighbors(node):
                if neighbor not in processed_nodes:
                    queue.append(neighbor)
                    processed_nodes.add(neighbor)

        peripheral_nodes = [
            node
            for node in residual.nodes()
            if residual.in_degree(node) == 0 or residual.out_degree(node) == 0
        ]

        # remove the edges of the role nodes
        edges_to_remove = list(residual.edges(nodes))
        # check whether the first in edge is removed, if removed, remove the all edges of the node
        residual.remove_edges_from(edges_to_remove)

        while queue:
            node = queue.popleft()
            if node in processed_nodes:
                continue

            if node in peripheral_nodes:
                # if the node is a peripheral node, means it may have external edges, so skip
                continue

            # get all out edges and in edges of the node
            out_edges = list(residual.out_edges(node, data=True, keys=True))
            in_edges = list(residual.in_edges(node, data=True, keys=True))

            # check whether the first in edge is removed, if removed, remove the all edges of the node
            for u, v, k, out_data in out_edges:
                message_type = out_data[message_type_label]
                out_time = out_data[time_label]
                out_val = out_data[message_label]
                # check whether prev in_edges sum message is greater than the out_val
                is_valid = (
                    sum(
                        [
                            in_data[message_label]
                            for _, _, _, in_data in in_edges
                            if in_data[message_type_label] == message_type
                            and in_data[time_label] < out_time
                        ]
                    )
                    >= out_val
                )

                # if there is no enough balance, remove the out edge
                if not is_valid:
                    # additional_edges_to_remove.append((u, v, k))
                    residual.remove_edge(u, v, k)

                    # add the destination node to the queue
                    if v not in processed_nodes:
                        queue.append(v)
                        processed_nodes.add(v)

        return residual


class EdgeRemovalOperator(DismantlingOperator):
    """
    Dismantling operator that removes edges from the graph.

    This dismantling operator removes edges from the graph.
    """

    element_kind = "edge"

    def operate(self, G: nx.Graph, elements: list[tuple[Hashable, Hashable]]) -> nx.Graph:
        """
        Remove edges from the graph.

        :param G: The input graph
        :param elements: Edges to remove
        :return: A modified copy of the graph
        """
        residual = G.copy()
        residual.remove_edges_from(elements)
        return residual


class TemporalEdgeRemovalOperator(DismantlingOperator):
    """
    Dismantling operator that removes edges from the graph.

    This dismantling operator removes edges from the graph.
    """

    element_kind = "edge"

    def operate(self, G: nx.Graph, elements: list[tuple[Hashable, Hashable]]) -> nx.Graph:
        """
        Remove edges from the graph.

        :param G: The input graph
        :param elements: Edges to remove
        :return: A modified copy of the graph
        """
        return self.dismantling_from_edges(G, elements)

    @staticmethod
    def dismantling_from_edges(
        G,
        edges,
        message_type_label="message_type",
        time_label="time",
        message_label="message",
    ):
        residual = G.copy()

        residual.remove_edges_from(edges)
        queue = deque(edges)
        processed_edges = set()

        for edge in edges:
            # add neighbors to the queue
            for neighbor in G.neighbors(edge[0]):
                if neighbor not in processed_edges:
                    queue.append(neighbor)
                    processed_edges.add(neighbor)

        peripheral_nodes = [
            node
            for node in residual.nodes()
            if residual.in_degree(node) == 0 or residual.out_degree(node) == 0
        ]

        while queue:
            edge = queue.popleft()
            if edge in processed_edges:
                continue

            if edge in peripheral_nodes:
                # if the node is a peripheral node, means it may have external edges, so skip
                continue

            # get all out edges and in edges of the node
            out_edges = list(residual.out_edges(edge[0], data=True, keys=True))
            in_edges = list(residual.in_edges(edge[0], data=True, keys=True))

            # check whether the first in edge is removed, if removed, remove the all edges of the node
            for u, v, k, out_data in out_edges:
                message_type = out_data[message_type_label]
                out_time = out_data[time_label]
                out_val = out_data[message_label]
                # check whether prev in_edges sum message is greater than the out_val
                is_valid = (
                    sum(
                        [
                            in_data[message_label]
                            for _, _, _, in_data in in_edges
                            if in_data[message_type_label] == message_type
                            and in_data[time_label] < out_time
                        ]
                    )
                    >= out_val
                )

                # if there is no enough balance, remove the out edge
                if not is_valid:
                    # additional_edges_to_remove.append((u, v, k))
                    residual.remove_edge(u, v, k)

                    # add the destination node to the queue
                    if v not in processed_edges:
                        queue.append(v)
                        processed_edges.add(v)

        return residual


TemporalNodeNeighborEgdesRemovalOperator = TemporalNodeNeighborEdgesRemovalOperator
