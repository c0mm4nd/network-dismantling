import os
import warnings
from collections.abc import Hashable

import networkx as nx
from openai import OpenAI
from pydantic import BaseModel, Field, StrictInt

from .._api import selection
from .node_selector import NodeSelector


class SelectionResponse(BaseModel):
    """
    Model to represent the response from the LLM.
    """

    nodes: list[StrictInt] = Field(
        ..., description="List of node IDs selected by the LLM."
    )


class LLMNode(NodeSelector):
    """
    Selects nodes using a Large Language Model (LLM) from OpenAI.
    """

    _selector_id = "LLMNodeSelector"

    def __init__(self, api_key: str | None = None, model: str = "gpt-4o-mini"):
        """
        Initializes the LLMNode.

        :param api_key: OpenAI API key. If None, it will use the OPENAI_API_KEY environment variable.
        :param model: The model to use for the completion.
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key not provided. Please set the OPENAI_API_KEY environment variable or pass it as an argument."
            )
        self.client = OpenAI(api_key=self.api_key)
        self.model = model

    def _format_graph(self, G: nx.Graph) -> str:
        """
        Formats the graph into a string representation for the LLM.
        Contains the attributes of nodes and edges only when they exist.
        """
        nodes = list(G.nodes(data=True))
        edges = list(G.edges(data=True))
        for i, (node, attrs) in enumerate(nodes):
            if attrs:
                nodes[i] = (
                    f"{node} ({', '.join(f'{k}: {v}' for k, v in attrs.items())})"
                )
            else:
                nodes[i] = str(node)
        for i, (u, v, attrs) in enumerate(edges):
            if attrs:
                edges[i] = (
                    f"({u})->({v}) {{ {', '.join(f'{k}: {v}' for k, v in attrs.items())} }}"
                )
            else:
                edges[i] = f"({u})->({v})"
        nodes = ", ".join(nodes)
        edges = ", ".join(edges)

        return f"The network has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.\nNodes: {nodes}\nEdges: {edges}"

    @selection("num_elements")
    def select(self, G: nx.Graph, budget: int) -> list[Hashable]:
        """Return up to budget node IDs in removal order.

        Send integer node IDs and graph data to OpenAI. Invalid replies use degree
        ranking.
        """
        budget = min(budget, G.number_of_nodes())
        if budget <= 0:
            return []
        prompt = (
            f"Select {budget} distinct nodes to maximize the number of connected "
            "components after removal. Return a JSON object with a nodes array "
            "of integer node IDs.\n" + self._format_graph(G)
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "selection_response",
                    "schema": SelectionResponse.model_json_schema(),
                },
            },
        )
        content = response.choices[0].message.content
        try:
            nodes = SelectionResponse.model_validate_json(content or "").nodes[:budget]
            if len(set(nodes)) == budget and all(v in G for v in nodes):
                return nodes
        except ValueError:
            pass

        warnings.warn(
            "Invalid node selection. Using degree ranking.",
            RuntimeWarning,
            stacklevel=2,
        )
        return sorted(G, key=G.degree.__getitem__, reverse=True)[:budget]


LLMNodeSelector = LLMNode
