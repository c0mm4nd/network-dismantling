import json
import os
import warnings
from collections.abc import Hashable

import networkx as nx
from openai import OpenAI

from .._api import selection
from .edge_selector import EdgeSelector


class LLMEdge(EdgeSelector):
    """
    Selects edges using a Large Language Model (LLM) from OpenAI.
    """

    _selector_id = "LLMEdgeSelector"

    def __init__(self, api_key: str | None = None, model: str = "gpt-4-turbo"):
        """
        Initializes the LLMEdge.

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
        """
        nodes = list(G.nodes())
        edges = list(G.edges())
        return f"The network has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.\nNodes: {nodes}\nEdges: {edges}"

    @selection("num_elements", edges=True)
    def select(self, G: nx.Graph, budget: int) -> list[tuple[Hashable, Hashable]]:
        """Return up to budget edge pairs in removal order.

        Send the graph to OpenAI for edge ranking. Invalid replies trigger a local
        fallback.
        """
        budget = min(budget, G.number_of_edges())
        if budget <= 0:
            return []
        prompt = (
            f"Select {budget} distinct edges to maximize the number of connected "
            "components or increase path lengths after removal. Return a JSON "
            'object of the form {"edges": [[1, 2], [3, 4]]}.\n' + self._format_graph(G)
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        try:
            data = json.loads(content or "")
            pairs = data.get("edges") if isinstance(data, dict) else None
            if isinstance(pairs, list) and len(pairs) >= budget:
                edges = []
                seen = set()
                for pair in pairs[:budget]:
                    if not isinstance(pair, list) or len(pair) != 2:
                        break
                    edge = tuple(pair)
                    key = edge if G.is_directed() else frozenset(edge)
                    if key in seen or not G.has_edge(*edge):
                        break
                    seen.add(key)
                    edges.append(edge)
                else:
                    return edges
        except (ValueError, TypeError):
            pass

        warnings.warn(
            "Invalid edge selection. Using edge betweenness ranking.",
            RuntimeWarning,
            stacklevel=2,
        )
        scores = nx.edge_betweenness_centrality(G)
        return sorted(scores, key=scores.get, reverse=True)[:budget]


LLMEdgeSelector = LLMEdge
