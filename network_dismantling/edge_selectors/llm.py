
import networkx as nx
from typing import List, Tuple
from openai import OpenAI
import os
import json

from ..selector import ElementSelector

class LLMEdgeSelector(ElementSelector):
    """
    Selects edges using a Large Language Model (LLM) from OpenAI.
    """
    def __init__(self, api_key: str | None = None, model: str = "gpt-4-turbo"):
        """
        Initializes the LLMEdgeSelector.

        :param api_key: OpenAI API key. If None, it will use the OPENAI_API_KEY environment variable.
        :param model: The model to use for the completion.
        """
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not provided. Please set the OPENAI_API_KEY environment variable or pass it as an argument.")
        self.client = OpenAI(api_key=self.api_key)
        self.model = model

    def _format_graph(self, G: nx.Graph) -> str:
        """
        Formats the graph into a string representation for the LLM.
        """
        nodes = list(G.nodes())
        edges = list(G.edges())
        return f"The network has {len(nodes)} nodes and {len(edges)} edges.\nNodes: {nodes}\nEdges: {edges}"

    def select(self, G: nx.Graph, num_elements: int) -> List[Tuple[int, int]]:
        """
        Selects edges to remove from the graph based on LLM's analysis.

        :param G: The input graph.
        :param num_elements: The number of edges to select.
        :return: A list of edges (tuples) to be removed.
        """
        graph_representation = self._format_graph(G)
        
        prompt = f"""
        You are an expert in network science. Your task is to identify the most critical edges in a network for the purpose of dismantling it. 
        Dismantling a network means removing a set of edges to break it into the largest number of disconnected components or to maximize the path lengths between nodes.
        
        Here is the network structure:
        {graph_representation}

        Please identify the {num_elements} most critical edges to remove. 
        Return your answer as a JSON array of edge lists. For example: [[1, 2], [3, 4]]
        """

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a network science expert."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"}
        )

        try:
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("LLM response content is None")
            selected_edges_list = json.loads(content)
            if isinstance(selected_edges_list, list) and all(isinstance(e, list) and len(e) == 2 for e in selected_edges_list):
                selected_edges = [tuple(e) for e in selected_edges_list]
                return selected_edges[:num_elements]
            else:
                raise ValueError("LLM did not return a valid list of edges.")
        except (json.JSONDecodeError, ValueError) as e:
            print(f"Error parsing LLM response: {e}")
            # Fallback to a simple heuristic if LLM fails
            return list(nx.edge_betweenness_centrality(G).keys())[:num_elements]
