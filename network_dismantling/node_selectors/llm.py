
import time
import networkx as nx
from typing import List
from openai import OpenAI
import os
import json
from pydantic import BaseModel, Field

from ..selector import ElementSelector

class SelectionResponse(BaseModel):
    """
    Model to represent the response from the LLM.
    """
    nodes: List[int] = Field(..., description="List of node IDs selected by the LLM.")

class LLMNodeSelector(ElementSelector):
    """
    Selects nodes using a Large Language Model (LLM) from OpenAI.
    """
    def __init__(self, api_key: str | None = None, model: str = "gpt-4o-mini"):
        """
        Initializes the LLMNodeSelector.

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
        Contains the attributes of nodes and edges only when they exist.
        """
        nodes = list(G.nodes(data=True))
        edges = list(G.edges(data=True))
        for i, (node, attrs) in enumerate(nodes):
            if attrs:
                nodes[i] = f"{node} ({', '.join(f'{k}: {v}' for k, v in attrs.items())})"
            else:
                nodes[i] = str(node)
        for i, (u, v, attrs) in enumerate(edges):
            if attrs:
                edges[i] = f"({u})->({v}) {{ {', '.join(f'{k}: {v}' for k, v in attrs.items())} }}"
            else:
                edges[i] = f"({u})->({v})"
        nodes = ', '.join(nodes)
        edges = ', '.join(edges)

        return f"The network has {len(nodes)} nodes and {len(edges)} edges.\nNodes: {nodes}\nEdges: {edges}"

    def select(self, G: nx.Graph, num_elements: int) -> List[int]:
        """
        Selects nodes to remove from the graph based on LLM's analysis.

        :param G: The input graph.
        :param num_elements: The number of nodes to select.
        :return: A list of nodes to be removed.
        """
        graph_representation = self._format_graph(G)
        


        prompt = f"""
        You are an expert in network science. Your task is to identify the most critical nodes in a network for the purpose of dismantling it. 
        Dismantling a network means removing a set of nodes to break it into the largest number of disconnected components.
        
        Here is the network structure:
        {graph_representation}

        Please identify the **{num_elements}** most critical nodes to remove. 
        """

        print(f"Sending prompt to LLM: {prompt}")

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a network science expert."},
                {"role": "user", "content": prompt}
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "selection_response",
                    "schema": SelectionResponse.model_json_schema()
                }
            }
        )

        try:
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("LLM response content is None")
            selected_nodes = SelectionResponse.model_validate_json(content).nodes
            if isinstance(selected_nodes, list) and all(isinstance(n, int) for n in selected_nodes):
                print(f"Selected nodes: {selected_nodes}")
                return selected_nodes[:num_elements]
            else:
                raise ValueError("LLM did not return a valid list of node IDs: " + str(content))
        except (json.JSONDecodeError, ValueError) as e:
            print(f"Error parsing LLM response: {e}")
            # Fallback to a simple heuristic if LLM fails
            time.sleep(10)  # Wait a bit before fallback
            return list(nx.degree_centrality(G).keys())[:num_elements]

