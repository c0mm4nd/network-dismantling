from unittest.mock import Mock, patch

import networkx as nx
import pytest

pytest.importorskip("openai")
from network_dismantling.node_selectors.llm import LLMNodeSelector


@pytest.fixture
def selector():
    with patch("network_dismantling.node_selectors.llm.OpenAI"):
        return LLMNodeSelector(api_key="test")


def test_node_prompt_and_selection(selector, capsys):
    graph = nx.path_graph(4)
    graph.nodes[0]["label"] = "example"
    create = selector.client.chat.completions.create
    create.return_value.choices = [Mock(message=Mock(content='{"nodes":[2]}'))]
    assert selector.select(graph, 1) == [2]
    prompt = create.call_args.kwargs["messages"][-1]["content"]
    assert "4 nodes and 3 edges" in prompt
    assert "example" in prompt
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("content", [None, "[]", '{"nodes":[99,1]}', '{"nodes":[1,1]}'])
def test_node_fallback_ranks_by_degree(selector, content):
    selector.client.chat.completions.create.return_value.choices = [
        Mock(message=Mock(content=content))
    ]
    with pytest.warns(RuntimeWarning, match="degree"):
        assert selector.select(nx.path_graph(4), 2) == [1, 2]


def test_no_request_for_zero_budget(selector):
    assert selector.select(nx.path_graph(3), 0) == []
    selector.client.chat.completions.create.assert_not_called()


def test_budget_and_name_compatibility(selector):
    from network_dismantling.node_selectors.llm import LLMNode
    from network_dismantling.node_selectors import NodeSelector

    assert LLMNode is LLMNodeSelector
    assert isinstance(selector, NodeSelector)
    graph = nx.path_graph(3)
    assert selector.select(graph, budget=0) == selector.select(graph, num_elements=0) == []
    with pytest.raises(ValueError):
        selector.select(graph, -1)
    with pytest.raises(TypeError):
        selector.select(graph, num_elements=1, budget=1)
    selector.client.chat.completions.create.assert_not_called()
