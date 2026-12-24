from unittest.mock import Mock, patch

import networkx as nx
import pytest

pytest.importorskip("openai")
from network_dismantling.edge_selectors.llm import LLMEdgeSelector


@pytest.fixture
def selector():
    with patch("network_dismantling.edge_selectors.llm.OpenAI"):
        return LLMEdgeSelector(api_key="test")


def test_edge_selection_uses_json_object(selector):
    create = selector.client.chat.completions.create
    create.return_value.choices = [Mock(message=Mock(content='{"edges":[[2,3]]}'))]
    assert selector.select(nx.path_graph(4), 1) == [(2, 3)]
    assert create.call_args.kwargs["response_format"] == {"type": "json_object"}
    assert '"edges"' in create.call_args.kwargs["messages"][-1]["content"]


@pytest.mark.parametrize(
    "content",
    [
        None,
        "[]",
        '{"edges":[[0,3]]}',
        '{"edges":[[0,1],[1,0]]}',
        '{"edges":[[[],1],[1,2]]}',
    ],
)
def test_invalid_selection_ranks_by_betweenness(selector, content):
    selector.client.chat.completions.create.return_value.choices = [
        Mock(message=Mock(content=content))
    ]
    with pytest.warns(RuntimeWarning, match="betweenness"):
        assert selector.select(nx.path_graph(4), 2) == [(1, 2), (0, 1)]


def test_no_request_without_edges(selector):
    assert selector.select(nx.empty_graph(3), 1) == []
    selector.client.chat.completions.create.assert_not_called()


def test_budget_and_name_compatibility(selector):
    from network_dismantling.edge_selectors.llm import LLMEdge
    from network_dismantling.edge_selectors import EdgeSelector

    assert LLMEdge is LLMEdgeSelector
    assert isinstance(selector, EdgeSelector)
    graph = nx.path_graph(3)
    assert selector.select(graph, budget=0) == selector.select(graph, num_elements=0) == []
    with pytest.raises(ValueError):
        selector.select(graph, -1)
    with pytest.raises(TypeError):
        selector.select(graph, num_elements=1, budget=1)
    selector.client.chat.completions.create.assert_not_called()
