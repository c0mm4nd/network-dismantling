import networkx as nx
import pytest

from benchmarks.schneider import robustness
from network_dismantling.node_selectors.mhrl import AMH, MHRL, _objective


@pytest.mark.parametrize("seed", range(5))
def test_schneider_r_is_normalized(seed):
    g = nx.gnp_random_graph(27, 0.12, seed=seed)
    nodes, score = _objective(g)
    assert score(nodes) == pytest.approx(robustness(g, nodes))
    assert score(nodes[::-1]) == pytest.approx(robustness(g, nodes[::-1]))


@pytest.mark.parametrize("method", [MHRL, AMH])
def test_budget_is_prefix_of_full_optimization(method):
    g = nx.relabel_nodes(nx.karate_club_graph(), str)
    model = method(max_iterations=200, random_state=7)
    order = model.select(g, len(g))
    assert order[:5] == model.select(g, 5)
    assert robustness(g, order) < robustness(g, sorted(g, key=lambda v: -g.degree[v]))


def test_proposal_state_and_q_learning():
    agent = MHRL(alpha=0.1, gamma=0.9)
    agent._observe(1, 0.1, 0.2)
    assert agent.state == 0
    assert agent.Q_table[2][1] == pytest.approx(-0.01)
    agent._observe(0, 0.18, 0.2)
    assert agent.state == 1
    agent._observe(2, 0.2, 0.1)
    assert agent.state == 2
    assert agent.Q_table[1][2] == pytest.approx(0.01)
