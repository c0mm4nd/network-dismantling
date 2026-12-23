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


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("method", [AMH, MHRL])
def test_wu_search_against_forward_deletion(method, seed):
    """Replay Algorithms 1 and 2 with direct R and independently generated moves."""
    from random import Random

    graph = nx.barbell_graph(4, 3)
    order = sorted(graph, key=graph.degree.__getitem__, reverse=True)
    rng = Random(seed)
    agent = method(max_iterations=50, random_state=seed)
    successes = [0] * 3
    trials = [0] * 3
    state = 2
    q = [[0.0] * 3 for _ in range(3)]
    for _ in range(agent.max_iterations):
        if method is AMH:
            rates = [wins / n if n else 1 / 3 for wins, n in zip(successes, trials)]
            action = rng.choices(range(3), rates if any(rates) else None)[0]
        elif rng.random() < agent.epsilon:
            action = rng.randrange(3)
        else:
            action = rng.choice([a for a in range(3) if q[state][a] == max(q[state])])

        i, j = rng.sample(range(len(graph)), 2)
        a, b = sorted((i, j))
        middle = order[a : b + 1]
        if action == 0:
            middle = [middle[-1], *middle[1:-1], middle[0]]
        elif action == 1:
            middle = middle[1:] + middle[:1] if i < j else middle[-1:] + middle[:-1]
        else:
            middle = middle[::-1]
        proposal = order[:a] + middle + order[b + 1 :]
        current = robustness(graph, order)
        candidate = robustness(graph, proposal)
        if method is AMH:
            trials[action] += 1
            successes[action] += candidate < current
        else:
            ratio = current / candidate
            successor = int(ratio >= agent.sigma) + int(ratio >= 1)
            reward = current - candidate
            target = reward + agent.gamma * max(q[successor])
            q[state][action] += agent.alpha * (target - q[state][action])
            state = successor
        if candidate < current:
            order = proposal

    assert agent.select(graph, len(graph)) == order
    if method is AMH:
        assert agent.success_counts == successes
        assert agent.failure_counts == [n - wins for n, wins in zip(trials, successes)]
    else:
        assert agent.state == state
        for s in range(3):
            assert agent.Q_table[s] == pytest.approx(dict(enumerate(q[s])))
