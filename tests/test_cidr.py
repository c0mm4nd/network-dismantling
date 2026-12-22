import networkx as nx

from network_dismantling.node_selectors import CIDR, CollectiveInfluence


def test_cidr_matches_rebuilding_each_component():
    graph = nx.karate_club_graph()
    candidates = CollectiveInfluence(l=2).select(graph, 10)
    active = graph.copy()
    active.remove_nodes_from(candidates)
    order = []
    while candidates:

        def cost(v):
            trial = graph.subgraph([*active, v])
            return len(nx.node_connected_component(trial, v))

        node = min(candidates, key=cost)
        candidates.remove(node)
        order.append(node)
        active = graph.subgraph([*active, node])
    assert CIDR(pool_size=10).select(graph, 4) == order[::-1][:4]
    assert len(graph) == 34


def test_cidr_isolates():
    graph = nx.empty_graph(["a", "b", "c"])
    assert CIDR().select(graph, 0) == []
    assert set(CIDR().select(graph, 10)) == set(graph)


def test_paper_order_against_fresh_ci_and_fresh_components():
    import pytest
    from benchmarks.cidr import areas

    for radius in range(3):
        for seed in range(3):
            g = nx.fast_gnp_random_graph(100, 0.032, seed=seed)
            h = g.copy()
            pending = []
            while h:
                if radius:
                    scores = CollectiveInfluence(l=radius).compute_collective_influence(
                        h
                    )
                else:
                    scores = dict(h.degree)
                v = max(scores, key=scores.get)
                h.remove_node(v)
                pending.append(v)
                if max(map(len, nx.connected_components(h)), default=0) <= 1:
                    break
            tail = list(h)
            restore = []
            while pending:

                def joined(v):
                    return len(nx.node_connected_component(g.subgraph([*h, v]), v))

                v = min(pending, key=joined)
                pending.remove(v)
                restore.append(v)
                h = g.subgraph([*h, v])
            expected = restore[::-1] + tail
            model = CIDR(radius, paper=True)
            assert model.paper_order(g) == (expected, len(restore))
            assert model.select(g, 5) == expected[:5]
            h = g.copy()
            trace = []
            for v in expected:
                h.remove_node(v)
                trace.append(max(map(len, nx.connected_components(h)), default=0))
            assert areas(g, expected) == trace
    with pytest.raises(ValueError):
        CIDR(paper=True, pool_size=5)


def test_batched_reinsertion_and_sparse_hub():
    from network_dismantling.node_selectors._cidr import _reinsert

    # The first two adjacent vertices must be chosen before refreshing costs.
    adj = [{1}, {0}] + [set() for _ in range(1998)]
    assert _reinsert(adj, list(range(2000)))[-2:] == [1, 0]
    star = nx.star_graph(50)
    assert _reinsert([set(star[v]) for v in star], [0, 1, 2]) == [0, 2, 1]
