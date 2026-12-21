"""Cross-check Appendix C against explicit neighbour time assignments."""

from itertools import product

import networkx as nx
import numpy as np
import pytest

from network_dismantling.node_selectors.min_sum import MinSum, _update


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_cavity_update(seed):
    src = np.array([0, 0, 0, 1, 2, 3])
    dst = np.array([1, 2, 3, 0, 0, 0])
    reverse = np.array([3, 4, 5, 0, 1, 2])
    rng = np.random.default_rng(seed)
    cost = rng.integers(0, 4, (4, 4)).astype(float)
    h0 = rng.integers(0, 4, (6, 4)).astype(float)
    h1 = rng.integers(0, 4, (6, 4)).astype(float)

    def direct(i, excluded=None, allowance=1):
        incoming = [j for j, v in enumerate(dst) if v == i and j != excluded]

        def energy(t, times):
            return cost[i, t] + sum(
                (h1 if x > t else h0)[j, x] for j, x in zip(incoming, times)
            )

        return np.array(
            [
                min(
                    energy(t, times)
                    for times in product(range(4), repeat=len(incoming))
                    if t == 0 or sum(x >= t for x in times) <= allowance
                )
                for t in range(4)
            ]
        )

    a, b, local = _update(cost, src, dst, reverse, h0, h1)
    for e, i in enumerate(src):
        free = direct(i, reverse[e], 1)
        np.testing.assert_allclose(b[e], free - free.min())
        np.testing.assert_allclose(a[e], direct(i, reverse[e], 0) - free.min())
    for i in range(len(cost)):
        expected = direct(i)
        np.testing.assert_allclose(local[i], expected - expected.min())


def test_tree_breaks_only_oversized_components():
    g = nx.path_graph(11)
    assert MinSum(tree_break_threshold_C=5, enable_rg=False).select(g) == [5]


def test_messages_can_actually_decycle_and_keep_global_rng():
    g = nx.karate_club_graph()
    state = np.random.get_state()
    model = MinSum(T=8, max_iter=150)
    assert model._messages(nx.k_core(g, 2))
    cut = model._stage1_min_sum_decycling(g)
    g.remove_nodes_from(cut)
    assert nx.is_forest(g)
    np.testing.assert_array_equal(state[1], np.random.get_state()[1])


def test_reinsertion_meets_stricter_target_with_noninteger_labels():
    g = nx.florentine_families_graph()
    model = MinSum(tree_break_threshold_C=7, rg_target_C=4, T=5)
    cut = model.select(g)
    assert len(cut) == len(set(cut))
    assert model.select(g, 2) == cut[:2]
    g.remove_nodes_from(cut)
    assert max(map(len, nx.connected_components(g))) <= 4
