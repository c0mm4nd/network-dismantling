import pytest
from benchmarks.distance import CASES, pairs_after


@pytest.mark.parametrize("cutoff,budget,pairs", CASES)
def test_karate_optimum(cutoff, budget, pairs):
    assert pairs_after(cutoff, budget) == pairs
