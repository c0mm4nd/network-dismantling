"""AAAI 2026 Table 5, real networks. Use the authors' post-removal Simpson AUC."""

import pytest
from benchmarks.mind import REFERENCE, evaluate
from benchmarks.quality import meets


@pytest.mark.parametrize("name", REFERENCE)
def test_mind_relative_auc(name):
    n, m, loops, mind, degree, ratio = evaluate(name)
    assert 0 < mind < n and 0 < degree < n
    assert meets("AD/MIND", ratio, REFERENCE[name])
