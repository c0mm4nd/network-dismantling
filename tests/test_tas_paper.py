"""Live CPU quality checks, distinct from the symmetric replication check."""

from statistics import median

import numpy as np
import pytest
import torch

from benchmarks.review import graph
from benchmarks.tas import METHODS, REFERENCES, measure
from network_dismantling.node_selectors import (
    Degree,
    Betweenness,
    DomiRank,
    GND,
    DCRSSelector,
)


@pytest.mark.parametrize("name", REFERENCES)
@pytest.mark.parametrize("method", [Degree, Betweenness, DomiRank, GND, DCRSSelector])
def test_tas_quality(name, method):
    g = graph(name)
    values = []
    for seed in range(3 if method is DCRSSelector else 1):
        torch.manual_seed(seed)
        np.random.seed(seed)
        selector = method(device="cpu") if method is DCRSSelector else method()
        raw, refined = measure(g, selector)
        assert 0 < refined <= raw <= 100
        values.append(raw)
    reference = REFERENCES[name][METHODS.index(method)]
    # A lower TAS is better. The standalone comparison reports deviations
    # in both directions, including better-than-published results.
    assert median(values) <= reference + 2
