"""Reproducible training fixtures shared by model and comparison tests."""

from contextlib import contextmanager
import os
import random

import networkx as nx
import numpy as np
import pytest
import torch

from network_dismantling.node_selectors import GASC_BA, GASC_CM


@contextmanager
def seeded_training():
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng():
            random.seed(42)
            np.random.seed(42)
            torch.manual_seed(42)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


@pytest.fixture(autouse=True)
def seeded_run():
    with seeded_training():
        yield


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


def _train_gasc(kind):
    with seeded_training():
        args = (
            {}
            if os.getenv("ND_FULL_GASC") == "1"
            else dict(
                num_training_networks=16,
                training_epochs=40,
                batch_size=8,
                learning_rate=0.001,
            )
        )
        if kind == "BA":
            return GASC_BA(**args)
        return GASC_CM(nx.barabasi_albert_graph(100, 3, seed=42), **args)


@pytest.fixture(scope="session")
def gasc_ba(cpu_threads):
    return _train_gasc("BA")


@pytest.fixture(scope="session")
def gasc_cm(cpu_threads):
    return _train_gasc("CM")
