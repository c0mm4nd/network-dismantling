import os
from pathlib import Path

import pytest
import torch

from benchmarks import shear, shear_archive
from benchmarks.check import read

ROOT = Path(shear.__file__).parent / "results"


def test_complete_training_protocol_and_orders():
    steps = shear_archive.verify(ROOT)
    assert set(steps) == {"0", "1", "2"}
    history = read(ROOT / "shear_full_validation.csv", ["seed", "step"])
    assert len(history) == 150
    short = read(ROOT / "shear_dqn.csv", ["graph", "seed"])
    for seed in steps:
        first = list(map(float, history[seed, "5000"]["values"].split()))
        reduced = list(map(float, short["Jazz", seed]["validation"].split()))
        assert first == pytest.approx(reduced[-15:], abs=1e-10)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("checkpoint", ["latest", "best"])
def test_inference_weights(seed, checkpoint):
    state = torch.get_rng_state()
    m = shear.SHEARSelector.from_pretrained(seed, checkpoint=checkpoint)
    assert torch.equal(state, torch.get_rng_state())
    assert m.paper and not m.encoder.training and not m.q_network.training
    for a, b in zip(
        m.q_network.parameters(), m.target_q_network.parameters(), strict=True
    ):
        torch.testing.assert_close(a, b)
    steps = shear_archive.verify(ROOT)
    step = steps[str(seed)] if checkpoint == "best" else shear_archive.STEPS
    row = read(ROOT / "shear_full_validation.csv", ["seed", "step"])[
        str(seed), str(step)
    ]
    assert next(shear.validate(m)) == pytest.approx(
        float(row["values"].split()[0]), abs=1e-9
    )


def test_full_grouping_and_selection():
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE to replay the full curves")
    results = list(shear_archive.summary(ROOT, Path(cache)))
    assert len(results) == 6
    for graph, checkpoint, seed, raw, grouped, selected, post in results:
        assert 0 < grouped <= raw < 1
        assert 0 < post <= selected < 1
        target = shear.TARGETS[graph][-1]
        assert max(grouped,post) <= target * 1.03
        assert len({s for _, c, s, *_ in results if c == checkpoint}) == 1


@pytest.mark.parametrize("seed", range(3))
def test_replay_all_inference_orders(seed):
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not (cache and os.getenv("ND_REPLAY_SHEAR") == "1"):
        pytest.skip("Set ND_BENCHMARK_CACHE and ND_REPLAY_SHEAR=1 for full inference")
    rows = read(ROOT / "shear_full.csv", ["graph", "seed", "checkpoint"])
    for checkpoint in shear_archive.CHECKPOINTS:
        model = shear.SHEARSelector.from_pretrained(seed, checkpoint=checkpoint)
        for name, _, score, cuts in shear.run(Path(cache), model, seed):
            row = rows[name, str(seed), checkpoint]
            assert score == pytest.approx(float(row["anc"]), abs=1e-10)
            assert cuts == row["cuts"]


def test_reject_unavailable_weights():
    for seed, key in [(4, "best"), (0, "missing")]:
        with pytest.raises(ValueError):
            shear.SHEARSelector.from_pretrained(seed, checkpoint=key)
