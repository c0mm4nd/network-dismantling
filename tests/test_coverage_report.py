from pathlib import Path
import math
import os

import pytest
from benchmarks import coverage
from benchmarks.check import read


TABLE = read(Path(coverage.__file__).parent / "results" / "coverage.csv", ["method"])
SELECTORS = coverage.selectors()


def test_exactly_one_objective_per_public_selector():
    assert set(TABLE) == {(k,) for k in SELECTORS}
    for row in TABLE.values():
        actual, minimum, gap = (float(row[k]) for k in ("measured", "minimum", "gap"))
        assert row["objective"] and row["graph"]
        assert 0 <= minimum <= actual < math.inf and gap == pytest.approx(
            actual - minimum
        )


@pytest.mark.parametrize("name", sorted(SELECTORS))
def test_live_small_graph_quality(name):
    nirm = weights = None
    if name in {"NIRM", "GDM", "CoreGDM"}:
        cache = os.getenv("ND_BENCHMARK_CACHE")
        if not cache:
            pytest.skip("Set ND_BENCHMARK_CACHE to enable author checkpoint tests")
        if name == "NIRM":
            nirm = coverage.nirm_checkpoint(Path(cache))
        else:
            weights = coverage.checkpoint(Path(cache))
    observed = coverage.run(
        SELECTORS[name], weights, nirm, replay_shear=os.getenv("ND_RETRAIN_SHEAR") != "1"
    )
    coverage.check_result(name, TABLE[name,], observed)


def test_verify_cached_checkpoint(tmp_path):
    (tmp_path / "NIRM_onepass.pkl").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checkpoint"):
        coverage.nirm_checkpoint(tmp_path)


def test_reject_worse_selector_measurement():
    row = TABLE["Degree",]
    experiment = row["graph"], row["objective"], int(row["actions"])
    with pytest.raises(ValueError, match="outside"):
        coverage.check_result(
            "Degree",
            row,
            (*experiment, float(row["measured"]) + 1, float(row["minimum"])),
        )
