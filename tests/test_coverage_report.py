from pathlib import Path
import math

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


# The checkpoint and long-training cases are exercised by the full runner.
@pytest.mark.parametrize(
    "name",
    sorted(
        set(SELECTORS)
        - {"NIRM", "GDM", "CoreGDM", "FINDER", "GASC_BA", "GASC_CM", "SHEARSelector"}
    ),
)
def test_live_small_graph_quality(name):
    row = TABLE[name,]
    label, score, budget, value, optimum = coverage.run(SELECTORS[name], None, None)
    assert (label, score, str(budget)) == (
        row["graph"],
        row["objective"],
        row["actions"],
    )
    assert optimum == pytest.approx(float(row["minimum"]))
    assert value >= optimum - 1e-8
    assert value <= float(row["measured"]) + 1e-8


def test_reject_worse_selector_measurement():
    row = TABLE["Degree",]
    experiment = row["graph"], row["objective"], int(row["actions"])
    with pytest.raises(ValueError, match="outside"):
        coverage.check_result(
            "Degree",
            row,
            (*experiment, float(row["measured"]) + 1, float(row["minimum"])),
        )
