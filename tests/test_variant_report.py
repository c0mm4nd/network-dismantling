from io import StringIO
import os
from pathlib import Path

import pytest

from benchmarks.check import read
from benchmarks.quality import meets
from benchmarks.variants import write_report


ROOT = Path(__file__).parents[1] / "benchmarks/results"


def test_alternates_keep_the_same_targets_and_separate_costs():
    columns = ["graph", "comparison"]
    baseline = read(ROOT / "published.csv", columns)
    alternatives = read(ROOT / "variants.csv", columns)
    assert len(alternatives) == 13
    for key, row in alternatives.items():
        base = baseline[key]
        assert row["unit"] == base["unit"]
        assert row["main"] == base["measured"]
        assert row["reference"] == base["published"]
        score = float(row["alternate"])
        assert row["meets_target"] == "True"
        assert meets(key[1], score, float(base["published"]))
        if key[1] != "FINDER/MIND":
            assert score <= float(row["main"])


def test_regenerate_variant_report():
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE to replay the original Email forest")
    stream = StringIO()
    write_report(stream, ROOT, Path(cache))
    assert stream.getvalue() == (ROOT / "variants.csv").read_text()
