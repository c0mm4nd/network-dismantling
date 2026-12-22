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
    assert len(alternatives) == 13 + 56 + 5 + 6 + 15 + 5 + 8
    assert alternatives.keys() <= baseline.keys()
    assert all(
        base["meets_target"] == "True" or key in alternatives
        for key, base in baseline.items()
    )
    for key, row in alternatives.items():
        base = baseline[key]
        assert row["unit"] == base["unit"]
        assert row["main"] == base["measured"]
        assert row["reference"] == base["published"]
        score = float(row["alternate"])
        assert row["meets_target"] == "True"
        assert meets(key[1], score, float(base["published"]))
        # A single checkpoint and a different graph population are separate
        # protocols. Same-input postprocessing must never worsen a result.
        if key[1] == "GirvanNewman-accuracy":
            assert score >= float(row["main"])
        elif key[1] not in {"FINDER/MIND", "AcquaintanceImmunization-fraction"}:
            assert score <= float(row["main"])


def test_regenerate_variant_report():
    cache = os.getenv("ND_BENCHMARK_CACHE")
    if not cache:
        pytest.skip("Set ND_BENCHMARK_CACHE to replay the original Email forest")
    stream = StringIO()
    write_report(stream, ROOT, Path(cache))
    assert stream.getvalue() == (ROOT / "variants.csv").read_text()


def test_combined_check_requires_the_same_operating_point(monkeypatch, capsys):
    from benchmarks import variants

    monkeypatch.setattr(
        variants,
        "compare",
        lambda root: [
            ("a", "MHRL-R", 0.4, 0.3, False),
            ("b", "MHRL-R", 0.3, 0.3, True),
        ],
    )
    monkeypatch.setattr(
        variants, "alternatives", lambda root, cache: [("b", "MHRL-R", "extra", 0.1)]
    )
    assert not variants.check_configurations(None, None)
    assert "MISS a MHRL-R" in capsys.readouterr().out
    monkeypatch.setattr(
        variants, "alternatives", lambda root, cache: [("a", "MHRL-R", "extra", 0.3)]
    )
    assert variants.check_configurations(None, None)
    assert "Main configurations 1/2" in capsys.readouterr().out
