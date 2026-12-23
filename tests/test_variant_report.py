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
    for key, row in alternatives.items():
        base = baseline[key]
        assert row["unit"] == base["unit"]
        assert row["main"] == base["measured"]
        assert row["reference"] == base["published"]
        score = float(row["alternate"])
        assert row["meets_target"] == str(meets(key[1], score, float(base["published"])))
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


def test_diagnostics_cannot_hide_a_failed_paper_target(monkeypatch, tmp_path):
    from benchmarks import variants
    from benchmarks.check import compare

    (tmp_path / "published.csv").write_bytes((ROOT / "published.csv").read_bytes())
    before = list(compare(ROOT))
    assert any(not passed for *_, passed in before)
    monkeypatch.setattr(variants, "alternatives", lambda *_: [])
    (tmp_path / "variants.csv").write_text("stale")
    assert not variants.check_configurations(tmp_path, None)
    with (tmp_path / "variants.csv").open("w") as output:
        variants.write_report(output, tmp_path, None)
    assert variants.check_configurations(tmp_path, None)
    assert list(compare(ROOT)) == before
