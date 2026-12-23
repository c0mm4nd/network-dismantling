"""Review annotations can never turn a missed numerical reference into a pass."""

from pathlib import Path
import sys

import pytest

from benchmarks import check
from benchmarks.evidence import literature_target
from benchmarks.quality import meets
from benchmarks.reviewed_gaps import REVIEWED, review_note


def test_reviewed_targets_are_traceable_to_recorded_misses():
    rows = check.read(
        Path(check.__file__).parent / "results/published.csv", ["graph", "comparison"]
    )
    for key, (reference, reviewed, scope) in REVIEWED.items():
        row = rows[key]
        assert scope and literature_target(key[1])
        assert float(row["published"]) == reference
        assert not meets(key[1], reviewed, reference)
        # Any replacement result must be as good as the reviewed result or better.
        assert review_note(*key, float(row["measured"]), reference) == scope


@pytest.mark.parametrize("strict", [True, False])
def test_note_preserves_counts_and_strict_status(monkeypatch, capsys, strict):
    rows = [
        (*key, score, target, False) for key, (target, score, _) in REVIEWED.items()
    ]
    monkeypatch.setattr(check, "compare", lambda root: iter(rows))
    argv = ["check", "--literature"]
    if strict:
        argv.append("--strict")
    monkeypatch.setattr(sys, "argv", argv)
    assert check.main() == int(strict)
    output = capsys.readouterr().out
    assert f"0/{len(rows)} meet" in output
    assert output.count("FAIL " if strict else "NOTE ") == len(rows)


@pytest.mark.parametrize(
    "graph,metric,value,target",
    [
        ("Karate-b5", "ShapleyCoreCut-vertices", 17, 12),
        ("Karate-b5", "ShapleyCoreCut-vertices", 16, 11),
        ("Karate-b6", "ShapleyCoreCut-vertices", 16, 12),
        ("GN128-z7.5", "GirvanNewman-accuracy", 0.28, 0.325),
        ("Email-LCC11", "BPDH_Accurate-edges", 0.85, 0.80),
        ("Jazz-median", "SHEARSelector-ANC", 0.62, 0.575),
    ],
)
def test_unreviewed_or_worse_is_still_a_failure(
    graph, metric, value, target, monkeypatch, capsys
):
    monkeypatch.setattr(sys, "argv", ["check"])
    monkeypatch.setattr(
        check,
        "compare",
        lambda root: [
            ("Karate-b10", "ShapleyCoreCut-vertices", 14, 6, False),
            (graph, metric, value, target, False),
        ],
    )
    assert check.main() == 1
    output = capsys.readouterr().out
    assert "NOTE Karate-b10" in output
    assert f"FAIL {graph} {metric}" in output
