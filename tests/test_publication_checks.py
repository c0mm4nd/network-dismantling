"""Check the verification pipeline itself, including failure paths."""

from pathlib import Path
import shutil
import pytest
from benchmarks import check


@pytest.fixture
def recordings(tmp_path):
    root = Path(check.__file__).parent / "results"
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    return tmp_path


def test_reject_missing_dataset(recordings):
    path = recordings / "mind.csv"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="one result"):
        list(check.compare(recordings))


def test_recompute_scores_instead_of_trusting_status(recordings):
    import csv

    path = recordings / "tas.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    rows[0].update(values="99", meets_target="True", reinserted_median="0")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    matches = list(check.compare(recordings))
    assert any(
        name == rows[0]["graph"] and method == rows[0]["method"] and not passed
        for name, method, _, _, passed in matches
    )


def test_tad_rejects_altered_reference(recordings):
    path = recordings / "tad.csv"
    lines = path.read_text().splitlines()
    lines[1] = lines[1].rsplit(",", 1)[0] + ",1.0"
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="Invalid TAD"):
        list(check.compare(recordings))


@pytest.mark.parametrize(
    "file",
    [
        "cep",
        "schneider",
        "wu_mhrl",
        "tad_curves",
        "spr_replay",
        "wu_amh",
        "corehd",
        "grid_release",
        "baselines",
        "minsum",
        "geometry",
        "transport",
        "finder",
        "finder_nd",
        "fitness",
        "girvan",
        "facebook",
        "enron",
        "sndhc",
        "cidr",
        "blogs",
        "blog_flow",
        "core_gdm",
        "blog_absorbing",
        "regular",
        "communities",
        "routes",
        "roads",
        "grid_curves",
        "duplex",
        "tiles",
        "tile_orders",
        "acquaintance",
        "sioux",
        "shapley",
        "forests",
        "chicago",
        "email_cores",
        "shield",
        "flow",
        "shear",
        "shear_validation",
    ],
)
def test_all_recorded_runs_are_required(recordings, file):
    path = recordings / (file + ".csv")
    path.write_text("\n".join(path.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="one result"):
        list(check.compare(recordings))


def test_reject_nonfinite_grid_result(recordings):
    path = recordings / "grid_release.csv"
    lines = path.read_text().splitlines()
    lines[1] = lines[1].rsplit(",", 1)[0] + ",nan"
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="Invalid auc"):
        list(check.compare(recordings))


def test_fixed_gdm_checkpoint_matches_release_grid(recordings):
    from network_dismantling.node_selectors.grassia import DIGEST

    path = recordings / "grid_release.csv"
    lines = path.read_text().splitlines()
    index = next(i for i, line in enumerate(lines) if DIGEST in line)
    lines[index] = lines[index].rsplit(",", 1)[0] + ",9999"
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="Fixed checkpoint"):
        list(check.compare(recordings))


def test_publication_report_up_to_date(recordings):
    from io import StringIO
    from benchmarks.report import write_report

    report = StringIO()
    write_report(report, recordings)
    assert report.getvalue() == (recordings / "published.csv").read_text()


@pytest.mark.parametrize(
    "metric,ref,margin",
    [
        ("GND", 11.3, 2),
        ("TAD@10%", 0.2, 0.02),
        ("CoreHD-decycling", 0.2, 0.02),
        ("MHRL-R", 0.2, 0.02),
        ("CEP-robustness", 0.2, 0.02),
        ("GDM/MIND", 100, 3),
    ],
)
def test_one_sided_limit(metric, ref, margin):
    from benchmarks.quality import meets

    assert meets(metric, ref / 2, ref)
    assert meets(metric, ref + margin, ref)
    assert not meets(metric, ref + margin + 0.001, ref)


def test_auc_denominator_and_exact_targets():
    from benchmarks.quality import meets

    assert meets("AD/MIND", 150, 100)
    assert meets("AD/MIND", 100 / 1.03, 100)
    assert not meets("AD/MIND", 95, 100)
    assert not meets("DistanceCriticalNodes(3,5)", 40, 41)
    assert not meets("GirvanNewman-label-errors", 1, 0)
    assert not meets("StrongPairGreedy-pairs", 44, 45)
    assert not meets("NetShield-radius", 1.0001, 1)
    assert meets("NetShield-radius", 1 - 1e-12, 1)
    with pytest.raises(ValueError):
        meets("AD/MIND", float("inf"), 100)


def test_no_regression_even_inside_paper_tolerance():
    from benchmarks.regression import regressions, raw_value

    labels = ("Karate", "GirvanNewman-label-errors")
    assert not list(regressions({labels: (0, 0)}, {labels: (1, 0)}))
    pairs = ("Karate", "StrongPairGreedy-pairs")
    assert list(regressions({pairs: (44, 45)}, {pairs: (45, 45)}))
    key = ("FilmTrust", "SPR")
    baseline = {key: (14, 14.3)}
    assert not list(regressions({key: (12, 14.3)}, baseline))
    assert list(regressions({key: (14.01, 14.3)}, baseline))
    with pytest.raises(ValueError):
        list(regressions({}, baseline))
    # A lower MIND area changes the ratio even if GDM stays exactly the same.
    before = {("g",): {"mind_auc": "50"}}
    after = {("g",): {"mind_auc": "40"}}
    assert raw_value(before, "g", "GDM/MIND", 120) == raw_value(
        after, "g", "GDM/MIND", 150
    )
    assert raw_value(after, "g", "AD/MIND", 150) == 40


@pytest.mark.parametrize(
    "file,field,replacement",
    [
        ("transport", "sizes", "74 75 66"),
        ("geometry", "sizes", "1898 1799"),
        ("blogs", "largest", "1224"),
        ("wu_mhrl", "lcc", "0"),
        ("spr_replay", "author", "0 0"),
        ("spr_replay", "order", "0 0"),
        ("tad_curves", "reference", "0:1"),
        ("tad_curves", "order", "0 0"),
        ("wu_amh", "order", "0 0"),
        ("blog_flow", "ri", "nan"),
        ("core_gdm", "scores", "0:nan"),
        ("core_gdm", "core_steps", "0"),
        ("blog_absorbing", "ri", "-1"),
        ("blogs", "score", "nan"),
        ("finder", "auc", "nan"),
        ("fitness", "efficiency", "nan"),
        ("girvan", "correct", "0"),
        ("facebook", "cuts", "1 1"),
        ("enron", "after", "11649"),
        ("tile_orders", "endpoints", "1234"),
        ("sndhc", "cost", "3600"),
        ("cidr", "blocks", "1 1"),
        ("regular", "removed", "0"),
        ("roads", "largest", "9999"),
        ("communities", "second", "0"),
        ("duplex", "removed", "11"),
        ("chicago", "removed", "999"),
        ("email_cores", "largest", "99"),
        ("shield", "cuts", "0 0"),
        ("flow", "cuts", "1 2 3"),
        ("shear", "cuts", "0-1"),
        ("shear", "anc", "nan"),
        ("shear_validation", "values", "nan"),
    ],
)
def test_invalid_trace(recordings, file, field, replacement):
    import csv

    path = recordings / (file + ".csv")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    rows[0][field] = replacement
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Invalid"):
        list(check.compare(recordings))


def test_evidence_not_confused_with_direct_paper_performance():
    from benchmarks.report import evidence

    with pytest.raises(ValueError, match="Unclassified evidence"):
        evidence("Unverified-ANC")
    assert evidence("DNE-R") == "other method as proxy"
    assert evidence("DNE_MF-R") == "publication or release"
    assert evidence("NetShield-radius") == "independent implementation"
    assert evidence("StrongPairGreedy-pairs") == "certified from published bound"
    assert evidence("SHEARSelector-ANC") == "inventors' patent"
    assert evidence("EntanglementCentrality-ARI") == "figure estimate"
    assert evidence("MultiscaleEntanglementCentrality-ARI") == "other method as proxy"


def test_finder_uses_one_released_policy_even_when_local_auc_is_lower(recordings):
    from benchmarks import finder_nd
    from benchmarks.extended import expect
    from benchmarks.check import read

    mind = read(recordings / "mind.csv", ["graph"])
    actual = {
        g: value
        for g, m, value, _ in check.measurements(recordings)
        if m == "FINDER/MIND"
    }
    expected = {
        g: 100 * area / float(mind[g,]["mind_auc"])
        for g, area in finder_nd.scores(recordings, read, expect)
    }
    assert actual == pytest.approx(expected)


def test_gdm_ignores_better_scores_from_other_checkpoints(recordings):
    from benchmarks.extended import compare_grid
    from benchmarks.check import read
    from network_dismantling.node_selectors.grassia import DIGEST

    auc = read(recordings / "mind.csv", ["graph"])
    expected = list(compare_grid(recordings, read, auc))
    path = recordings / "grid_release.csv"
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines[1:], 1):
        if DIGEST not in line:
            lines[i] = line.rsplit(",", 1)[0] + ",0.00001"
    path.write_text("\n".join(lines))
    assert list(compare_grid(recordings, read, auc)) == expected


def test_literature_gate_excludes_diagnostics_and_preserves_misses(monkeypatch, capsys):
    import sys

    rows = [
        ("g", "DNE-R", 0.1, 0.2, True),
        ("g", "DNE_MF-R", 0.1, 0.2, True),
        ("g", "SPR-reinsertion-cost", 1, 1, True),
        ("g", "SPR", 25, 15, False),
        ("g", "SHEARSelector-ANC", 0.1, 0.2, True),
        ("g", "ShapleyCoreCut-vertices", 16, 6, False),
        ("g", "TileDamage-curve-cost", 1, 1, True),
    ]
    monkeypatch.setattr(sys, "argv", ["check", "--literature"])
    monkeypatch.setattr(check, "compare", lambda root: iter(rows))
    assert check.main() == 1
    out = capsys.readouterr().out
    assert "Selectors meeting all literature targets 2/4" in out
    assert "FAIL g SPR " in out
    assert "FAIL g ShapleyCoreCut-vertices " in out
    assert "2/4 meet the one-sided or exact target" in out
