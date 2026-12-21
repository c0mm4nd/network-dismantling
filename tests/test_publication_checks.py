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
    rows[0].update(values="99", within_2pp="True", reinserted_median="0")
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
    "file", ["cep", "schneider", "corehd", "grid", "baselines", "minsum"]
)
def test_all_recorded_runs_are_required(recordings, file):
    path = recordings / (file + ".csv")
    path.write_text("\n".join(path.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="one result"):
        list(check.compare(recordings))


def test_reject_nonfinite_grid_result(recordings):
    path = recordings / "grid.csv"
    lines = path.read_text().splitlines()
    lines[1] = lines[1].rsplit(",", 1)[0] + ",nan"
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="Invalid auc"):
        list(check.compare(recordings))


def test_verify_all_grid_models_before_picking_minimum(recordings):
    from network_dismantling.node_selectors.grassia import DIGEST

    path = recordings / "grid.csv"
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
