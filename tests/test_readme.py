"""Check README claims against the repository's evidence and measurements."""

import csv
import re
from pathlib import Path

from benchmarks import coverage, selection_time

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def section(title):
    return README.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]


def test_catalog_and_literature_totals():
    with (ROOT / "benchmarks/results/methods.csv").open() as source:
        methods = list(csv.DictReader(source))
    catalog = section("Algorithm Catalog")
    by_id = coverage.selectors()
    assert set(by_id) == {row["method"] for row in methods}
    names = [
        name
        for module in (coverage.node, coverage.edge, coverage.directed, coverage.spatial)
        for name in module.__all__
        if getattr(module, name) in by_id.values()
    ]
    assert len(names) == len(methods)
    for name in names:
        assert re.search(rf"\b{name}\b", catalog), name
    compared = [r for r in methods if int(r["literature_points"])]
    passed = sum(r["literature_met"] == r["literature_points"] for r in compared)
    points = sum(int(r["literature_points"]) for r in compared)
    met = sum(int(r["literature_met"]) for r in compared)
    assert f"{len(methods)} selectors" in section("Features")
    assert f"{met} of {points} measurements" in README
    assert f"{len(compared)} selectors" in section("Performance Guide")
    assert f"{passed} meet every applicable target" in section("Performance Guide")


def test_references_include_mapped_papers_and_classics():
    coverage = (ROOT / "docs/coverage.md").read_text(encoding="utf-8")
    papers = {
        line.split("](", 1)[1].split(")", 1)[0]
        for line in coverage.splitlines()
        if line.startswith("|") and "[`" in line
    }
    bib = (ROOT / "docs/references.bib").read_text(encoding="utf-8")
    for record in bib.split("@")[1:]:
        year = int(re.search(r"year = \{(\d+)\}", record)[1])
        if year < 2017:
            papers.add("https://doi.org/" + re.search(r"doi = \{([^}]+)\}", record)[1])
    links = re.findall(
        r"\]\((https://(?:doi.org|proceedings.iclr.cc)/[^)]+)\)", section("References")
    )
    assert set(links) == papers
    assert len(links) == len(papers)


def test_measurement_table_matches_recorded_runs():
    with (ROOT / "benchmarks/results/selection_time.csv").open() as source:
        results = list(csv.DictReader(source))
    guide = section("Performance Guide")
    names = ["Degree", "AdaptiveDegree", "CoreHD", "LGDNA", "MIND"]
    assert "| Nodes | Degree | AdaptiveDegree | CoreHD | LGD_NA (RA2) | MIND |" in guide
    assert len(results) == len(names) * len(selection_time.SIZES)
    for n in selection_time.SIZES:
        rows = [r for r in results if int(r["nodes"]) == n]
        assert [r["selector"] for r in rows] == names
        cells = " | ".join(r["median_ms"] for r in rows)
        assert f"| {n:,} | {cells} |" in guide
        for row in rows:
            assert float(row["median_ms"]) > 0
            assert 0 < int(row["lcc"]) <= n - selection_time.BUDGET


def test_architecture_examples_run_independently():
    path = ROOT / "ARCHITECTURE.md"
    snippets = re.findall(r"```python\n(.*?)```", path.read_text(), re.DOTALL)
    assert len(snippets) >= 2
    for snippet in snippets:
        exec(compile(snippet, str(path), "exec"), {})


def test_readme_examples_run_in_order():
    namespace = {}
    snippets = re.findall(r"```python\n(.*?)```", README, re.DOTALL)
    assert len(snippets) >= 4
    for snippet in snippets:
        exec(compile(snippet, "README.md", "exec"), namespace)
    assert namespace["results"]["LCC Size"] == (8 - 34) / 34
    assert namespace["cells"]
    assert set(namespace["residual"]) == set(namespace["spatial_graph"]) - set(
        namespace["nodes_to_remove"]
    )
