from io import StringIO
from pathlib import Path

from benchmarks import wu, wu_synthetic
from benchmarks.check import read
from benchmarks.quality import meets

ROOT = Path(wu.__file__).parent / "results"
RAW = ROOT / "wu_synthetic.csv"


def test_table3_replay_of_all_135_orders():
    records = read(RAW, ["graph", "seed", "method"])
    assert len(records) == 135
    for name, seed in wu_synthetic.cases():
        graph = wu_synthetic.synthetic(name, seed)
        for method in wu_synthetic.METHODS:
            row = records[name, str(seed), method]
            order = list(map(int, row["order"].split()))
            assert wu.curve(graph, order) == list(map(int, row["lcc"].split()))
            if method == "Betweenness" and seed == 0:
                assert wu.schneider.Betweenness().select(graph, len(graph)) == order


def test_table3_compares_the_printed_family():
    report = ROOT / "wu_table3.csv"
    stream = StringIO()
    wu_synthetic.summarize(RAW, stream)
    assert report.read_text() == stream.getvalue()
    rows = read(report, ["graph", "method"])
    assert len(rows) == 45
    for (name, method), row in rows.items():
        kind, i = name.split("_")
        score = float(row["median_R"])
        target = float(row["table3"])
        assert (
            target
            == wu_synthetic.targets(kind, int(i) - 1)[
                wu_synthetic.METHODS.index(method)
            ]
        )
        assert str(meets(method + "-R", score, target)) == row["meets_target"]
        if kind == "WS":
            assert not row["opposite_family_reference"]
        else:
            other = "ER" if kind == "BA" else "BA"
            alternate = rows[other + "_" + i, method]["table3"]
            assert row["opposite_family_reference"] == alternate
