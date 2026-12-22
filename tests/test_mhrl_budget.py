from pathlib import Path
from statistics import median

from benchmarks import mhrl, schneider
from benchmarks.check import read
from benchmarks.quality import meets


def test_mhrl_budget_and_seed_sensitivity():
    root = Path(mhrl.__file__).parent / "results"
    baseline = read(root / "schneider.csv", ["graph", "method"])
    runs = read(root / "mhrl.csv", ["graph", "iterations", "seed"])
    assert len(runs) == sum(mhrl.RUNS.values()) * len(schneider.REFERENCES)
    for name, refs in schneider.REFERENCES.items():
        values = {
            n: [float(runs[name, str(n), str(i)]["robustness"]) for i in range(count)]
            for n, count in mhrl.RUNS.items()
        }
        assert all(0 < r <= 1 for scores in values.values() for r in scores)
        assert values[4000][:3] == list(
            map(float, baseline[name, "MHRL"]["values"].split())
        )
        assert all(v <= values[4000][i] for i, v in enumerate(values[8000]))
        assert meets("MHRL-R", median(values[8000]), refs[-1])
