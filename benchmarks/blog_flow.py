"""Wu et al., Tables 2 and 3. BG flow under a static mean-field ranking."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from .blogs import DNE_MF, blogs
from .check import read

TARGETS = {0.1: 0.249, 3.0: 0.244, 30.0: 0.246}


def received(cache, root, tau, absorbing=False):
    rows = read(root / "blogs.csv", ["method", "rank"])
    model = DNE_MF(tau=tau)
    g = blogs(cache)
    for step in range(len(g) + 1):
        if step:
            g.remove_node(rows["DNE_MF", str(step)]["node"])
        # Isolates contribute only diagonal entries, excluded by Eq. 3.
        h = g.subgraph([v for v, d in g.degree if d]).copy()
        yield step, tau, model.received_information(h, absorbing_sinks=absorbing)


def record(args):
    return list(received(*args))


if __name__ == "__main__":
    print("rank,tau,ri", flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for curve in pool.map(
            record,
            [
                (Path(sys.argv[1]), Path(sys.argv[2]), t, "--absorbing" in sys.argv)
                for t in TARGETS
            ],
        ):
            for row in curve:
                print(*row, sep=",", flush=True)


def correlation(rows):
    """Align exact and approximate scores by vertex rather than by rank."""
    from statistics import correlation as pearson

    scores = {
        name: {
            row["node"]: float(row["score"])
            for (method, _), row in rows.items()
            if method == name
        }
        for name in ("DNE", "DNE_MF")
    }
    nodes = sorted(scores["DNE"])
    if len(nodes) != 1224 or scores["DNE"].keys() != scores["DNE_MF"].keys():
        raise ValueError("Invalid BG vertex correspondence")
    return pearson(*([values[v] for v in nodes] for values in scores.values()))


def areas(root, read, expect, *, absorbing):
    from math import isfinite, fsum

    file = "blog_absorbing.csv" if absorbing else "blog_flow.csv"
    rows = read(root / file, ["rank", "tau"])
    n = 1224
    expect(rows, ((str(i), str(t)) for i in range(n + 1) for t in TARGETS))
    for t in TARGETS:
        ri = [float(rows[str(i), str(t)]["ri"]) for i in range(n + 1)]
        if (
            ri[0] <= 0
            or any(
                not isfinite(x) or x < 0 or x > n - i + 1e-9 for i, x in enumerate(ri)
            )
            or any(ri[-2:])
        ):
            raise ValueError("Invalid BG received information")
        yield t, fsum(ri[1:]) / ri[0] / n


def comparisons(root, read, expect):
    scores = read(root / "blogs.csv", ["method", "rank"])
    # Figure 3 prints r = 1 for BG. Check to the five decimal places
    # used for the other panels, without treating a correlation as an area.
    if round(correlation(scores), 5) != 1:
        raise ValueError("Invalid BG score correlation")
    for tau, area in areas(root, read, expect, absorbing=True):
        yield f"BG-t{tau}", "DNE_MF-FR", area, TARGETS[tau]
    # Preserve the original zero-row convention as a sensitivity analysis.
    list(areas(root, read, expect, absorbing=False))
