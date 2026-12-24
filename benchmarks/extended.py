"""Additional publication comparisons and consistency checks for raw traces."""

from math import isclose, isfinite
from statistics import median

from network_dismantling.node_selectors.grassia import DIGEST
from network_dismantling.selector import selector_id

from . import baselines, distance, figures, grid, schneider


def expect(rows, keys):
    if set(rows) != set(keys):
        raise ValueError(
            "Expected one result per configured method and dataset or seed"
        )


def value(row, field, upper=float("inf")):
    x = float(row[field])
    if not isfinite(x) or not 0 < x <= upper:
        raise ValueError(f"Invalid {field} measurement")
    return x


def compare_grid(root, read, auc):
    models = grid.manifest()
    scores = read(root / "grid_release.csv", ["graph", "sha256"])
    fixed = read(root / "baselines.csv", ["graph", "method"])
    targets = baselines.TARGETS
    expect(scores, ((name, k) for name in targets for k in models))
    expect(fixed, ((name, selector_id(m)) for name in targets for m in baselines.METHODS))
    for name, refs in targets.items():
        by_model = {k: value(scores[name, k], "auc") for k in models}
        for m, ref in zip(
            baselines.METHODS, (baselines.REFERENCE[name], *refs), strict=True
        ):
            method = selector_id(m)
            row = fixed[name, method]
            measured = value(row, "auc")
            denominator = value(row, "mind_auc")
            if not (
                isclose(denominator, value(auc[name,], "mind_auc"))
                and isclose(ref, float(row["reference"]))
            ):
                raise ValueError(f"Inconsistent AUC reference for {name}")
            if method == "AdaptiveDegree":
                if not isclose(measured, value(auc[name,], "ad_auc")):
                    raise ValueError(
                        f"Adaptive degree disagrees with independent baseline on {name}"
                    )
                # Already counted in AD/MIND.
                continue
            if method == "GDM":
                if not isclose(measured, by_model[DIGEST]):
                    raise ValueError(f"Fixed checkpoint disagrees with grid on {name}")
                # Never choose the checkpoint on the evaluation graph.
            ratio = 100 * measured / denominator
            yield name, method + "/MIND", ratio, ref


def compare_powergrid(root, read):
    name = "opsahl-powergrid"
    n = 4941
    seeds = [(str(i),) for i in range(3)]
    core = read(root / "corehd.csv", ["seed"])
    ms = read(root / "minsum.csv", ["seed"])
    expect(core, seeds + [("CI4",)])
    expect(ms, seeds)
    for row in ms.values():
        value(row, "largest", n // 100)
    groups = [
        ("CoreHD-decycling", 519, [core[k]["decycling"] for k in seeds]),
        ("CoreHD-dismantling", 327, [core[k]["dismantling"] for k in seeds]),
        ("CI4", 476, [core["CI4",]["dismantling"]]),
        ("MinSum", 0.074 * n, [ms[k]["removed"] for k in seeds]),
    ]
    for method, ref, counts in groups:
        sizes = list(map(int, counts))
        if not all(0 < c <= n for c in sizes):
            raise ValueError("Invalid Grid count")
        actual = median(sizes) / n
        yield name, method, actual, ref / n
    cep = read(root / "cep.csv", ["seed"])
    expect(cep, ((str(i),) for i in range(300)))
    for field, ref in [("fraction", 0.103), ("robustness", 0.022)]:
        observed = min(value(row, field, 1) for row in cep.values())
        yield name, "CEP-" + field, observed, ref


def compare(root, read, auc):
    runs = read(root / "schneider.csv", ["graph", "method"])
    expected = {
        (g, selector_id(m)): ref
        for g, refs in schneider.REFERENCES.items()
        for m, ref in zip(schneider.METHODS, refs, strict=True)
    }
    expect(runs, expected)
    for (name, method), ref in expected.items():
        row = runs[name, method]
        scores = list(map(float, row["values"].split()))
        if (
            len(scores) != (3 if method in ("AMH", "MHRL") else 1)
            or not all(0 < x <= 1 for x in scores)
            or not isclose(median(scores), float(row["median"]))
            or float(row["reference"]) != ref
        ):
            raise ValueError(f"Invalid Schneider R measurements for {name}")
        yield name, method + "-R", median(scores), ref
    yield from compare_powergrid(root, read)
    yield from compare_grid(root, read, auc)
    for cutoff, budget, ref in distance.CASES:
        pairs = distance.pairs_after(cutoff, budget)
        yield "Karate", f"DistanceCriticalNodes({cutoff},{budget})", pairs, ref
    for name, method, labels, ref in [
        ("Karate", "GirvanNewman", figures.misclassified(), {3}),
        ("Path100", "FitnessCentrality", figures.chain_maxima(), {2, 99}),
    ]:
        # Exact agreement on labels. Report the size of the symmetric difference.
        yield name, method + "-label-errors", len(labels ^ ref), 0

    from . import geometry

    curves = read(root / "geometry.csv", ["rule"])
    expect(curves, ((rule,) for rule in geometry.TARGETS))
    for rule, ref in geometry.TARGETS.items():
        sizes = list(map(int, curves[rule,]["sizes"].split()))
        yield "opsahl-ucsocial", f"LGDNA-{rule}-AUC", geometry.auc(sizes), ref

    from . import transport

    curves = read(root / "transport.csv", ["graph", "method", "seed"])
    groups = {
        (name, selector_id(cls)): (
            ref,
            range(3 if cls in (transport.GASC_BA, transport.GASC_CM) else 1),
        )
        for name, (_, refs) in transport.TARGETS.items()
        for cls, ref in zip(transport.METHODS, refs, strict=True)
    }
    expect(
        curves,
        (
            (name, method, str(i))
            for (name, method), (_, seeds) in groups.items()
            for i in seeds
        ),
    )
    for (name, method), (ref, seeds) in groups.items():
        values = [
            transport.anc(
                name, list(map(int, curves[name, method, str(i)]["sizes"].split()))
            )
            for i in seeds
        ]
        yield name, method + "-ANC", median(values), ref

    from . import finder, finder_nd

    released = dict(finder_nd.scores(root, read, expect))

    trials = read(root / "finder.csv", ["graph", "seed"])
    expect(trials, ((name, str(seed)) for name in finder.TARGETS for seed in range(3)))
    for name, ref in finder.TARGETS.items():
        # Audit the local runs separately. Only the authors' step-78000
        # checkpoint supplies the paper comparison on every input.
        for i in range(3):
            value(trials[name, str(i)], "auc", int(auc[name,]["n"]))
        result = released[name]
        yield name, "FINDER/MIND", 100 * result / value(auc[name,], "mind_auc"), ref

    from . import blogs

    rows = read(root / "blogs.csv", ["method", "rank"])
    expect(rows, ((method, str(i)) for method in blogs.METHODS for i in range(1, 1225)))
    for method in blogs.METHODS:
        trace = [rows[method, str(i)] for i in range(1, 1225)]
        yield "BG", method + "-R", blogs.robustness(trace), blogs.TARGET

    from . import (
        acquaintance,
        blog_flow,
        chicago,
        cidr,
        communities,
        component_order,
        core_gdm,
        cycle_rank,
        duplex,
        email_cores,
        enron,
        examples,
        facebook,
        fitness,
        flow,
        forests,
        girvan,
        grid_curves,
        multiscale,
        regular,
        roads,
        routes,
        shapley,
        shear,
        shield,
        sioux,
        sndhc,
        spr_replay,
        strong_pairs,
        tad_curves,
        tile_orders,
        tiles,
        wu,
    )

    for experiment in (
        regular,
        communities,
        routes,
        roads,
        grid_curves,
        duplex,
        tiles,
        tile_orders,
        acquaintance,
        sioux,
        shapley,
        forests,
        chicago,
        email_cores,
        shield,
        shear,
        flow,
        fitness,
        girvan,
        facebook,
        enron,
        sndhc,
        cidr,
        blog_flow,
        core_gdm,
    ):
        yield from experiment.comparisons(root, read, expect)
    yield from examples.compare()
    yield from strong_pairs.compare()
    yield from cycle_rank.compare()
    yield from component_order.compare()
    yield from multiscale.compare()
    yield from wu.comparisons(root, read, expect)
    yield from tad_curves.compare(root, read, expect)
    yield from spr_replay.comparisons(root, read, expect)
