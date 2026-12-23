"""Numerical shortfalls with an independently checked method, see docs/validation.md.

Keep the reviewed values separate from newly supplied benchmark results. An
entry only applies to the named graph, metric and reference value.
"""

from .quality import direction

# (dataset, metric) -> (reference, reviewed result, scope of the implementation check)
REVIEWED = {
    ("net_green_eggs", "TAD@10%"): (0.04, 0.08, "dense author ranking"),
    ("Jazz", "MHRL-R"): (0.246, 0.26782981328435873, "Wu Algorithm 2"),
    ("Fat200", "AMH-R"): (0.161, 0.186125, "Wu Algorithm 1"),
    ("dimacs10-celegansneural", "GDM/MIND"): (
        113.8,
        122.23178290867955,
        "released GAT inference",
    ),
    ("london_transport_multiplex_aggr", "GDM/MIND"): (
        105.4,
        121.7886461776941,
        "released GAT inference",
    ),
    ("librec-filmtrust-trust", "GDM/MIND"): (
        109.8,
        121.50284734991165,
        "released GAT inference",
    ),
    ("maayan-figeys", "GDM/MIND"): (
        103.0,
        109.88675540804283,
        "released GAT inference",
    ),
    ("scale-free-2.2", "AcquaintanceImmunization-fraction"): (
        0.25,
        0.2901066666666667,
        "nomination probabilities",
    ),
    ("Karate-b5", "ShapleyCoreCut-vertices"): (12, 16, "Medya Algorithm 2"),
    ("Karate-b10", "ShapleyCoreCut-vertices"): (6, 15, "Medya Algorithm 2"),
    ("Email-LCC11", "BPDH-edges"): (0.80, 4531 / 5451, "Peng Eqs. 4-7 and forest rule"),
    ("GN128-z7.5", "GirvanNewman-accuracy"): (
        0.325,
        0.286171875,
        "recomputed edge betweenness",
    ),
}


def review_note(graph, metric, actual, target):
    """Return a note for a reviewed miss only if it has not worsened."""
    entry = REVIEWED.get((graph, metric))
    if entry is None:
        return None
    reference, reviewed, scope = entry
    if target != reference:
        return None
    rule = direction(metric)
    if (rule == "higher" and actual >= reviewed) or (
        rule == "lower" and actual <= reviewed
    ):
        return scope
    return None
