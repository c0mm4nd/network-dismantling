"""One-sided publication limits. Keep identity and optimum checks exact."""

from math import isfinite, isclose


def direction(metric):
    if (
        metric.endswith("-label-errors")
        or metric.startswith("DistanceCriticalNodes")
        or metric
        in {
            "StrongPairGreedy-pairs",
            "BPDH_Accurate-forest-cost",
            "BruteForce-optimum-cost",
        }
    ):
        return "exact"
    # MIND is the denominator. Improving it increases AD/MIND.
    return (
        "higher"
        if metric in {"AD/MIND", "GreedyCoreCut-DN"}
        or metric.endswith(("-AOC", "-accuracy", "-followers", "-loss"))
        else "lower"
    )


def limit(metric, ref):
    if metric == "MultiscaleEntanglementCentrality-replay-ARI":
        return ref + 1e-9
    if direction(metric) == "exact" or metric.endswith(
        ("-cost", "-vertices", "-radius")
    ):
        return ref
    if metric.endswith(("-AOC", "-accuracy", "-followers", "-loss")):
        return max(0, ref - 0.02)
    if metric == "GreedyCoreCut-DN":
        return ref
    if metric == "AD/MIND":
        return ref / 1.03
    if metric.endswith(("/MIND", "-AUC", "-ANC")):
        return ref * 1.03
    if metric in (
        "Degree",
        "Betweenness",
        "DomiRank",
        "GND",
        "NIRM",
        "SPR",
        "DCRSSelector",
    ):
        return ref + 2
    return ref + 0.02


def meets(metric, actual, ref):
    if not all(isfinite(x) and x >= 0 for x in (actual, ref)):
        raise ValueError(f"Invalid measurement for {metric}")
    rule = direction(metric)
    bound = limit(metric, ref)
    if rule == "exact":
        return actual == ref
    if isclose(actual, bound, rel_tol=1e-12):
        return True
    return actual >= bound if rule == "higher" else actual <= bound
