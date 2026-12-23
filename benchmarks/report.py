"""Export every publication comparison, including cases outside tolerance."""

import argparse
import csv
from pathlib import Path
import sys
from .check import compare, read
from .quality import direction, limit as boundary


def units(metric):
    if metric == "MultiscaleEntanglementCentrality-replay-ARI":
        return "mean residual ARI", "1e-9 absolute"
    if metric == "BruteForce-optimum-cost":
        return "vertex cuts", "exact"
    if metric == "BPDH_Accurate-forest-cost":
        return "forest cuts", "exact"
    if metric == "NetShield-radius":
        return "spectral radius", "no excess"
    if metric == "StrongPairGreedy-pairs":
        return "mutually reachable pairs", "exact"
    if metric == "SHEARSelector-ANC":
        return "full pair ANC", "3% relative"
    if metric == "GreedyCoreCut-DN":
        return "core loss (%)", "no shortfall"
    if metric == "GA_SNDHC-loss":
        return "fractional LCC loss", "0.02"
    if metric.endswith("-followers"):
        return "follower fraction", "0.02"
    if metric.endswith("-accuracy"):
        return "correct vertex fraction", "0.02"
    if metric.endswith("-AOC"):
        return "area over curve", "0.02"
    if metric.endswith("-ARI"):
        return "average received information", "0.02"
    if metric.endswith("-edges"):
        return "edge fraction", "0.02"
    if metric == "TileDamage-curve-cost":
        return "sum of LCC sizes", "no excess"
    if metric == "DNE_MF-FR":
        return "flow robustness", "0.02"
    if metric == "TileDamage-cost":
        return "remaining edges", "no excess"
    if metric in (
        "CoreGDM-sequence-cost",
        "CoreGDM-cost",
        "BruteForce-cost",
        "SPR-reinsertion-cost",
    ):
        return "vertex cuts", "no excess"
    if metric.endswith("-cost"):
        return "cut cost", "no excess"
    if metric.endswith("-vertices"):
        return "residual vertices", "no excess"
    if metric.endswith("-fraction") and metric != "CEP-fraction":
        return "vertex fraction", "0.02"
    if metric.endswith("-LCC"):
        return "LCC fraction", "0.02"
    if metric.endswith("-ANC"):
        return "prefix ANC (figure estimate)", "3% relative"
    if metric.endswith("-AUC"):
        return "normalized AUC", "3% relative"
    if metric.endswith("/MIND"):
        return "relative AUC (MIND=100)", "3% relative"
    if metric.endswith("-label-errors"):
        return "mismatched labels", "exact"
    if metric.startswith("DistanceCriticalNodes"):
        return "pairs", "exact"
    if metric.endswith("-R") or metric == "CEP-robustness":
        return "robustness", "0.02"
    if metric.startswith("TAD@"):
        return "GSCC fraction", "0.02"
    if metric == "CEP-fraction":
        return "edge fraction", "0.02"
    if metric.startswith("CoreHD-") or metric in ("CI4", "MinSum"):
        return "vertex fraction", "0.02"
    return "target set (%)", "2 pp"


def write_report(stream, root):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        (
            "graph",
            "comparison",
            "unit",
            "measured",
            "published",
            "difference",
            "tolerance",
            "direction",
            "acceptance_bound",
            "meets_target",
            "evidence",
        )
    )
    for name, metric, value, ref, within in compare(root):
        unit, limit = units(metric)
        writer.writerow(
            (
                name,
                metric,
                unit,
                value,
                ref,
                round(value - ref, 10),
                limit,
                direction(metric),
                boundary(metric, ref),
                within,
                evidence(metric),
            )
        )


def selector(metric):
    if metric == "AD/MIND":
        return "MIND"
    if metric == "CI4":
        return "CollectiveInfluence"
    for sep in ("-", "/", "@", "("):
        metric = metric.split(sep, 1)[0]
    return metric


def evidence(metric):
    if metric == "MultiscaleEntanglementCentrality-replay-ARI":
        return "independent numerical replay"
    if metric == "BruteForce-optimum-cost":
        return "independent optimization"
    name = selector(metric)
    if metric == "DNE-R":
        return "other method as proxy"
    if metric == "CIDR-R":
        return "publication or release"
    if name == "NetShield":
        return "independent implementation"
    if name == "StrongPairGreedy" or metric == "BPDH_Accurate-forest-cost":
        return "certified from published bound"
    if name == "SHEARSelector":
        return "inventors' patent"
    if metric in {"GreedyCoreCut-DN", "GA_SNDHC-loss"}:
        return "figure estimate"
    if name == "EntanglementCentrality" or metric.endswith(("-accuracy", "-followers")):
        return "figure estimate"
    if name in {
        "BruteForce",
        "BPDH_Accurate",
        "MultiscaleEntanglementCentrality",
    }:
        return "other method as proxy"
    if metric == "CoreGDM-sequence-cost":
        return "author modules with local driver"
    if metric == "TileDamage-curve-cost":
        return "author code"
    if name in {"CoreGDM", "TileDamage"} or metric == "SPR-reinsertion-cost":
        return "author code (one stage)"
    if name in {"CollapsedCore", "CollapsedTruss", "CIDR", "GreedyCoreCut", "GA_SNDHC"}:
        return "worked example"
    if metric.endswith("-label-errors"):
        return "published labels"
    if name in {
        "EigenScoreCutSelector",
        "NaiveEdgeCutSelector",
        "PathAttackLPSelector",
        "PathAttackGreedySelector",
    }:
        return "author code"
    if metric.endswith("-ANC") or name in {
        "APTA",
        "LaplacianEdgeDismantling",
        "MultiplexHDA",
        "ShapleyCoreCut",
        "AcquaintanceImmunization",
        "DisintegrationCircleModel",
    }:
        return "figure estimate"
    return "publication or release"


def by_selector(root):
    grouped = {}
    for graph, metric, actual, ref, passed in compare(root):
        grouped.setdefault(selector(metric), []).append((graph, metric, passed))
    return grouped


def write_methods(stream, root):
    small = read(root / "coverage.csv", ["method"])
    comparisons = by_selector(root)
    if not set(comparisons) <= {name for name, in small}:
        raise ValueError("Unrecognized selector in comparison")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        (
            "method",
            "graph",
            "objective",
            "measured",
            "minimum",
            "comparison_points",
            "met",
            "missed_points",
            "additional_check",
        )
    )
    for (name,), row in sorted(small.items()):
        cases = comparisons.get(name, [])
        failed = [f"{graph} {metric}" for graph, metric, passed in cases if not passed]
        sources = {evidence(metric) for _, metric, _ in cases}
        source = " + ".join(sorted(sources)) or "independent reference"
        writer.writerow(
            (
                name,
                row["graph"],
                row["objective"],
                row["measured"],
                row["minimum"],
                len(cases),
                len(cases) - len(failed) if cases else "",
                " | ".join(failed),
                source,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, nargs="?", default=Path(__file__).parent / "results"
    )
    parser.add_argument(
        "--methods", action="store_true", help="Summarize evidence per selector"
    )
    args = parser.parse_args()
    (write_methods if args.methods else write_report)(sys.stdout, args.root)
