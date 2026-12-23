"""Classify reference sources independently of the measured outcome."""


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
    if metric in {
        "AD/MIND",
        "AMH-R",
        "BPDH-edges",
        "Betweenness",
        "Betweenness-R",
        "CEP-fraction",
        "CEP-robustness",
        "CI4",
        "CIDR-R",
        "CommunityBridge-fraction",
        "CoreHD-decycling",
        "CoreHD-dismantling",
        "DCRSSelector",
        "DNE_MF-FR",
        "DNE_MF-R",
        "Degree",
        "DomiRank",
        "DomiRank-R",
        "ExplosiveImmunization/MIND",
        "FINDER/MIND",
        "FitnessCentrality-efficiency-AOC",
        "FitnessCentrality-lcc-AOC",
        "FitnessCentrality-nonisolated-AOC",
        "GDM/MIND",
        "GND",
        "LGDNA-CND-AUC",
        "LGDNA-RA2-AUC",
        "LGDNA-RA2num-AUC",
        "MHRL-R",
        "MinSum",
        "NIRM",
        "RegionCentralityRSD-LCC",
        "RegionCentralityRSE-LCC",
        "SPR",
        "TAD-AUC",
        "WeakNeighbor-fraction",
    } or metric.startswith(("DistanceCriticalNodes(", "TAD@")):
        return "publication or release"
    if name == "NetShield":
        return "independent implementation"
    if name == "StrongPairGreedy" or metric == "BPDH_Accurate-forest-cost":
        return "certified from published bound"
    if name == "SHEARSelector":
        return "inventors' patent"
    if metric in {
        "APTA-LCC",
        "AcquaintanceImmunization-fraction",
        "AdaptiveBetweenness-ANC",
        "AdaptiveDegree-ANC",
        "Betweenness-ANC",
        "CollapsedCore-followers",
        "CollapsedTruss-followers",
        "Degree-ANC",
        "DisintegrationCircleModel-LCC",
        "EntanglementCentrality-ARI",
        "GASC_BA-ANC",
        "GASC_CM-ANC",
        "GA_SNDHC-loss",
        "GirvanNewman-accuracy",
        "GreedyCoreCut-DN",
        "LaplacianEdgeDismantling-LCC",
        "MultiplexHDA-fraction",
        "ShapleyCoreCut-vertices",
    }:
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
    if metric in {
        "EigenScoreCutSelector-cost",
        "NaiveEdgeCutSelector-cost",
        "PathAttackLPSelector-cost",
        "PathAttackGreedySelector-cost",
    }:
        return "author code"
    raise ValueError(f"Unclassified evidence for {metric}")


LITERATURE = ("publication or release", "author code", "figure estimate")


def literature_target(metric):
    """Whole-method paper, release, author-code and figure targets."""
    return evidence(metric) in LITERATURE
