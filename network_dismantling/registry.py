"""Discover and construct selectors without initializing models or loading weights."""

from __future__ import annotations

import builtins
import inspect
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from typing import Any, Literal, cast

from .selector import ElementSelector


@dataclass(frozen=True)
class SelectorInfo:
    """Default protocol for a selector. Options can change its behavior.

    Directed means designed for directed graphs. Weighted marks explicit
    edge length or cost support. Training refers to a default run, including
    training at construction. A checkpoint can bypass it for some methods.
    The paper URL identifies a source or related protocol for local variants.
    """

    name: str
    module: str
    objective: str
    paper: str | None = None
    element: Literal["node", "edge"] = "node"
    directed: bool = False
    weighted: bool = False
    adaptive: bool = False
    requires_training: bool = False
    supports_checkpoint: bool = False
    dependencies: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    implementation: str | None = None


# Import paths, not live instances. In particular DCRS is also the name of
# the underlying network in the implementation module.
_CATALOG = (
    SelectorInfo(
        "AMH",
        "node_selectors.mhrl",
        "robustness",
        "https://doi.org/10.1088/2632-072X/adfff1",
    ),
    SelectorInfo(
        "APTA",
        "node_selectors.apta",
        "connectivity",
        "https://doi.org/10.1038/ncomms14223",
        adaptive=True,
    ),
    SelectorInfo(
        "AcquaintanceImmunization",
        "node_selectors.acquaintance",
        "immunization",
        "https://doi.org/10.1103/PhysRevLett.91.247901",
    ),
    SelectorInfo(
        "AdaptiveBetweenness",
        "node_selectors.adaptive",
        "connectivity",
        "https://doi.org/10.1103/PhysRevE.65.056109",
        adaptive=True,
    ),
    SelectorInfo(
        "AdaptiveDegree",
        "node_selectors.adaptive",
        "connectivity",
        "https://doi.org/10.1103/PhysRevE.65.056109",
        adaptive=True,
    ),
    SelectorInfo(
        "BPDH",
        "edge_selectors.bpdh",
        "k_core",
        "https://doi.org/10.3390/e26030248",
        element="edge",
        adaptive=True,
    ),
    SelectorInfo(
        "BPDHAccurate",
        "edge_selectors.bpdh",
        "k_core",
        "https://doi.org/10.3390/e26030248",
        element="edge",
        adaptive=True,
        aliases=("BPDH_Accurate",),
    ),
    SelectorInfo(
        "Betweenness",
        "node_selectors.centrality",
        "connectivity",
        "https://doi.org/10.1103/PhysRevE.65.056109",
    ),
    SelectorInfo("BruteForce", "node_selectors.basic", "connectivity", None),
    SelectorInfo(
        "CEP",
        "edge_selectors.cep",
        "connectivity",
        "https://doi.org/10.1016/j.ipm.2025.104295",
        element="edge",
    ),
    SelectorInfo(
        "CIDR",
        "node_selectors.cidr",
        "connectivity",
        "https://doi.org/10.1038/s41598-018-32874-5",
        adaptive=True,
    ),
    SelectorInfo(
        "CollapsedCore",
        "node_selectors.collapsed_core",
        "k_core",
        "https://doi.org/10.1609/aaai.v31i1.10482",
        adaptive=True,
    ),
    SelectorInfo(
        "CollapsedTruss",
        "node_selectors.collapsed_truss",
        "k_truss",
        "https://doi.org/10.1109/tkde.2018.2880976",
        adaptive=True,
    ),
    SelectorInfo(
        "CollectiveInfluence",
        "node_selectors.influence",
        "connectivity",
        "https://doi.org/10.1038/nature14604",
        adaptive=True,
    ),
    SelectorInfo(
        "CommunityBridge",
        "node_selectors.community_bridge",
        "connectivity",
        "https://doi.org/10.1038/s41598-023-40867-2",
        adaptive=True,
    ),
    SelectorInfo(
        "CoreGDM",
        "node_selectors.gdm",
        "connectivity",
        "https://doi.org/10.1007/978-3-031-28276-8_8",
        adaptive=True,
        requires_training=True,
        supports_checkpoint=True,
        dependencies=("ml",),
    ),
    SelectorInfo(
        "CoreHD",
        "node_selectors.gnd",
        "connectivity",
        "https://doi.org/10.1038/srep37954",
        adaptive=True,
    ),
    SelectorInfo(
        "DCRS",
        "node_selectors.dcrs",
        "connectivity",
        "https://doi.org/10.1145/3543507.3583233",
        requires_training=True,
        dependencies=("ml",),
        aliases=("DCRSSelector",),
        implementation="DCRSSelector",
    ),
    SelectorInfo(
        "DNE",
        "directed.dne",
        "information_flow",
        "https://doi.org/10.1016/j.chaos.2025.116404",
        directed=True,
    ),
    SelectorInfo(
        "DNE_MF",
        "directed.dne",
        "information_flow",
        "https://doi.org/10.1016/j.chaos.2025.116404",
        directed=True,
    ),
    SelectorInfo(
        "Degree",
        "node_selectors.centrality",
        "connectivity",
        "https://doi.org/10.1103/PhysRevE.65.056109",
    ),
    SelectorInfo(
        "DisintegrationCircleModel",
        "spatial.circle_model",
        "connectivity",
        "https://doi.org/10.1063/1.5093201",
    ),
    SelectorInfo(
        "DistanceCriticalNodes",
        "node_selectors.distance_critical",
        "distance_pairs",
        "https://doi.org/10.1287/ijoc.2021.1136",
    ),
    SelectorInfo(
        "DomiRank",
        "node_selectors.domirank",
        "connectivity",
        "https://doi.org/10.1038/s41467-023-44257-0",
    ),
    SelectorInfo(
        "EigenScoreCut",
        "edge_selectors.eigen_score",
        "protected_path",
        "https://doi.org/10.1145/3622941",
        element="edge",
        weighted=True,
        adaptive=True,
        aliases=("EigenScoreCutSelector",),
    ),
    SelectorInfo(
        "EntanglementCentrality",
        "node_selectors.entanglement",
        "information_flow",
        "https://doi.org/10.1103/PhysRevResearch.5.013084",
        adaptive=True,
    ),
    SelectorInfo(
        "ExplosiveImmunization",
        "node_selectors.influence",
        "immunization",
        "https://doi.org/10.1103/PhysRevLett.117.208301",
        adaptive=True,
    ),
    SelectorInfo(
        "FINDER",
        "node_selectors.finder",
        "connectivity",
        "https://doi.org/10.1038/s42256-020-0177-2",
        adaptive=True,
        requires_training=True,
        supports_checkpoint=True,
        dependencies=("ml",),
    ),
    SelectorInfo(
        "FitnessCentrality",
        "node_selectors.fitness_centrality",
        "connectivity",
        "https://doi.org/10.1088/2632-072x/ada845",
    ),
    SelectorInfo(
        "GASC_BA",
        "node_selectors.gasc",
        "connectivity",
        "https://doi.org/10.1016/j.chaos.2025.116148",
        requires_training=True,
        dependencies=("ml",),
    ),
    SelectorInfo(
        "GASC_CM",
        "node_selectors.gasc",
        "connectivity",
        "https://doi.org/10.1016/j.chaos.2025.116148",
        requires_training=True,
        dependencies=("ml",),
    ),
    SelectorInfo(
        "GA_SNDHC",
        "spatial.ga_sndhc",
        "connectivity",
        "https://doi.org/10.1016/j.ress.2025.111612",
    ),
    SelectorInfo(
        "GDM",
        "node_selectors.gdm",
        "connectivity",
        "https://doi.org/10.1038/s41467-021-25485-8",
        requires_training=True,
        supports_checkpoint=True,
        dependencies=("ml",),
    ),
    SelectorInfo(
        "GND",
        "node_selectors.gnd",
        "connectivity",
        "https://doi.org/10.1073/pnas.1806108116",
        adaptive=True,
    ),
    SelectorInfo(
        "GirvanNewman",
        "edge_selectors.girvan_newman",
        "connectivity",
        "https://doi.org/10.1073/pnas.122653799",
        element="edge",
        adaptive=True,
    ),
    SelectorInfo(
        "GreedyCoreCut",
        "edge_selectors.greedy_core_cut",
        "k_core",
        "https://doi.org/10.1145/3269206.3269254",
        element="edge",
        adaptive=True,
    ),
    SelectorInfo(
        "LGD_NA",
        "node_selectors.lgd_na",
        "connectivity",
        "https://proceedings.iclr.cc/paper_files/paper/2026/hash/ab9f9cfe97da3665e08f50ade9f8c4d6-Abstract-Conference.html",
        adaptive=True,
        aliases=("LGDNA",),
    ),
    SelectorInfo(
        "LaplacianEdgeDismantling",
        "edge_selectors.laplacian_edge",
        "connectivity",
        "https://doi.org/10.1103/physrevresearch.5.013076",
        element="edge",
        adaptive=True,
    ),
    SelectorInfo(
        "MHRL",
        "node_selectors.mhrl",
        "robustness",
        "https://doi.org/10.1088/2632-072X/adfff1",
    ),
    SelectorInfo(
        "MIND",
        "node_selectors.mind",
        "connectivity",
        "https://doi.org/10.1609/aaai.v40i31.39790",
        adaptive=True,
        supports_checkpoint=True,
        dependencies=("ml",),
    ),
    SelectorInfo(
        "MinSum",
        "node_selectors.min_sum",
        "connectivity",
        "https://doi.org/10.1073/pnas.1605083113",
    ),
    SelectorInfo(
        "MultiplexHDA",
        "node_selectors.multiplex_hda",
        "mutual_connectivity",
        "https://doi.org/10.1038/s41467-017-01442-2",
        adaptive=True,
    ),
    SelectorInfo(
        "MultiscaleEntanglementCentrality",
        "node_selectors.entanglement",
        "information_flow",
        "https://doi.org/10.1103/PhysRevResearch.5.013084",
    ),
    SelectorInfo(
        "NIRM",
        "node_selectors.nirm",
        "connectivity",
        "https://doi.org/10.1145/3511808.3557290",
        supports_checkpoint=True,
        dependencies=("ml",),
    ),
    SelectorInfo(
        "NaiveEdgeCut",
        "edge_selectors.naive",
        "protected_path",
        "https://doi.org/10.1145/3622941",
        element="edge",
        weighted=True,
        adaptive=True,
        aliases=("NaiveEdgeCutSelector",),
    ),
    SelectorInfo(
        "NetShield",
        "node_selectors.netshield",
        "spectral_radius",
        "https://doi.org/10.1109/ICDM.2010.54",
    ),
    SelectorInfo(
        "PathAttackGreedy",
        "edge_selectors.pathattack",
        "protected_path",
        "https://doi.org/10.1145/3622941",
        element="edge",
        weighted=True,
        aliases=("PathAttackGreedySelector",),
    ),
    SelectorInfo(
        "PathAttackLP",
        "edge_selectors.pathattack",
        "protected_path",
        "https://doi.org/10.1145/3622941",
        element="edge",
        weighted=True,
        aliases=("PathAttackLPSelector",),
    ),
    SelectorInfo(
        "RegionCentralityRSD",
        "spatial.region_centrality",
        "connectivity",
        "https://doi.org/10.1063/5.0046731",
        adaptive=True,
    ),
    SelectorInfo(
        "RegionCentralityRSE",
        "spatial.region_centrality",
        "connectivity",
        "https://doi.org/10.1063/5.0046731",
        adaptive=True,
    ),
    SelectorInfo(
        "SHEAR",
        "edge_selectors.shear",
        "pair_connectivity",
        "https://doi.org/10.1016/j.knosys.2023.110562",
        element="edge",
        adaptive=True,
        supports_checkpoint=True,
        dependencies=("ml",),
        aliases=("SHEARSelector",),
    ),
    SelectorInfo(
        "SPR",
        "node_selectors.spr",
        "connectivity",
        "https://doi.org/10.1038/s42005-026-02601-y",
        requires_training=True,
        dependencies=("ml",),
    ),
    SelectorInfo(
        "ShapleyCoreCut",
        "edge_selectors.shapley_core_cut",
        "k_core",
        "https://doi.org/10.65109/cryt3038",
        element="edge",
    ),
    SelectorInfo(
        "StrongPairGreedy",
        "directed.strong_pair_greedy",
        "strong_pairs",
        "https://doi.org/10.1145/3228332",
        directed=True,
        adaptive=True,
    ),
    SelectorInfo(
        "TAD",
        "directed.tad",
        "strong_connectivity",
        "https://doi.org/10.1038/s41467-026-74467-1",
        directed=True,
    ),
    SelectorInfo(
        "TileDamage",
        "edge_selectors.tile_damage",
        "tile_damage",
        "https://doi.org/10.1038/s42005-025-02228-5",
        element="edge",
        adaptive=True,
    ),
    SelectorInfo(
        "WeakNeighbor",
        "node_selectors.weak_neighbor",
        "k_core",
        "https://doi.org/10.1103/physreve.99.022310",
        adaptive=True,
    ),
)

_entries = {entry.name: entry for entry in _CATALOG}
_aliases = {alias: entry.name for entry in _CATALOG for alias in entry.aliases}
_custom: dict[str, type[ElementSelector]] = {}


def list(
    *,
    element: Literal["node", "edge"] | None = None,
    directed: bool | None = None,
    requires_training: bool | None = None,
    supports_checkpoint: bool | None = None,
    adaptive: bool | None = None,
    weighted: bool | None = None,
    objective: str | None = None,
    builtins_only: bool = False,
) -> builtins.list[str]:
    """Return canonical names sorted alphabetically, without loading implementations."""
    if element not in (None, "node", "edge"):
        raise ValueError("element must be 'node' or 'edge'")
    entries = _CATALOG if builtins_only else _entries.values()
    return sorted(
        info.name
        for info in entries
        if (element is None or info.element == element)
        and (directed is None or info.directed == directed)
        and (requires_training is None or info.requires_training == requires_training)
        and (
            supports_checkpoint is None
            or info.supports_checkpoint == supports_checkpoint
        )
        and (adaptive is None or info.adaptive == adaptive)
        and (weighted is None or info.weighted == weighted)
        and (objective is None or info.objective == objective)
    )


def describe(name: str) -> SelectorInfo:
    """Look up a canonical name or a legacy result identifier."""
    try:
        return _entries[_aliases.get(name, name)]
    except KeyError:
        raise KeyError(f"Unknown selector {name!r}. See registry.list()") from None


def resolve(name: str) -> type[ElementSelector]:
    """Import a selector class without constructing it."""
    info = describe(name)
    if info.name in _custom:
        return _custom[info.name]
    try:
        module = import_module(f".{info.module}", __package__)
    except ModuleNotFoundError as exc:
        if exc.name not in {"torch", "torch_geometric", "sklearn"}:
            raise
        raise ImportError(
            f"{info.name} requires the ML dependencies. "
            'Install with pip install "network-dismantling[ml]".'
        ) from exc
    return cast(
        type[ElementSelector], getattr(module, info.implementation or info.name)
    )


def create(name: str, *args: Any, **kwargs: Any) -> ElementSelector:
    """Instantiate a selector. Its normal training and checkpoint rules apply."""
    return resolve(name)(*args, **kwargs)


def register(
    cls: type[ElementSelector],
    *,
    objective: str,
    directed: bool = False,
    weighted: bool = False,
    adaptive: bool = False,
    requires_training: bool = False,
    supports_checkpoint: bool = False,
    paper: str | None = None,
) -> None:
    """Register a concrete node or edge selector in this Python process."""
    if (
        not inspect.isclass(cls)
        or not issubclass(cls, ElementSelector)
        or inspect.isabstract(cls)
        or cls.element_kind not in ("node", "edge")
    ):
        raise TypeError("Expected a concrete node or edge selector class")
    name = cls.__name__
    if name in _entries or name in _aliases:
        raise ValueError(f"Selector name {name!r} is already in use")
    _entries[name] = SelectorInfo(
        name,
        cls.__module__,
        objective,
        paper,
        element=cls.element_kind,
        directed=directed,
        weighted=weighted,
        adaptive=adaptive,
        requires_training=requires_training,
        supports_checkpoint=supports_checkpoint,
    )
    _custom[name] = cls


def unregister(name: str) -> None:
    """Remove a custom registration. Built-in names cannot be removed."""
    if name not in _custom:
        raise KeyError(f"No custom selector named {name!r}")
    del _custom[name]
    del _entries[name]


def _export(package: str, name: str) -> type[ElementSelector]:
    """Resolve public imports only in the package that defines the selector."""
    info = _entries.get(_aliases.get(name, name))
    if (
        info is None
        or info.name in _custom
        or not info.module.startswith(package + ".")
    ):
        raise AttributeError(f"module {package!r} has no attribute {name!r}")
    return resolve(name)


def _names(package: str) -> builtins.list[str]:
    """Keep wildcard imports usable when the optional ML stack is absent."""
    ml = all(
        find_spec(name) is not None for name in ("torch", "torch_geometric", "sklearn")
    )
    return [
        info.name
        for info in _CATALOG
        if info.module.startswith(package + ".")
        and (ml or "ml" not in info.dependencies)
    ]
