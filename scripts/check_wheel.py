"""Run with python -I after installing the release wheel in a clean environment."""

import argparse
import sys
from importlib.metadata import distribution
from pathlib import Path

import networkx as nx

import network_dismantling as nd
from network_dismantling.experiments import compare
from network_dismantling.node_selectors import Degree


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-only", action="store_true")
    args = parser.parse_args()
    package = distribution("network-dismantling")
    installed = package.locate_file("network_dismantling/__init__.py")
    assert Path(nd.__file__).samefile(installed), "Imported the source checkout"
    assert package.version == nd.__version__
    assert package.metadata["License-Expression"] == "MIT"
    assert "LICENSE" in package.metadata.get_all("License-File", [])
    assert any(
        str(path).endswith(".dist-info/licenses/LICENSE") and path.locate().is_file()
        for path in package.files
    )
    assert package.locate_file(
        "network_dismantling/node_selectors/weights/MIND-LICENSE.md"
    ).is_file()

    graph = nx.star_graph(4)
    dismantler = nd.NetworkDismantler(Degree())
    residual, removed = dismantler.dismantle(graph, budget=1)
    assert removed == [0] and residual.number_of_edges() == 0
    assert package.locate_file("network_dismantling/py.typed").is_file()
    for group in ("node_selectors", "edge_selectors", "directed", "spatial"):
        assert package.locate_file(
            f"network_dismantling/{group}/__init__.pyi"
        ).is_file()
    edge_model = nd.NetworkDismantler(nd.registry.create("GirvanNewman"))
    run = edge_model.run(nx.path_graph(4), budget=1, record_curve=True)
    assert run.metrics == {"lcc": 2} and run.curve.sizes == (4, 2)
    report = compare(
        {"star": graph},
        {"degree": lambda seed: nd.NetworkDismantler(Degree())},
        budgets=[1],
        metrics=["connected_pairs"],
        curve_metrics=["components"],
        target_fraction=0.2,
    )
    assert report.records()[0]["target_count"] == 1
    assert report.records()[0]["metric.connected_pairs"] == 0
    assert report.curve_records()[-1]["metric.components"] == 4
    names = nd.registry.list()
    assert not {"torch", "torch_geometric", "sklearn"}.intersection(sys.modules)
    if args.core_only:
        for name in names:
            info = nd.registry.describe(name)
            if "ml" in info.dependencies:
                try:
                    nd.registry.resolve(name)
                except ImportError as exc:
                    assert "network-dismantling[ml]" in str(exc)
                else:
                    raise AssertionError(f"{name} unexpectedly loaded without ML")
            else:
                nd.registry.resolve(name)
        print(
            f"Verified core imports and optional dependency errors for {len(names)} selectors"
        )
        return

    from network_dismantling.edge_selectors import SHEAR, SHEARSelector
    from network_dismantling.node_selectors import MIND

    assert len(MIND().select(graph, 1)) == 1
    assert SHEAR is SHEARSelector
    for seed in range(3):
        for checkpoint in ("best", "latest"):
            SHEAR.from_pretrained(seed, checkpoint=checkpoint)
    print(f"Verified network-dismantling {package.version} and its bundled models")


if __name__ == "__main__":
    main()
