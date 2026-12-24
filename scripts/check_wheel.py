"""Run with python -I after installing the release wheel in a clean environment."""

from importlib.metadata import distribution
from pathlib import Path

import networkx as nx

import network_dismantling as nd
from network_dismantling.edge_selectors import SHEAR, SHEARSelector
from network_dismantling.node_selectors import MIND, Degree
from network_dismantling.operators import NodeRemovalOperator


def main() -> None:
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
    dismantler = nd.NetworkDismantler(Degree(), NodeRemovalOperator())
    residual, removed = dismantler.dismantle(graph, budget=1)
    assert removed == [0] and residual.number_of_edges() == 0
    assert len(MIND().select(graph, 1)) == 1
    assert SHEAR is SHEARSelector
    for seed in range(3):
        for checkpoint in ("best", "latest"):
            SHEAR.from_pretrained(seed, checkpoint=checkpoint)
    print(f"Verified network-dismantling {package.version} and its bundled models")


if __name__ == "__main__":
    main()
