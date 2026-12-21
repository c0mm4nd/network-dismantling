"""Compare TAD against the authors' published GSCC trajectories."""

import argparse
import csv
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor

import networkx as nx
from network_dismantling.directed import TAD

REVISION = "b1e2ebb49012d2bfed45912801df9914a9b22499"
BASE = f"https://raw.githubusercontent.com/GavinHust/TAD/{REVISION}/Data/"
NETWORKS = {
    "FoodWebs_little_rock": 92,
    "FoodWebs_Weddel_sea": 483,
    "subelj_cora.e": 23166,
    "p2p-Gnutella08": 6301,
    "Wiki-Vote": 7115,
    "p2p-Gnutella06": 8717,
    "FoodWebs_reef": 50,
    "out.moreno_blogs_blogs": 1224,
    "Neural_net_celegans_neural": 297,
    "net_green_eggs": 50,
    "Social-leader2Inter": 32,
    "Neural_rhesus_brain_1": 242,
    "Trade_net_trade_basic": 24,
    "Trade_net_trade_food": 24,
}
BUDGETS = (5, 10, 18, 25)


# GSCC vertex counts from the pinned authors' _back column at BUDGETS.
REFERENCE_COUNTS = {
    "FoodWebs_little_rock": (3, 3, 1, 1),
    "FoodWebs_Weddel_sea": (59, 10, 1, 1),
    "subelj_cora.e": (5, 3, 3, 2),
    "p2p-Gnutella08": (692, 7, 1, 1),
    "Wiki-Vote": (775, 24, 1, 1),
    "p2p-Gnutella06": (1925, 33, 1, 1),
    "FoodWebs_reef": (23, 7, 4, 2),
    "out.moreno_blogs_blogs": (629, 513, 127, 5),
    "Neural_net_celegans_neural": (187, 159, 64, 8),
    "net_green_eggs": (7, 2, 1, 1),
    "Social-leader2Inter": (10, 8, 2, 2),
    "Neural_rhesus_brain_1": (213, 195, 153, 128),
    "Trade_net_trade_basic": (20, 18, 15, 13),
    "Trade_net_trade_food": (23, 21, 18, 15),
}


def fetch(name, root):
    for relative, extension in [
        (f"Real/{name}", ".graphml"),
        (f"DNdata/CSV/Real/{name}.csv", ".csv"),
    ]:
        path = root / (name + extension)
        if not path.exists():
            with urlopen(BASE + relative, timeout=60) as response:
                content = response.read()
            path.write_bytes(content)


def measure(name, root):
    g = nx.read_graphml(root / (name + ".graphml"))
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    n = len(g)
    with (root / (name + ".csv")).open() as stream:
        expected = [float(row["_back"]) for row in csv.DictReader(stream)]
    assert n == NETWORKS[name] and g.is_directed() and len(expected) == n

    def gscc():
        return max(map(len, nx.strongly_connected_components(g)), default=0) / n

    assert abs(gscc() - expected[0]) < 1e-6
    order = TAD(reference_solver=True).select(g, n)
    previous = 0
    for fraction, target in zip(BUDGETS, REFERENCE_COUNTS[name], strict=True):
        count = round(fraction * n / 100)
        if abs(expected[count] * n - target) > 1e-6:
            raise ValueError(f"Unexpected reference trajectory for {name}")
        g.remove_nodes_from(order[previous:count])
        previous = count
        yield fraction, count, gscc(), expected[count]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    root = parser.parse_args().cache / REVISION
    root.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda name: fetch(name, root), NETWORKS))
    print("graph,budget_percent,removed,gscc,reference", flush=True)
    for name in NETWORKS:
        for point in measure(name, root):
            print(name, *point, sep=",", flush=True)
