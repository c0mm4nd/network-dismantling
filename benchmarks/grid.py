"""Run the full published GDM model grid. Keep all scores, including the fixed model."""

from pathlib import Path
import sys
from urllib.request import urlopen
import hashlib
import torch
from network_dismantling.node_selectors import GDM
from network_dismantling.node_selectors.grassia import GrassiaGAT, WEIGHTS
from .baselines import TARGETS, order_auc
from .review import graph


def manifest():
    lines = Path(__file__).with_name("weights.sha256").read_text().splitlines()
    keys = dict(line.split() for line in lines)
    if len(keys) != 70 or len(set(keys.values())) != 70:
        raise ValueError("Incomplete GDM grid")
    return keys


def load_models(cache, *, release_flow=False):
    cache.mkdir(exist_ok=True, parents=True)
    for digest, name in manifest().items():
        path = cache / name
        if not path.exists():
            with urlopen(
                WEIGHTS.rsplit("/", 1)[0] + "/" + name, timeout=90
            ) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("GDM checkpoint checksum mismatch")
            path.write_bytes(data)
        yield digest, GrassiaGAT.load(path, digest=digest, release_flow=release_flow)


if __name__ == "__main__":
    torch.set_num_threads(1)
    models = list(
        load_models(
            Path(sys.argv[1]) / "grid", release_flow="--release-flow" in sys.argv
        )
    )
    print("graph,sha256,auc")
    for name in TARGETS:
        g = graph(name)
        for digest, model in models:
            order = GDM._lcc_order(g, model.scores(g), len(g), stop_below=len(g) * 0.1)
            print(name, digest, order_auc(g, order), sep=",", flush=True)
