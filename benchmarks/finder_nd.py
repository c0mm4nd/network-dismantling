"""Replay Fan et al.'s 78,000-step checkpoint with the testReal.py settings."""

import base64
import json
import sys
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from network_dismantling.node_selectors import FINDER
from network_dismantling.node_selectors.finder_nd import DIGEST, FILENAME
from .baselines import order_auc
from .finder import TARGETS
from .review import graph

BLOB = "29292d1b6670550418d5589e81ceccfa86d9fe98"


def checkpoint(cache):
    path = cache / FILENAME
    if not path.exists():
        url = f"https://api.github.com/repos/fanchangjun/FINDER/git/blobs/{BLOB}"
        with urlopen(url, timeout=60) as response:
            data = base64.b64decode(json.load(response)["content"])
        if sha256(data).hexdigest() != DIGEST:
            raise ValueError("FINDER_ND checksum mismatch")
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path


def scores(root, read, expect):
    rows = read(root / "finder_nd.csv", ["graph"])
    expect(rows, ((name,) for name in TARGETS))
    for (name,), row in rows.items():
        g = graph(name)
        order = row["cuts"].split()
        if row["sha256"] != DIGEST or len(order) != len(g) or set(order) != set(g):
            raise ValueError("Invalid FINDER_ND trace")
        yield name, order_auc(g, order)


if __name__ == "__main__":
    model = FINDER(checkpoint=checkpoint(Path(sys.argv[1])))
    print("graph,sha256,cuts")
    for name in TARGETS:
        g = graph(name)
        print(name, DIGEST, " ".join(model.select(g, len(g))), sep=",")
