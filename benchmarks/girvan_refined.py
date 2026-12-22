"""Refine each frozen Girvan-Newman partition without using the planted labels."""

from pathlib import Path
import sys
from .girvan import GirvanNewman, correct, graph
from .check import read


def refine(z, seed, labels):
    g = graph(z, seed)
    parts = [{v for v in g if labels[v] == str(i)} for i in range(4)]
    final = GirvanNewman.refine_partition(g, parts)
    membership = {v: str(i) for i, c in enumerate(final) for v in c}
    return "".join(membership[v] for v in range(len(g)))


if __name__ == "__main__":
    rows = read(Path(sys.argv[1]) / "girvan.csv", ["zout", "seed"])
    print("zout,seed,correct,labels")
    for (z, seed), row in rows.items():
        labels = refine(float(z), int(seed), row["labels"])
        print(z, seed, correct(labels), labels, sep=",", flush=True)
