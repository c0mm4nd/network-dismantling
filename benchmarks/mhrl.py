"""Sensitivity to search budget and random seed for Wu et al., Algorithm 2."""

from pathlib import Path
import sys
from .schneider import MHRL, graphs, robustness

RUNS = {4000: 30, 8000: 3}


if __name__ == "__main__":
    print("graph,iterations,seed,robustness")
    for name, g in graphs(Path(sys.argv[1])):
        for iterations, count in RUNS.items():
            for seed in range(count):
                model = MHRL(max_iterations=iterations, random_state=seed)
                score = robustness(g, model.select(g, len(g)))
                print(name, iterations, seed, score, sep=",", flush=True)
