"""Cohen et al., Fig. 1 simulation size with a finite random degree sample."""

from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from scipy.sparse import csr_array
from .acquaintance import AcquaintanceImmunization, TARGETS, SEEDS

N = 1_000_000


def sample(n, exponent, rng, truncated=False):
    # Retain rounding and m=1, without truncating the tail at sqrt(n).
    degrees = 1 + rng.pareto(exponent - 1, n)
    if truncated:
        # Invert the conditional CDF on [1, sqrt(n)] using the same uniforms.
        tail = n ** ((1 - exponent) / 2)
        degrees = (tail + (1 - tail) * degrees ** (1 - exponent)) ** (
            1 / (1 - exponent)
        )
    counts = np.rint(degrees).clip(1, n - 1).astype(np.int64)
    counts[0] += counts.sum() % 2
    ends = np.repeat(np.arange(n, dtype=np.int32), counts)
    rng.shuffle(ends)
    u, v = ends.reshape(2, -1)
    a = csr_array((np.ones(len(u), dtype=np.int32), (u, v)), shape=(n, n))
    a = a + a.T
    a.setdiag(0)
    a.eliminate_zeros()
    a.data.fill(1)
    a.sort_indices()
    return a


def peak(a, order):
    """Activate vertices in reverse order and merge their active neighbors."""
    n = a.shape[0]
    parent = [None] * n
    largest = total = best = at = 0
    indices = a.indices.tolist()
    bounds = a.indptr.tolist()
    for count, v in enumerate(order[::-1].tolist(), 1):
        root = v
        parent[v] = -1
        total += 1
        for w in indices[bounds[v] : bounds[v + 1]]:
            if parent[w] is None:
                continue
            while parent[w] >= 0:
                w = parent[w]
            if root == w:
                continue
            if parent[root] > parent[w]:
                root, w = w, root
            total += 2 * parent[root] * parent[w]
            parent[root] += parent[w]
            parent[w] = root
        largest = max(largest, -parent[root])
        score = (total - largest * largest) / count
        if score > best:
            best = score
            at = n - count
    return at


def run(case):
    exponent, seed, n, truncated = case
    rng = np.random.default_rng(seed)
    a = sample(n, exponent, rng, truncated)
    order = AcquaintanceImmunization(seed).select_sparse(a, n)
    degree = np.diff(a.indptr)
    order = np.concatenate([order, np.flatnonzero(degree == 0)])
    return (
        exponent,
        seed,
        n,
        int(truncated),
        a.nnz // 2,
        degree.max(),
        peak(a, order),
        peak(a, rng.permutation(n)),
    )


if __name__ == "__main__":
    print("exponent,seed,n,truncated,edges,max_degree,removed,random", flush=True)
    with ProcessPoolExecutor(
        max_workers=int(sys.argv[1]) if sys.argv[1:] else 2
    ) as pool:
        for row in pool.map(
            run,
            (
                (e, s, n, t)
                for n in (50000, N)
                for t in (True, False)
                for e in TARGETS
                for s in SEEDS
            ),
        ):
            print(*row, sep=",", flush=True)


def comparisons(root, read, expect):
    from statistics import mean

    rows = read(root / "acquaintance_full.csv", ["exponent", "seed", "n", "truncated"])
    expect(
        rows,
        (
            (str(e), str(s), str(n), t)
            for n in (50000, N)
            for t in ("0", "1")
            for e in TARGETS
            for s in SEEDS
        ),
    )
    for (_, _, n, t), row in rows.items():
        size = int(n)
        maximum = int(row["max_degree"])
        if not (
            0 < int(row["removed"]) < int(row["random"]) < size
            and 1 <= maximum < size
            and maximum <= int(row["edges"]) <= size * maximum // 2
            and (t == "0" or maximum <= round(size**0.5) + 1)
        ):
            raise ValueError("Invalid acquaintance simulation")
    for exponent in TARGETS:
        values = [
            int(rows[str(exponent), str(s), str(N), "0"]["removed"]) for s in SEEDS
        ]
        yield f"scale-free-{exponent}", "AcquaintanceImmunization-fraction", "1M vertices without sqrt(N) cutoff", mean(
            values
        ) / N
