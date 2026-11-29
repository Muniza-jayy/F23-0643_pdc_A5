"""Monte-Carlo estimation of pi (Option 3) - serial and parallel kernels.

Throw n random points into the unit square; the fraction that lands inside the
quarter circle x^2 + y^2 <= 1 approaches pi/4.

Serial (T_S): a single process using NumPy's vectorised PCG64 generator in
fixed-size blocks (so memory stays constant even for n = 1e8). Vectorised
NumPy avoids the per-sample interpreter cost of a pure-Python loop, and float32
halves memory traffic with no meaningful effect on the estimate at these sizes.

Parallel (T_P): the same kernel, with the n samples split into
TASKS_PER_WORKER * p near-equal tasks executed by a multiprocessing.Pool of p
worker processes with dynamic scheduling (imap_unordered). Over-decomposing the
work matters on Apple Silicon: the M1 has 4 performance + 4 efficiency cores,
so with exactly one task per worker the slowest (efficiency) core dictates the
finish time. With many small tasks, fast cores simply take more of them.
Every task gets an independent random stream from SeedSequence.spawn, so the
streams never overlap and the result is reproducible.
"""
from __future__ import annotations

import numpy as np

BLOCK = 1 << 20  # 1,048,576 samples per vectorised block (~8 MB of float32)
TASKS_PER_WORKER = 8  # over-decomposition factor for load balancing


def count_hits(n: int, seed) -> int:
    """Count how many of n random points fall inside the unit quarter circle."""
    rng = np.random.Generator(np.random.PCG64(seed))
    hits = 0
    remaining = n
    while remaining > 0:
        m = BLOCK if remaining > BLOCK else remaining
        x = rng.random(m, dtype=np.float32)
        y = rng.random(m, dtype=np.float32)
        hits += int(np.count_nonzero(x * x + y * y <= 1.0))
        remaining -= m
    return hits


def pi_serial(n: int, seed: int = 12345) -> float:
    """Serial baseline: one process, one stream."""
    return 4.0 * count_hits(n, seed) / n


def _worker(args):
    n_i, seed_seq = args
    return count_hits(n_i, seed_seq)


def split(n: int, p: int) -> list[int]:
    """Split n into p shares whose sizes differ by at most 1."""
    base, extra = divmod(n, p)
    return [base + (1 if i < extra else 0) for i in range(p)]


def pi_parallel(pool, n: int, p: int, seed: int = 12345) -> float:
    """Parallel version on an existing pool of p worker processes."""
    tasks = p * TASKS_PER_WORKER
    seeds = np.random.SeedSequence(seed).spawn(tasks)
    hits = pool.imap_unordered(_worker, zip(split(n, tasks), seeds), chunksize=1)
    return 4.0 * sum(hits) / n


def warmup(_=None) -> int:
    """Tiny task used to make sure every worker has imported NumPy."""
    return count_hits(1000, 0)
