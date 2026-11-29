"""End-to-end driver: timings -> metrics -> plots.

    python src/main.py            # full run: n = 1e6, 1e7, 1e8; p = 1, 2, 4, 8; 5 runs
    python src/main.py --quick    # smoke test with small n and 2 runs

Writes:
    results/raw_timings.csv    workload, n, p, run, time_sec
    results/pool_startup.csv   one-off cost of starting each worker pool
    results/metrics.csv        (via metrics.py)
    figures/*.png              (via plot.py)
"""
from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import metrics  # noqa: E402
import plot  # noqa: E402
import workload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
WORKLOAD = "monte_carlo_pi"


def time_call(fn, *args) -> tuple[float, float]:
    t0 = time.perf_counter()
    value = fn(*args)
    return time.perf_counter() - t0, value


def run_benchmarks(sizes, procs, runs) -> list[dict]:
    rows: list[dict] = []
    startup_rows: list[dict] = []

    # Serial baseline T_S (stored as p = 0 rows tagged "<workload>_serial").
    print(f"[serial] sizes={sizes} runs={runs}")
    for n in sizes:
        for r in range(1, runs + 1):
            t, est = time_call(workload.pi_serial, n)
            rows.append(dict(workload=f"{WORKLOAD}_serial", n=n, p=1, run=r,
                             time_sec=t))
            print(f"  serial n={n:>11,} run={r} t={t:8.4f}s  pi~{est:.6f} "
                  f"(err {abs(est - math.pi):.2e})")

    # Parallel T_P: one persistent pool per p. Pool start-up is measured
    # separately and NOT included in T_P (it is a one-time cost that would be
    # amortised over many calls in a real program).
    ctx = mp.get_context("spawn")
    for p in procs:
        t0 = time.perf_counter()
        pool = ctx.Pool(processes=p)
        pool.map(workload.warmup, range(p), chunksize=1)
        startup = time.perf_counter() - t0
        startup_rows.append(dict(p=p, startup_sec=startup))
        print(f"[parallel] p={p}  pool start-up {startup:.3f}s (excluded from T_P)")
        try:
            for n in sizes:
                for r in range(1, runs + 1):
                    t, est = time_call(workload.pi_parallel, pool, n, p)
                    rows.append(dict(workload=f"{WORKLOAD}_parallel", n=n, p=p,
                                     run=r, time_sec=t))
                    print(f"  p={p} n={n:>11,} run={r} t={t:8.4f}s  pi~{est:.6f}")
        finally:
            pool.close()
            pool.join()

    with open(RESULTS / "pool_startup.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["p", "startup_sec"])
        w.writeheader()
        w.writerows(startup_rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small smoke-test run")
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--skip-bench", action="store_true",
                    help="reuse existing raw_timings.csv; only redo metrics + plots")
    args = ap.parse_args()

    sizes = [10**5, 10**6] if args.quick else [10**6, 10**7, 10**8]
    procs = [1, 2, 4, 8]
    runs = args.runs or (2 if args.quick else 5)

    RESULTS.mkdir(exist_ok=True)
    print(f"Python {platform.python_version()} on {platform.platform()}, "
          f"{os.cpu_count()} logical CPUs")

    if not args.skip_bench:
        rows = run_benchmarks(sizes, procs, runs)
        with open(RESULTS / "raw_timings.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["workload", "n", "p", "run", "time_sec"])
            w.writeheader()
            for row in rows:
                w.writerow({**row, "time_sec": f"{row['time_sec']:.6f}"})
        print(f"\nSaved {len(rows)} rows -> results/raw_timings.csv")

    metrics.main()
    plot.main()


if __name__ == "__main__":
    main()
