# PDC-A4-F23-0643 — Parallel Performance Analyzer

**Roll No:** F23-0643  
**Course:** Parallel & Distributed Computing — Assignment 4 (Programming Using the Message-Passing Paradigm, Ch. 6)

This repository has two parts:

| Part | Folder | What |
|---|---|---|
| Q1 & Q2 | [`mpi/`](mpi/) | Six MPI C programs: point-to-point chain, ring (blocking + non-blocking), all-to-all exchange, Scatter/Reduce sum, Bcast/Gather prime counter, Scatter/Gather mat-vec. See [`mpi/README.md`](mpi/README.md). |
| Q3 | [`src/`](src/), [`results/`](results/), [`figures/`](figures/) | A serial vs. parallel benchmark, metrics engine and automatic plots. |

## Q3: chosen workload, Option 3 (Monte-Carlo estimation of π)

We draw `n` random points in the unit square and count how many fall inside the quarter circle `x² + y² ≤ 1`. Then π ≈ 4·hits/n.

- **Serial (T_S):** [`src/workload.py`](src/workload.py) runs one process with NumPy's vectorised PCG64 generator. It works in 1M-sample `float32` blocks, so memory use stays constant even for n = 10⁸.
- **Parallel (T_P):** the same kernel runs on a `multiprocessing.Pool` of `p` worker processes. The `n` samples are split into `8·p` tasks, and dynamic scheduling (`imap_unordered`) hands them to idle workers. Each task gets its own random stream from `SeedSequence.spawn`, so no two streams overlap.
- **Measurements:** p ∈ {1, 2, 4, 8} and n ∈ {10⁶, 10⁷, 10⁸}, 5 runs each. The median is used. Raw data is in [`results/raw_timings.csv`](results/raw_timings.csv) and the computed metrics in [`results/metrics.csv`](results/metrics.csv).

## Machine specs

| | |
|---|---|
| CPU | Apple M1 (ARM64), 8 cores = **4 performance + 4 efficiency**, 8 hardware threads (no SMT) |
| RAM | 8 GB unified memory |
| OS | macOS 26.2 (Darwin 25.2.0) |
| Software | Python 3.11.7, NumPy 1.26.4, pandas 2.1.4, matplotlib 3.8.0; Open MPI (Homebrew) for Q1/Q2 |

## How to run

```bash
pip install -r requirements.txt
python src/main.py            # benchmark -> metrics -> plots (about 1 minute)
```

Other modes:

- `python src/main.py --quick` runs a small smoke test.
- `python src/main.py --skip-bench` recomputes only the metrics and plots from the existing CSV.
- `python src/metrics.py` and `python src/plot.py` also run on their own.

## Results

Terminal output of `python src/metrics.py` (median of 5 runs):

```
Performance metrics (median of runs)
----------------------------------------------------------------------------------
           n   p   T_S (s)   T_P (s)  Speedup  Effic.  Cost (s)   T_o (s)  f (K-F)
----------------------------------------------------------------------------------
   1,000,000   1    0.0079    0.0074    1.063   1.063    0.0074   -0.0005        -
   1,000,000   2    0.0079    0.0045    1.739   0.869    0.0091    0.0012   0.1502
   1,000,000   4    0.0079    0.0040    1.990   0.497    0.0159    0.0080   0.3367
   1,000,000   8    0.0079    0.0098    0.806   0.101    0.0783    0.0704   1.2743
----------------------------------------------------------------------------------
  10,000,000   1    0.0713    0.0714    0.998   0.998    0.0714    0.0001        -
  10,000,000   2    0.0713    0.0405    1.759   0.879    0.0810    0.0098   0.1371
  10,000,000   4    0.0713    0.0236    3.025   0.756    0.0942    0.0230   0.1074
  10,000,000   8    0.0713    0.0241    2.955   0.369    0.1929    0.1216   0.2439
----------------------------------------------------------------------------------
 100,000,000   1    0.7219    0.7065    1.022   1.022    0.7065   -0.0154        -
 100,000,000   2    0.7219    0.3718    1.941   0.971    0.7437    0.0218   0.0302
 100,000,000   4    0.7219    0.2320    3.112   0.778    0.9279    0.2061   0.0952
 100,000,000   8    0.7219    0.2045    3.530   0.441    1.6360    0.9141   0.1809
----------------------------------------------------------------------------------

Bonus - isoefficiency estimate (problem size needed for E >= 0.6)
  model: T_o(n,p) = alpha_p + beta_p*n,  T_S = c*n
  p = 2: alpha = 0.0043s, beta = 1.781e-10s/sample -> n >= 934,477
  p = 4: alpha = 0.0045s, beta = 2.015e-09s/sample -> n >= 1,595,758   (x1.71 vs p/2)
  p = 8: alpha = 0.0492s, beta = 8.637e-09s/sample -> unreachable (per-sample overhead too high for this p)
```

Starting a worker pool takes about 0.94 s for p ≤ 4 and 1.36 s for p = 8 (see [`results/pool_startup.csv`](results/pool_startup.csv)). This is a one-time cost, so it is **excluded** from T_P.

## Figures

![Dashboard](figures/dashboard.png)

| | |
|---|---|
| ![Execution time](figures/exec_time_vs_p.png) | ![Speedup](figures/speedup_vs_p.png) |
| ![Efficiency](figures/efficiency_vs_p.png) | ![Overhead](figures/overhead_vs_p.png) |

## Analysis

Monte-Carlo π is close to *embarrassingly parallel*: the tasks share no data. The only communication is sending each task's sample count and seed to a worker and returning a single integer. In principle, then, the speedup should be nearly linear. The measurements show three regimes.

**Small problems are overhead-bound.** For n = 10⁶ the serial run takes only 8 ms, which is about the same as the fixed per-call **overhead** of the parallel version. That overhead comes from three sources: pickling 8·p task descriptors, inter-process communication through the pool's pipes, and waking the worker processes. As p grows, this fixed cost stays the same or rises while the useful work per worker shrinks. At p = 8 the run is actually *slower* than serial (S = 0.81, E = 0.10). The total overhead T_o = p·T_P − T_S grows almost linearly with p. This is the classic sign that **process management and communication**, not computation, are the bottleneck.

**Larger problems scale better.** With n = 10⁸, efficiency stays at 0.97 for p = 2 and 0.78 for p = 4. The Karp-Flatt **experimentally determined serial fraction** is only f ≈ 0.03–0.10, so more than 90% of the program behaves as parallel work. Efficiency rises with n at every p, which means the system is **scalable** in the isoefficiency sense. The bonus model puts the required n at about 0.93 M for p = 2 and about 1.6 M for p = 4. The problem size has to grow faster than p to hold E ≥ 0.6.

**The hardware sets the scalability limit at p = 8.** Speedup at n = 10⁸ rises only from 3.1 to 3.5 between p = 4 and p = 8, so efficiency drops to 0.44. The M1 has only four performance cores; the other four efficiency cores run this kernel at roughly a third of the speed. So the 8 "processors" are not identical, and the ideal S = 8 line is unreachable. The real ceiling is roughly 4 + 4·⅓ ≈ 5.3. Splitting the work into many small tasks (8 per worker) with dynamic scheduling was essential. With exactly one task per worker, the slowest efficiency core decided the finish time, and p = 8 was barely faster than p = 4 (≈0.35 s vs 0.20 s for n = 10⁸ in our tests). At p = 8, some of the overhead also comes from the main process and OS daemons competing for cores, and from the higher memory-bandwidth demand of eight NumPy streams.

**What the speedup curve shows.** Up to p = 4 the curve for large n follows the ideal line closely. This confirms a very large **parallel fraction**. The bend after p = 4 is caused by heterogeneous cores and fixed per-call overhead, not by an inherently serial part of the algorithm. Amdahl's law with f ≈ 0.03 would still allow S ≈ 6.6 at p = 8. A homogeneous machine, or a larger n per task, should get much closer to linear speedup.

One more detail: at p = 1 the efficiency is slightly above 1 (S ≈ 1.02–1.06). The serial and parallel versions run the same kernel, so this is measurement noise and OS core placement (the worker landing on a performance core). It is not real super-linear speedup.

## Repository layout

```
├── mpi/              Q1 & Q2 MPI C programs, Makefile, run script, outputs/
├── src/
│   ├── main.py       runs everything end-to-end
│   ├── workload.py   serial + parallel Monte-Carlo π kernels
│   ├── metrics.py    speedup, efficiency, cost, overhead, Karp-Flatt, isoefficiency
│   └── plot.py       figures i–v
├── results/          raw_timings.csv, metrics.csv, pool_startup.csv
├── figures/          generated plots
├── requirements.txt
└── .gitignore
```
