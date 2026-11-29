"""Metrics engine: results/raw_timings.csv -> results/metrics.csv + terminal table.

For every (n, p): T_S = median serial time for n, T_P = median parallel time.
    Speedup          S   = T_S / T_P
    Efficiency       E   = S / p
    Cost             C   = p * T_P
    Total overhead   T_o = p * T_P - T_S
    Serial fraction  f   = (1/S - 1/p) / (1 - 1/p)    (Karp-Flatt; undefined at p = 1)

Bonus: isoefficiency estimate - the n needed to keep E >= 0.6 as p doubles.

    python src/metrics.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw_timings.csv"
OUT = ROOT / "results" / "metrics.csv"
TARGET_E = 0.6


# ---- the five metric functions -------------------------------------------
def speedup(t_s: float, t_p: float) -> float:
    return t_s / t_p


def efficiency(s: float, p: int) -> float:
    return s / p


def cost(p: int, t_p: float) -> float:
    return p * t_p


def total_overhead(p: int, t_p: float, t_s: float) -> float:
    return p * t_p - t_s


def serial_fraction(s: float, p: int) -> float:
    """Experimentally determined serial fraction (Karp-Flatt). NaN for p = 1."""
    if p == 1:
        return float("nan")
    return (1.0 / s - 1.0 / p) / (1.0 - 1.0 / p)


# ---- pipeline --------------------------------------------------------------
def compute(raw: pd.DataFrame) -> pd.DataFrame:
    serial = raw[raw.workload.str.endswith("_serial")]
    par = raw[raw.workload.str.endswith("_parallel")]
    t_s = serial.groupby("n").time_sec.median()
    t_p = par.groupby(["n", "p"]).time_sec.median()

    rows = []
    for (n, p), tp in t_p.items():
        ts = float(t_s.loc[n])
        s = speedup(ts, tp)
        rows.append(dict(
            workload=par.workload.iloc[0].removesuffix("_parallel"),
            n=int(n), p=int(p), T_S=ts, T_P=tp,
            speedup=s, efficiency=efficiency(s, p), cost=cost(p, tp),
            overhead=total_overhead(p, tp, ts), serial_fraction=serial_fraction(s, p),
        ))
    return pd.DataFrame(rows).sort_values(["n", "p"]).reset_index(drop=True)


def print_table(m: pd.DataFrame) -> None:
    hdr = (f"{'n':>12} {'p':>3} {'T_S (s)':>9} {'T_P (s)':>9} {'Speedup':>8} "
           f"{'Effic.':>7} {'Cost (s)':>9} {'T_o (s)':>9} {'f (K-F)':>8}")
    line = "-" * len(hdr)
    print("\nPerformance metrics (median of runs)")
    print(line)
    print(hdr)
    print(line)
    last_n = None
    for r in m.itertuples():
        if last_n is not None and r.n != last_n:
            print(line)
        last_n = r.n
        f = "   -" if math.isnan(r.serial_fraction) else f"{r.serial_fraction:8.4f}"
        print(f"{r.n:>12,} {r.p:>3} {r.T_S:9.4f} {r.T_P:9.4f} {r.speedup:8.3f} "
              f"{r.efficiency:7.3f} {r.cost:9.4f} {r.overhead:9.4f} {f:>8}")
    print(line)


def isoefficiency(m: pd.DataFrame) -> pd.DataFrame:
    """Estimate the n that keeps E >= TARGET_E for each p.

    Model (fit by least squares on the measured points):
        T_S(n)    = c * n                   (useful work is linear in n)
        T_o(n, p) = alpha_p + beta_p * n    (fixed + per-sample overhead)
    E = T_S / (T_S + T_o) >= E*  <=>  c n >= k (alpha_p + beta_p n),  k = E*/(1-E*)
    =>  n >= k * alpha_p / (c - k * beta_p)     (unreachable if c <= k * beta_p)
    """
    k = TARGET_E / (1 - TARGET_E)
    ts = m.groupby("n").T_S.first()
    c = float(np.sum(ts.index * ts.values) / np.sum(ts.index.values ** 2))
    out = []
    for p, g in m[m.p > 1].groupby("p"):
        beta, alpha = np.polyfit(g.n.values.astype(float), g.overhead.values, 1)
        alpha = max(alpha, 0.0)
        denom = c - k * beta
        n_req = k * alpha / denom if denom > 0 else float("inf")
        out.append(dict(p=int(p), alpha=alpha, beta=beta, n_required=n_req))
    return pd.DataFrame(out)


def print_iso(iso: pd.DataFrame) -> None:
    print(f"\nBonus - isoefficiency estimate (problem size needed for E >= {TARGET_E})")
    print("  model: T_o(n,p) = alpha_p + beta_p*n,  T_S = c*n")
    prev = None
    for r in iso.itertuples():
        if math.isinf(r.n_required):
            msg = "unreachable (per-sample overhead too high for this p)"
        else:
            msg = f"n >= {max(r.n_required, 1):,.0f}"
            if prev is not None and not math.isinf(prev):
                msg += f"   (x{r.n_required / prev:.2f} vs p/2)"
        print(f"  p = {r.p}: alpha = {r.alpha:.4f}s, beta = {r.beta:.3e}s/sample -> {msg}")
        prev = r.n_required


def main() -> pd.DataFrame:
    raw = pd.read_csv(RAW)
    m = compute(raw)
    m.to_csv(OUT, index=False, float_format="%.6f")
    print_table(m)
    print(f"Saved {len(m)} (n, p) rows -> results/metrics.csv")
    print_iso(isoefficiency(m))
    return m


if __name__ == "__main__":
    main()
