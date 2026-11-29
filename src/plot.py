"""Read results/metrics.csv and write all figures to figures/.

    python src/plot.py

  i   exec_time_vs_p.png    execution time vs p, one line per n
  ii  speedup_vs_p.png      speedup vs p with ideal linear speedup (dashed)
  iii efficiency_vs_p.png   efficiency vs p, one line per n
  iv  overhead_vs_p.png     total overhead T_o vs p
  v   dashboard.png         all four as subplots
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
METRICS = ROOT / "results" / "metrics.csv"
FIG = ROOT / "figures"

# Validated categorical palette (fixed order) + distinct markers so series are
# never identified by colour alone.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "^", "D"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titleweight": "bold",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "font.size": 10,
})


def _label(n: int) -> str:
    exp = len(str(n)) - 1
    return f"n = $10^{{{exp}}}$" if n == 10 ** exp else f"n = {n:,}"


def _series(ax, m, col):
    for i, (n, g) in enumerate(m.groupby("n")):
        ax.plot(g.p, g[col], color=COLORS[i % 4], marker=MARKERS[i % 4],
                lw=2, ms=7, label=_label(n))
    ps = sorted(m.p.unique())
    ax.set_xscale("log", base=2)
    ax.set_xticks(ps, [str(p) for p in ps])
    ax.set_xlabel("Number of worker processes p")


def exec_time(ax, m):
    _series(ax, m, "T_P")
    ax.set_yscale("log")
    ax.set_ylabel("Parallel execution time T_P (s, log scale)")
    ax.set_title("(i) Execution time vs p")
    ax.legend()


def speedup(ax, m):
    ps = sorted(m.p.unique())
    ax.plot(ps, ps, ls="--", color=MUTED, lw=1.5, label="Ideal (S = p)")
    _series(ax, m, "speedup")
    ax.set_ylabel("Speedup S = T_S / T_P (×)")
    ax.set_title("(ii) Speedup vs p")
    ax.legend()


def efficiency(ax, m):
    ax.axhline(1.0, ls="--", color=MUTED, lw=1.5, label="Ideal (E = 1)")
    ax.axhline(0.6, ls=":", color=MUTED, lw=1.2, label="E = 0.6 target")
    _series(ax, m, "efficiency")
    ax.set_ylim(0, max(1.1, m.efficiency.max() * 1.1))
    ax.set_ylabel("Efficiency E = S / p (fraction)")
    ax.set_title("(iii) Efficiency vs p")
    ax.legend()


def overhead(ax, m):
    ax.axhline(0.0, color=MUTED, lw=1)
    _series(ax, m, "overhead")
    ax.set_ylabel("Total overhead T_o = p·T_P − T_S (s)")
    ax.set_title("(iv) Total overhead vs p")
    ax.legend()


PLOTS = [("exec_time_vs_p", exec_time), ("speedup_vs_p", speedup),
         ("efficiency_vs_p", efficiency), ("overhead_vs_p", overhead)]


def main() -> None:
    m = pd.read_csv(METRICS)
    FIG.mkdir(exist_ok=True)
    wl = m.workload.iloc[0].replace("_", " ")
    for name, fn in PLOTS:
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        fn(ax, m)
        fig.suptitle(f"Workload: {wl}", fontsize=9, color=MUTED)
        fig.tight_layout()
        fig.savefig(FIG / f"{name}.png", dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (_, fn) in zip(axes.flat, PLOTS):
        fn(ax, m)
    fig.suptitle(f"Parallel performance dashboard: {wl} (Python multiprocessing)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "dashboard.png", dpi=150)
    plt.close(fig)
    print(f"Saved {len(PLOTS) + 1} figures -> figures/")


if __name__ == "__main__":
    main()
