#!/usr/bin/env python3
"""
analysis/robustness.py
──────────────────────
Multi-seed robustness analysis for the market maker.

Runs N simulations with different random seeds and reports:
  • Summary statistics (mean, median, std, min, max PnL)
  • Win rate (fraction of seeds with positive PnL)
  • Per-seed breakdown table
  • Histogram of final PnL distribution
  • CSV export for further analysis

Usage:
    python analysis/robustness.py                  # default 20 seeds
    python analysis/robustness.py --seeds 50       # custom count
    python analysis/robustness.py --seeds 100 --csv results/robustness.csv
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass, asdict
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Ensure project root is on path ──────────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config as cfg
from lob_simulator.core.orderbook import LimitOrderBook
from lob_simulator.simulation.market_sim import MarketSimulator
from lob_simulator.simulation.informed_trader import InformedTrader
from lob_simulator.agents.market_maker import MarketMaker
from lob_simulator.analytics.metrics import compute_metrics


# ═════════════════════════════════════════════════════════════════════════════
# Data structures
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class SeedResult:
    """Metrics from a single seed run."""
    seed: int
    final_pnl: float
    sharpe_ratio: float
    max_drawdown: float
    max_inventory: int
    avg_inventory: float
    fill_rate: float
    total_trades: int
    fee_rebate: float
    end_price: float
    price_return_pct: float
    final_inventory: int


# ═════════════════════════════════════════════════════════════════════════════
# Simulation runner
# ═════════════════════════════════════════════════════════════════════════════

def run_seed(seed: int) -> SeedResult:
    """Run a single simulation with the given seed and return metrics."""
    np.random.seed(seed)

    lob = LimitOrderBook()
    sim = MarketSimulator(seed=seed)
    mm = MarketMaker(
        gamma=cfg.MM_GAMMA,
        kappa=cfg.MM_KAPPA,
        order_size=cfg.MM_ORDER_SIZE,
        max_inventory=cfg.MM_MAX_INVENTORY,
    )
    price_path = sim.pre_generate_path(cfg.N_TICKS)
    informed = InformedTrader(price_path)

    # Independent RNG for noise orders
    sim2 = MarketSimulator(seed=seed + 1000)
    sim2.price_path = price_path

    for t in range(1, cfg.N_TICKS + 1):
        trades = []
        lob.expire_orders(t, cfg.ORDER_TTL)

        if mm.active_bid_id:
            lob.cancel_order(mm.active_bid_id)
            mm.active_bid_id = None
        if mm.active_ask_id:
            lob.cancel_order(mm.active_ask_id)
            mm.active_ask_id = None

        b, a = mm.get_quotes(lob, t)
        if b:
            trades.extend(lob.add_order(b))
        if a:
            trades.extend(lob.add_order(a))

        if np.random.random() < cfg.INFORMED_FRACTION:
            inf = informed.get_order(t, lob)
            if inf:
                trades.extend(lob.add_order(inf))

        for o in sim2.next_tick():
            o.timestamp = t
            trades.extend(lob.add_order(o))

        mid = lob.mid_price
        mm.update_from_trades(trades, mid_at_fill=mid)
        mm.record_snapshot(mid)

    metrics = compute_metrics(mm, lob)
    end_price = price_path[-1]
    price_return = (end_price / cfg.INITIAL_PRICE - 1) * 100

    return SeedResult(
        seed=seed,
        final_pnl=metrics["final_pnl"],
        sharpe_ratio=metrics["sharpe_ratio"],
        max_drawdown=metrics["max_drawdown"],
        max_inventory=metrics["max_inventory"],
        avg_inventory=metrics["avg_inventory"],
        fill_rate=metrics["fill_rate"],
        total_trades=metrics["total_trades"],
        fee_rebate=metrics.get("fee_rebate", 0.0),
        end_price=round(end_price, 4),
        price_return_pct=round(price_return, 2),
        final_inventory=mm.inventory,
    )


# ═════════════════════════════════════════════════════════════════════════════
# Plotting
# ═════════════════════════════════════════════════════════════════════════════

BG_DARK  = "#1A1A2E"
GRID_CLR = "#2A2A3E"
TEXT_CLR = "#CCCCCC"
GREEN    = "#1D9E75"
RED      = "#E74C3C"
BLUE     = "#3498DB"

RESULTS_DIR = "results"


def plot_robustness(results: List[SeedResult]) -> str:
    """
    Two-panel robustness chart:
      Panel 1: PnL distribution histogram
      Panel 2: PnL vs price return scatter (shows hedging quality)
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    plt.rcParams.update({
        "figure.facecolor": BG_DARK,
        "axes.facecolor":   BG_DARK,
        "axes.edgecolor":   GRID_CLR,
        "axes.labelcolor":  TEXT_CLR,
        "xtick.color":      TEXT_CLR,
        "ytick.color":      TEXT_CLR,
        "text.color":       TEXT_CLR,
        "grid.color":       GRID_CLR,
        "grid.alpha":       0.4,
        "font.family":      "sans-serif",
        "font.size":        10,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Robustness Analysis — {len(results)} Seeds",
        fontsize=14, fontweight="bold", color="white", y=0.98,
    )

    pnls = [r.final_pnl for r in results]
    returns = [r.price_return_pct for r in results]

    # ── Panel 1: PnL histogram ──────────────────────────────────────────
    colors = [GREEN if p > 0 else RED for p in pnls]
    n_bins = min(20, max(5, len(pnls) // 3))
    ax1.hist(pnls, bins=n_bins, color=GREEN, alpha=0.7,
             edgecolor="white", linewidth=0.3)
    ax1.axvline(0, color=RED, linewidth=1.5, linestyle="--", alpha=0.8,
                label="Breakeven")
    ax1.axvline(np.mean(pnls), color="#FFD700", linewidth=2.0,
                label=f"Mean: ${np.mean(pnls):.1f}")
    ax1.set_xlabel("Final PnL ($)")
    ax1.set_ylabel("Frequency")
    ax1.set_title("PnL Distribution", fontsize=12, color=GREEN, loc="left")
    ax1.legend(fontsize=9, loc="upper left", facecolor=BG_DARK,
               edgecolor=GRID_CLR)
    ax1.grid(True, axis="y", linewidth=0.3)

    # Stats box
    win_rate = sum(1 for p in pnls if p > 0) / len(pnls) * 100
    ax1.text(0.97, 0.95,
             f"Seeds: {len(pnls)}\n"
             f"Mean: ${np.mean(pnls):.1f}\n"
             f"Std: ${np.std(pnls):.1f}\n"
             f"Win: {win_rate:.0f}%\n"
             f"Min: ${min(pnls):.1f}\n"
             f"Max: ${max(pnls):.1f}",
             transform=ax1.transAxes, fontsize=9,
             verticalalignment="top", horizontalalignment="right",
             bbox=dict(boxstyle="round,pad=0.4",
                       facecolor=BG_DARK, edgecolor=GRID_CLR, alpha=0.9))

    # ── Panel 2: PnL vs price return (hedging quality) ──────────────────
    scatter_colors = [GREEN if p > 0 else RED for p in pnls]
    ax2.scatter(returns, pnls, c=scatter_colors, s=40, alpha=0.8,
                edgecolors="white", linewidth=0.3, zorder=3)
    ax2.axhline(0, color=TEXT_CLR, linewidth=0.5, linestyle=":", alpha=0.4)
    ax2.axvline(0, color=TEXT_CLR, linewidth=0.5, linestyle=":", alpha=0.4)

    # Regression line
    if len(returns) > 2:
        z = np.polyfit(returns, pnls, 1)
        x_line = np.linspace(min(returns), max(returns), 100)
        ax2.plot(x_line, np.polyval(z, x_line), color=BLUE, linewidth=1.5,
                 alpha=0.7, label=f"β={z[0]:.1f}")

    # Correlation
    corr = np.corrcoef(returns, pnls)[0, 1] if len(returns) > 2 else 0
    ax2.set_xlabel("Price Return (%)")
    ax2.set_ylabel("MM Final PnL ($)")
    ax2.set_title("PnL vs Market Direction", fontsize=12, color=BLUE, loc="left")
    ax2.legend(fontsize=9, loc="best", facecolor=BG_DARK, edgecolor=GRID_CLR)
    ax2.grid(True, linewidth=0.3)

    ax2.text(0.97, 0.05,
             f"Corr: {corr:.2f}",
             transform=ax2.transAxes, fontsize=10,
             verticalalignment="bottom", horizontalalignment="right",
             color="#FFD700", fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    path = os.path.join(RESULTS_DIR, "robustness.png")
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [robustness] Saved → {path}")
    return path


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-seed robustness analysis for the Avellaneda–Stoikov market maker"
    )
    parser.add_argument("--seeds", type=int, default=20,
                        help="Number of random seeds to test (default: 20)")
    parser.add_argument("--csv", type=str, default=None,
                        help="Path to save CSV output (default: results/robustness.csv)")
    args = parser.parse_args()

    n_seeds = args.seeds
    csv_path = args.csv or os.path.join(RESULTS_DIR, "robustness.csv")

    print("═" * 64)
    print(f"  ROBUSTNESS ANALYSIS — {n_seeds} Seeds")
    print("═" * 64)

    t_start = time.perf_counter()
    results = []
    for i in range(n_seeds):
        result = run_seed(i)
        results.append(result)
        if (i + 1) % 10 == 0 or i == n_seeds - 1:
            print(f"    {i+1}/{n_seeds} seeds complete...")

    elapsed = time.perf_counter() - t_start

    # ── Per-seed table ───────────────────────────────────────────────────
    print()
    header = (
        f"  {'seed':>4}  │ {'PnL':>9}  │ {'Sharpe':>7}  │ {'MaxDD':>8}  │ "
        f"{'MaxInv':>6}  │ {'AvgInv':>6}  │ {'FillRt':>6}  │ {'Fee$':>6}  │ "
        f"{'EndPx':>8}  │ {'Ret%':>6}"
    )
    print(header)
    print("  " + "─" * (len(header) - 2))

    for r in results:
        status = "✓" if r.final_pnl > 0 else "✗"
        print(
            f"  {r.seed:>4}  │ {r.final_pnl:>+9.2f}  │ {r.sharpe_ratio:>7.1f}  │ "
            f"{r.max_drawdown:>8.2f}  │ {r.max_inventory:>6d}  │ "
            f"{r.avg_inventory:>6.1f}  │ {r.fill_rate:>5.1%}  │ "
            f"{r.fee_rebate:>+6.2f}  │ {r.end_price:>8.2f}  │ "
            f"{r.price_return_pct:>+5.1f}% {status}"
        )

    # ── Summary ──────────────────────────────────────────────────────────
    pnls = [r.final_pnl for r in results]
    sharpes = [r.sharpe_ratio for r in results]
    fees = [r.fee_rebate for r in results]
    win_count = sum(1 for p in pnls if p > 0)

    print()
    print("  " + "═" * 52)
    print("  SUMMARY")
    print("  " + "═" * 52)
    print(f"    Seeds tested    : {n_seeds}")
    print(f"    Win rate        : {win_count}/{n_seeds} ({win_count/n_seeds*100:.0f}%)")
    print(f"    Mean PnL        : ${np.mean(pnls):>+.2f}")
    print(f"    Median PnL      : ${np.median(pnls):>+.2f}")
    print(f"    Std PnL         : ${np.std(pnls):>.2f}")
    print(f"    Min / Max PnL   : ${min(pnls):>+.2f} / ${max(pnls):>+.2f}")
    print(f"    Mean Sharpe     : {np.mean(sharpes):>.1f}")
    print(f"    Total Fee Rebate: ${np.sum(fees):>+.2f} (avg ${np.mean(fees):>+.2f}/run)")
    print(f"    Elapsed         : {elapsed:.1f}s ({elapsed/n_seeds:.2f}s/seed)")
    print("  " + "═" * 52)

    # ── Save CSV ─────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    df = pd.DataFrame([asdict(r) for r in results])
    df.to_csv(csv_path, index=False)
    print(f"  [robustness] Saved → {csv_path}")

    # ── Plot ──────────────────────────────────────────────────────────────
    plot_robustness(results)

    print()


if __name__ == "__main__":
    main()
