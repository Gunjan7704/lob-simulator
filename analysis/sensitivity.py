#!/usr/bin/env python3
"""
analysis/sensitivity.py
───────────────────────
Parameter sensitivity analysis for the Avellaneda–Stoikov market maker.

Sweeps four key parameters (γ, κ, σ, informed_fraction) while holding
the others at their default values. For each parameter value, runs
N_SEEDS independent simulations and reports mean ± std of:
  • Final PnL
  • Sharpe ratio
  • Max |inventory|
  • Avg |inventory|

Outputs:
  • results/sensitivity_analysis.png  — 4×3 grid of plots
  • results/sensitivity_data.csv      — raw data for all runs

Usage:
    python -m analysis.sensitivity
    python analysis/sensitivity.py
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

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
# Configuration
# ═════════════════════════════════════════════════════════════════════════════

N_SEEDS = 10        # Seeds per parameter value (balance speed vs robustness)
RESULTS_DIR = "results"

# Parameter sweep ranges
SWEEPS: Dict[str, Dict] = {
    "gamma": {
        "label": "Risk Aversion (γ)",
        "values": [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
        "default": cfg.MM_GAMMA,
    },
    "kappa": {
        "label": "Order Arrival (κ)",
        "values": [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0],
        "default": cfg.MM_KAPPA,
    },
    "sigma": {
        "label": "Volatility (σ)",
        "values": [0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01],
        "default": cfg.SIGMA,
    },
    "informed_fraction": {
        "label": "Informed Fraction",
        "values": [0.0, 0.05, 0.1, 0.2, 0.3, 0.5],
        "default": cfg.INFORMED_FRACTION,
    },
}


# ═════════════════════════════════════════════════════════════════════════════
# Simulation runner
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class RunResult:
    """Metrics from a single simulation run."""
    param_name: str
    param_value: float
    seed: int
    final_pnl: float
    sharpe_ratio: float
    max_inventory: int
    avg_inventory: float
    fill_rate: float
    total_trades: int


def run_single(
    seed: int,
    gamma: float = cfg.MM_GAMMA,
    kappa: float = cfg.MM_KAPPA,
    sigma: float = cfg.SIGMA,
    informed_fraction: float = cfg.INFORMED_FRACTION,
) -> Dict[str, float]:
    """
    Run one full simulation with the given parameters and return metrics.
    
    Temporarily overrides config values for sigma and informed_fraction,
    while gamma/kappa are passed directly to MarketMaker.
    """
    np.random.seed(seed)

    # ── Override config for this run ─────────────────────────────────────
    original_sigma = cfg.SIGMA
    original_informed = cfg.INFORMED_FRACTION
    cfg.SIGMA = sigma
    cfg.INFORMED_FRACTION = informed_fraction

    try:
        lob = LimitOrderBook()
        sim = MarketSimulator(seed=seed)
        mm = MarketMaker(gamma=gamma, kappa=kappa)

        price_path = sim.pre_generate_path(cfg.N_TICKS)
        informed = InformedTrader(price_path)

        sim2 = MarketSimulator(seed=seed + 1000)
        sim2.price_path = price_path

        for t in range(1, cfg.N_TICKS + 1):
            trades_tick = []
            lob.expire_orders(t, cfg.ORDER_TTL)

            if mm.active_bid_id:
                lob.cancel_order(mm.active_bid_id)
                mm.active_bid_id = None
            if mm.active_ask_id:
                lob.cancel_order(mm.active_ask_id)
                mm.active_ask_id = None

            b, a = mm.get_quotes(lob, t)
            if b:
                trades_tick.extend(lob.add_order(b))
            if a:
                trades_tick.extend(lob.add_order(a))

            if np.random.random() < cfg.INFORMED_FRACTION:
                inf_order = informed.get_order(t, lob)
                if inf_order:
                    trades_tick.extend(lob.add_order(inf_order))

            for order in sim2.next_tick():
                order.timestamp = t
                trades_tick.extend(lob.add_order(order))

            mm.update_from_trades(trades_tick)
            mid = lob.mid_price
            mm.record_snapshot(mid)

        return compute_metrics(mm, lob)

    finally:
        # ── Restore original config ─────────────────────────────────────
        cfg.SIGMA = original_sigma
        cfg.INFORMED_FRACTION = original_informed


def sweep_parameter(param_name: str) -> List[RunResult]:
    """
    Sweep one parameter across its range, running N_SEEDS per value.
    Returns a list of RunResult objects.
    """
    sweep_cfg = SWEEPS[param_name]
    values = sweep_cfg["values"]
    results = []

    for val in values:
        for seed in range(N_SEEDS):
            kwargs = {
                "seed": seed,
                "gamma": cfg.MM_GAMMA,
                "kappa": cfg.MM_KAPPA,
                "sigma": cfg.SIGMA,
                "informed_fraction": cfg.INFORMED_FRACTION,
            }
            kwargs[param_name] = val

            metrics = run_single(**kwargs)

            results.append(RunResult(
                param_name=param_name,
                param_value=val,
                seed=seed,
                final_pnl=metrics["final_pnl"],
                sharpe_ratio=metrics["sharpe_ratio"],
                max_inventory=metrics["max_inventory"],
                avg_inventory=metrics["avg_inventory"],
                fill_rate=metrics["fill_rate"],
                total_trades=metrics["total_trades"],
            ))

    return results


# ═════════════════════════════════════════════════════════════════════════════
# Plotting
# ═════════════════════════════════════════════════════════════════════════════

# ── Colour palette ───────────────────────────────────────────────────────────
BG_DARK   = "#1A1A2E"
GRID_CLR  = "#2A2A3E"
TEXT_CLR  = "#CCCCCC"
COLOURS   = ["#1D9E75", "#3498DB", "#D85A30", "#534AB7"]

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
    "font.size":        9,
})


def plot_sensitivity(all_results: Dict[str, List[RunResult]]) -> str:
    """
    Create a 4×3 grid: one row per parameter, columns = PnL, Sharpe, Max Inv.
    
    Each cell shows mean ± 1 std as a shaded band with line plot.
    A vertical dashed line marks the default parameter value.
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    param_names = list(SWEEPS.keys())
    metric_names = [
        ("final_pnl", "Final PnL ($)"),
        ("sharpe_ratio", "Sharpe Ratio (ann.)"),
        ("avg_inventory", "Avg |Inventory|"),
    ]

    fig, axes = plt.subplots(
        len(param_names), len(metric_names),
        figsize=(16, 14),
        squeeze=False,
    )
    fig.suptitle(
        "Parameter Sensitivity Analysis — Avellaneda–Stoikov Market Maker",
        fontsize=15, fontweight="bold", color="white", y=0.98,
    )

    for row, param_name in enumerate(param_names):
        sweep_cfg = SWEEPS[param_name]
        results = all_results[param_name]
        colour = COLOURS[row % len(COLOURS)]

        # Group by param_value
        df = pd.DataFrame([r.__dict__ for r in results])
        grouped = df.groupby("param_value")

        values = sorted(df["param_value"].unique())
        default_val = sweep_cfg["default"]

        for col, (metric_key, metric_label) in enumerate(metric_names):
            ax = axes[row][col]

            means = [grouped.get_group(v)[metric_key].mean() for v in values]
            stds = [grouped.get_group(v)[metric_key].std() for v in values]

            # Plot mean line + std band
            ax.plot(values, means, color=colour, linewidth=2.0,
                    marker="o", markersize=5, zorder=3)
            ax.fill_between(
                values,
                [m - s for m, s in zip(means, stds)],
                [m + s for m, s in zip(means, stds)],
                color=colour, alpha=0.15, zorder=2,
            )

            # Mark default value
            ax.axvline(default_val, color="#FFD700", linewidth=1.2,
                       linestyle="--", alpha=0.7, zorder=1,
                       label=f"default={default_val}")

            # Zero line for PnL
            if metric_key == "final_pnl":
                ax.axhline(0, color=TEXT_CLR, linewidth=0.5,
                           linestyle=":", alpha=0.4)

            ax.set_ylabel(metric_label if col == 0 or row == 0 else "")
            ax.grid(True, linewidth=0.3)

            # Axis labels
            if row == len(param_names) - 1:
                ax.set_xlabel(sweep_cfg["label"])
            if row == 0:
                ax.set_title(metric_label, fontsize=11, color=colour)

            # Y-axis label on left column
            if col == 0:
                ax.set_ylabel(sweep_cfg["label"], fontsize=10,
                              fontweight="bold", color=colour)

            # Use log scale for sigma and kappa
            if param_name in ("sigma", "kappa"):
                ax.set_xscale("log")

            ax.legend(fontsize=7, loc="best", facecolor=BG_DARK,
                      edgecolor=GRID_CLR)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(RESULTS_DIR, "sensitivity_analysis.png")
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[sensitivity] Saved → {path}")
    return path


def save_csv(all_results: Dict[str, List[RunResult]]) -> str:
    """Save all results as a CSV for reference."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    for results in all_results.values():
        for r in results:
            rows.append(r.__dict__)

    df = pd.DataFrame(rows)
    path = os.path.join(RESULTS_DIR, "sensitivity_data.csv")
    df.to_csv(path, index=False)
    print(f"[sensitivity] Saved → {path}")
    return path


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    t_start = time.perf_counter()

    print("═" * 60)
    print("  PARAMETER SENSITIVITY ANALYSIS")
    print(f"  Seeds per value: {N_SEEDS}")
    print("═" * 60)

    all_results: Dict[str, List[RunResult]] = {}
    total_runs = sum(len(s["values"]) for s in SWEEPS.values()) * N_SEEDS

    run_count = 0
    for param_name, sweep_cfg in SWEEPS.items():
        n_vals = len(sweep_cfg["values"])
        print(f"\n  Sweeping {sweep_cfg['label']}: "
              f"{n_vals} values × {N_SEEDS} seeds = {n_vals * N_SEEDS} runs")

        results = sweep_parameter(param_name)
        all_results[param_name] = results
        run_count += len(results)

        # Quick summary
        df = pd.DataFrame([r.__dict__ for r in results])
        grouped = df.groupby("param_value")["final_pnl"]
        for val, group in grouped:
            marker = " ◀ default" if val == sweep_cfg["default"] else ""
            print(f"    {param_name}={val:<8} → "
                  f"PnL: ${group.mean():>8.2f} ± ${group.std():>6.2f}"
                  f"  (win: {(group > 0).sum()}/{len(group)}){marker}")

    elapsed = time.perf_counter() - t_start
    print(f"\n  Completed {run_count} runs in {elapsed:.1f}s")

    # ── Generate outputs ─────────────────────────────────────────────────
    plot_sensitivity(all_results)
    save_csv(all_results)

    print("\n  All sensitivity outputs saved to results/")
    print("═" * 60)


if __name__ == "__main__":
    main()
