"""
analysis/microstructure.py
──────────────────────────
Post-simulation microstructure analysis for the market maker.

Computes:
  • Realized half-spread per fill
  • Adverse selection cost per fill (using mid N ticks later)
  • PnL decomposition: spread_pnl + inventory_pnl = total_pnl

These are the core metrics that quantitative trading firms use to evaluate
market-making strategies.  See Madhavan (2000) and O'Hara (1995) for
the theoretical foundations.

Definitions
-----------
For each MM fill with price P, quantity Q, mid-price M at fill time,
and mid-price M' at fill_time + HORIZON ticks:

  side_sign = +1 if MM sold, -1 if MM bought

  realized_half_spread_i   = side_sign × (P - M)
      → how far inside the spread the MM captured (positive = good)

  adverse_selection_i      = side_sign × (M' - M)
      → how much the mid moved against the MM after the fill
        (positive = price moved in MM's favor = no adverse selection)
        (negative = price moved against MM = adverse selection)

  effective_half_spread_i  = realized_half_spread_i
  price_impact_i           = adverse_selection_i

  Aggregate per-share:
    avg_realized_hs  = Σ(qty_i × rhs_i) / Σ(qty_i)
    avg_adverse_sel  = Σ(qty_i × as_i)  / Σ(qty_i)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lob_simulator.agents.market_maker import MarketMaker


# ── Configurable ─────────────────────────────────────────────────────────────
ADVERSE_SEL_HORIZON = 10   # ticks after fill to measure adverse selection

# ── Colour palette ───────────────────────────────────────────────────────────
BG_DARK  = "#1A1A2E"
GRID_CLR = "#2A2A3E"
TEXT_CLR = "#CCCCCC"
GREEN    = "#1D9E75"
RED      = "#E74C3C"
BLUE     = "#3498DB"
ORANGE   = "#D85A30"
PURPLE   = "#534AB7"


# ═════════════════════════════════════════════════════════════════════════════
# Core computation
# ═════════════════════════════════════════════════════════════════════════════

@dataclass
class MicrostructureMetrics:
    """Container for microstructure analysis results."""
    # Per-share averages (qty-weighted)
    avg_realized_half_spread: float     # positive = MM captures spread
    avg_adverse_selection: float        # negative = price moves against MM
    avg_effective_half_spread: float    # = realized - adverse selection cost

    # Volume-weighted totals ($)
    total_spread_pnl: float             # from realized half-spread × 2 × qty
    total_adverse_selection_pnl: float  # from adverse selection
    total_inventory_pnl: float          # residual: total_pnl - spread_pnl

    # Overall
    total_pnl: float
    n_fills: int
    total_qty: int
    horizon_ticks: int


def compute_microstructure(
    mm: MarketMaker,
    mid_price_history: List[Optional[float]],
    horizon: int = ADVERSE_SEL_HORIZON,
) -> MicrostructureMetrics:
    """
    Compute microstructure metrics from the MM's fill log.

    Parameters
    ----------
    mm               : MarketMaker with filled fill_log.
    mid_price_history : Mid-price at each tick (index 0 = tick 1).
                        None entries are skipped.
    horizon           : Number of ticks after fill to measure adverse selection.

    Returns
    -------
    MicrostructureMetrics with all fields populated.
    """
    fills = mm.fill_log
    if not fills:
        return MicrostructureMetrics(
            avg_realized_half_spread=0.0,
            avg_adverse_selection=0.0,
            avg_effective_half_spread=0.0,
            total_spread_pnl=0.0,
            total_adverse_selection_pnl=0.0,
            total_inventory_pnl=0.0,
            total_pnl=mm.pnl_history[-1] if mm.pnl_history else 0.0,
            n_fills=0,
            total_qty=0,
            horizon_ticks=horizon,
        )

    # ── Per-fill metrics ─────────────────────────────────────────────────
    realized_hs_list = []     # realized half-spread per fill
    adverse_sel_list = []     # adverse selection per fill
    qty_list = []

    for fill in fills:
        tick = fill["tick"]
        price = fill["price"]
        qty = fill["quantity"]
        side_sign = fill["side_sign"]
        mid_at_fill = fill["mid_at_fill"]

        if mid_at_fill is None:
            continue

        # Realized half-spread: how much MM captured from the spread
        rhs = side_sign * (price - mid_at_fill)

        # Adverse selection: how much mid moved against MM after the fill
        future_tick_idx = tick + horizon - 1  # -1 because history is 0-indexed
        if future_tick_idx < len(mid_price_history):
            mid_later = mid_price_history[future_tick_idx]
        else:
            # Near end of simulation, use last available mid
            mid_later = mid_price_history[-1] if mid_price_history else mid_at_fill

        if mid_later is not None:
            adv_sel = side_sign * (mid_later - mid_at_fill)
        else:
            adv_sel = 0.0

        realized_hs_list.append(rhs)
        adverse_sel_list.append(adv_sel)
        qty_list.append(qty)

    # ── Quantity-weighted averages ────────────────────────────────────────
    qtys = np.array(qty_list, dtype=float)
    rhs_arr = np.array(realized_hs_list)
    adv_arr = np.array(adverse_sel_list)
    total_qty = int(qtys.sum())

    if total_qty > 0:
        avg_rhs = float(np.average(rhs_arr, weights=qtys))
        avg_adv = float(np.average(adv_arr, weights=qtys))
    else:
        avg_rhs = 0.0
        avg_adv = 0.0

    avg_effective = avg_rhs + avg_adv  # net: realized + impact (adv is signed)

    # ── Dollar PnL decomposition ─────────────────────────────────────────
    # Spread PnL: sum of (qty × realized_half_spread × 2)
    # The ×2 accounts for both halves of the spread (we measure half-spread)
    spread_pnl = float(np.sum(qtys * rhs_arr * 2))

    # Adverse selection PnL (typically negative)
    adverse_pnl = float(np.sum(qtys * adv_arr * 2))

    # Total PnL from MM
    total_pnl = mm.pnl_history[-1] if mm.pnl_history else 0.0

    # Inventory PnL = Total - Spread PnL
    # This captures the PnL from holding inventory (directional exposure)
    inventory_pnl = total_pnl - spread_pnl

    return MicrostructureMetrics(
        avg_realized_half_spread=round(avg_rhs, 6),
        avg_adverse_selection=round(avg_adv, 6),
        avg_effective_half_spread=round(avg_effective, 6),
        total_spread_pnl=round(spread_pnl, 2),
        total_adverse_selection_pnl=round(adverse_pnl, 2),
        total_inventory_pnl=round(inventory_pnl, 2),
        total_pnl=round(total_pnl, 2),
        n_fills=len(qty_list),
        total_qty=total_qty,
        horizon_ticks=horizon,
    )


def print_microstructure(m: MicrostructureMetrics) -> str:
    """Format microstructure metrics as a readable table."""
    lines = [
        "",
        "═" * 56,
        "  MICROSTRUCTURE ANALYSIS",
        "═" * 56,
        f"  Fills analysed     : {m.n_fills:>8d}  ({m.total_qty} shares)",
        f"  Adverse sel. horizon: {m.horizon_ticks:>7d} ticks",
        "─" * 56,
        "  Per-Share (qty-weighted):",
        f"    Realized half-spread : {m.avg_realized_half_spread:>+10.4f}",
        f"    Adverse selection    : {m.avg_adverse_selection:>+10.4f}",
        f"    Effective half-spread: {m.avg_effective_half_spread:>+10.4f}",
        "─" * 56,
        "  PnL Decomposition ($):",
        f"    Spread capture PnL   : {m.total_spread_pnl:>+10.2f}",
        f"    Inventory PnL        : {m.total_inventory_pnl:>+10.2f}",
        f"    ──────────────────────────────────",
        f"    Total PnL            : {m.total_pnl:>+10.2f}",
        "═" * 56,
    ]
    return "\n".join(lines)


# ═════════════════════════════════════════════════════════════════════════════
# Visualization
# ═════════════════════════════════════════════════════════════════════════════

RESULTS_DIR = "results"


def plot_microstructure(m: MicrostructureMetrics, mm: MarketMaker) -> str:
    """
    Two-panel microstructure chart:
      Panel 1 — PnL Decomposition waterfall (bar chart)
      Panel 2 — Per-fill realized half-spread distribution (histogram)

    Saves to results/microstructure.png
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
        "Microstructure Analysis — PnL Decomposition & Spread Quality",
        fontsize=14, fontweight="bold", color="white", y=0.98,
    )

    # ── Panel 1: PnL Decomposition Waterfall ─────────────────────────────
    categories = ["Spread\nCapture", "Inventory\nPnL", "Total\nPnL"]
    values = [m.total_spread_pnl, m.total_inventory_pnl, m.total_pnl]
    colours = [
        GREEN if v >= 0 else RED for v in values
    ]
    # Make total bar a different style
    colours[2] = BLUE

    bars = ax1.bar(categories, values, color=colours, width=0.55,
                   edgecolor="white", linewidth=0.5, alpha=0.85)

    # Value labels on bars
    for bar, val in zip(bars, values):
        y_pos = bar.get_height()
        offset = 3 if val >= 0 else -15
        ax1.text(bar.get_x() + bar.get_width() / 2, y_pos + offset,
                 f"${val:+.1f}", ha="center", va="bottom" if val >= 0 else "top",
                 fontsize=11, fontweight="bold", color="white")

    ax1.axhline(0, color=TEXT_CLR, linewidth=0.5, linestyle="--", alpha=0.4)
    ax1.set_ylabel("PnL ($)")
    ax1.set_title("PnL Decomposition", fontsize=12, color=BLUE, loc="left")
    ax1.grid(True, axis="y", linewidth=0.3)

    # ── Panel 2: Per-fill Realized Half-Spread Distribution ──────────────
    if mm.fill_log:
        rhs_values = []
        for fill in mm.fill_log:
            if fill["mid_at_fill"] is not None:
                rhs = fill["side_sign"] * (fill["price"] - fill["mid_at_fill"])
                rhs_values.append(rhs)

        if rhs_values:
            rhs_arr = np.array(rhs_values)
            # Histogram
            bins = np.linspace(
                max(rhs_arr.min(), -0.2),
                min(rhs_arr.max(), 0.3),
                40,
            )
            ax2.hist(rhs_arr, bins=bins, color=GREEN, alpha=0.7,
                     edgecolor="white", linewidth=0.3)
            ax2.axvline(0, color=RED, linewidth=1.5, linestyle="--", alpha=0.8,
                        label="Zero (breakeven)")
            ax2.axvline(np.mean(rhs_arr), color="#FFD700", linewidth=2.0,
                        linestyle="-", alpha=0.9,
                        label=f"Mean: ${np.mean(rhs_arr):.4f}")

            # Stats text
            pct_positive = (rhs_arr > 0).sum() / len(rhs_arr) * 100
            ax2.text(0.97, 0.95,
                     f"Fills: {len(rhs_arr)}\n"
                     f"Mean: ${np.mean(rhs_arr):.4f}\n"
                     f"Median: ${np.median(rhs_arr):.4f}\n"
                     f"Positive: {pct_positive:.0f}%",
                     transform=ax2.transAxes, fontsize=9,
                     verticalalignment="top", horizontalalignment="right",
                     bbox=dict(boxstyle="round,pad=0.4",
                               facecolor=BG_DARK, edgecolor=GRID_CLR, alpha=0.9))

            ax2.legend(fontsize=9, loc="upper left", facecolor=BG_DARK,
                       edgecolor=GRID_CLR)

    ax2.set_xlabel("Realized Half-Spread ($)")
    ax2.set_ylabel("Number of Fills")
    ax2.set_title("Fill Quality Distribution", fontsize=12, color=GREEN, loc="left")
    ax2.grid(True, axis="y", linewidth=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    path = os.path.join(RESULTS_DIR, "microstructure.png")
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[microstructure] Saved → {path}")
    return path
