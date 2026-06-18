"""
analytics/visualizer.py
───────────────────────
Publication-quality plots for market-maker performance and LOB depth.

Two public functions:
  • plot_results(mm, lob, price_history)  → results/mm_results.png
  • plot_orderbook_depth(lob)             → results/orderbook_depth.png
"""

from __future__ import annotations

import os
from typing import List

import matplotlib.pyplot as plt
import numpy as np

from lob_simulator.agents.market_maker import MarketMaker
from lob_simulator.core.orderbook import LimitOrderBook

# ── Colour palette ───────────────────────────────────────────────────────────
GREEN  = "#1D9E75"
PURPLE = "#534AB7"
ORANGE = "#D85A30"
BLUE   = "#3498DB"
BID_GREEN = "#2ECC71"
ASK_RED   = "#E74C3C"
BG_DARK   = "#1A1A2E"
GRID_CLR  = "#2A2A3E"
TEXT_CLR   = "#CCCCCC"

# ── Global style ─────────────────────────────────────────────────────────────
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

RESULTS_DIR = "results"


def _ensure_dir() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)


# ═════════════════════════════════════════════════════════════════════════════
# 1.  Four-panel performance chart
# ═════════════════════════════════════════════════════════════════════════════

def plot_results(
    mm: MarketMaker,
    lob: LimitOrderBook,
    price_history: List[float],
) -> str:
    """
    Four-panel figure (shared x-axis = tick number):

      Panel 1 – Mid-price over time        (blue #3498DB)
      Panel 2 – PnL over time              (green #1D9E75)
      Panel 3 – Inventory over time         (purple #534AB7, fill_between α=0.15)
      Panel 4 – Quoted spread over time     (orange #D85A30, α=0.7)

    Saves to ``results/mm_results.png`` at 150 dpi and returns the path.
    """
    _ensure_dir()

    n_pnl   = len(mm.pnl_history)
    n_inv   = len(mm.inventory_history)
    n_spr   = len(mm.spread_history)
    n_price = len(price_history)
    ticks_pnl = np.arange(n_pnl)
    ticks_inv = np.arange(n_inv)
    ticks_spr = np.arange(n_spr)
    ticks_price = np.arange(n_price)

    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True,
                             gridspec_kw={"height_ratios": [1.2, 1, 1, 0.8]})
    fig.suptitle(
        "Market Maker — Avellaneda–Stoikov Performance",
        fontsize=15,
        fontweight="bold",
        color="white",
        y=0.97,
    )

    # ── Panel 1: Mid-Price ──────────────────────────────────────────────
    ax0 = axes[0]
    ax0.plot(ticks_price, price_history, color=BLUE, linewidth=0.8, alpha=0.9)
    ax0.fill_between(ticks_price, price_history, price_history[0],
                     color=BLUE, alpha=0.06)
    ax0.axhline(price_history[0], color=TEXT_CLR, linewidth=0.5,
                linestyle="--", alpha=0.4)
    ax0.set_ylabel("Mid-Price ($)")
    ax0.set_title("Reference Price Path (GBM)", fontsize=11, color=BLUE, loc="left")
    ax0.grid(True, linewidth=0.3)

    # ── Panel 2: PnL ───────────────────────────────────────────────────
    ax1 = axes[1]
    ax1.plot(ticks_pnl, mm.pnl_history, color=GREEN, linewidth=1.0)
    ax1.fill_between(ticks_pnl, mm.pnl_history, 0, color=GREEN, alpha=0.10)
    ax1.axhline(0, color=TEXT_CLR, linewidth=0.5, linestyle="--", alpha=0.4)
    ax1.set_ylabel("Mark-to-Market PnL ($)")
    ax1.set_title("PnL Over Time", fontsize=11, color=GREEN, loc="left")
    ax1.grid(True, linewidth=0.3)

    # ── Panel 3: Inventory ─────────────────────────────────────────────
    ax2 = axes[2]
    ax2.plot(ticks_inv, mm.inventory_history, color=PURPLE, linewidth=1.0)
    ax2.fill_between(
        ticks_inv, mm.inventory_history, 0,
        color=PURPLE, alpha=0.15,
    )
    ax2.axhline(0, color=TEXT_CLR, linewidth=0.5, linestyle="--", alpha=0.4)
    ax2.set_ylabel("Inventory (shares)")
    ax2.set_title("Inventory Over Time", fontsize=11, color=PURPLE, loc="left")
    ax2.grid(True, linewidth=0.3)

    # ── Panel 4: Quoted spread ─────────────────────────────────────────
    ax3 = axes[3]
    ax3.plot(ticks_spr, mm.spread_history, color=ORANGE, linewidth=0.8, alpha=0.7)
    ax3.set_ylabel("Quoted Spread ($)")
    ax3.set_xlabel("Tick")
    ax3.set_title("Quoted Spread Over Time", fontsize=11, color=ORANGE, loc="left")
    ax3.grid(True, linewidth=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(RESULTS_DIR, "mm_results.png")
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[visualizer] Saved → {path}")
    return path


# ═════════════════════════════════════════════════════════════════════════════
# 2.  Order-book depth chart
# ═════════════════════════════════════════════════════════════════════════════

def plot_orderbook_depth(lob: LimitOrderBook) -> str:
    """
    Horizontal bar chart of current bid/ask depth by price level.
    Top 10 bid levels (green) and top 10 ask levels (red).

    Saves to ``results/orderbook_depth.png`` and returns the path.
    """
    _ensure_dir()

    bid_levels = lob.bid_levels()[:10]   # best (highest price) first
    ask_levels = lob.ask_levels()[:10]   # best (lowest price) first

    # Build arrays: bids shown as negative width for visual separation
    bid_prices = [f"{p:.2f}" for p, _ in bid_levels]
    bid_qtys   = [q for _, q in bid_levels]
    ask_prices = [f"{p:.2f}" for p, _ in ask_levels]
    ask_qtys   = [q for _, q in ask_levels]

    # Combine into one chart — bids on the left, asks on the right
    all_prices = list(reversed(bid_prices)) + ask_prices
    all_qtys   = [-q for q in reversed(bid_qtys)] + ask_qtys
    colours    = [BID_GREEN] * len(bid_prices) + [ASK_RED] * len(ask_prices)

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.suptitle(
        "Order Book Depth Snapshot",
        fontsize=14,
        fontweight="bold",
        color="white",
        y=0.96,
    )

    y_pos = np.arange(len(all_prices))
    ax.barh(y_pos, all_qtys, color=colours, edgecolor="none", height=0.7, alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(all_prices, fontsize=9)
    ax.axvline(0, color=TEXT_CLR, linewidth=0.6)
    ax.set_xlabel("Quantity  ← Bids  |  Asks →")
    ax.set_ylabel("Price Level ($)")
    ax.grid(True, axis="x", linewidth=0.3)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=BID_GREEN, label="Bids"),
        Patch(facecolor=ASK_RED,   label="Asks"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9,
              facecolor=BG_DARK, edgecolor=GRID_CLR)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(RESULTS_DIR, "orderbook_depth.png")
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[visualizer] Saved → {path}")
    return path
