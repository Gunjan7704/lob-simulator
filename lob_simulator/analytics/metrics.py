"""
analytics/metrics.py
────────────────────
Post-simulation performance metrics for the market maker.
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from lob_simulator.agents.market_maker import MarketMaker
from lob_simulator.core.orderbook import LimitOrderBook


def compute_metrics(mm: MarketMaker, lob: LimitOrderBook) -> Dict[str, float]:
    """
    Compute a dictionary of summary statistics from a completed simulation.

    Parameters
    ----------
    mm  : The market-making agent (must have populated history lists).
    lob : The limit order book (used for ``total_trades``).

    Returns
    -------
    dict with keys:
        final_pnl      – last value in ``mm.pnl_history``
        sharpe_ratio   – annualised Sharpe (√(252×390) scaling)
        max_drawdown   – worst peak-to-trough PnL drawdown
        max_inventory  – max of |inventory| over the run
        avg_inventory  – mean of |inventory| over the run
        fill_rate      – mm.fill_count / mm.quote_count
        total_trades   – total number of trades in the LOB
    """
    pnl: List[float] = mm.pnl_history
    inv: List[int] = mm.inventory_history

    # ── Final PnL ────────────────────────────────────────────────────────
    final_pnl = pnl[-1] if pnl else 0.0

    # ── Sharpe ratio (annualised) ────────────────────────────────────────
    #   tick-by-tick PnL returns → mean / std → × √(252 trading days × 390 min/day)
    sharpe_ratio = 0.0
    if len(pnl) >= 2:
        returns = np.diff(pnl)
        mean_ret = float(np.mean(returns))
        std_ret = float(np.std(returns, ddof=1))  # sample std
        if std_ret > 0:
            annualisation = math.sqrt(252 * 390)
            sharpe_ratio = (mean_ret / std_ret) * annualisation

    # ── Max drawdown ─────────────────────────────────────────────────────
    max_drawdown = 0.0
    if pnl:
        running_max = -math.inf
        for p in pnl:
            running_max = max(running_max, p)
            dd = p - running_max          # always ≤ 0
            max_drawdown = min(max_drawdown, dd)

    # ── Inventory stats ──────────────────────────────────────────────────
    abs_inv = [abs(i) for i in inv] if inv else [0]
    max_inventory = max(abs_inv)
    avg_inventory = float(np.mean(abs_inv))

    # ── Fill rate ────────────────────────────────────────────────────────
    fill_rate = 0.0
    if mm.quote_count > 0:
        fill_rate = mm.fill_count / mm.quote_count

    # ── Total trades ─────────────────────────────────────────────────────
    total_trades = len(lob.trades)

    # ── Fee rebate ─────────────────────────────────────────────────────
    fee_rebate = -mm.total_fees   # total_fees is negative for rebate, flip for display

    return {
        "final_pnl":     round(final_pnl, 4),
        "sharpe_ratio":  round(sharpe_ratio, 4),
        "max_drawdown":  round(max_drawdown, 4),
        "max_inventory": max_inventory,
        "avg_inventory": round(avg_inventory, 4),
        "fill_rate":     round(fill_rate, 4),
        "total_trades":  total_trades,
        "fee_rebate":    round(fee_rebate, 4),
    }


def print_metrics(metrics: Dict[str, float]) -> str:
    """
    Format the metrics dict as a readable summary string.
    """
    lines = [
        "═" * 48,
        "  MARKET MAKER PERFORMANCE SUMMARY",
        "═" * 48,
        f"  Final PnL          : {metrics['final_pnl']:>12.4f}",
        f"  Sharpe Ratio (ann.): {metrics['sharpe_ratio']:>12.4f}",
        f"  Max Drawdown       : {metrics['max_drawdown']:>12.4f}",
        f"  Max |Inventory|    : {metrics['max_inventory']:>12d}",
        f"  Avg |Inventory|    : {metrics['avg_inventory']:>12.4f}",
        f"  Fill Rate          : {metrics['fill_rate']:>11.2%}",
        f"  Maker Fee Rebate   : {metrics.get('fee_rebate', 0):>+12.4f}",
        f"  Total Trades (LOB) : {metrics['total_trades']:>12d}",
        "═" * 48,
    ]
    return "\n".join(lines)
