#!/usr/bin/env python3
"""
run_simulation.py
─────────────────
Entry point — wires together the LOB, market simulator, market maker,
and informed trader, then runs analytics and saves plots.

Usage:
    python3 run_simulation.py
"""

from __future__ import annotations

import time

# Force non-interactive backend BEFORE any matplotlib imports
import matplotlib
matplotlib.use("Agg")

import numpy as np

import config as cfg
from lob_simulator.core.orderbook import LimitOrderBook
from lob_simulator.simulation.market_sim import MarketSimulator
from lob_simulator.simulation.informed_trader import InformedTrader
from lob_simulator.agents.market_maker import MarketMaker
from lob_simulator.analytics.metrics import compute_metrics, print_metrics
from lob_simulator.analytics.visualizer import plot_results, plot_orderbook_depth
from analysis.microstructure import (
    compute_microstructure, print_microstructure, plot_microstructure,
)


def main() -> None:
    t_start = time.perf_counter()
    np.random.seed(cfg.SEED)

    # ── 1. Initialise components ─────────────────────────────────────────
    lob = LimitOrderBook()
    sim = MarketSimulator(seed=cfg.SEED)
    mm  = MarketMaker(
        gamma=cfg.MM_GAMMA,
        kappa=cfg.MM_KAPPA,
        order_size=cfg.MM_ORDER_SIZE,
        max_inventory=cfg.MM_MAX_INVENTORY,
    )

    # ── 2. Pre-generate the full GBM price path ─────────────────────────
    #    (so InformedTrader can look ahead without time-travel issues)
    price_path = sim.pre_generate_path(cfg.N_TICKS)
    informed = InformedTrader(price_path)

    # Reset the market simulator with a DIFFERENT seed for order generation
    # to avoid correlation between price path draws and noise order draws
    sim = MarketSimulator(seed=cfg.SEED + 1000)
    sim.price_path = price_path  # share the pre-generated path

    print("═" * 56)
    print("  LOB SIMULATOR  —  Avellaneda–Stoikov Market Maker")
    print("═" * 56)
    print(f"  Ticks        : {cfg.N_TICKS}")
    print(f"  Initial price: ${cfg.INITIAL_PRICE:.2f}")
    print(f"  σ (per tick) : {cfg.SIGMA}")
    print(f"  MM γ / κ     : {cfg.MM_GAMMA} / {cfg.MM_KAPPA}")
    print(f"  Order rate   : {cfg.ORDER_RATE} (Poisson λ)")
    print(f"  Informed frac: {cfg.INFORMED_FRACTION}")
    print(f"  Order TTL    : {cfg.ORDER_TTL} ticks")
    print("═" * 56)

    # ── 3. Main simulation loop ──────────────────────────────────────────
    trades_this_tick = []
    mid_price_history = []     # track mid-price each tick for microstructure analysis

    for t in range(1, cfg.N_TICKS + 1):
        trades_this_tick.clear()

        # (a) Expire stale noise orders to keep book clean
        lob.expire_orders(t, cfg.ORDER_TTL)

        # (b) Cancel MM's previous quotes if they exist
        if mm.active_bid_id is not None:
            lob.cancel_order(mm.active_bid_id)
            mm.active_bid_id = None
        if mm.active_ask_id is not None:
            lob.cancel_order(mm.active_ask_id)
            mm.active_ask_id = None

        # (c) Get new MM quotes and add to LOB
        bid_order, ask_order = mm.get_quotes(lob, t)
        if bid_order is not None:
            mm_bid_trades = lob.add_order(bid_order)
            trades_this_tick.extend(mm_bid_trades)
        if ask_order is not None:
            mm_ask_trades = lob.add_order(ask_order)
            trades_this_tick.extend(mm_ask_trades)

        # (d) Informed trader order (if any)
        if np.random.random() < cfg.INFORMED_FRACTION:
            inf_order = informed.get_order(t, lob)
            if inf_order is not None:
                inf_trades = lob.add_order(inf_order)
                trades_this_tick.extend(inf_trades)

        # (e) Noise trader orders from MarketSimulator
        noise_orders = sim.next_tick()
        for order in noise_orders:
            order.timestamp = t
            noise_trades = lob.add_order(order)
            trades_this_tick.extend(noise_trades)

        # (f) Update MM state from all trades this tick
        #     Pass mid-price at time of fill for microstructure analysis
        mid = lob.mid_price
        mm.update_from_trades(trades_this_tick, mid_at_fill=mid)

        # (g) Record MM snapshot (PnL + inventory)
        mm.record_snapshot(mid)
        mid_price_history.append(mid)  # for microstructure analysis

        # (h) Append a BookSnapshot
        lob.get_snapshot(timestamp=t)

        # Progress logging
        if t % 200 == 0 or t == cfg.N_TICKS:
            pnl = mm.mark_to_market(mid) if mid else 0.0
            spread = lob.spread
            spread_str = f"${spread:.4f}" if spread else "N/A"
            print(
                f"  tick {t:>5}/{cfg.N_TICKS}  |  "
                f"mid={mid if mid is None else f'${mid:.4f}':>10}  |  "
                f"spread={spread_str:>8}  |  "
                f"inv={mm.inventory:>5}  |  "
                f"pnl=${pnl:>9.2f}  |  "
                f"trades={len(lob.trades)}"
            )

    elapsed = time.perf_counter() - t_start

    # ── 4. Print metrics ─────────────────────────────────────────────────
    print()
    metrics = compute_metrics(mm, lob)
    summary = print_metrics(metrics)
    print(summary)
    print(f"\n  Simulation completed in {elapsed:.2f}s")

    # ── 5. Generate plots ────────────────────────────────────────────────
    print()
    plot_results(mm, lob, price_path)
    plot_orderbook_depth(lob)

    # ── 6. Microstructure analysis ────────────────────────────────────────
    micro = compute_microstructure(mm, mid_price_history)
    micro_summary = print_microstructure(micro)
    print(micro_summary)
    plot_microstructure(micro, mm)
    print("\n  All outputs saved to results/")
    print("═" * 56)


if __name__ == "__main__":
    main()
