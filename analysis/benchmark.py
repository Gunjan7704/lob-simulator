#!/usr/bin/env python3
"""
analysis/benchmark.py
─────────────────────
Performance benchmark for the matching engine.

Measures throughput (orders/second) and latency (μs/order) across
different scenarios:
  • Insert-only (resting limit orders, no crossing)
  • Cancel-heavy (rapid add/cancel cycles)
  • Match-heavy (aggressive orders that cross the spread)
  • Mixed workload (realistic mix: 50% insert, 20% cancel, 30% cross)
  • Full simulation throughput

Reports data structure choices and their complexity:
  • SortedDict for price levels: O(log N) insert/remove
  • deque for FIFO queues: O(1) append/popleft
  • dict for order map: O(1) lookup/cancel

Usage:
    python analysis/benchmark.py
"""

from __future__ import annotations

import os
import sys
import time
from typing import List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from lob_simulator.core.models import Order
from lob_simulator.core.orderbook import LimitOrderBook


# ═════════════════════════════════════════════════════════════════════════════
# Benchmark helpers
# ═════════════════════════════════════════════════════════════════════════════

def _timed(func, *args, **kwargs) -> Tuple[float, any]:
    """Run func and return (elapsed_seconds, result)."""
    t0 = time.perf_counter()
    result = func(*args, **kwargs)
    return time.perf_counter() - t0, result


def _make_order(oid: int, side: str, price: float, qty: int = 1) -> Order:
    return Order(
        order_id=f"O{oid}",
        side=side,
        price=price,
        quantity=qty,
        timestamp=0,
        order_type="limit",
        trader_id="bench",
    )


# ═════════════════════════════════════════════════════════════════════════════
# Scenarios
# ═════════════════════════════════════════════════════════════════════════════

def bench_insert_only(n: int = 50_000) -> dict:
    """Insert N non-crossing limit orders (builds deep book)."""
    lob = LimitOrderBook()
    orders = []
    for i in range(n):
        if i % 2 == 0:
            orders.append(_make_order(i, "bid", 99.00 - (i % 500) * 0.01))
        else:
            orders.append(_make_order(i, "ask", 101.00 + (i % 500) * 0.01))

    t0 = time.perf_counter()
    for o in orders:
        lob.add_order(o)
    elapsed = time.perf_counter() - t0

    return {
        "scenario": "Insert only (no crossing)",
        "operations": n,
        "elapsed_s": elapsed,
        "ops_per_sec": n / elapsed,
        "us_per_op": elapsed / n * 1e6,
        "book_levels": len(lob._bids) + len(lob._asks),
    }


def bench_cancel_heavy(n: int = 50_000) -> dict:
    """Insert then immediately cancel each order."""
    lob = LimitOrderBook()

    t0 = time.perf_counter()
    for i in range(n):
        o = _make_order(i, "bid", 99.00 - (i % 100) * 0.01)
        lob.add_order(o)
        lob.cancel_order(o.order_id)
    elapsed = time.perf_counter() - t0

    return {
        "scenario": "Insert + cancel (add/cancel pairs)",
        "operations": n * 2,  # each iteration is add + cancel
        "elapsed_s": elapsed,
        "ops_per_sec": (n * 2) / elapsed,
        "us_per_op": elapsed / (n * 2) * 1e6,
        "book_levels": len(lob._bids) + len(lob._asks),
    }


def bench_match_heavy(n: int = 50_000) -> dict:
    """Each order crosses and fills — maximum matching throughput."""
    lob = LimitOrderBook()

    t0 = time.perf_counter()
    for i in range(n):
        if i % 2 == 0:
            # Post an ask at $100
            lob.add_order(_make_order(i, "ask", 100.00, qty=1))
        else:
            # Aggressive bid at $100 → fills immediately
            lob.add_order(_make_order(i, "bid", 100.00, qty=1))
    elapsed = time.perf_counter() - t0

    return {
        "scenario": "Match heavy (every 2nd order fills)",
        "operations": n,
        "elapsed_s": elapsed,
        "ops_per_sec": n / elapsed,
        "us_per_op": elapsed / n * 1e6,
        "trades": len(lob.trades),
    }


def bench_mixed_workload(n: int = 50_000) -> dict:
    """Realistic mix: 50% passive inserts, 20% cancels, 30% aggressive crosses."""
    lob = LimitOrderBook()
    rng = np.random.RandomState(42)
    active_ids = []

    t0 = time.perf_counter()
    for i in range(n):
        r = rng.random()
        if r < 0.50:
            # Passive insert (won't cross)
            side = "bid" if rng.random() < 0.5 else "ask"
            px = 99.00 - rng.random() * 2 if side == "bid" else 101.00 + rng.random() * 2
            o = _make_order(i, side, round(px, 2))
            lob.add_order(o)
            active_ids.append(o.order_id)
        elif r < 0.70 and active_ids:
            # Cancel
            idx = rng.randint(0, len(active_ids))
            lob.cancel_order(active_ids.pop(idx))
        else:
            # Aggressive market order
            side = "bid" if rng.random() < 0.5 else "ask"
            o = Order(
                order_id=f"M{i}", side=side, price=0.0, quantity=1,
                timestamp=0, order_type="market", trader_id="bench",
            )
            lob.add_order(o)
    elapsed = time.perf_counter() - t0

    return {
        "scenario": "Mixed (50% insert, 20% cancel, 30% market)",
        "operations": n,
        "elapsed_s": elapsed,
        "ops_per_sec": n / elapsed,
        "us_per_op": elapsed / n * 1e6,
        "trades": len(lob.trades),
    }


def bench_full_simulation() -> dict:
    """Time the full 1000-tick simulation end-to-end."""
    import config as cfg
    from lob_simulator.simulation.market_sim import MarketSimulator
    from lob_simulator.simulation.informed_trader import InformedTrader
    from lob_simulator.agents.market_maker import MarketMaker

    np.random.seed(cfg.SEED)
    lob = LimitOrderBook()
    sim = MarketSimulator(seed=cfg.SEED)
    mm = MarketMaker()
    price_path = sim.pre_generate_path(cfg.N_TICKS)
    informed = InformedTrader(price_path)
    sim2 = MarketSimulator(seed=cfg.SEED + 1000)
    sim2.price_path = price_path

    t0 = time.perf_counter()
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
            inf_order = informed.get_order(t, lob)
            if inf_order:
                trades.extend(lob.add_order(inf_order))
        for order in sim2.next_tick():
            order.timestamp = t
            trades.extend(lob.add_order(order))
        mm.update_from_trades(trades)
        mid = lob.mid_price
        mm.record_snapshot(mid)
    elapsed = time.perf_counter() - t0

    total_orders = len(lob.trades) * 2 + len(lob._order_map)  # approx
    return {
        "scenario": f"Full simulation ({cfg.N_TICKS} ticks)",
        "operations": total_orders,
        "elapsed_s": elapsed,
        "trades": len(lob.trades),
        "ticks_per_sec": cfg.N_TICKS / elapsed,
    }


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("═" * 64)
    print("  MATCHING ENGINE PERFORMANCE BENCHMARK")
    print("═" * 64)
    print()
    print("  Data structures:")
    print("    Price levels : SortedDict  → O(log N) insert/peek/remove")
    print("    FIFO queues  : deque       → O(1) append/popleft")
    print("    Order lookup : dict        → O(1) cancel by ID")
    print()

    benchmarks = [
        bench_insert_only,
        bench_cancel_heavy,
        bench_match_heavy,
        bench_mixed_workload,
        bench_full_simulation,
    ]

    print(f"  {'Scenario':<45} {'Ops/sec':>12} {'μs/op':>10} {'Time':>8}")
    print("  " + "─" * 78)

    for bench_fn in benchmarks:
        result = bench_fn()
        scenario = result["scenario"]

        if "ops_per_sec" in result:
            ops_s = f"{result['ops_per_sec']:>12,.0f}"
            us_op = f"{result['us_per_op']:>9.1f}"
        else:
            ops_s = f"{'—':>12}"
            us_op = f"{'—':>9}"

        elapsed = f"{result['elapsed_s']:.3f}s"

        extra = ""
        if "trades" in result:
            extra = f"  ({result['trades']:,} trades)"
        if "ticks_per_sec" in result:
            extra = f"  ({result['ticks_per_sec']:,.0f} ticks/s)"
        if "book_levels" in result:
            extra = f"  ({result['book_levels']} levels)"

        print(f"  {scenario:<45} {ops_s} {us_op} {elapsed:>8}{extra}")

    print()
    print("  " + "─" * 78)
    print("  Note: Python implementation. Production systems use C++/FPGA")
    print("  for sub-microsecond latency. This benchmark validates algorithmic")
    print("  complexity and data structure choices.")
    print("═" * 64)


if __name__ == "__main__":
    main()
