"""
simulation/market_sim.py
────────────────────────
Generates the background noise order flow that drives the LOB.

The reference (fundamental) price follows a Geometric Brownian Motion.
Each tick, a Poisson-distributed number of random orders are created —
some limit, some market — that provide liquidity and price discovery.
"""

from __future__ import annotations

import math
import uuid
from typing import List

import numpy as np

from lob_simulator.core.models import Order
import config as cfg


class MarketSimulator:
    """
    Noise-order generator driven by a GBM reference price.

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.

    Attributes
    ----------
    ref_price : float
        Current fundamental / reference price (GBM path).
    tick : int
        Internal tick counter (advanced on each ``next_tick()`` call).
    price_path : list[float]
        Full history of reference prices (one entry per tick).
    """

    def __init__(self, seed: int = cfg.SEED) -> None:
        self.rng = np.random.default_rng(seed)
        self.ref_price: float = cfg.INITIAL_PRICE
        self.tick: int = 0
        self.price_path: List[float] = [self.ref_price]

    # ── Public API ───────────────────────────────────────────────────────────

    def next_tick(self) -> List[Order]:
        """
        Advance the reference price by one GBM step and generate a batch
        of noise orders.

        Returns
        -------
        list[Order]
            Random orders for this tick (mix of limit and market).
        """
        self.tick += 1

        # ── GBM price step ───────────────────────────────────────────────
        # If a pre-generated path exists, replay it; otherwise generate.
        if self.tick < len(self.price_path):
            self.ref_price = self.price_path[self.tick]
        else:
            z = self.rng.normal(0.0, cfg.SIGMA)
            self.ref_price *= math.exp(z)
            self.price_path.append(self.ref_price)

        # ── Generate Poisson(ORDER_RATE) noise orders ────────────────────
        n_orders = self.rng.poisson(cfg.ORDER_RATE)
        orders: List[Order] = []

        for _ in range(n_orders):
            orders.append(self._random_order())

        return orders

    # ── Internals ────────────────────────────────────────────────────────────

    def _random_order(self) -> Order:
        """Build a single random noise order."""

        # Side: 50 / 50
        side = "bid" if self.rng.random() < 0.5 else "ask"

        # Quantity: log-normal with mean ≈ 20 shares
        #   ln(qty) ~ N(mu, sigma)  →  E[qty] = exp(mu + sigma²/2) ≈ 20
        #   Using mu=2.9, sigma=0.5  →  exp(2.9 + 0.125) ≈ 20.3
        qty = max(1, int(self.rng.lognormal(mean=2.9, sigma=0.5)))

        # Market vs. limit
        is_market = self.rng.random() < cfg.MKT_ORDER_PROB

        if is_market:
            price = 0.0
            order_type = "market"
        else:
            # Limit order: log-normal offset from reference price.
            # Tight distribution keeps orders close to mid.
            # Hard cap at $0.20 prevents stale far-from-mid orders.
            offset = self.rng.lognormal(mean=-2.0, sigma=0.2)
            offset = min(offset, 0.20)  # cap: no further than $0.20 from mid
            # Round to tick size
            offset = round(offset / cfg.TICK_SIZE) * cfg.TICK_SIZE
            offset = max(cfg.TICK_SIZE, offset)  # at least 1 tick away

            if side == "bid":
                price = round(self.ref_price - offset, 2)
            else:
                price = round(self.ref_price + offset, 2)

            order_type = "limit"

        order_id = f"N-{self.tick}-{uuid.uuid4().hex[:6]}"

        return Order(
            order_id=order_id,
            side=side,
            price=price,
            quantity=qty,
            timestamp=self.tick,
            order_type=order_type,
            trader_id="noise",
        )

    def get_future_price(self, tick: int) -> float:
        """
        Return the reference price at a future tick.

        Only valid *after* the full price path has been pre-generated
        (used by ``InformedTrader``).  Falls back to the last known price
        if ``tick`` is beyond the generated path.
        """
        if tick < len(self.price_path):
            return self.price_path[tick]
        return self.price_path[-1]

    def pre_generate_path(self, n_ticks: int) -> List[float]:
        """
        Pre-generate the entire GBM reference-price path *without*
        producing orders.  Used so the ``InformedTrader`` can peek ahead.

        Returns the full path (length = n_ticks + 1, including t=0).
        """
        prices = [cfg.INITIAL_PRICE]
        p = cfg.INITIAL_PRICE
        for _ in range(n_ticks):
            z = self.rng.normal(0.0, cfg.SIGMA)
            p *= math.exp(z)
            prices.append(p)
        self.price_path = prices
        return prices
