"""
simulation/informed_trader.py
─────────────────────────────
An agent with (noisy) knowledge of the future reference price.

At each tick it peeks ``INFORMED_LOOKAHEAD`` steps ahead on the
pre-generated GBM path and, if the expected move exceeds the current
spread, submits an aggressive market order in that direction.
"""

from __future__ import annotations

import uuid
from typing import List, Optional

from lob_simulator.core.models import Order
from lob_simulator.core.orderbook import LimitOrderBook
import config as cfg


class InformedTrader:
    """
    Informed trader that can see the future reference price path.

    Parameters
    ----------
    price_path : list[float]
        The full pre-generated GBM reference-price path (index = tick).
    """

    def __init__(self, price_path: List[float]) -> None:
        self.price_path = price_path
        self.trader_id = "informed"

    def get_order(self, tick: int, lob: LimitOrderBook) -> Optional[Order]:
        """
        Decide whether to submit an informed market order.

        Logic
        -----
        1. Look at ``price_path[tick + INFORMED_LOOKAHEAD]``.
        2. Compare to the current LOB mid-price.
        3. If the expected move exceeds one spread, trade in that direction.
        4. Otherwise return ``None`` (no trade).

        Returns
        -------
        Order or None
        """
        mid = lob.mid_price
        if mid is None:
            return None

        spread = lob.spread
        if spread is None or spread <= 0:
            return None

        # Future reference price
        future_tick = tick + cfg.INFORMED_LOOKAHEAD
        if future_tick >= len(self.price_path):
            return None
        future_price = self.price_path[future_tick]

        diff = future_price - mid

        # Only trade if expected move exceeds one full spread
        if abs(diff) <= spread:
            return None

        side = "bid" if diff > 0 else "ask"
        order_id = f"INF-{tick}-{uuid.uuid4().hex[:6]}"

        # Quantity: moderate size — informed but not unlimited
        qty = max(1, int(20 * abs(diff) / spread))
        qty = min(qty, 50)  # cap to avoid unrealistic sizes

        return Order(
            order_id=order_id,
            side=side,
            price=0.0,            # market order — no price needed
            quantity=qty,
            timestamp=tick,
            order_type="market",
            trader_id=self.trader_id,
        )
