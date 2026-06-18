"""
agents/market_maker.py
──────────────────────
Market-making agent using the Avellaneda–Stoikov (2008) optimal quoting
framework.

Key equations
─────────────
  reservation price  : r  = mid − q · γ · σ² · (T − t)
  optimal half-spread: δ  = (γ · σ² · (T−t)) / 2  +  (1/γ) · ln(1 + γ/κ)
  inventory skew     : skew = q · tick_size · 0.5
  bid quote          : r − δ − skew     (rounded to half-tick)
  ask quote          : r + δ − skew     (rounded to half-tick)

Critical: quotes are clamped so they never cross the existing book.
The MM must always be a passive liquidity provider, never an aggressor.
"""

from __future__ import annotations

import math
import uuid
from typing import List, Optional, Tuple

from lob_simulator.core.models import Order, Trade
from lob_simulator.core.orderbook import LimitOrderBook
import config as cfg

# ── Minimum spread floor ─────────────────────────────────────────────────────
# Prevents spread collapse as t → T (when γ·σ²·(T-t) → 0)
MIN_SPREAD = 0.04


class MarketMaker:
    """
    Avellaneda–Stoikov market maker with book-crossing prevention.
    """

    def __init__(
        self,
        gamma: float = cfg.MM_GAMMA,
        kappa: float = cfg.MM_KAPPA,
        order_size: int = cfg.MM_ORDER_SIZE,
        max_inventory: int = cfg.MM_MAX_INVENTORY,
    ) -> None:
        self.trader_id: str = "mm"
        self.gamma = gamma
        self.kappa = kappa
        self.order_size = order_size
        self.max_inventory = max_inventory
        self.sigma: float = cfg.SIGMA
        self.tick_size: float = cfg.TICK_SIZE
        self.T: int = cfg.N_TICKS

        # ── Live state ───────────────────────────────────────────────────
        self.inventory: int = 0
        self.cash: float = 0.0
        self.active_bid_id: Optional[str] = None
        self.active_ask_id: Optional[str] = None

        # ── History / stats ──────────────────────────────────────────────
        self.pnl_history: List[float] = []
        self.inventory_history: List[int] = []
        self.spread_history: List[float] = []
        self.fill_count: int = 0
        self.quote_count: int = 0

        # ── Fill log for microstructure analysis ─────────────────────────
        # Each entry: {tick, price, quantity, side_sign, mid_at_fill}
        #   side_sign: +1 if MM sold, -1 if MM bought
        self.fill_log: List[dict] = []

        # ── Fee accounting ───────────────────────────────────────────────
        self.maker_fee: float = cfg.MAKER_FEE   # per share (negative = rebate)
        self.total_fees: float = 0.0             # cumulative fees paid (neg = earned)

    # ── Core quoting logic ───────────────────────────────────────────────────

    def get_quotes(
        self, lob: LimitOrderBook, t: int
    ) -> Tuple[Optional[Order], Optional[Order]]:
        """
        Compute A-S optimal quotes.

        Returns (bid_order, ask_order) — either may be None.
        """
        mid = lob.mid_price
        if mid is None:
            return None, None

        q = self.inventory
        sigma_sq = self.sigma ** 2
        remaining = max(self.T - t, 1)

        # ── Reservation price ────────────────────────────────────────────
        r = mid - q * self.gamma * sigma_sq * remaining

        # ── Optimal half-spread ──────────────────────────────────────────
        half_s = (
            (self.gamma * sigma_sq * remaining) / 2.0
            + (1.0 / self.gamma) * math.log(1.0 + self.gamma / self.kappa)
        )
        # Floor: never tighter than MIN_SPREAD
        half_s = max(half_s, MIN_SPREAD / 2.0)

        # ── Inventory skew (quadratic) ────────────────────────────────────
        # Linear at low |q|, increasingly aggressive at high |q|.
        # At q= 5: skew = 5*0.005 + 25*0.0002  = $0.030
        # At q=10: skew = 10*0.005 + 100*0.0002 = $0.070
        # At q=20: skew = 20*0.005 + 400*0.0002 = $0.180
        skew = q * self.tick_size * 0.5 + (q * abs(q)) * 0.0002

        # ── Raw quotes ───────────────────────────────────────────────────
        raw_bid = r - half_s - skew
        raw_ask = r + half_s - skew

        # ── Round to half-tick ───────────────────────────────────────────
        half_tick = self.tick_size / 2.0
        bid_price = round(round(raw_bid / half_tick) * half_tick, 6)
        ask_price = round(round(raw_ask / half_tick) * half_tick, 6)

        # ── CRITICAL: Prevent book-crossing ──────────────────────────────
        # The MM must NEVER lift offers or hit bids. It must always rest
        # passively inside the spread. If our computed price would cross
        # the existing book, clamp it to one tick inside.
        best_bid = lob.best_bid
        best_ask = lob.best_ask
        if best_ask is not None:
            bid_price = min(bid_price, best_ask - self.tick_size)
        if best_bid is not None:
            ask_price = max(ask_price, best_bid + self.tick_size)

        # ── Enforce bid < ask ────────────────────────────────────────────
        if ask_price <= bid_price:
            ask_price = bid_price + self.tick_size

        # ── Record spread ────────────────────────────────────────────────
        self.spread_history.append(round(ask_price - bid_price, 6))

        # ── Adaptive order sizing ─────────────────────────────────────────
        # Reduce size on the risk-adding side as inventory grows.
        # This slows inventory accumulation before hitting the hard limit.
        abs_q = abs(q)
        inv_ratio = abs_q / self.max_inventory  # 0.0 to 1.0
        # Scale: full size at 0%, half at 50%, zero at 80%
        reduce_factor = max(0.0, 1.0 - inv_ratio * 1.25)
        reduced_size = max(1, int(self.order_size * reduce_factor))

        # ── Build orders (respecting inventory limits) ───────────────────
        bid_order: Optional[Order] = None
        ask_order: Optional[Order] = None

        # When long: reduce bid size (buying less), keep ask full (selling more)
        # When short: reduce ask size, keep bid full
        bid_qty = reduced_size if q > 0 else self.order_size
        ask_qty = reduced_size if q < 0 else self.order_size

        if q < self.max_inventory and bid_qty > 0:
            bid_id = f"MM-B-{t}-{uuid.uuid4().hex[:4]}"
            bid_order = Order(
                order_id=bid_id,
                side="bid",
                price=bid_price,
                quantity=bid_qty,
                timestamp=t,
                order_type="limit",
                trader_id=self.trader_id,
            )
            self.active_bid_id = bid_id
            self.quote_count += 1

        if q > -self.max_inventory and ask_qty > 0:
            ask_id = f"MM-A-{t}-{uuid.uuid4().hex[:4]}"
            ask_order = Order(
                order_id=ask_id,
                side="ask",
                price=ask_price,
                quantity=ask_qty,
                timestamp=t,
                order_type="limit",
                trader_id=self.trader_id,
            )
            self.active_ask_id = ask_id
            self.quote_count += 1

        return bid_order, ask_order

    # ── Trade / fill processing ──────────────────────────────────────────────

    def update_from_trades(
        self,
        trades: List[Trade],
        mid_at_fill: Optional[float] = None,
    ) -> None:
        """
        Update cash and inventory for fills where this agent was counterparty.

        Parameters
        ----------
        trades       : All trades generated this tick.
        mid_at_fill  : Mid-price at the time of these fills.  Used to log
                       fill-level data for realized-spread / adverse-selection
                       analysis.  If ``None``, fills are still processed but
                       not logged for microstructure metrics.
        """
        for trade in trades:
            if trade.buyer_id == self.trader_id:
                self.inventory += trade.quantity
                fee = self.maker_fee * trade.quantity   # negative = rebate
                self.cash -= trade.price * trade.quantity + fee
                self.total_fees += fee
                self.fill_count += 1
                if mid_at_fill is not None:
                    self.fill_log.append({
                        "tick": trade.timestamp,
                        "price": trade.price,
                        "quantity": trade.quantity,
                        "side_sign": -1,       # MM bought
                        "mid_at_fill": mid_at_fill,
                    })
            elif trade.seller_id == self.trader_id:
                self.inventory -= trade.quantity
                fee = self.maker_fee * trade.quantity   # negative = rebate
                self.cash += trade.price * trade.quantity - fee
                self.total_fees += fee
                self.fill_count += 1
                if mid_at_fill is not None:
                    self.fill_log.append({
                        "tick": trade.timestamp,
                        "price": trade.price,
                        "quantity": trade.quantity,
                        "side_sign": +1,       # MM sold
                        "mid_at_fill": mid_at_fill,
                    })

    # ── Mark-to-market ───────────────────────────────────────────────────────

    def mark_to_market(self, mid: float) -> float:
        """Return cash + inventory × mid."""
        return self.cash + self.inventory * mid

    # ── Snapshot helpers ─────────────────────────────────────────────────────

    def record_snapshot(self, mid: Optional[float]) -> None:
        """Append current inventory and PnL to history lists."""
        self.inventory_history.append(self.inventory)
        if mid is not None:
            self.pnl_history.append(self.mark_to_market(mid))
        else:
            self.pnl_history.append(
                self.pnl_history[-1] if self.pnl_history else 0.0
            )

    def __repr__(self) -> str:
        return (
            f"MarketMaker(inv={self.inventory}, cash={self.cash:.2f}, "
            f"fills={self.fill_count}, quotes={self.quote_count})"
        )
