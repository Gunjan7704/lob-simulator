"""
core/models.py
──────────────
Three core dataclasses used throughout the simulator:
  • Order        — a single order submitted to the LOB
  • Trade        — a record of a matched execution
  • BookSnapshot — point-in-time state of the order book
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Optional


# ── helpers ──────────────────────────────────────────────────────────────────

def _new_id() -> str:
    """Short unique identifier."""
    return uuid.uuid4().hex[:8]


# ── Order ────────────────────────────────────────────────────────────────────

@dataclass
class Order:
    """
    Represents a single order in the limit order book.

    Parameters
    ----------
    order_id   : Unique identifier (auto-generated if not supplied).
    side       : ``'bid'`` (buy) or ``'ask'`` (sell).
    price      : Limit price.  Ignored for market orders (set to 0).
    quantity   : Number of shares / units.
    timestamp  : Simulation tick when the order was created.
    order_type : ``'limit'`` (rests in book) or ``'market'`` (immediate execution).
    trader_id  : Identifier of the agent that submitted the order.
    """

    order_id:   str   = field(default_factory=_new_id)
    side:       str   = "bid"
    price:      float = 0.0
    quantity:   int   = 1
    timestamp:  int   = 0
    order_type: str   = "limit"
    trader_id:  str   = "unknown"

    def __repr__(self) -> str:
        return (
            f"Order(id={self.order_id}, {self.side} {self.order_type}, "
            f"px={self.price:.4f}, qty={self.quantity}, "
            f"trader={self.trader_id}, t={self.timestamp})"
        )


# ── Trade ────────────────────────────────────────────────────────────────────

@dataclass
class Trade:
    """
    Immutable record of a matched trade.

    Parameters
    ----------
    trade_id       : Unique trade identifier (auto-generated).
    price          : Execution price (passive order's limit price).
    quantity       : Number of shares exchanged.
    aggressor_side : ``'bid'`` if a buy order initiated the match, ``'ask'`` otherwise.
    buyer_id       : Agent ID of the buyer.
    seller_id      : Agent ID of the seller.
    timestamp      : Simulation tick when the match occurred.
    """

    trade_id:       str   = field(default_factory=_new_id)
    price:          float = 0.0
    quantity:       int   = 0
    aggressor_side: str   = "bid"
    buyer_id:       str   = ""
    seller_id:      str   = ""
    timestamp:      int   = 0

    @property
    def notional(self) -> float:
        """Price × quantity."""
        return self.price * self.quantity

    def __repr__(self) -> str:
        return (
            f"Trade(id={self.trade_id}, px={self.price:.4f}, qty={self.quantity}, "
            f"aggr={self.aggressor_side}, buyer={self.buyer_id}, "
            f"seller={self.seller_id}, t={self.timestamp})"
        )


# ── BookSnapshot ─────────────────────────────────────────────────────────────

@dataclass
class BookSnapshot:
    """
    Point-in-time snapshot of the order-book state.

    Captured once per tick by the simulation engine for analytics.
    """

    timestamp: int              = 0
    best_bid:  Optional[float]  = None
    best_ask:  Optional[float]  = None
    mid_price: Optional[float]  = None
    spread:    Optional[float]  = None
    bid_depth: int              = 0      # Total bid-side volume (shares)
    ask_depth: int              = 0      # Total ask-side volume (shares)

    def __repr__(self) -> str:
        bb = f"{self.best_bid:.4f}" if self.best_bid is not None else "None"
        ba = f"{self.best_ask:.4f}" if self.best_ask is not None else "None"
        return (
            f"BookSnapshot(t={self.timestamp}, bid={bb}, ask={ba}, "
            f"mid={self.mid_price}, spread={self.spread}, "
            f"depth={self.bid_depth}/{self.ask_depth})"
        )
