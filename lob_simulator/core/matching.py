"""
core/matching.py
────────────────
Price-time priority matching engine.

Separated from the order book so the matching logic can be tested and
extended independently (e.g. pro-rata matching, iceberg orders, etc.).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

from .models import Order, Trade

if TYPE_CHECKING:
    from .orderbook import LimitOrderBook


# ── Public API ───────────────────────────────────────────────────────────────

def match_order(lob: "LimitOrderBook", order: Order) -> List[Trade]:
    """
    Attempt to match *order* against the resting book.

    Returns a list of Trade objects for every fill that occurred.
    After matching, any unfilled remainder of a **limit** order is inserted
    into the book as a resting order.  Market-order remainders are discarded
    (no resting market orders).
    """
    if order.side == "bid":
        trades = _match_buy(lob, order)
    else:
        trades = _match_sell(lob, order)

    # ── Insert unfilled remainder (limit orders only) ────────────────────
    if order.quantity > 0 and order.order_type == "limit":
        _insert_resting(lob, order)

    return trades


# ── Buy-side matching ────────────────────────────────────────────────────────

def _match_buy(lob: "LimitOrderBook", incoming: Order) -> List[Trade]:
    """
    Walk ask levels from lowest upward.

    • Limit buy:  match while ask_price <= incoming.price
    • Market buy: match unconditionally (no price gate)
    """
    trades: List[Trade] = []
    is_market = incoming.order_type == "market"

    # _asks is a SortedDict keyed by price (ascending).
    # We iterate from the lowest ask upward.
    while incoming.quantity > 0 and len(lob._asks) > 0:
        best_ask_price = lob._asks.peekitem(0)[0]          # lowest ask

        # Price gate for limit orders
        if not is_market and incoming.price < best_ask_price:
            break

        queue = lob._asks[best_ask_price]                  # deque of Orders

        while incoming.quantity > 0 and queue:
            resting = queue[0]
            fill_qty = min(incoming.quantity, resting.quantity)

            # Record the trade
            trade = Trade(
                price=resting.price,
                quantity=fill_qty,
                aggressor_side="bid",
                buyer_id=incoming.trader_id,
                seller_id=resting.trader_id,
                timestamp=incoming.timestamp,
            )
            trades.append(trade)
            lob.trades.append(trade)

            # Decrement quantities
            incoming.quantity  -= fill_qty
            resting.quantity   -= fill_qty

            # Remove fully-filled resting order
            if resting.quantity == 0:
                queue.popleft()
                lob._order_map.pop(resting.order_id, None)

        # Remove empty price level
        if not queue:
            del lob._asks[best_ask_price]

    return trades


# ── Sell-side matching ───────────────────────────────────────────────────────

def _match_sell(lob: "LimitOrderBook", incoming: Order) -> List[Trade]:
    """
    Walk bid levels from highest downward.

    • Limit sell:  match while bid_price >= incoming.price
    • Market sell: match unconditionally
    """
    trades: List[Trade] = []
    is_market = incoming.order_type == "market"

    # _bids is a SortedDict keyed by *negated* price, so index 0 is
    # the highest (most aggressive) bid.
    while incoming.quantity > 0 and len(lob._bids) > 0:
        neg_price, queue = lob._bids.peekitem(0)
        best_bid_price = -neg_price                        # un-negate

        # Price gate for limit orders
        if not is_market and incoming.price > best_bid_price:
            break

        while incoming.quantity > 0 and queue:
            resting = queue[0]
            fill_qty = min(incoming.quantity, resting.quantity)

            trade = Trade(
                price=resting.price,
                quantity=fill_qty,
                aggressor_side="ask",
                buyer_id=resting.trader_id,
                seller_id=incoming.trader_id,
                timestamp=incoming.timestamp,
            )
            trades.append(trade)
            lob.trades.append(trade)

            incoming.quantity  -= fill_qty
            resting.quantity   -= fill_qty

            if resting.quantity == 0:
                queue.popleft()
                lob._order_map.pop(resting.order_id, None)

        if not queue:
            del lob._bids[neg_price]

    return trades


# ── Resting-order insertion ──────────────────────────────────────────────────

def _insert_resting(lob: "LimitOrderBook", order: Order) -> None:
    """Place an unfilled (or partially-filled) limit order into the book."""
    from collections import deque

    if order.side == "bid":
        key = -order.price                                 # negate for bid sorting
        book = lob._bids
    else:
        key = order.price
        book = lob._asks

    if key not in book:
        book[key] = deque()

    book[key].append(order)
    lob._order_map[order.order_id] = order
