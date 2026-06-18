"""
tests/test_matching.py
──────────────────────
Unit tests for the price-time priority matching engine and LimitOrderBook.

Covers:
  • Resting order insertion and book state
  • Limit order matching (full fills, partial fills, multi-level sweeps)
  • Market order matching (full fills, partial fills, empty book)
  • Price-time priority (FIFO within same price level)
  • Order cancellation
  • Order expiry (TTL-based cleanup)
  • Book properties (best_bid, best_ask, mid_price, spread)
  • Trade record correctness (price, qty, aggressor, buyer/seller IDs)
  • Edge cases (zero liquidity, single-share orders, self-trade)
"""

import pytest

from lob_simulator.core.models import Order, Trade
from lob_simulator.core.orderbook import LimitOrderBook


# ═════════════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════════════

def make_limit_bid(price: float, qty: int = 10, order_id: str = "B1",
                   trader_id: str = "traderA", timestamp: int = 0) -> Order:
    """Convenience factory for limit buy orders."""
    return Order(
        order_id=order_id, side="bid", price=price, quantity=qty,
        timestamp=timestamp, order_type="limit", trader_id=trader_id,
    )


def make_limit_ask(price: float, qty: int = 10, order_id: str = "A1",
                   trader_id: str = "traderB", timestamp: int = 0) -> Order:
    """Convenience factory for limit sell orders."""
    return Order(
        order_id=order_id, side="ask", price=price, quantity=qty,
        timestamp=timestamp, order_type="limit", trader_id=trader_id,
    )


def make_market_buy(qty: int = 10, order_id: str = "MB1",
                    trader_id: str = "traderC", timestamp: int = 0) -> Order:
    """Convenience factory for market buy orders."""
    return Order(
        order_id=order_id, side="bid", price=0.0, quantity=qty,
        timestamp=timestamp, order_type="market", trader_id=trader_id,
    )


def make_market_sell(qty: int = 10, order_id: str = "MS1",
                     trader_id: str = "traderC", timestamp: int = 0) -> Order:
    """Convenience factory for market sell orders."""
    return Order(
        order_id=order_id, side="ask", price=0.0, quantity=qty,
        timestamp=timestamp, order_type="market", trader_id=trader_id,
    )


# ═════════════════════════════════════════════════════════════════════════════
# 1. Empty Book — Properties
# ═════════════════════════════════════════════════════════════════════════════

class TestEmptyBook:
    """Test that an empty LOB returns correct sentinel values."""

    def test_best_bid_is_none(self):
        lob = LimitOrderBook()
        assert lob.best_bid is None

    def test_best_ask_is_none(self):
        lob = LimitOrderBook()
        assert lob.best_ask is None

    def test_mid_price_is_none(self):
        lob = LimitOrderBook()
        assert lob.mid_price is None

    def test_spread_is_none(self):
        lob = LimitOrderBook()
        assert lob.spread is None

    def test_no_trades(self):
        lob = LimitOrderBook()
        assert lob.trades == []

    def test_bid_levels_empty(self):
        lob = LimitOrderBook()
        assert lob.bid_levels() == []

    def test_ask_levels_empty(self):
        lob = LimitOrderBook()
        assert lob.ask_levels() == []


# ═════════════════════════════════════════════════════════════════════════════
# 2. Resting Order Insertion (No Crossing)
# ═════════════════════════════════════════════════════════════════════════════

class TestRestingOrderInsertion:
    """Test that non-crossing limit orders rest in the book correctly."""

    def test_single_bid_rests(self):
        lob = LimitOrderBook()
        trades = lob.add_order(make_limit_bid(99.00))
        assert trades == []
        assert lob.best_bid == 99.00
        assert lob.best_ask is None

    def test_single_ask_rests(self):
        lob = LimitOrderBook()
        trades = lob.add_order(make_limit_ask(101.00))
        assert trades == []
        assert lob.best_ask == 101.00
        assert lob.best_bid is None

    def test_multiple_bids_best_is_highest(self):
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(98.00, order_id="B1"))
        lob.add_order(make_limit_bid(99.00, order_id="B2"))
        lob.add_order(make_limit_bid(97.00, order_id="B3"))
        assert lob.best_bid == 99.00

    def test_multiple_asks_best_is_lowest(self):
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(102.00, order_id="A1"))
        lob.add_order(make_limit_ask(101.00, order_id="A2"))
        lob.add_order(make_limit_ask(103.00, order_id="A3"))
        assert lob.best_ask == 101.00

    def test_spread_calculation(self):
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00))
        lob.add_order(make_limit_ask(101.00))
        assert lob.spread == 2.00

    def test_mid_price_calculation(self):
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00))
        lob.add_order(make_limit_ask(101.00))
        assert lob.mid_price == 100.00

    def test_bid_levels_sorted_best_first(self):
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(97.00, order_id="B1"))
        lob.add_order(make_limit_bid(99.00, order_id="B2"))
        lob.add_order(make_limit_bid(98.00, order_id="B3"))
        levels = lob.bid_levels()
        prices = [p for p, _ in levels]
        assert prices == [99.00, 98.00, 97.00]

    def test_ask_levels_sorted_best_first(self):
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(103.00, order_id="A1"))
        lob.add_order(make_limit_ask(101.00, order_id="A2"))
        lob.add_order(make_limit_ask(102.00, order_id="A3"))
        levels = lob.ask_levels()
        prices = [p for p, _ in levels]
        assert prices == [101.00, 102.00, 103.00]

    def test_multiple_orders_same_price_aggregate_depth(self):
        """Two bids at the same price should aggregate quantity."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00, qty=5, order_id="B1"))
        lob.add_order(make_limit_bid(99.00, qty=8, order_id="B2"))
        levels = lob.bid_levels()
        assert len(levels) == 1
        assert levels[0] == (99.00, 13)  # 5 + 8

    def test_order_map_tracks_resting_orders(self):
        """Internal _order_map should contain all resting orders."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00, order_id="B1"))
        lob.add_order(make_limit_ask(101.00, order_id="A1"))
        assert "B1" in lob._order_map
        assert "A1" in lob._order_map
        assert len(lob._order_map) == 2


# ═════════════════════════════════════════════════════════════════════════════
# 3. Limit Order Matching
# ═════════════════════════════════════════════════════════════════════════════

class TestLimitOrderMatching:
    """Test limit orders that cross the spread and generate fills."""

    def test_exact_full_fill(self):
        """Limit buy at ask price with matching qty → full fill, both removed."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=10, order_id="A1"))

        trades = lob.add_order(make_limit_bid(100.00, qty=10, order_id="B1"))

        assert len(trades) == 1
        t = trades[0]
        assert t.price == 100.00   # executes at passive (resting) price
        assert t.quantity == 10
        assert t.buyer_id == "traderA"
        assert t.seller_id == "traderB"
        assert t.aggressor_side == "bid"

        # Book should be empty
        assert lob.best_bid is None
        assert lob.best_ask is None
        assert len(lob._order_map) == 0

    def test_partial_fill_incoming_larger(self):
        """Incoming bid qty > resting ask qty → partial fill, remainder rests."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=5, order_id="A1"))

        trades = lob.add_order(make_limit_bid(100.00, qty=15, order_id="B1"))

        assert len(trades) == 1
        assert trades[0].quantity == 5       # filled 5 from resting ask

        # Ask side cleared; remaining 10 of bid rests
        assert lob.best_ask is None
        assert lob.best_bid == 100.00
        levels = lob.bid_levels()
        assert levels[0] == (100.00, 10)     # 15 - 5 = 10

    def test_partial_fill_incoming_smaller(self):
        """Incoming bid qty < resting ask qty → full fill for incoming, ask partially depleted."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=20, order_id="A1"))

        trades = lob.add_order(make_limit_bid(100.00, qty=5, order_id="B1"))

        assert len(trades) == 1
        assert trades[0].quantity == 5

        # Ask partially depleted (20 → 15); bid fully consumed (no resting)
        assert lob.best_bid is None
        levels = lob.ask_levels()
        assert levels[0] == (100.00, 15)

    def test_aggressive_buy_matches_at_ask_price(self):
        """Limit buy priced above best ask → executes at the ask (passive) price."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=10, order_id="A1"))

        trades = lob.add_order(make_limit_bid(105.00, qty=10, order_id="B1"))

        assert len(trades) == 1
        assert trades[0].price == 100.00  # NOT 105 — fills at resting price

    def test_aggressive_sell_matches_at_bid_price(self):
        """Limit sell priced below best bid → executes at the bid (passive) price."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(100.00, qty=10, order_id="B1"))

        trades = lob.add_order(make_limit_ask(95.00, qty=10, order_id="A1"))

        assert len(trades) == 1
        assert trades[0].price == 100.00  # fills at resting bid price
        assert trades[0].aggressor_side == "ask"

    def test_no_match_when_spread_uncrossed(self):
        """Bid below ask → no match, both rest."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(101.00, order_id="A1"))
        trades = lob.add_order(make_limit_bid(99.00, order_id="B1"))
        assert trades == []
        assert lob.best_bid == 99.00
        assert lob.best_ask == 101.00

    def test_multi_level_sweep(self):
        """Large buy sweeps through multiple ask price levels."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=5, order_id="A1"))
        lob.add_order(make_limit_ask(101.00, qty=5, order_id="A2"))
        lob.add_order(make_limit_ask(102.00, qty=5, order_id="A3"))

        # Buy 12 shares at up to $102 → fills 5@100 + 5@101 + 2@102
        trades = lob.add_order(make_limit_bid(102.00, qty=12, order_id="B1"))

        assert len(trades) == 3
        assert trades[0].price == 100.00
        assert trades[0].quantity == 5
        assert trades[1].price == 101.00
        assert trades[1].quantity == 5
        assert trades[2].price == 102.00
        assert trades[2].quantity == 2

        # 3 shares remain at $102 on the ask side
        assert lob.best_ask == 102.00
        levels = lob.ask_levels()
        assert levels[0] == (102.00, 3)
        # No resting bid (fully consumed by fills)
        assert lob.best_bid is None

    def test_buy_stops_at_price_limit(self):
        """Buy at $101 should NOT fill asks at $102."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=5, order_id="A1"))
        lob.add_order(make_limit_ask(102.00, qty=5, order_id="A2"))

        trades = lob.add_order(make_limit_bid(101.00, qty=10, order_id="B1"))

        assert len(trades) == 1
        assert trades[0].price == 100.00
        assert trades[0].quantity == 5

        # Remaining 5 rests at $101
        assert lob.best_bid == 101.00
        assert lob.best_ask == 102.00


# ═════════════════════════════════════════════════════════════════════════════
# 4. Market Order Matching
# ═════════════════════════════════════════════════════════════════════════════

class TestMarketOrderMatching:
    """Test market orders which have no price limit."""

    def test_market_buy_full_fill(self):
        """Market buy fills against resting asks."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=10, order_id="A1"))

        trades = lob.add_order(make_market_buy(qty=10, order_id="MB1"))

        assert len(trades) == 1
        assert trades[0].price == 100.00
        assert trades[0].quantity == 10
        assert lob.best_ask is None

    def test_market_sell_full_fill(self):
        """Market sell fills against resting bids."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00, qty=10, order_id="B1"))

        trades = lob.add_order(make_market_sell(qty=10, order_id="MS1"))

        assert len(trades) == 1
        assert trades[0].price == 99.00
        assert lob.best_bid is None

    def test_market_buy_sweeps_all_levels(self):
        """Market buy has no price gate — fills through all ask levels."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=3, order_id="A1"))
        lob.add_order(make_limit_ask(200.00, qty=3, order_id="A2"))
        lob.add_order(make_limit_ask(500.00, qty=3, order_id="A3"))

        trades = lob.add_order(make_market_buy(qty=9, order_id="MB1"))

        assert len(trades) == 3
        assert trades[0].price == 100.00
        assert trades[1].price == 200.00
        assert trades[2].price == 500.00

    def test_market_order_partial_fill_insufficient_liquidity(self):
        """Market buy with more qty than available → partial fill, remainder discarded."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=5, order_id="A1"))

        trades = lob.add_order(make_market_buy(qty=20, order_id="MB1"))

        assert len(trades) == 1
        assert trades[0].quantity == 5
        # Market order remainder is NOT inserted into the book
        assert lob.best_bid is None
        assert lob.best_ask is None

    def test_market_order_on_empty_book(self):
        """Market buy on empty book → no fills, no crash."""
        lob = LimitOrderBook()
        trades = lob.add_order(make_market_buy(qty=10, order_id="MB1"))
        assert trades == []
        assert lob.best_bid is None

    def test_market_order_does_not_rest(self):
        """Market order remainder should never be inserted into the book."""
        lob = LimitOrderBook()
        # No liquidity on ask side
        trades = lob.add_order(make_market_buy(qty=10, order_id="MB1"))
        assert len(lob._order_map) == 0  # nothing resting


# ═════════════════════════════════════════════════════════════════════════════
# 5. Price-Time Priority (FIFO)
# ═════════════════════════════════════════════════════════════════════════════

class TestPriceTimePriority:
    """Verify FIFO execution within the same price level."""

    def test_fifo_same_price_asks(self):
        """First-in ask at same price gets filled first."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=5, order_id="A1",
                                     trader_id="first", timestamp=1))
        lob.add_order(make_limit_ask(100.00, qty=5, order_id="A2",
                                     trader_id="second", timestamp=2))

        # Buy 5 → should fill A1 (arrived first), not A2
        trades = lob.add_order(make_market_buy(qty=5, order_id="MB1"))

        assert len(trades) == 1
        assert trades[0].seller_id == "first"  # FIFO: A1 was first

        # A2 should still be resting
        assert "A2" in lob._order_map

    def test_fifo_same_price_bids(self):
        """First-in bid at same price gets filled first."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00, qty=5, order_id="B1",
                                     trader_id="first", timestamp=1))
        lob.add_order(make_limit_bid(99.00, qty=5, order_id="B2",
                                     trader_id="second", timestamp=2))

        trades = lob.add_order(make_market_sell(qty=5, order_id="MS1"))

        assert len(trades) == 1
        assert trades[0].buyer_id == "first"

    def test_price_priority_before_time_priority(self):
        """Better price always gets filled before worse price, regardless of time."""
        lob = LimitOrderBook()
        # A1 at $101 arrives FIRST, but A2 at $100 is better price for a buyer
        lob.add_order(make_limit_ask(101.00, qty=5, order_id="A1",
                                     trader_id="worse", timestamp=1))
        lob.add_order(make_limit_ask(100.00, qty=5, order_id="A2",
                                     trader_id="better", timestamp=2))

        trades = lob.add_order(make_market_buy(qty=5, order_id="MB1"))

        assert len(trades) == 1
        assert trades[0].price == 100.00  # better price wins
        assert trades[0].seller_id == "better"

    def test_fifo_partial_fill_preserves_queue_position(self):
        """Partially filling the front order doesn't skip to the next."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=10, order_id="A1",
                                     trader_id="first"))
        lob.add_order(make_limit_ask(100.00, qty=10, order_id="A2",
                                     trader_id="second"))

        # Buy 7 → partially fills A1 (10→3), doesn't touch A2
        trades = lob.add_order(make_market_buy(qty=7, order_id="MB1"))

        assert len(trades) == 1
        assert trades[0].quantity == 7
        assert trades[0].seller_id == "first"

        # A1 has 3 remaining, A2 still full at 10 → total 13
        levels = lob.ask_levels()
        assert levels[0] == (100.00, 13)

    def test_fifo_spans_multiple_fills(self):
        """Buy 15 fills: 10 from A1 (first), then 5 from A2 (second)."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=10, order_id="A1",
                                     trader_id="first"))
        lob.add_order(make_limit_ask(100.00, qty=10, order_id="A2",
                                     trader_id="second"))

        trades = lob.add_order(make_market_buy(qty=15, order_id="MB1"))

        assert len(trades) == 2
        assert trades[0].seller_id == "first"
        assert trades[0].quantity == 10
        assert trades[1].seller_id == "second"
        assert trades[1].quantity == 5


# ═════════════════════════════════════════════════════════════════════════════
# 6. Order Cancellation
# ═════════════════════════════════════════════════════════════════════════════

class TestOrderCancellation:
    """Test cancel_order functionality."""

    def test_cancel_existing_bid(self):
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00, order_id="B1"))
        assert lob.cancel_order("B1") is True
        assert lob.best_bid is None
        assert "B1" not in lob._order_map

    def test_cancel_existing_ask(self):
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(101.00, order_id="A1"))
        assert lob.cancel_order("A1") is True
        assert lob.best_ask is None

    def test_cancel_nonexistent_returns_false(self):
        lob = LimitOrderBook()
        assert lob.cancel_order("DOES_NOT_EXIST") is False

    def test_double_cancel_returns_false(self):
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00, order_id="B1"))
        assert lob.cancel_order("B1") is True
        assert lob.cancel_order("B1") is False  # already gone

    def test_cancel_removes_only_target_order(self):
        """Cancelling one order at a price level leaves others intact."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00, qty=5, order_id="B1"))
        lob.add_order(make_limit_bid(99.00, qty=8, order_id="B2"))

        lob.cancel_order("B1")

        assert lob.best_bid == 99.00
        levels = lob.bid_levels()
        assert levels[0] == (99.00, 8)  # only B2 remains
        assert "B1" not in lob._order_map
        assert "B2" in lob._order_map

    def test_cancel_cleans_up_empty_price_level(self):
        """Cancelling the last order at a price level removes the level entirely."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00, order_id="B1"))
        lob.add_order(make_limit_bid(98.00, order_id="B2"))

        lob.cancel_order("B1")

        assert lob.best_bid == 98.00
        assert len(lob.bid_levels()) == 1

    def test_cancel_then_re_add_at_same_price(self):
        """After cancelling, a new order at the same price works correctly."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=5, order_id="A1"))
        lob.cancel_order("A1")
        lob.add_order(make_limit_ask(100.00, qty=3, order_id="A2"))
        assert lob.best_ask == 100.00
        levels = lob.ask_levels()
        assert levels[0] == (100.00, 3)


# ═════════════════════════════════════════════════════════════════════════════
# 7. Order Expiry (TTL)
# ═════════════════════════════════════════════════════════════════════════════

class TestOrderExpiry:
    """Test the expire_orders (TTL) mechanism."""

    def test_fresh_orders_not_expired(self):
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00, order_id="B1", timestamp=10))
        removed = lob.expire_orders(current_tick=15, max_age=10)
        assert removed == 0
        assert lob.best_bid == 99.00

    def test_old_orders_expired(self):
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00, order_id="B1", timestamp=1))
        removed = lob.expire_orders(current_tick=20, max_age=10)
        assert removed == 1
        assert lob.best_bid is None

    def test_mixed_ages_selective_expiry(self):
        """Only orders older than max_age are removed."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00, order_id="B_old", timestamp=1))
        lob.add_order(make_limit_bid(98.00, order_id="B_new", timestamp=15))

        removed = lob.expire_orders(current_tick=20, max_age=10)

        assert removed == 1
        assert "B_old" not in lob._order_map
        assert "B_new" in lob._order_map
        assert lob.best_bid == 98.00

    def test_expiry_cleans_ask_side(self):
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(101.00, order_id="A1", timestamp=1))
        lob.add_order(make_limit_ask(102.00, order_id="A2", timestamp=1))
        removed = lob.expire_orders(current_tick=100, max_age=50)
        assert removed == 2
        assert lob.best_ask is None

    def test_boundary_condition_exact_age(self):
        """Order at exactly max_age should NOT be expired (only strictly older)."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00, order_id="B1", timestamp=10))
        # current_tick - timestamp = 20 - 10 = 10, max_age = 10
        # condition is (current_tick - timestamp) > max_age → 10 > 10 → False
        removed = lob.expire_orders(current_tick=20, max_age=10)
        assert removed == 0
        assert lob.best_bid == 99.00


# ═════════════════════════════════════════════════════════════════════════════
# 8. Trade Record Correctness
# ═════════════════════════════════════════════════════════════════════════════

class TestTradeRecords:
    """Verify Trade objects have correct metadata."""

    def test_trade_ids_unique(self):
        """Each trade should have a unique trade_id."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=5, order_id="A1"))
        lob.add_order(make_limit_ask(101.00, qty=5, order_id="A2"))
        lob.add_order(make_market_buy(qty=10, order_id="MB1"))

        ids = [t.trade_id for t in lob.trades]
        assert len(ids) == len(set(ids))  # all unique

    def test_aggressor_side_buy(self):
        """When a buy crosses, aggressor_side should be 'bid'."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, order_id="A1"))
        trades = lob.add_order(make_market_buy(qty=10, order_id="MB1"))
        assert trades[0].aggressor_side == "bid"

    def test_aggressor_side_sell(self):
        """When a sell crosses, aggressor_side should be 'ask'."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(100.00, order_id="B1"))
        trades = lob.add_order(make_market_sell(qty=10, order_id="MS1"))
        assert trades[0].aggressor_side == "ask"

    def test_buyer_seller_ids_correct(self):
        """buyer_id and seller_id should reflect the actual participants."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, order_id="A1", trader_id="alice"))
        trades = lob.add_order(make_market_buy(qty=5, order_id="MB1",
                                                trader_id="bob"))

        assert trades[0].buyer_id == "bob"
        assert trades[0].seller_id == "alice"

    def test_trade_timestamp_is_aggressor_timestamp(self):
        """Trade timestamp should be the aggressor's timestamp."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, order_id="A1", timestamp=1))
        trades = lob.add_order(make_market_buy(qty=5, order_id="MB1",
                                                timestamp=42))
        assert trades[0].timestamp == 42  # aggressor's timestamp

    def test_trade_notional_property(self):
        """Trade.notional should be price × quantity."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=7, order_id="A1"))
        trades = lob.add_order(make_market_buy(qty=7, order_id="MB1"))
        assert trades[0].notional == 700.00

    def test_trades_appended_to_lob(self):
        """lob.trades should accumulate all trades across multiple operations."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=5, order_id="A1"))
        lob.add_order(make_limit_ask(101.00, qty=5, order_id="A2"))

        lob.add_order(make_market_buy(qty=5, order_id="MB1"))
        assert len(lob.trades) == 1

        lob.add_order(make_market_buy(qty=5, order_id="MB2"))
        assert len(lob.trades) == 2


# ═════════════════════════════════════════════════════════════════════════════
# 9. Book Snapshot
# ═════════════════════════════════════════════════════════════════════════════

class TestBookSnapshot:
    """Test get_snapshot captures correct state."""

    def test_snapshot_captures_current_state(self):
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00, qty=10, order_id="B1"))
        lob.add_order(make_limit_ask(101.00, qty=7, order_id="A1"))

        snap = lob.get_snapshot(timestamp=5)

        assert snap.timestamp == 5
        assert snap.best_bid == 99.00
        assert snap.best_ask == 101.00
        assert snap.mid_price == 100.00
        assert snap.spread == 2.00
        assert snap.bid_depth == 10
        assert snap.ask_depth == 7

    def test_snapshot_appended_to_list(self):
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00, order_id="B1"))
        lob.add_order(make_limit_ask(101.00, order_id="A1"))

        lob.get_snapshot(timestamp=1)
        lob.get_snapshot(timestamp=2)
        assert len(lob.snapshots) == 2

    def test_snapshot_empty_book(self):
        lob = LimitOrderBook()
        snap = lob.get_snapshot(timestamp=0)
        assert snap.best_bid is None
        assert snap.best_ask is None
        assert snap.mid_price is None
        assert snap.spread is None
        assert snap.bid_depth == 0
        assert snap.ask_depth == 0


# ═════════════════════════════════════════════════════════════════════════════
# 10. Edge Cases & Stress Tests
# ═════════════════════════════════════════════════════════════════════════════

class TestEdgeCases:
    """Corner cases that a robust matching engine must handle."""

    def test_single_share_orders(self):
        """qty=1 orders should work correctly."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=1, order_id="A1"))
        trades = lob.add_order(make_limit_bid(100.00, qty=1, order_id="B1"))
        assert len(trades) == 1
        assert trades[0].quantity == 1
        assert lob.best_bid is None
        assert lob.best_ask is None

    def test_many_small_fills(self):
        """One large order fills many small resting orders."""
        lob = LimitOrderBook()
        for i in range(50):
            lob.add_order(make_limit_ask(100.00, qty=1,
                                         order_id=f"A{i}", trader_id=f"t{i}"))

        trades = lob.add_order(make_market_buy(qty=50, order_id="MB1"))
        assert len(trades) == 50
        assert sum(t.quantity for t in trades) == 50
        assert lob.best_ask is None

    def test_order_map_consistency_after_fills(self):
        """_order_map should only contain orders still resting in the book."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=5, order_id="A1"))
        lob.add_order(make_limit_ask(100.00, qty=5, order_id="A2"))

        # Fill A1 completely, leave A2
        lob.add_order(make_market_buy(qty=5, order_id="MB1"))

        assert "A1" not in lob._order_map  # fully filled → removed
        assert "A2" in lob._order_map       # still resting

    def test_self_trade_is_allowed(self):
        """Same trader_id on both sides — the engine doesn't prevent self-trade.
        (In production you'd add a self-trade check, but our engine is simple.)"""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=5, order_id="A1",
                                     trader_id="same"))

        trades = lob.add_order(make_limit_bid(100.00, qty=5, order_id="B1",
                                              trader_id="same"))
        # Self-trade occurs — this documents current behavior
        assert len(trades) == 1
        assert trades[0].buyer_id == "same"
        assert trades[0].seller_id == "same"

    def test_bid_ask_depth_with_multiple_levels(self):
        """Total depth sums across all price levels."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_bid(99.00, qty=10, order_id="B1"))
        lob.add_order(make_limit_bid(98.00, qty=20, order_id="B2"))
        lob.add_order(make_limit_bid(97.00, qty=30, order_id="B3"))

        snap = lob.get_snapshot()
        assert snap.bid_depth == 60  # 10 + 20 + 30

    def test_rapid_add_cancel_sequence(self):
        """Rapid add/cancel should leave the book clean."""
        lob = LimitOrderBook()
        for i in range(100):
            oid = f"order_{i}"
            lob.add_order(make_limit_bid(99.00, qty=1, order_id=oid))
            lob.cancel_order(oid)

        assert lob.best_bid is None
        assert len(lob._order_map) == 0

    def test_fill_then_cancel_filled_order_returns_false(self):
        """Trying to cancel an order that was already filled returns False."""
        lob = LimitOrderBook()
        lob.add_order(make_limit_ask(100.00, qty=5, order_id="A1"))
        lob.add_order(make_market_buy(qty=5, order_id="MB1"))  # fills A1

        assert lob.cancel_order("A1") is False  # already gone

    def test_large_book_depth_query(self):
        """bid_levels() / ask_levels() return all levels in correct order."""
        lob = LimitOrderBook()
        prices = [100 + i * 0.01 for i in range(20)]
        for i, p in enumerate(prices):
            lob.add_order(make_limit_ask(p, qty=i + 1, order_id=f"A{i}"))

        levels = lob.ask_levels()
        assert len(levels) == 20
        # Prices should be ascending (best first for asks)
        for i in range(len(levels) - 1):
            assert levels[i][0] < levels[i + 1][0]
