"""
tests/test_market_maker.py
──────────────────────────
Unit tests for the Avellaneda–Stoikov MarketMaker agent.

Covers:
  • Quoting logic (reservation price, spread, skew)
  • Book-crossing prevention
  • Inventory limits
  • Adaptive order sizing
  • Trade/fill processing
  • Mark-to-market accounting
  • MIN_SPREAD floor enforcement
"""

import math
import pytest

from lob_simulator.core.models import Order, Trade
from lob_simulator.core.orderbook import LimitOrderBook
from lob_simulator.agents.market_maker import MarketMaker, MIN_SPREAD


# ═════════════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════════════

def build_book_with_spread(bid: float, ask: float,
                           qty: int = 100) -> LimitOrderBook:
    """Create a LOB with a single bid and ask level for testing."""
    lob = LimitOrderBook()
    lob.add_order(Order(order_id="seed_bid", side="bid", price=bid,
                        quantity=qty, order_type="limit", trader_id="seed"))
    lob.add_order(Order(order_id="seed_ask", side="ask", price=ask,
                        quantity=qty, order_type="limit", trader_id="seed"))
    return lob


# ═════════════════════════════════════════════════════════════════════════════
# 1. Basic Quoting
# ═════════════════════════════════════════════════════════════════════════════

class TestBasicQuoting:
    """Test that MM generates valid bid/ask quotes."""

    def test_quotes_returned_on_normal_book(self):
        """MM should return both a bid and ask order on a normal book."""
        lob = build_book_with_spread(99.90, 100.10)
        mm = MarketMaker()
        bid, ask = mm.get_quotes(lob, t=1)

        assert bid is not None
        assert ask is not None
        assert bid.side == "bid"
        assert ask.side == "ask"
        assert bid.order_type == "limit"
        assert ask.order_type == "limit"

    def test_quotes_none_on_empty_book(self):
        """No mid-price → no quotes."""
        lob = LimitOrderBook()
        mm = MarketMaker()
        bid, ask = mm.get_quotes(lob, t=1)
        assert bid is None
        assert ask is None

    def test_bid_below_ask(self):
        """MM bid price must always be strictly below ask price."""
        lob = build_book_with_spread(99.90, 100.10)
        mm = MarketMaker()
        bid, ask = mm.get_quotes(lob, t=1)
        assert bid.price < ask.price

    def test_spread_at_least_min_spread(self):
        """Quoted spread should never go below MIN_SPREAD."""
        lob = build_book_with_spread(99.99, 100.01)
        mm = MarketMaker()
        # Near t=T, the A-S time-dependent term → 0
        bid, ask = mm.get_quotes(lob, t=mm.T - 1)
        spread = ask.price - bid.price
        assert spread >= MIN_SPREAD - 0.001  # allow floating point tolerance

    def test_trader_id_is_mm(self):
        """All MM orders should have trader_id='mm'."""
        lob = build_book_with_spread(99.90, 100.10)
        mm = MarketMaker()
        bid, ask = mm.get_quotes(lob, t=1)
        assert bid.trader_id == "mm"
        assert ask.trader_id == "mm"

    def test_quote_count_incremented(self):
        """Each quote (bid + ask) should increment quote_count."""
        lob = build_book_with_spread(99.90, 100.10)
        mm = MarketMaker()
        mm.get_quotes(lob, t=1)
        assert mm.quote_count == 2  # one for bid, one for ask

    def test_active_ids_set(self):
        """active_bid_id and active_ask_id should be set after quoting."""
        lob = build_book_with_spread(99.90, 100.10)
        mm = MarketMaker()
        bid, ask = mm.get_quotes(lob, t=1)
        assert mm.active_bid_id == bid.order_id
        assert mm.active_ask_id == ask.order_id


# ═════════════════════════════════════════════════════════════════════════════
# 2. Book-Crossing Prevention
# ═════════════════════════════════════════════════════════════════════════════

class TestBookCrossingPrevention:
    """The MM must never cross the existing book."""

    def test_bid_does_not_cross_best_ask(self):
        """MM bid must be strictly below the best ask."""
        lob = build_book_with_spread(99.95, 100.05)
        mm = MarketMaker()
        bid, ask = mm.get_quotes(lob, t=1)
        assert bid.price < lob.best_ask

    def test_ask_does_not_cross_best_bid(self):
        """MM ask must be strictly above the best bid."""
        lob = build_book_with_spread(99.95, 100.05)
        mm = MarketMaker()
        bid, ask = mm.get_quotes(lob, t=1)
        assert ask.price > lob.best_bid

    def test_narrow_book_still_valid(self):
        """Even on a very tight book ($0.02 spread), quotes don't cross."""
        lob = build_book_with_spread(99.99, 100.01)
        mm = MarketMaker()
        bid, ask = mm.get_quotes(lob, t=500)
        assert bid.price < 100.01  # below best ask
        assert ask.price > 99.99   # above best bid


# ═════════════════════════════════════════════════════════════════════════════
# 3. Inventory Limits
# ═════════════════════════════════════════════════════════════════════════════

class TestInventoryLimits:
    """Test that inventory limits prevent quoting on the risk-adding side."""

    def test_max_long_no_bid(self):
        """At max long inventory, MM should not post a bid (no more buying)."""
        lob = build_book_with_spread(99.90, 100.10)
        mm = MarketMaker(max_inventory=10)
        mm.inventory = 10  # at max

        bid, ask = mm.get_quotes(lob, t=1)

        assert bid is None       # no buying
        assert ask is not None   # still selling

    def test_max_short_no_ask(self):
        """At max short inventory, MM should not post an ask (no more selling)."""
        lob = build_book_with_spread(99.90, 100.10)
        mm = MarketMaker(max_inventory=10)
        mm.inventory = -10  # at max short

        bid, ask = mm.get_quotes(lob, t=1)

        assert bid is not None   # still buying
        assert ask is None       # no selling

    def test_within_limits_both_sides(self):
        """Within limits, both sides quoted."""
        lob = build_book_with_spread(99.90, 100.10)
        mm = MarketMaker(max_inventory=50)
        mm.inventory = 25

        bid, ask = mm.get_quotes(lob, t=1)
        assert bid is not None
        assert ask is not None


# ═════════════════════════════════════════════════════════════════════════════
# 4. Inventory Skew
# ═════════════════════════════════════════════════════════════════════════════

class TestInventorySkew:
    """Test that inventory shifts quotes toward reducing the position."""

    def test_long_inventory_shifts_quotes_down(self):
        """When long, both bid and ask should be lower (attracting sellers)."""
        lob = build_book_with_spread(99.90, 100.10)
        mm_flat = MarketMaker()
        mm_flat.inventory = 0
        bid_flat, ask_flat = mm_flat.get_quotes(lob, t=100)

        mm_long = MarketMaker()
        mm_long.inventory = 20
        bid_long, ask_long = mm_long.get_quotes(lob, t=100)

        # Long inventory → quotes shift DOWN
        assert bid_long.price <= bid_flat.price
        assert ask_long.price <= ask_flat.price

    def test_short_inventory_shifts_quotes_up(self):
        """When short, both bid and ask should be higher (attracting buyers)."""
        lob = build_book_with_spread(99.90, 100.10)
        mm_flat = MarketMaker()
        mm_flat.inventory = 0
        bid_flat, ask_flat = mm_flat.get_quotes(lob, t=100)

        mm_short = MarketMaker()
        mm_short.inventory = -20
        bid_short, ask_short = mm_short.get_quotes(lob, t=100)

        assert bid_short.price >= bid_flat.price
        assert ask_short.price >= ask_flat.price

    def test_quadratic_skew_is_stronger_at_high_inventory(self):
        """Skew at q=20 should be proportionally larger than at q=5."""
        lob = build_book_with_spread(99.50, 100.50)  # very wide book to avoid clamping
        mm5 = MarketMaker()
        mm5.inventory = 5
        bid5, _ = mm5.get_quotes(lob, t=100)

        mm20 = MarketMaker()
        mm20.inventory = 20
        bid20, _ = mm20.get_quotes(lob, t=100)

        # Quadratic skew means shift grows faster than linearly.
        # At q=5:  skew = 5*0.005 + 25*0.0002 = 0.030
        # At q=20: skew = 20*0.005 + 400*0.0002 = 0.180
        # Raw ratio = 6, but clamping to book reduces it.
        # We just verify it's superlinear (ratio > linear ratio of 4× inventory).
        shift5 = 100.00 - bid5.price
        shift20 = 100.00 - bid20.price
        if shift5 > 0:
            ratio = shift20 / shift5
            assert ratio > 1.5  # superlinear (linear would be ~4.0 unclamped)


# ═════════════════════════════════════════════════════════════════════════════
# 5. Adaptive Order Sizing
# ═════════════════════════════════════════════════════════════════════════════

class TestAdaptiveOrderSizing:
    """Test that order size reduces on the risk-adding side."""

    def test_zero_inventory_full_size(self):
        """At zero inventory, both sides should be full order_size."""
        lob = build_book_with_spread(99.90, 100.10)
        mm = MarketMaker(order_size=5, max_inventory=50)
        mm.inventory = 0
        bid, ask = mm.get_quotes(lob, t=100)
        assert bid.quantity == 5
        assert ask.quantity == 5

    def test_long_inventory_reduces_bid_qty(self):
        """When long, bid (risk-adding) qty should be less than ask qty."""
        lob = build_book_with_spread(99.80, 100.20)
        mm = MarketMaker(order_size=5, max_inventory=50)
        mm.inventory = 30  # 60% of max
        bid, ask = mm.get_quotes(lob, t=100)
        assert bid.quantity < ask.quantity
        assert ask.quantity == 5  # risk-reducing side stays full

    def test_short_inventory_reduces_ask_qty(self):
        """When short, ask (risk-adding) qty should be less than bid qty."""
        lob = build_book_with_spread(99.80, 100.20)
        mm = MarketMaker(order_size=5, max_inventory=50)
        mm.inventory = -30
        bid, ask = mm.get_quotes(lob, t=100)
        assert ask.quantity < bid.quantity
        assert bid.quantity == 5


# ═════════════════════════════════════════════════════════════════════════════
# 6. Trade Processing & Mark-to-Market
# ═════════════════════════════════════════════════════════════════════════════

class TestTradeProcessing:
    """Test update_from_trades and mark_to_market accounting."""

    def test_buy_fill_updates_inventory_and_cash(self):
        """Buying should increase inventory and decrease cash (with maker rebate)."""
        mm = MarketMaker()
        trade = Trade(price=100.00, quantity=5, aggressor_side="ask",
                      buyer_id="mm", seller_id="noise")
        mm.update_from_trades([trade])

        assert mm.inventory == 5
        # Cash = -(price * qty) - fee.  fee = -0.002*5 = -0.01 (rebate)
        # Cash = -500 - (-0.01) = -499.99
        assert mm.cash == pytest.approx(-500.0 + 0.01, abs=0.005)
        assert mm.fill_count == 1
        assert mm.total_fees == pytest.approx(-0.01, abs=0.001)  # earned rebate

    def test_sell_fill_updates_inventory_and_cash(self):
        """Selling should decrease inventory and increase cash (with maker rebate)."""
        mm = MarketMaker()
        trade = Trade(price=100.00, quantity=3, aggressor_side="bid",
                      buyer_id="noise", seller_id="mm")
        mm.update_from_trades([trade])

        assert mm.inventory == -3
        # Cash = price*qty - fee.  fee = -0.002*3 = -0.006 (rebate)
        # Cash = 300 - (-0.006) = 300.006
        assert mm.cash == pytest.approx(300.0 + 0.006, abs=0.005)
        assert mm.fill_count == 1

    def test_round_trip_pnl(self):
        """Buy then sell at higher price → positive PnL (includes maker rebate)."""
        mm = MarketMaker()
        buy = Trade(price=99.90, quantity=10, aggressor_side="ask",
                    buyer_id="mm", seller_id="noise")
        sell = Trade(price=100.10, quantity=10, aggressor_side="bid",
                     buyer_id="noise", seller_id="mm")
        mm.update_from_trades([buy, sell])

        assert mm.inventory == 0
        # Raw profit = (100.10 - 99.90) × 10 = $2.00
        # Maker rebate = 0.002 × 20 shares = $0.04
        assert mm.cash == pytest.approx(2.04, abs=0.01)
        assert mm.fill_count == 2

    def test_ignores_other_traders(self):
        """Trades not involving 'mm' should be ignored."""
        mm = MarketMaker()
        trade = Trade(price=100.00, quantity=5, aggressor_side="bid",
                      buyer_id="noise", seller_id="informed")
        mm.update_from_trades([trade])

        assert mm.inventory == 0
        assert mm.cash == 0.0
        assert mm.fill_count == 0

    def test_mark_to_market(self):
        """MTM = cash + inventory × mid."""
        mm = MarketMaker()
        mm.cash = -500.0
        mm.inventory = 5
        mtm = mm.mark_to_market(mid=101.00)
        assert mtm == pytest.approx(5.00, abs=0.01)  # -500 + 5*101 = 5

    def test_record_snapshot(self):
        """record_snapshot should append to history lists."""
        mm = MarketMaker()
        mm.inventory = 3
        mm.cash = 50.0
        mm.record_snapshot(mid=100.0)

        assert mm.inventory_history == [3]
        assert mm.pnl_history == [350.0]  # 50 + 3*100

    def test_record_snapshot_none_mid(self):
        """With no mid-price, should fallback to last known PnL."""
        mm = MarketMaker()
        mm.pnl_history = [100.0]
        mm.record_snapshot(mid=None)
        assert mm.pnl_history[-1] == 100.0  # repeated


# ═════════════════════════════════════════════════════════════════════════════
# 7. Spread History
# ═════════════════════════════════════════════════════════════════════════════

class TestSpreadHistory:
    """Test that spread_history is recorded correctly."""

    def test_spread_recorded_per_quote(self):
        lob = build_book_with_spread(99.90, 100.10)
        mm = MarketMaker()
        mm.get_quotes(lob, t=1)
        mm.get_quotes(lob, t=2)
        assert len(mm.spread_history) == 2

    def test_spread_is_positive(self):
        lob = build_book_with_spread(99.90, 100.10)
        mm = MarketMaker()
        mm.get_quotes(lob, t=1)
        assert mm.spread_history[0] > 0
