# LOB Simulator — Limit Order Book with Avellaneda–Stoikov Market Maker

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-94%20passed-1D9E75)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A discrete-time **Limit Order Book (LOB) simulator** that models price-time priority matching, noise-driven order flow, and informed trading. At its core sits a **market-making agent** that quotes bid and ask prices using the **Avellaneda–Stoikov (2008) optimal quoting framework**, dynamically managing inventory risk in a stochastic environment.

The simulator produces publication-quality analytics — PnL curves, inventory paths, spread dynamics, microstructure decomposition, and order-book depth snapshots — to evaluate market-maker performance under realistic conditions.

---

## Sample Output

### Market Maker Performance (4-panel dashboard)

<p align="center">
  <img src="results/mm_results.png" width="100%" alt="Market Maker Performance Dashboard"/>
</p>

### Microstructure Analysis — PnL Decomposition

<p align="center">
  <img src="results/microstructure.png" width="100%" alt="Microstructure PnL Decomposition"/>
</p>

### Order Book Depth Snapshot

<p align="center">
  <img src="results/orderbook_depth.png" width="60%" alt="Order Book Depth"/>
</p>

### Parameter Sensitivity Analysis

<p align="center">
  <img src="results/sensitivity_analysis.png" width="100%" alt="Sensitivity Analysis"/>
</p>

### Multi-Seed Robustness Analysis (20/20 profitable)

<p align="center">
  <img src="results/robustness.png" width="100%" alt="Robustness Analysis — 20 Seeds"/>
</p>

---

## Key Results

| Metric | Value |
|--------|-------|
| **Final PnL** | +$93.82 |
| **Sharpe Ratio (annualised)** | 48.96 |
| **Max Drawdown** | -$12.47 |
| **Win Rate (20 seeds)** | 100% |
| **Avg Inventory** | 3.7 shares |
| **Maker Fee Rebate** | +$4.64/run |
| **Matching Engine** | 1.2M ops/sec |
| **Spread Capture PnL** | +$225.94 |
| **Inventory PnL** | -$132.13 |

---

## Installation & Usage

```bash
# 1. Clone the repository
git clone https://github.com/Gunjan7704/lob-simulator.git
cd lob-simulator

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the main simulation
python run_simulation.py

# 4. Run unit tests (94 tests)
python -m pytest tests/ -v
```

### Analysis Scripts

```bash
python analysis/sensitivity.py           # Parameter sensitivity sweep (260 runs)
python analysis/robustness.py --seeds 50 # Multi-seed robustness analysis
python analysis/benchmark.py             # Matching engine performance benchmark
```

### Output Files

| File | Description |
|------|-------------|
| `results/mm_results.png` | 4-panel dashboard: reference price, PnL, inventory, quoted spread |
| `results/orderbook_depth.png` | Bid/ask depth by price level |
| `results/microstructure.png` | PnL decomposition waterfall + per-fill realized half-spread distribution |
| `results/sensitivity_analysis.png` | PnL, Sharpe, Avg Inventory vs γ, κ, σ, informed fraction |
| `results/robustness.png` | PnL distribution + PnL vs market direction scatter |
| `results/sensitivity_data.csv` | Raw data for all sensitivity sweep runs |
| `results/robustness.csv` | Per-seed metrics for all robustness runs |

---

## Project Structure

```
lob_simulator/
├── core/
│   ├── models.py              # Order, Trade, BookSnapshot dataclasses
│   ├── orderbook.py           # LimitOrderBook (SortedDict + deque FIFO)
│   └── matching.py            # Price-time priority matching engine
├── simulation/
│   ├── market_sim.py          # GBM reference price + Poisson noise orders
│   └── informed_trader.py     # Lookahead-based informed trader
├── agents/
│   └── market_maker.py        # Avellaneda–Stoikov market maker
└── analytics/
    ├── metrics.py             # PnL, Sharpe, drawdown, fill rate, fees
    └── visualizer.py          # Matplotlib dark-theme dashboards
tests/
├── test_matching.py           # 72 tests: matching engine + order book
└── test_market_maker.py       # 22 tests: MM quoting, fills, accounting
analysis/
├── sensitivity.py             # Parameter sweep (γ, κ, σ, informed fraction)
├── microstructure.py          # Realized spread, adverse selection, PnL decomposition
├── robustness.py              # Multi-seed robustness analysis with CSV export
└── benchmark.py               # Matching engine performance benchmark (ops/sec)
config.py                      # All tunable simulation parameters
run_simulation.py              # Entry point
```

---

## Architecture

```
run_simulation.py
    │
    ├── LimitOrderBook              ← Price-time priority matching engine
    │       └── matching.py         ← Bid/ask crossing + partial fills
    │
    ├── MarketSimulator             ← GBM reference price + noise orders
    │
    ├── MarketMaker                 ← Avellaneda–Stoikov quoting
    │       └── cancel → quote → update_from_trades → record_snapshot
    │
    ├── InformedTrader              ← Peeks ahead on GBM price path
    │
    └── Analytics
            ├── compute_metrics         → Summary statistics
            ├── plot_results            → 4-panel dashboard
            ├── plot_orderbook_depth    → Depth chart
            └── compute_microstructure  → Realized spread + PnL decomposition
```

**Data structures:**
- **Price levels**: `SortedDict` → O(log N) insert/peek/remove
- **FIFO queues**: `deque` → O(1) append/popleft per price level
- **Order lookup**: `dict` → O(1) cancel by order ID

**Performance:** 1.2M inserts/sec, 350K matches/sec, full 1000-tick simulation in 0.06s.

---

## Configuration Parameters

All tunables live in [`config.py`](config.py) as plain constants.

### Price / Market Structure

| Parameter | Default | Description |
|-----------|---------|-------------|
| `INITIAL_PRICE` | `100.0` | Starting mid-price in dollars. |
| `TICK_SIZE` | `0.01` | Minimum price increment. All quotes are rounded to this grid. |
| `SIGMA` | `0.001` | Per-tick volatility of the GBM reference price. Higher → more volatile market. |
| `N_TICKS` | `1000` | Total number of simulation steps. |

### Noise / Liquidity Traders

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ORDER_RATE` | `5.0` | Average noise orders per tick (Poisson λ). Higher → more liquid market. |
| `MKT_ORDER_PROB` | `0.3` | Fraction of noise orders that are market orders (immediately executable). |
| `ORDER_TTL` | `50` | Noise limit orders expire after this many ticks. |

### Market Maker (Avellaneda–Stoikov)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MM_GAMMA` (γ) | `0.05` | **Risk aversion.** Higher → wider spreads, faster inventory mean-reversion. |
| `MM_KAPPA` (κ) | `10.0` | **Order arrival intensity.** Higher → tighter optimal spread. |
| `MM_ORDER_SIZE` | `5` | Base shares quoted per side. Adaptive sizing reduces this as inventory grows. |
| `MM_MAX_INVENTORY` | `50` | Hard position limit. Stops quoting on the risk-adding side at the limit. |

### Exchange Fee Model

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MAKER_FEE` | `-0.002` | Per-share fee for liquidity providers (negative = rebate). |
| `TAKER_FEE` | `+0.003` | Per-share fee charged to aggressors. |

### Informed Trader

| Parameter | Default | Description |
|-----------|---------|-------------|
| `INFORMED_FRACTION` | `0.1` | Probability the informed trader acts each tick. |
| `INFORMED_LOOKAHEAD` | `5` | Ticks ahead the informed trader can see. Trades when expected move > spread. |

---

## Avellaneda–Stoikov Equations

The market maker uses the **Avellaneda–Stoikov (2008)** optimal quoting framework. At each tick *t*, with inventory *q* and remaining time *(T − t)*:

### 1. Reservation Price

```
r = mid − q · γ · σ² · (T − t)
```

The market maker's **indifference price** — when long (q > 0), it drops below mid (eager to sell); when short (q < 0), it rises above mid (eager to buy).

### 2. Optimal Half-Spread

```
δ = (γ · σ² · (T − t)) / 2  +  (1/γ) · ln(1 + γ/κ)
```

Balances two forces:
- **Inventory risk** (first term) — wider when volatility is high or time remaining is long.
- **Adverse selection** (second term) — wider when order arrivals are infrequent (low κ).

### 3. Inventory Skew (Quadratic)

```
skew = q · tick_size · 0.5  +  q · |q| · 0.0002
```

Shifts both quotes toward reducing inventory. Linear at low |q|, quadratic acceleration at high |q|.

### 4. Final Quotes

```
bid = r − δ − skew       (rounded to nearest half-tick)
ask = r + δ − skew       (rounded to nearest half-tick)
```

**Safety constraints:**
- **Book-crossing prevention**: `bid ≤ best_ask − tick_size`, `ask ≥ best_bid + tick_size`
- **Minimum spread floor**: `spread ≥ $0.04` (prevents collapse as t → T)
- **Adaptive sizing**: Risk-adding side reduces to 0 at 80% of max inventory
- **Hard limits**: No bid when `inventory ≥ max`, no ask when `inventory ≤ −max`

---

## Output Metrics

### Performance Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **Final PnL** | `cash + inventory × mid` | Total mark-to-market profit/loss. |
| **Sharpe Ratio** | `mean(ΔPnL) / std(ΔPnL) × √(252×390)` | Annualised risk-adjusted return. Values > 2 are strong. |
| **Max Drawdown** | `min(PnL_t − peak_t)` | Worst peak-to-trough decline. |
| **Fill Rate** | `fills / quotes` | What fraction of quotes got filled. |
| **Maker Fee Rebate** | `−total_fees` | Earnings from exchange maker rebates. |

### Microstructure Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **Realized half-spread** | `side_sign × (fill_price − mid_at_fill)` | How much spread the MM captured per share. |
| **Adverse selection** | `side_sign × (mid₊₁₀ − mid_at_fill)` | Mid-price movement against MM after fill. |
| **Spread capture PnL** | `Σ(qty × realized_hs × 2)` | Dollar PnL from spread capturing ("market-making" component). |
| **Inventory PnL** | `total_pnl − spread_pnl` | Dollar PnL from holding inventory ("directional" component). |

---

## Test Coverage

**94 unit tests** covering all critical paths (`python -m pytest tests/ -v`):

| Category | Tests | What It Covers |
|----------|-------|----------------|
| Empty book | 7 | Sentinel values (None) for bid/ask/mid/spread |
| Resting insertion | 10 | Non-crossing limits rest correctly, levels sorted |
| Limit matching | 8 | Full fills, partial fills, multi-level sweeps |
| Market orders | 6 | Sweeps, partial fills, no-rest for unfilled remainder |
| Price-time priority | 5 | FIFO within same level, price priority across levels |
| Cancellation | 7 | Cancel by ID, double-cancel, level cleanup |
| Order expiry | 5 | TTL-based removal, boundary conditions |
| Trade records | 7 | Correct price/qty/aggressor/buyer/seller/timestamp |
| MM quoting | 22 | Book-crossing, skew, adaptive sizing, fee accounting |
| Edge cases | 8 | Single-share, 50-order sweep, self-trade, rapid add/cancel |

---

## References

- Avellaneda, M. & Stoikov, S. (2008). *High-frequency trading in a limit order book.* Quantitative Finance, 8(3), 217-224.
- Guéant, O., Lehalle, C.A. & Fernandez-Tapia, J. (2013). *Dealing with the inventory risk: a solution to the market making problem.* Mathematics and Financial Economics, 7(4), 477-507.
- Madhavan, A. (2000). *Market microstructure: A survey.* Journal of Financial Markets, 3(3), 205-258.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
