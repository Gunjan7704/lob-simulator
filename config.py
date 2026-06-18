# ──────────────────────────────────────────────────────────────────────────────
# LOB Simulator — Global Configuration
# ──────────────────────────────────────────────────────────────────────────────

# ── Price / Market Structure ─────────────────────────────────────────────────
INITIAL_PRICE       = 100.0       # Starting mid-price ($)
TICK_SIZE           = 0.01        # Minimum price increment ($)
SIGMA               = 0.001       # GBM volatility per tick

# ── Simulation Length ────────────────────────────────────────────────────────
N_TICKS             = 1000        # Total simulation steps

# ── Noise / Liquidity Traders ────────────────────────────────────────────────
ORDER_RATE          = 5.0         # Avg noise orders per tick (Poisson λ)
MKT_ORDER_PROB      = 0.3         # Fraction of noise orders that are market orders
ORDER_TTL           = 50          # Noise limit orders expire after this many ticks

# ── Market Maker (Avellaneda–Stoikov) ────────────────────────────────────────
MM_GAMMA            = 0.05        # Risk aversion (γ)
MM_KAPPA            = 10.0        # Order arrival rate parameter (κ)
MM_ORDER_SIZE       = 5           # Shares per MM quote (each side)
MM_MAX_INVENTORY    = 50          # Hard position limit (absolute value, shares)

# ── Exchange Fee Model ───────────────────────────────────────────────────
# Maker/taker fee schedule (per share, in dollars)
# Negative = rebate (maker earns), Positive = fee (taker pays)
# Typical US equity: maker rebate ≈ -$0.002, taker fee ≈ +$0.003
MAKER_FEE           = -0.002      # Rebate per share to liquidity providers
TAKER_FEE           =  0.003      # Fee per share charged to aggressors

# ── Informed Trader ──────────────────────────────────────────────────────────
INFORMED_FRACTION   = 0.1         # Probability informed trader acts each tick
INFORMED_LOOKAHEAD  = 5           # Ticks ahead the informed trader can see

# ── Output ───────────────────────────────────────────────────────────────────
OUTPUT_DIR          = "results"
SEED                = 42
