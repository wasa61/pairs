"""
Single-file smoke-test runner for hybrid-frequency ETF pair trading.

Goal
----
Use DAILY bars for the parameter layer:
    - train / rerank windows
    - beta / alpha / spread mean / spread std snapshots
    - pair robust ranking

Use INTRADAY bars for the execution layer:
    - entry / exit signal evaluation
    - trade prices
    - PnL accounting

This is intentionally simpler than the 3-step cache flow:
    s1_candidate_snapshot_cache.py
    s2_execution_feature_cache.py
    s3_fast_replay_from_execution_cache.py

It is closer to pair_trading_new.py: one command, one run folder, one set of outputs.

Typical usage
-------------
python hybrid_pair_trading_new.py --config cfg_hybrid.py --overwrite

Quick smoke test:
python hybrid_pair_trading_new.py --config cfg_hybrid.py --max-candidates 200 --n-jobs 1 --overwrite

Important
---------
Your cfg_hybrid.py should normally contain:
    PARAM_FREQ = "1d"
    EXECUTION_FREQ = "5min"
    USE_PARAMETER_SNAPSHOT_FOR_SIGNAL = True

The package function run_sliding_window_robust_validation must be the intraday-ready
version that accepts param_prices/execution_prices and param/execution BarConfig.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import os
import platform
import re
import sys
import traceback
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 250)
pd.set_option("display.width", 240)
pd.set_option("display.max_colwidth", 180)

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

DEFAULT_CONFIG_PATH = None


# =============================================================================
# Embedded cfg_hybrid_fixed.py settings
# =============================================================================
# This single-file runner intentionally embeds the hybrid config so it can run
# without --config. You can still pass --config to override these constants.
# =============================================================================
# Price inputs
# =============================================================================
# Parameter layer: pair selection, rerank snapshots, beta/alpha/spread distribution.
PARAM_PRICE_H5_PATH = Path("ibkr_euronext_etf_data/ibkr_euronext_etf_daily.h5")
PARAM_PRICE_H5_KEY = "etf/close"
PARAM_PRICE_START = "2021-01-01"
PARAM_PRICE_END = None
PARAM_PRICE_MIN_OBS_RATIO = 0.30
PARAM_PRICE_FFILL_LIMIT = 5
PARAM_PRICE_KEEP_MISSING = True

# Execution layer: entry/exit features and PnL accounting.
# For daily-only runs, set this equal to PARAM_PRICE_*.
EXECUTION_PRICE_H5_PATH = Path("ibkr_euronext_etf_data/ibkr_euronext_etf_15m.h5")
EXECUTION_PRICE_H5_KEY = "etf/15m/close"
EXECUTION_PRICE_START = PARAM_PRICE_START
EXECUTION_PRICE_END = None
EXECUTION_PRICE_MIN_OBS_RATIO = 0.10
EXECUTION_PRICE_FFILL_LIMIT = 2
EXECUTION_PRICE_KEEP_MISSING = True

# Backward-compatible aliases.  Older helper code may still look these up.
PRICE_H5_PATH = PARAM_PRICE_H5_PATH
PRICE_H5_KEY = PARAM_PRICE_H5_KEY
PRICE_START = PARAM_PRICE_START
PRICE_END = PARAM_PRICE_END
PRICE_MIN_OBS_RATIO = PARAM_PRICE_MIN_OBS_RATIO
PRICE_FFILL_LIMIT = PARAM_PRICE_FFILL_LIMIT
PRICE_KEEP_MISSING = PARAM_PRICE_KEEP_MISSING

# =============================================================================
# Frequency config
# =============================================================================
PARAM_FREQ = "1d"          # "1d", "5min", "1min", ...
EXECUTION_FREQ = "15min"    # "1d" for daily execution; "5min" for intraday execution.

# Euronext continuous trading is commonly ~78 5-minute bars or ~390 1-minute bars.
PARAM_BARS_PER_DAY = 1
EXECUTION_BARS_PER_DAY = 34

# Signal lag belongs to the execution layer.
# For intraday close-derived signals, 1 means: decision at bar t, execute at bar t+1.
EXECUTION_SIGNAL_LAG_BARS = 1

# For intraday execution, keep raw bar PnL, but compute summary statistics on daily-aggregated PnL.
EXECUTION_SUMMARY_RESAMPLE = "D"     # None for raw bar summary; "D" recommended for intraday.
EXECUTION_SUMMARY_ANNUALIZATION = 252

# Main hybrid mode switch:
# True  = s2 computes execution-bar z-score from frozen parameter snapshot.
# False = s2 can compute rolling execution-bar z-scores.
USE_PARAMETER_SNAPSHOT_FOR_SIGNAL = True

# =============================================================================
# Pair universe / selection results
# =============================================================================
REBUILD_RESULTS = False
SELECTED_PAIRS_CSV = Path("pair_trading/selected_pairs.csv")
RESULTS_SELECTION_END = None
STRICT_OOS_CHECK = False

# If you rebuild pairs elsewhere, keep these here for parameter snapshots / metadata.
SELECTION_START = "2021-01-01"
SELECTION_END = "2024-10-31"
SELECTION_USE_LOG = True

# =============================================================================
# Costs
# =============================================================================
COST_CURRENCY = "EUR"
COST_PRICING_MODE = "fixed"            # fixed 3 EUR/order commission + spread/slippage + borrow
COST_HALF_SPREAD_BPS = 5.0
COST_SLIPPAGE_BPS = 2.0
FIXED_COMMISSION_PER_ORDER_EUR = 3.0
FORCE_FIXED_COMMISSION_EUR = FIXED_COMMISSION_PER_ORDER_EUR
COST_COMMISSION_RATE = 0.0
COST_EXTERNAL_FEES_BPS = 0.0
COST_SHORT_BORROW_FEE_ANNUAL_BPS = 175.0
COST_MARGIN_FINANCING_ANNUAL_BPS = 0.0
# Explicit safety multiplier for short-borrow accrual.
# Use 1.0 for literal IBKR/per-asset borrow rates.  Set 2.0 only if you
# intentionally want the old conservative research convention.
BORROW_SAFETY_MULTIPLIER = 1.0
BORROW_DAY_COUNT = "calendar"          # recommended for intraday
BORROW_NOTIONAL_PRICE_BASIS = "previous"

ALLOCATED_CAPITAL_PER_PAIR = 8_000.0
COST_REFERENCE_NOTIONAL_PER_LEG_EUR = ALLOCATED_CAPITAL_PER_PAIR / 2

USE_FINAL_ASSET_COST_CSV = True
FINAL_ASSET_COST_CSV = Path("costs/ibkr_final_asset_costs_5000eur.csv")
FINAL_ASSET_COST_CSV_CANDIDATES = [
    FINAL_ASSET_COST_CSV,
    Path("ibkr_euronext_etf_data/ibkr_final_asset_costs_5000eur.csv"),
    Path("ibkr_final_asset_costs_5000eur.csv"),
]
FINAL_ASSET_COST_ASSET_COL = None
FILTER_RESULTS_BY_FINAL_COSTS = False  # keep False unless your selected_pairs require hard cost filtering here
REQUIRE_BOTH_LONG_AND_SHORT_TRADABLE = True
REQUIRE_ASSET_IN_FINAL_COST_CSV = False

# =============================================================================
# Strategy parameters
# =============================================================================
TRAIN_STRATEGY_Z_WINDOW = 126
TEST_STRATEGY_Z_WINDOW = 63
STRATEGY_MEAN_METHOD = "rolling"
STRATEGY_STD_METHOD = "ewm"
STRATEGY_EWM_ADJUST = False

TRAIN_STRATEGY_ENTRY_Z = 2.5
TEST_STRATEGY_ENTRY_Z = 3.0
TRAIN_STRATEGY_EXIT_Z = 0.5
TEST_STRATEGY_EXIT_Z = 0.5
STRATEGY_COST_MULTIPLE = 2.0

TRAIN_EXPECTED_PROFIT_WINDOW = 90
TEST_EXPECTED_PROFIT_WINDOW = 60
EXPECTED_PROFIT_MEAN_METHOD = "rolling"
EXPECTED_PROFIT_EWM_ADJUST = False

# Include expected borrow carry in entry cost gate, aligned with s1 default.
INCLUDE_EXPECTED_BORROW_IN_ENTRY_COST = True

TRAIN_STRATEGY_COINT_CHECK_EVERY_SIGNAL = False
TRAIN_STRATEGY_COINT_LOOKBACK = 126
TRAIN_STRATEGY_COINT_PVALUE_THRESHOLD = 0.05
TRAIN_STRATEGY_COINT_MIN_OBS = 90
TEST_STRATEGY_COINT_CHECK_EVERY_SIGNAL = False
TEST_STRATEGY_COINT_LOOKBACK = 90
TEST_STRATEGY_COINT_PVALUE_THRESHOLD = 0.05
TEST_STRATEGY_COINT_MIN_OBS = 60

# Legacy name, still counted in bars.  For intraday configs, prefer setting *_BARS explicitly.
STRATEGY_MAX_HOLDING_DAYS = 25
STRATEGY_MAX_HOLDING_BARS = EXECUTION_BARS_PER_DAY * 5    # 5 trading days on execution bars
EXPECTED_BORROW_DAYS = 5.0            # calendar days; if None, cost functions can use bar-based proxy
EXPECTED_BORROW_BARS = None

STRATEGY_STOP_LOSS_EUR = 100.0
STRATEGY_STOP_LOSS_PCT_OF_CAPITAL = 0.01
STRATEGY_USE_LOG = True
STRATEGY_ROUNDING = "round"
STRATEGY_FORCE_CLOSE_AT_END_SIGNAL = True
ENGINE_FORCE_CLOSE_AT_END = True
FORCE_CLOSE_AT_TEST_END = True
ENGINE_ROUNDING = STRATEGY_ROUNDING

# =============================================================================
# Walk-forward / candidate cache stage
# =============================================================================
FIRST_TRAIN_START = "2025-07-01"
LAST_TEST_END = None
N_SLIDING_WINDOWS = 1
TRAIN_BARS = 126        # counted in parameter bars
TEST_BARS = 63          # counted in parameter bars
STEP_BARS = 63          # counted in parameter bars
TRAIN_SIGNAL_WARMUP_BARS = 126

# When execution is intraday, this is counted in execution bars.
# For daily parameter + 5min execution, 78*5 means 5 trading days of signal warmup.
TEST_SIGNAL_WARMUP_BARS = EXECUTION_BARS_PER_DAY * 5

RERANK_PAIRS_DURING_TEST = True
RERANK_EVERY_PARAM_BARS = 10
RERANK_LOOKBACK_PARAM_BARS = 126
# Backward-compatible aliases
RERANK_EVERY_BARS = RERANK_EVERY_PARAM_BARS
RERANK_LOOKBACK_BARS = RERANK_LOOKBACK_PARAM_BARS

BETA_LOOKBACK_BARS_FOR_RERANK = 63     # counted in parameter bars
BETA_MIN_OBS_FOR_RERANK = 40
KEEP_OPEN_POSITIONS_ON_RERANK = True
ALLOW_STALE_SIGNAL_ENTRY_ON_RERANK = False

MAX_NORMALIZED_GAP_AT_TRAIN_END = 10.0
MAX_SPREAD_MEAN_SHIFT_STD = 1.5
BETA_STABILITY_LOOKBACK_BARS = 63
MAX_BETA_RELATIVE_CHANGE = 0.30
RECENT_SHOCK_LOOKBACK_BARS = 20
MAX_RECENT_ABS_RETURN = 0.06

TRAIN_N_PAIRS = 5000
TRAIN_SORT_BY = None
TRAIN_ASCENDING = False
TOP_N_FOR_TEST = 500
REQUIRE_TRAIN_ROBUST_FILTER_PASS = False
MAX_ACTIVE_TEST_PAIRS = 5
MAX_ACTIVE_OCCURRENCES_PER_ASSET = 2

N_JOBS = 1
PARALLEL_BACKEND = "loky"
SHOW_PROGRESS = True
STORE_BY_PAIR = False
CONTINUE_ON_ERROR = True
CONTINUE_ON_WINDOW_ERROR = True
KEEP_WINDOW_DETAILS = False

ROBUST_SCORE_WEIGHTS = {
    "pnl": 0.35,
    "sharpe": 0.25,
    "drawdown": 0.20,
    "zero_crossing": 0.10,
    "drift_risk": 0.10,
}
ROBUST_WEIGHT_SETS = {
    "base": ROBUST_SCORE_WEIGHTS,
    "stable": {"pnl": 0.25, "sharpe": 0.30, "drawdown": 0.25, "zero_crossing": 0.10, "drift_risk": 0.10},
    "reversion": {"pnl": 0.25, "sharpe": 0.20, "drawdown": 0.15, "zero_crossing": 0.25, "drift_risk": 0.15},
    "anti_drift": {"pnl": 0.25, "sharpe": 0.25, "drawdown": 0.20, "zero_crossing": 0.10, "drift_risk": 0.20},
}

MIN_ROBUST_NET_PNL = None
MIN_ROBUST_SHARPE = None
MIN_ZERO_CROSSINGS_PER_YEAR = 1.0
USE_ROBUST_FILTERS_AS_HARD_GATE = False
DRIFT_LAST_N_DAYS = 60
CORR_MIN_N = 5
RAW_TOPN_LIST = (10, 20, 50, 100, 200, 300, 500, 750, 1000)
CAPPED_TARGET_N_LIST = (50, 100, 200, 300, 500)
MAX_ASSET_OCCURRENCES = 3

TIME_BLOCKS_DEFAULT = [
    {
        "TIME_BLOCK_NAME": "recent_8q",
        "FIRST_TRAIN_START": FIRST_TRAIN_START,
        "LAST_TEST_END": LAST_TEST_END,
        "N_SLIDING_WINDOWS": N_SLIDING_WINDOWS,
        "TRAIN_BARS": TRAIN_BARS,
        "TEST_BARS": TEST_BARS,
        "STEP_BARS": STEP_BARS,
    }
]

GRIDSEARCH_ROOT_DIR = PROJECT_DIR / "pair_strategy_gridsearch"
GRIDSEARCH_NAME = "hybrid_candidate_cache"
GRIDSEARCH_SKIP_FINISHED = True
GRIDSEARCH_KEEP_WINDOW_DETAILS = False
GRIDSEARCH_SHOW_PROGRESS = False
GRIDSEARCH_CONTINUE_ON_WINDOW_ERROR = True

CANDIDATE_CACHE_GRID_STAGE1 = {
    "TOP_N_FOR_TEST": [250, 500],
    "ROBUST_WEIGHT_SET": ["base", "stable", "anti_drift", "reversion"],
    "RERANK_EVERY_PARAM_BARS": [10],
    "RERANK_LOOKBACK_PARAM_BARS": [60, 90, 180],
    "BETA_LOOKBACK_BARS_FOR_RERANK": [60, 120],
}

CANDIDATE_CACHE_FIXED_STRATEGY_PARAMS = {
    "TEST_STRATEGY_ENTRY_Z": TEST_STRATEGY_ENTRY_Z,
    "TEST_STRATEGY_EXIT_Z": TEST_STRATEGY_EXIT_Z,
    "STRATEGY_COST_MULTIPLE": STRATEGY_COST_MULTIPLE,
    "STRATEGY_MAX_HOLDING_DAYS": STRATEGY_MAX_HOLDING_DAYS,
    "STRATEGY_MAX_HOLDING_BARS": STRATEGY_MAX_HOLDING_BARS,
    "TEST_STRATEGY_Z_WINDOW": TEST_STRATEGY_Z_WINDOW,
    "TEST_EXPECTED_PROFIT_WINDOW": TEST_EXPECTED_PROFIT_WINDOW,
    "TEST_STRATEGY_COINT_LOOKBACK": TEST_STRATEGY_COINT_LOOKBACK,
    "TEST_STRATEGY_COINT_PVALUE_THRESHOLD": TEST_STRATEGY_COINT_PVALUE_THRESHOLD,
}

# =============================================================================
# Step 2 feature cache config
# =============================================================================
CANDIDATE_GRID_DIR = GRIDSEARCH_ROOT_DIR / GRIDSEARCH_NAME
FEATURE_CACHE_FILENAME = "feature_cache"
COINT_CACHE_FILENAME = "coint_cache"
FEATURE_MAX_CANDIDATE_RUNS = None
FEATURE_N_JOBS = 1
FEATURE_PARALLEL_BACKEND = "processes"

# Extend features past window end so fast replay can respect max-holding exits when window-end close is off.
FEATURE_MONITOR_EXTRA_BARS = None  # inferred from FAST_C1_GRID / STRATEGY_MAX_HOLDING_BARS

# Rolling execution z-scores are only used when USE_PARAMETER_SNAPSHOT_FOR_SIGNAL=False.
EXECUTION_Z_WINDOWS = [EXECUTION_BARS_PER_DAY * 2, EXECUTION_BARS_PER_DAY * 5, EXECUTION_BARS_PER_DAY * 10]
EXECUTION_EXPECTED_PROFIT_WINDOWS = [EXECUTION_BARS_PER_DAY * 2, EXECUTION_BARS_PER_DAY * 5]

# Optional coint cache.  Keep off initially; it is expensive on minute bars.
FEATURE_BUILD_COINT_CACHE = False
COINT_LOOKBACKS = [60, 90, 126]

# =============================================================================
# Step 3 fast replay config
# =============================================================================
FAST_REPLAY_OUTPUT_DIR = GRIDSEARCH_ROOT_DIR / "hybrid_fast_replay"
FAST_REPLAY_REQUIRE_FRESH_ENTRY = True
FAST_REPLAY_WAIT_ZERO_AFTER_EXIT = True
FAST_REPLAY_USE_DIRECTIONAL_COST = True
FAST_REPLAY_COINT_GATE_ENABLED = False
FAST_REPLAY_FORCE_CLOSE_AT_WINDOW_END = False
FAST_REPLAY_FORCE_CLOSE_AT_END = True
FAST_REPLAY_SIGNAL_LAG_BARS = EXECUTION_SIGNAL_LAG_BARS
FAST_REPLAY_BORROW_DAY_COUNT = "calendar"
FAST_REPLAY_SAVE_BAR_PNL = True

FAST_C1_GRID = {
    "TEST_STRATEGY_ENTRY_Z": [2.8, 3.0, 3.2, 3.5],
    "STRATEGY_COST_MULTIPLE": [1.5, 2.0, 2.5, 3.0],
    "TEST_STRATEGY_EXIT_Z": [0.3, 0.5, 0.8, 1.0],
    "STRATEGY_MAX_HOLDING_BARS": [EXECUTION_BARS_PER_DAY * 2, EXECUTION_BARS_PER_DAY * 3, EXECUTION_BARS_PER_DAY * 5, EXECUTION_BARS_PER_DAY * 8],
}
FAST_C2_GRID = {
    # Used only if feature cache contains rolling execution z-score columns.
    "EXECUTION_Z_WINDOW": EXECUTION_Z_WINDOWS,
}
FAST_C3_GRID = {
    "TEST_STRATEGY_COINT_LOOKBACK": [60, 90, 126],
    "TEST_STRATEGY_COINT_PVALUE_THRESHOLD": [0.03, 0.05, 0.10],
}
FAST_C4_PORTFOLIO_GRID = {
    "MAX_ACTIVE_TEST_PAIRS": [3, 5, 7, 10],
    "MAX_ACTIVE_OCCURRENCES_PER_ASSET": [1, 2, 3],
}

FIXED_C1_PARAMS = {
    "TEST_STRATEGY_ENTRY_Z": TEST_STRATEGY_ENTRY_Z,
    "STRATEGY_COST_MULTIPLE": STRATEGY_COST_MULTIPLE,
    "TEST_STRATEGY_EXIT_Z": TEST_STRATEGY_EXIT_Z,
    "STRATEGY_MAX_HOLDING_BARS": STRATEGY_MAX_HOLDING_BARS or STRATEGY_MAX_HOLDING_DAYS,
}
FIXED_C2_PARAMS = {"EXECUTION_Z_WINDOW": EXECUTION_Z_WINDOWS[1]}
FIXED_C3_PARAMS = {
    "TEST_STRATEGY_COINT_LOOKBACK": TEST_STRATEGY_COINT_LOOKBACK,
    "TEST_STRATEGY_COINT_PVALUE_THRESHOLD": TEST_STRATEGY_COINT_PVALUE_THRESHOLD,
}
FIXED_C4_PARAMS = {
    "MAX_ACTIVE_TEST_PAIRS": MAX_ACTIVE_TEST_PAIRS,
    "MAX_ACTIVE_OCCURRENCES_PER_ASSET": MAX_ACTIVE_OCCURRENCES_PER_ASSET,
}

FAST_SCORE_WEIGHTS = {
    "net_pnl": 1.00,
    "profit_factor": 0.50,
    "worst_trade": 0.40,
    "cost_drag": 0.30,
    "active_days": 0.20,
    "trade_count_health": 0.20,
}


# =============================================================================
# Single-file smoke-test defaults
# =============================================================================
# These defaults prevent an accidental no-argument run from launching the full
# 8-window / top-500 validation with no visible progress. Use
# --full-config-defaults to use the embedded cfg values exactly.
DEFAULT_SMOKE_MAX_CANDIDATES = 500
DEFAULT_SMOKE_MAX_WINDOWS = 2
DEFAULT_SMOKE_TRAIN_N_PAIRS = 50
DEFAULT_SMOKE_TOP_N_FOR_TEST = 30
DEFAULT_SMOKE_N_JOBS = 1
HYBRID_SIMPLE_RUNS_ROOT_DIR = Path("pair_strategy_runs_hybrid_simple")
SHOW_PROGRESS = True
SHOW_PAIR_PROGRESS = True



# =============================================================================
# Small display / path / serialization helpers
# =============================================================================

def display(obj: Any, max_rows: int = 80) -> None:
    """Notebook-like display for command-line scripts."""
    if isinstance(obj, pd.DataFrame):
        if len(obj) > max_rows:
            print(obj.head(max_rows).to_string(index=False))
            print(f"... [{len(obj)} rows x {len(obj.columns)} columns]")
        else:
            print(obj.to_string(index=False))
    elif isinstance(obj, pd.Series):
        print(obj.to_string())
    else:
        print(obj)


def log(msg: str) -> None:
    """Timestamped progress log with flush=True for long CLI runs."""
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def hdf_keys(path: Path) -> list[str]:
    try:
        with pd.HDFStore(path, mode="r") as store:
            return list(store.keys())
    except Exception:
        return []


def call_with_supported_kwargs(func: Any, **kwargs: Any) -> Any:
    """Call package function while dropping unsupported kwargs for version compatibility."""
    try:
        sig = inspect.signature(func)
        has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kwargs:
            return func(**kwargs)
        allowed = set(sig.parameters)
        dropped = sorted(k for k in kwargs if k not in allowed)
        if dropped:
            log(f"[KWARG FILTER] dropping unsupported kwargs: {dropped}")
        return func(**{k: v for k, v in kwargs.items() if k in allowed})
    except (TypeError, ValueError):
        # If signature inspection fails, try direct call.
        return func(**kwargs)


def project_path(path: str | Path | None) -> Path | None:
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else PROJECT_DIR / p


def first_existing_path(candidates: Iterable[str | Path | None]) -> Path | None:
    for cand in candidates:
        if cand is None:
            continue
        p = project_path(cand)
        if p is not None and p.exists():
            return p
    return None


def safe_run_name_part(x: Any, max_len: int = 180, default: str = "run") -> str:
    s = re.sub(r"[^0-9a-zA-Z_.=-]+", "_", str(x)).strip("_")
    return (s[:max_len] or default)


def _json_safe(x: Any) -> Any:
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, (pd.Timestamp, datetime)):
        if pd.isna(x):
            return None
        return pd.Timestamp(x).isoformat()
    if isinstance(x, np.generic):
        return _json_safe(x.item())
    if isinstance(x, float):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    if isinstance(x, Mapping):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_json_safe(v) for v in x]
    try:
        json.dumps(x)
        return x
    except TypeError:
        return repr(x)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(obj), indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def first_existing_col(df: pd.DataFrame, names: Iterable[str]) -> str | None:
    lower = {str(c).lower(): c for c in df.columns}
    for n in names:
        key = str(n).lower()
        if key in lower:
            return lower[key]
    return None


# =============================================================================
# Config loader
# =============================================================================

def load_external_config(config_path: str | Path | None = None) -> dict[str, Any]:
    p = project_path(config_path or DEFAULT_CONFIG_PATH)
    if p is None or not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}. Pass --config <path>.")
    spec = importlib.util.spec_from_file_location("_hybrid_cfg", p)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load config module from {p}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    applied: list[str] = []
    for name in dir(module):
        if name.isupper():
            globals()[name] = getattr(module, name)
            applied.append(name)
    print(f"[CONFIG] loaded {p} ({len(applied)} uppercase settings)")
    return {"config_path": str(p), "applied_names": applied}


def all_uppercase_config() -> dict[str, Any]:
    return {k: _json_safe(v) for k, v in globals().items() if k.isupper() and not k.startswith("_")}


# =============================================================================
# Import pair_trading package after config path is known
# =============================================================================

def import_pair_trading_package() -> dict[str, Any]:
    from pair_trading.entry_exit_rules import PairStrategyConfig
    from pair_trading.price_utils import load_price_matrix_from_hdf
    from pair_trading.costs import make_default_leg_cost, build_cost_by_asset
    from pair_trading.backtest import run_sliding_window_robust_validation
    from pair_trading.bar_config import DAILY_BARS, make_intraday_bar_config, BarConfig

    return {
        "PairStrategyConfig": PairStrategyConfig,
        "load_price_matrix_from_hdf": load_price_matrix_from_hdf,
        "make_default_leg_cost": make_default_leg_cost,
        "build_cost_by_asset": build_cost_by_asset,
        "run_sliding_window_robust_validation": run_sliding_window_robust_validation,
        "DAILY_BARS": DAILY_BARS,
        "make_intraday_bar_config": make_intraday_bar_config,
        "BarConfig": BarConfig,
    }


# =============================================================================
# Bar config / data loading
# =============================================================================

def make_bar_config(kind: str, pkg: Mapping[str, Any]):
    kind = str(kind).lower()
    if kind == "param":
        freq = str(globals().get("PARAM_FREQ", "1d")).lower()
        if freq in {"1d", "d", "daily", "day"}:
            return pkg["DAILY_BARS"]
        return pkg["make_intraday_bar_config"](
            freq,
            bars_per_day=int(globals().get("PARAM_BARS_PER_DAY", 1)),
            signal_lag_bars=0,
            summary_resample=None,
        )

    freq = str(globals().get("EXECUTION_FREQ", "1d")).lower()
    if freq in {"1d", "d", "daily", "day"}:
        return pkg["BarConfig"](
            name="1d",
            normalize_dates=True,
            bars_per_day=1,
            bars_per_year=252,
            summary_resample=None,
            summary_annualization=252,
            signal_lag_bars=int(globals().get("EXECUTION_SIGNAL_LAG_BARS", 0)),
        )

    return pkg["make_intraday_bar_config"](
        freq,
        bars_per_day=int(globals().get("EXECUTION_BARS_PER_DAY", 78)),
        signal_lag_bars=int(globals().get("EXECUTION_SIGNAL_LAG_BARS", 1)),
        summary_resample=globals().get("EXECUTION_SUMMARY_RESAMPLE", "D"),
        summary_annualization=globals().get("EXECUTION_SUMMARY_ANNUALIZATION", None),
    )


def load_prices(kind: str, pkg: Mapping[str, Any]) -> pd.DataFrame:
    kind = str(kind).lower()
    cfg = make_bar_config(kind, pkg)

    if kind == "param":
        path = project_path(globals().get("PARAM_PRICE_H5_PATH", globals().get("PRICE_H5_PATH", None)))
        key = globals().get("PARAM_PRICE_H5_KEY", globals().get("PRICE_H5_KEY", "etf/close"))
        start = globals().get("PARAM_PRICE_START", globals().get("PRICE_START", None))
        end = globals().get("PARAM_PRICE_END", globals().get("PRICE_END", None))
        min_obs_ratio = globals().get("PARAM_PRICE_MIN_OBS_RATIO", globals().get("PRICE_MIN_OBS_RATIO", 0.3))
        ffill_limit = globals().get("PARAM_PRICE_FFILL_LIMIT", globals().get("PRICE_FFILL_LIMIT", 5))
        keep_missing = globals().get("PARAM_PRICE_KEEP_MISSING", globals().get("PRICE_KEEP_MISSING", True))
    elif kind == "execution":
        path = project_path(globals().get("EXECUTION_PRICE_H5_PATH", globals().get("PARAM_PRICE_H5_PATH", globals().get("PRICE_H5_PATH", None))))
        key = globals().get("EXECUTION_PRICE_H5_KEY", globals().get("PARAM_PRICE_H5_KEY", globals().get("PRICE_H5_KEY", "etf/close")))
        start = globals().get("EXECUTION_PRICE_START", globals().get("PARAM_PRICE_START", globals().get("PRICE_START", None)))
        end = globals().get("EXECUTION_PRICE_END", globals().get("PARAM_PRICE_END", globals().get("PRICE_END", None)))
        min_obs_ratio = globals().get("EXECUTION_PRICE_MIN_OBS_RATIO", globals().get("PARAM_PRICE_MIN_OBS_RATIO", 0.3))
        ffill_limit = globals().get("EXECUTION_PRICE_FFILL_LIMIT", globals().get("PARAM_PRICE_FFILL_LIMIT", 5))
        keep_missing = globals().get("EXECUTION_PRICE_KEEP_MISSING", globals().get("PARAM_PRICE_KEEP_MISSING", True))
    else:
        raise ValueError("kind must be 'param' or 'execution'")

    if path is None or not path.exists():
        raise FileNotFoundError(f"{kind} price HDF not found: {path}")

    keys = hdf_keys(path)
    log(f"[PRICE] loading {kind}: {path} | key={key} | normalize_dates={cfg.normalize_dates}")
    if keys:
        log(f"[PRICE] {kind} HDF keys sample: {keys[:12]}")
    key_norm = str(key).lstrip("/")
    available_no_slash = {str(k).lstrip("/") for k in keys}
    if keys and key_norm not in available_no_slash:
        # Helpful fallback for the intraday collector's default output.
        fallback_key = "etf/5m/close"
        if kind == "execution" and fallback_key in available_no_slash:
            log(f"[PRICE WARNING] key={key!r} not found. Falling back to {fallback_key!r}.")
            key = fallback_key
        else:
            raise KeyError(f"HDF key {key!r} not found in {path}. Available keys: {keys}")

    prices = pkg["load_price_matrix_from_hdf"](
        path,
        h5_key=key,
        start=start,
        end=end,
        min_obs_ratio=float(min_obs_ratio),
        ffill_limit=int(ffill_limit),
        keep_missing=bool(keep_missing),
        normalize_dates=bool(cfg.normalize_dates),
    ).sort_index()

    log(f"[PRICE] {kind}: shape={prices.shape}, index={prices.index.min()} -> {prices.index.max()}")
    return prices


def load_candidates(max_candidates: int | None = None) -> pd.DataFrame:
    path = project_path(globals().get("SELECTED_PAIRS_CSV", Path("pair_trading/selected_pairs.csv")))
    if path is None or not path.exists():
        raise FileNotFoundError(f"Selected-pairs CSV not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Selected-pairs CSV is empty: {path}")

    a1 = first_existing_col(df, ["Asset_1", "asset1", "Y", "Leg1"])
    a2 = first_existing_col(df, ["Asset_2", "asset2", "X", "Leg2"])
    if a1 is None or a2 is None:
        raise ValueError(f"Cannot detect Asset_1 / Asset_2 columns in {path}. Columns={list(df.columns)}")

    if a1 != "Asset_1":
        df["Asset_1"] = df[a1].astype(str)
    if a2 != "Asset_2":
        df["Asset_2"] = df[a2].astype(str)

    df = df[df["Asset_1"].notna() & df["Asset_2"].notna()].copy()
    df = df[df["Asset_1"].astype(str) != df["Asset_2"].astype(str)].copy()

    if max_candidates is not None:
        df = df.head(int(max_candidates)).copy()

    log(f"[CANDIDATES] loaded {len(df)} rows from {path}")
    return df.reset_index(drop=True)


# =============================================================================
# Cost / strategy config
# =============================================================================

def make_default_cost(pkg: Mapping[str, Any]) -> dict[str, Any]:
    kwargs = dict(
        currency=str(globals().get("COST_CURRENCY", "EUR")),
        pricing_mode=str(globals().get("COST_PRICING_MODE", "fixed")),
        half_spread_bps=float(globals().get("COST_HALF_SPREAD_BPS", 5.0)),
        slippage_bps=float(globals().get("COST_SLIPPAGE_BPS", 0.0)),
        commission_rate=float(globals().get("COST_COMMISSION_RATE", 0.0)),
        external_fees_bps=float(globals().get("COST_EXTERNAL_FEES_BPS", 0.0)),
        short_borrow_fee_annual_bps=float(globals().get("COST_SHORT_BORROW_FEE_ANNUAL_BPS", 0.0)),
        margin_financing_annual_bps=float(globals().get("COST_MARGIN_FINANCING_ANNUAL_BPS", 0.0)),
        commission_min=float(globals().get("FORCE_FIXED_COMMISSION_EUR", globals().get("FIXED_COMMISSION_PER_ORDER_EUR", 3.0))),
        commission_fixed=0.0,
    )
    return pkg["make_default_leg_cost"](**kwargs)


def load_cost_by_asset(default_leg_cost: Mapping[str, Any], pkg: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    if not bool(globals().get("USE_FINAL_ASSET_COST_CSV", False)):
        return {}

    candidates = globals().get("FINAL_ASSET_COST_CSV_CANDIDATES", [globals().get("FINAL_ASSET_COST_CSV", None)])
    p = first_existing_path(candidates)
    if p is None:
        log("[COST] asset-level cost CSV not found; using default costs only")
        return {}

    df = pd.read_csv(p)
    out = pkg["build_cost_by_asset"](
        df,
        asset_col=globals().get("FINAL_ASSET_COST_ASSET_COL", None),
        default_leg_cost=default_leg_cost,
    )
    # Research convention for this run: fixed 3 EUR/order commission is always
    # charged.  Asset-level CSV may still provide spread/slippage/borrow fields,
    # but it must not silently switch commission back to 0.
    fixed_comm = float(globals().get("FORCE_FIXED_COMMISSION_EUR", globals().get("FIXED_COMMISSION_PER_ORDER_EUR", 3.0)))
    for _asset, _cost in out.items():
        _cost["pricing_mode"] = "fixed"
        _cost["commission_rate"] = 0.0
        _cost["commission_min"] = fixed_comm
        _cost["commission_fixed"] = 0.0
    log(f"[COST] loaded {len(out)} asset-level costs from {p}; fixed commission={fixed_comm:.2f} EUR/order")
    return out


def maybe_filter_candidates_by_costs(candidates: pd.DataFrame, cost_by_asset: dict[str, dict[str, Any]]) -> pd.DataFrame:
    if not bool(globals().get("FILTER_RESULTS_BY_FINAL_COSTS", False)):
        return candidates
    if not bool(globals().get("REQUIRE_ASSET_IN_FINAL_COST_CSV", False)):
        print("[COST FILTER] FILTER_RESULTS_BY_FINAL_COSTS=True but REQUIRE_ASSET_IN_FINAL_COST_CSV=False; skip hard asset-existence filter")
        return candidates

    mask = candidates["Asset_1"].astype(str).isin(cost_by_asset) & candidates["Asset_2"].astype(str).isin(cost_by_asset)
    print(f"[COST FILTER] kept {int(mask.sum())}/{len(mask)} candidates")
    return candidates.loc[mask].copy().reset_index(drop=True)


def make_strategy_config(prefix: str, params: Mapping[str, Any], pkg: Mapping[str, Any]):
    PairStrategyConfig = pkg["PairStrategyConfig"]
    prefix = str(prefix).upper()

    def gp(name: str, default: Any = None) -> Any:
        return params.get(name, globals().get(name, default))

    return PairStrategyConfig(
        z_window=int(gp(f"{prefix}_STRATEGY_Z_WINDOW", gp("TEST_STRATEGY_Z_WINDOW", 63))),
        mean_method=str(gp("STRATEGY_MEAN_METHOD", "rolling")),
        std_method=str(gp("STRATEGY_STD_METHOD", "ewm")),
        ewm_adjust=bool(gp("STRATEGY_EWM_ADJUST", False)),
        entry_z=float(gp(f"{prefix}_STRATEGY_ENTRY_Z", gp("TEST_STRATEGY_ENTRY_Z", 3.0))),
        exit_z=float(gp(f"{prefix}_STRATEGY_EXIT_Z", gp("TEST_STRATEGY_EXIT_Z", 0.5))),
        cost_multiple=float(gp("STRATEGY_COST_MULTIPLE", 2.0)),
        expected_profit_window=(None if gp(f"{prefix}_EXPECTED_PROFIT_WINDOW", None) is None else int(gp(f"{prefix}_EXPECTED_PROFIT_WINDOW"))),
        expected_profit_mean_method=gp("EXPECTED_PROFIT_MEAN_METHOD", None),
        expected_profit_ewm_adjust=gp("EXPECTED_PROFIT_EWM_ADJUST", None),
        coint_check_every_signal=bool(gp(f"{prefix}_STRATEGY_COINT_CHECK_EVERY_SIGNAL", False)),
        coint_lookback=int(gp(f"{prefix}_STRATEGY_COINT_LOOKBACK", 90)),
        coint_pvalue_threshold=float(gp(f"{prefix}_STRATEGY_COINT_PVALUE_THRESHOLD", 0.05)),
        coint_min_obs=int(gp(f"{prefix}_STRATEGY_COINT_MIN_OBS", 60)),
        max_holding_days=(None if gp("STRATEGY_MAX_HOLDING_DAYS", None) is None else int(gp("STRATEGY_MAX_HOLDING_DAYS"))),
        max_holding_bars=(None if gp("STRATEGY_MAX_HOLDING_BARS", None) is None else int(gp("STRATEGY_MAX_HOLDING_BARS"))),
        expected_borrow_days=(None if gp("EXPECTED_BORROW_DAYS", None) is None else float(gp("EXPECTED_BORROW_DAYS"))),
        expected_borrow_bars=(None if gp("EXPECTED_BORROW_BARS", None) is None else float(gp("EXPECTED_BORROW_BARS"))),
        include_expected_borrow_in_entry_cost=bool(gp("INCLUDE_EXPECTED_BORROW_IN_ENTRY_COST", True)),
        stop_loss_eur=(None if gp("STRATEGY_STOP_LOSS_EUR", None) is None else float(gp("STRATEGY_STOP_LOSS_EUR"))),
        stop_loss_pct_of_capital=(None if gp("STRATEGY_STOP_LOSS_PCT_OF_CAPITAL", None) is None else float(gp("STRATEGY_STOP_LOSS_PCT_OF_CAPITAL"))),
        use_log=bool(gp("STRATEGY_USE_LOG", True)),
        rounding=str(gp("STRATEGY_ROUNDING", "round")),
        force_close_at_end_signal=bool(gp("STRATEGY_FORCE_CLOSE_AT_END_SIGNAL", True)),
    )


def selected_robust_weights(params: Mapping[str, Any]) -> Mapping[str, float] | None:
    explicit = params.get("ROBUST_SCORE_WEIGHTS", globals().get("ROBUST_SCORE_WEIGHTS", None))
    weight_set = str(params.get("ROBUST_WEIGHT_SET", globals().get("ROBUST_WEIGHT_SET", "base")))
    sets = globals().get("ROBUST_WEIGHT_SETS", {})
    if isinstance(sets, Mapping) and weight_set in sets:
        return sets[weight_set]
    return explicit


# =============================================================================
# Output helpers
# =============================================================================

def write_run_parameter_files(params: Mapping[str, Any], run_dir: Path, config_info: Mapping[str, Any]) -> None:
    payload = {
        "metadata": {
            "RUN_TIMESTAMP": datetime.now().isoformat(),
            "RUN_DIR": str(run_dir),
            "PROJECT_DIR": str(PROJECT_DIR),
            "PYTHON_VERSION": sys.version.replace("\n", " "),
            "PLATFORM": platform.platform(),
            "CONFIG_INFO": config_info,
            "RUN_SCRIPT": Path(__file__).name,
        },
        "parameters": _json_safe(dict(params)),
    }
    write_json(payload, run_dir / "run_parameters.json")
    pd.DataFrame([{"Parameter": k, "Value": _json_safe(v)} for k, v in dict(params).items()]).to_csv(run_dir / "run_parameters.csv", index=False)


def save_validation_outputs(out: dict[str, Any], run_dir: Path, params: Mapping[str, Any], config_info: Mapping[str, Any]) -> dict[str, str]:
    run_dir.mkdir(parents=True, exist_ok=True)

    preferred_names = {
        "windows": "sliding_windows.csv",
        "comparison": "sliding_comparison.csv",
        "correlations": "sliding_correlations.csv",
        "raw_topn_summary": "sliding_raw_topn_summary.csv",
        "capped_summary": "sliding_capped_summary.csv",
        "train_summary": "sliding_train_summary.csv",
        "test_summary": "sliding_test_summary.csv",
        "summary": "final_test_pnl_report.csv",
        "test_daily": "all_test_bar_pnl.csv",
        "daily": "all_test_bar_pnl.csv",
        "portfolio_daily": "portfolio_bar_pnl.csv",
        "test_trades": "all_test_trades.csv",
        "trades": "all_test_trades.csv",
        "diagnostics": "all_test_diagnostics.csv",
        "portfolio_report": "sliding_portfolio_report.csv",
        "portfolio_cap_log": "sliding_portfolio_cap_log.csv",
        "cap_log": "sliding_portfolio_cap_log.csv",
        "selected_by_rerank": "sliding_selected_by_rerank.csv",
        "rerank_windows": "sliding_rerank_windows.csv",
        "rerank_schedule": "sliding_rerank_schedule.csv",
        "window_errors": "sliding_window_errors.csv",
        "errors": "sliding_window_errors.csv",
    }

    manifest: dict[str, str] = {}
    used_files: set[str] = set()

    for key, val in out.items():
        if not isinstance(val, pd.DataFrame) or val.empty:
            continue
        fname = preferred_names.get(key, f"{safe_run_name_part(key)}.csv")
        if fname in used_files:
            fname = f"{safe_run_name_part(key)}.csv"
        used_files.add(fname)
        path = run_dir / fname
        val.to_csv(path, index=False)
        manifest[key] = fname

    write_run_parameter_files(params, run_dir, config_info)
    pd.DataFrame([{"Key": k, "File": v} for k, v in manifest.items()]).to_csv(run_dir / "output_files_manifest.csv", index=False)
    write_json({"manifest": manifest}, run_dir / "output_files_manifest.json")
    return manifest


def summarize_run(out: dict[str, Any], run_dir: Path, params: Mapping[str, Any]) -> pd.DataFrame:
    row: dict[str, Any] = {
        "Status": "ok",
        "Run_Dir": str(run_dir),
        "PARAM_FREQ": globals().get("PARAM_FREQ", None),
        "EXECUTION_FREQ": globals().get("EXECUTION_FREQ", None),
        "USE_PARAMETER_SNAPSHOT_FOR_SIGNAL": bool(globals().get("USE_PARAMETER_SNAPSHOT_FOR_SIGNAL", True)),
        "TOP_N_FOR_TEST": params.get("TOP_N_FOR_TEST", globals().get("TOP_N_FOR_TEST", None)),
        "TEST_STRATEGY_ENTRY_Z": params.get("TEST_STRATEGY_ENTRY_Z", globals().get("TEST_STRATEGY_ENTRY_Z", None)),
        "TEST_STRATEGY_EXIT_Z": params.get("TEST_STRATEGY_EXIT_Z", globals().get("TEST_STRATEGY_EXIT_Z", None)),
        "STRATEGY_COST_MULTIPLE": params.get("STRATEGY_COST_MULTIPLE", globals().get("STRATEGY_COST_MULTIPLE", None)),
        "MAX_ACTIVE_TEST_PAIRS": params.get("MAX_ACTIVE_TEST_PAIRS", globals().get("MAX_ACTIVE_TEST_PAIRS", None)),
        "MAX_ACTIVE_OCCURRENCES_PER_ASSET": params.get("MAX_ACTIVE_OCCURRENCES_PER_ASSET", globals().get("MAX_ACTIVE_OCCURRENCES_PER_ASSET", None)),
    }

    for key in ["summary", "test_summary", "portfolio_report"]:
        df = out.get(key)
        if isinstance(df, pd.DataFrame) and not df.empty:
            for c in ["Total_Net_PnL", "Portfolio_Test_Net_PnL", "Total_Gross_PnL", "Sharpe", "Max_Drawdown", "N_Trades"]:
                if c in df.columns:
                    vals = pd.to_numeric(df[c], errors="coerce")
                    if c in {"Sharpe", "Max_Drawdown"}:
                        row[c] = float(vals.mean())
                    else:
                        row[c] = float(vals.sum())
            row[f"{key}_rows"] = int(len(df))

    trades = out.get("test_trades", out.get("trades", pd.DataFrame()))
    if isinstance(trades, pd.DataFrame):
        row["Trade_Rows"] = int(len(trades))
        if not trades.empty and "Net_PnL" in trades.columns:
            net = pd.to_numeric(trades["Net_PnL"], errors="coerce")
            row["Mean_Trade_Net_PnL"] = float(net.mean())
            row["Worst_Trade_Net_PnL"] = float(net.min())
            row["Best_Trade_Net_PnL"] = float(net.max())

    selected = out.get("selected_by_rerank", pd.DataFrame())
    if isinstance(selected, pd.DataFrame):
        row["Selected_Rows"] = int(len(selected))
        if {"Asset_1", "Asset_2"}.issubset(selected.columns):
            row["Selected_Pairs"] = int(selected[["Asset_1", "Asset_2"]].drop_duplicates().shape[0])

    return pd.DataFrame([row])


# =============================================================================
# Main hybrid run
# =============================================================================

def build_single_run_params(args: argparse.Namespace) -> dict[str, Any]:
    """Collect the one set of parameters used by this smoke-test run."""
    params: dict[str, Any] = {
        "GRID_PHASE": "hybrid_simple_single",
        "TIME_BLOCK_NAME": "simple",
        "PARAM_FREQ": globals().get("PARAM_FREQ", "1d"),
        "EXECUTION_FREQ": globals().get("EXECUTION_FREQ", "5min"),
        "USE_PARAMETER_SNAPSHOT_FOR_SIGNAL": bool(globals().get("USE_PARAMETER_SNAPSHOT_FOR_SIGNAL", True)),
        "FIRST_TRAIN_START": globals().get("FIRST_TRAIN_START", "2023-11-01"),
        "LAST_TEST_END": globals().get("LAST_TEST_END", None),
        "N_SLIDING_WINDOWS": args.max_windows if args.max_windows is not None else globals().get("N_SLIDING_WINDOWS", 1),
        "TRAIN_BARS": globals().get("TRAIN_BARS", 126),
        "TEST_BARS": globals().get("TEST_BARS", 63),
        "STEP_BARS": globals().get("STEP_BARS", 63),
        "TRAIN_N_PAIRS": args.train_n_pairs if args.train_n_pairs is not None else globals().get("TRAIN_N_PAIRS", None),
        "TOP_N_FOR_TEST": args.top_n_for_test if args.top_n_for_test is not None else globals().get("TOP_N_FOR_TEST", 500),
        "ROBUST_WEIGHT_SET": globals().get("ROBUST_WEIGHT_SET", "base"),
        "ROBUST_SCORE_WEIGHTS": globals().get("ROBUST_SCORE_WEIGHTS", None),
        "RERANK_PAIRS_DURING_TEST": globals().get("RERANK_PAIRS_DURING_TEST", True),
        "RERANK_EVERY_PARAM_BARS": globals().get("RERANK_EVERY_PARAM_BARS", globals().get("RERANK_EVERY_BARS", 10)),
        "RERANK_LOOKBACK_PARAM_BARS": globals().get("RERANK_LOOKBACK_PARAM_BARS", globals().get("RERANK_LOOKBACK_BARS", 126)),
        "BETA_LOOKBACK_BARS_FOR_RERANK": globals().get("BETA_LOOKBACK_BARS_FOR_RERANK", 63),
        "BETA_MIN_OBS_FOR_RERANK": globals().get("BETA_MIN_OBS_FOR_RERANK", 40),
        "TEST_STRATEGY_ENTRY_Z": args.entry_z if args.entry_z is not None else globals().get("TEST_STRATEGY_ENTRY_Z", 3.0),
        "TEST_STRATEGY_EXIT_Z": args.exit_z if args.exit_z is not None else globals().get("TEST_STRATEGY_EXIT_Z", 0.5),
        "STRATEGY_COST_MULTIPLE": args.cost_multiple if args.cost_multiple is not None else globals().get("STRATEGY_COST_MULTIPLE", 2.0),
        "STRATEGY_MAX_HOLDING_BARS": args.max_holding_bars if args.max_holding_bars is not None else globals().get("STRATEGY_MAX_HOLDING_BARS", None),
        "STRATEGY_MAX_HOLDING_DAYS": globals().get("STRATEGY_MAX_HOLDING_DAYS", 25),
        "MAX_ACTIVE_TEST_PAIRS": args.max_active_pairs if args.max_active_pairs is not None else globals().get("MAX_ACTIVE_TEST_PAIRS", 5),
        "MAX_ACTIVE_OCCURRENCES_PER_ASSET": args.max_asset_occurrences if args.max_asset_occurrences is not None else globals().get("MAX_ACTIVE_OCCURRENCES_PER_ASSET", 2),
        "N_JOBS": args.n_jobs if args.n_jobs is not None else globals().get("N_JOBS", 1),
    }

    params["ROBUST_SCORE_WEIGHTS"] = selected_robust_weights(params)
    return params


def run_hybrid_single(params: dict[str, Any], args: argparse.Namespace, config_info: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    pkg = import_pair_trading_package()

    # Hard safety switches for the intended mode.
    if str(globals().get("PARAM_FREQ", "1d")).lower() not in {"1d", "d", "daily", "day"}:
        print(f"[WARNING] PARAM_FREQ={globals().get('PARAM_FREQ')} is not daily. You said you want daily parameters.")
    if str(globals().get("EXECUTION_FREQ", "5min")).lower() in {"1d", "d", "daily", "day"}:
        print(f"[WARNING] EXECUTION_FREQ={globals().get('EXECUTION_FREQ')} is daily. You said you want minute execution.")
    if not bool(globals().get("USE_PARAMETER_SNAPSHOT_FOR_SIGNAL", True)):
        print("[WARNING] USE_PARAMETER_SNAPSHOT_FOR_SIGNAL=False. For daily-parameter/minute-execution testing, True is usually intended.")

    log("[STEP 1/7] Importing pair_trading package and loading candidates")
    candidates = load_candidates(max_candidates=args.max_candidates)
    raw_pair_assets = set(candidates["Asset_1"].astype(str)) | set(candidates["Asset_2"].astype(str))

    log("[STEP 2/7] Building cost assumptions")
    default_cost = make_default_cost(pkg)
    cost_by_asset = load_cost_by_asset(default_cost, pkg)
    candidates = maybe_filter_candidates_by_costs(candidates, cost_by_asset)

    log("[STEP 3/7] Loading daily parameter prices")
    param_prices = load_prices("param", pkg)
    log("[STEP 4/7] Loading intraday execution prices")
    execution_prices = load_prices("execution", pkg)

    # Keep only candidates that exist in both daily and intraday matrices.
    log("[STEP 5/7] Filtering candidates by daily/intraday price coverage")
    common_assets = set(param_prices.columns.astype(str)) & set(execution_prices.columns.astype(str))
    before = len(candidates)
    candidates = candidates[
        candidates["Asset_1"].astype(str).isin(common_assets)
        & candidates["Asset_2"].astype(str).isin(common_assets)
    ].copy()
    log(f"[CANDIDATES] after param/execution price coverage filter: {len(candidates)}/{before}")
    if len(candidates) < before:
        _missing_assets = sorted(raw_pair_assets - common_assets)
        log(f"[CANDIDATES] dropped rows due to missing daily/intraday coverage: {before - len(candidates)}")
        log(f"[CANDIDATES] missing asset sample: {_missing_assets[:30]}")
    if candidates.empty:
        raise ValueError("No candidates remain after matching Asset_1/Asset_2 to both daily and intraday price matrices.")

    train_cfg = make_strategy_config("TRAIN", params, pkg)
    test_cfg = make_strategy_config("TEST", params, pkg)
    param_cfg = make_bar_config("param", pkg)
    exec_cfg = make_bar_config("execution", pkg)

    engine_kwargs = exec_cfg.engine_kwargs(
        force_close_at_end=bool(globals().get("ENGINE_FORCE_CLOSE_AT_END", True)),
        rounding=str(globals().get("ENGINE_ROUNDING", globals().get("STRATEGY_ROUNDING", "round"))),
        borrow_day_count=str(globals().get("BORROW_DAY_COUNT", globals().get("ENGINE_BORROW_DAY_COUNT", "calendar"))),
        borrow_safety_multiplier=float(globals().get("BORROW_SAFETY_MULTIPLIER", 1.0)),
    )

    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_label = safe_run_name_part(
        f"hybrid_simple_pf{globals().get('PARAM_FREQ', '1d')}_xf{globals().get('EXECUTION_FREQ', '5min')}"
        f"_top{params.get('TOP_N_FOR_TEST')}_ez{params.get('TEST_STRATEGY_ENTRY_Z')}_cm{params.get('STRATEGY_COST_MULTIPLE')}"
    )
    root = project_path(globals().get("HYBRID_SIMPLE_RUNS_ROOT_DIR", Path("pair_strategy_runs_hybrid_simple")))
    assert root is not None
    run_dir = root / f"{run_ts}_{run_label}"
    if run_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Run dir already exists: {run_dir}. Use --overwrite or change run label.")
    run_dir.mkdir(parents=True, exist_ok=True)

    full_params = {**all_uppercase_config(), **params, "RUN_DIR": str(run_dir), "RUN_SCRIPT": Path(__file__).name}
    write_run_parameter_files(full_params, run_dir, config_info)

    log("[STEP 6/7] Preparing strategy configs and run folder")
    print("\n[RUN CONFIG]", flush=True)
    print(f"run_dir:        {run_dir}")
    print(f"param_freq:     {globals().get('PARAM_FREQ', '1d')}")
    print(f"execution_freq: {globals().get('EXECUTION_FREQ', '5min')}")
    print(f"snapshot signal:{globals().get('USE_PARAMETER_SNAPSHOT_FOR_SIGNAL', True)}")
    print(f"train/test/step parameter bars: {params['TRAIN_BARS']} / {params['TEST_BARS']} / {params['STEP_BARS']}")
    print(f"test warmup execution bars:     {globals().get('TEST_SIGNAL_WARMUP_BARS', None)}")
    print(f"top_n_for_test: {params.get('TOP_N_FOR_TEST')}")
    print(f"entry/exit/cost_multiple: {params.get('TEST_STRATEGY_ENTRY_Z')} / {params.get('TEST_STRATEGY_EXIT_Z')} / {params.get('STRATEGY_COST_MULTIPLE')}")
    print(f"max active pairs/assets: {params.get('MAX_ACTIVE_TEST_PAIRS')} / {params.get('MAX_ACTIVE_OCCURRENCES_PER_ASSET')}")

    run_func = pkg["run_sliding_window_robust_validation"]
    run_kwargs = dict(
        results=candidates,
        param_prices=param_prices,
        execution_prices=execution_prices,
        param_bar_config=param_cfg,
        execution_bar_config=exec_cfg,
        use_parameter_snapshot_for_signal=bool(params.get("USE_PARAMETER_SNAPSHOT_FOR_SIGNAL", True)),

        # Walk-forward windows are counted in PARAMETER bars.
        train_bars=int(params.get("TRAIN_BARS", globals().get("TRAIN_BARS", 126))),
        test_bars=int(params.get("TEST_BARS", globals().get("TEST_BARS", 63))),
        step_bars=int(params.get("STEP_BARS", globals().get("STEP_BARS", 63))),
        first_train_start=params.get("FIRST_TRAIN_START", globals().get("FIRST_TRAIN_START", None)),
        last_test_end=params.get("LAST_TEST_END", globals().get("LAST_TEST_END", None)),
        max_windows=params.get("N_SLIDING_WINDOWS", globals().get("N_SLIDING_WINDOWS", 1)),

        # Signal warmups: train is parameter bars; test is execution bars in hybrid mode.
        train_signal_warmup_bars=int(globals().get("TRAIN_SIGNAL_WARMUP_BARS", 126)),
        test_signal_warmup_bars=int(globals().get("TEST_SIGNAL_WARMUP_BARS", 78 * 5)),

        train_n_pairs=params.get("TRAIN_N_PAIRS", globals().get("TRAIN_N_PAIRS", None)),
        train_sort_by=globals().get("TRAIN_SORT_BY", None),
        train_ascending=bool(globals().get("TRAIN_ASCENDING", False)),
        top_n_for_test=int(params.get("TOP_N_FOR_TEST", globals().get("TOP_N_FOR_TEST", 500))),
        require_train_robust_filter_pass=bool(globals().get("REQUIRE_TRAIN_ROBUST_FILTER_PASS", False)),

        max_active_test_pairs=int(params.get("MAX_ACTIVE_TEST_PAIRS", globals().get("MAX_ACTIVE_TEST_PAIRS", 5))),
        max_active_occurrences_per_asset=params.get("MAX_ACTIVE_OCCURRENCES_PER_ASSET", globals().get("MAX_ACTIVE_OCCURRENCES_PER_ASSET", None)),

        allocated_capital_per_pair=float(globals().get("ALLOCATED_CAPITAL_PER_PAIR", 8000.0)),
        default_leg_cost=default_cost,
        cost_by_asset=cost_by_asset,
        train_config=train_cfg,
        test_config=test_cfg,
        engine_kwargs=engine_kwargs,

        robust_score_weights=params.get("ROBUST_SCORE_WEIGHTS", globals().get("ROBUST_SCORE_WEIGHTS", None)),
        min_robust_net_pnl=globals().get("MIN_ROBUST_NET_PNL", None),
        min_robust_sharpe=globals().get("MIN_ROBUST_SHARPE", None),
        min_zero_crossings_per_year=globals().get("MIN_ZERO_CROSSINGS_PER_YEAR", 1.0),
        use_robust_filters_as_hard_gate=bool(globals().get("USE_ROBUST_FILTERS_AS_HARD_GATE", False)),

        # Dynamic rerank is counted in PARAMETER bars.
        rerank_pairs_during_test=bool(globals().get("RERANK_PAIRS_DURING_TEST", True)),
        rerank_every_param_bars=int(params.get("RERANK_EVERY_PARAM_BARS", globals().get("RERANK_EVERY_PARAM_BARS", globals().get("RERANK_EVERY_BARS", 10)))),
        rerank_lookback_param_bars=int(params.get("RERANK_LOOKBACK_PARAM_BARS", globals().get("RERANK_LOOKBACK_PARAM_BARS", globals().get("RERANK_LOOKBACK_BARS", 126)))),
        keep_open_positions_on_rerank=bool(globals().get("KEEP_OPEN_POSITIONS_ON_RERANK", True)),
        allow_stale_signal_entry_on_rerank=bool(globals().get("ALLOW_STALE_SIGNAL_ENTRY_ON_RERANK", False)),
        force_close_at_test_end=bool(globals().get("FORCE_CLOSE_AT_TEST_END", True)),

        # Beta/quality filters are based on PARAMETER bars.
        reestimate_beta_on_rerank=bool(globals().get("REESTIMATE_BETA_ON_RERANK", True)),
        beta_lookback_bars_for_rerank=params.get("BETA_LOOKBACK_BARS_FOR_RERANK", globals().get("BETA_LOOKBACK_BARS_FOR_RERANK", None)),
        beta_min_obs_for_rerank=int(globals().get("BETA_MIN_OBS_FOR_RERANK", 40)),
        max_normalized_gap_at_train_end=globals().get("MAX_NORMALIZED_GAP_AT_TRAIN_END", None),
        max_spread_mean_shift_std=globals().get("MAX_SPREAD_MEAN_SHIFT_STD", None),
        max_beta_relative_change=globals().get("MAX_BETA_RELATIVE_CHANGE", None),
        beta_stability_lookback_bars=int(globals().get("BETA_STABILITY_LOOKBACK_BARS", 63)),
        max_recent_abs_return=globals().get("MAX_RECENT_ABS_RETURN", None),
        recent_shock_lookback_bars=int(globals().get("RECENT_SHOCK_LOOKBACK_BARS", 20)),

        # Runtime.
        n_jobs=int(params.get("N_JOBS", globals().get("N_JOBS", 1))),
        parallel_backend=str(globals().get("PARALLEL_BACKEND", "loky")),
        continue_on_error=bool(globals().get("CONTINUE_ON_ERROR", True)),
        continue_on_window_error=bool(globals().get("CONTINUE_ON_WINDOW_ERROR", True)),
        show_progress=bool(globals().get("SHOW_PROGRESS", True)),
        show_pair_progress=bool(globals().get("SHOW_PAIR_PROGRESS", True)),
        store_by_pair=bool(globals().get("STORE_BY_PAIR", False)),
        keep_window_details=bool(globals().get("KEEP_WINDOW_DETAILS", False)),

        # Diagnostics.
        raw_topn_list=globals().get("RAW_TOPN_LIST", None),
        capped_target_n_list=globals().get("CAPPED_TARGET_N_LIST", None),
        max_asset_occurrences=globals().get("MAX_ASSET_OCCURRENCES", None),
        drift_last_n_days=int(globals().get("DRIFT_LAST_N_DAYS", 60)),
        corr_min_n=int(globals().get("CORR_MIN_N", 5)),
    )

    log("[STEP 7/7] Entering run_sliding_window_robust_validation. Internal progress is enabled if supported by your package.")
    log(f"[RUN SIZE] windows={params.get('N_SLIDING_WINDOWS')} | candidates={len(candidates)} | top_n={params.get('TOP_N_FOR_TEST')} | train_n={params.get('TRAIN_N_PAIRS')} | exec_rows={len(execution_prices)}")
    start_time = datetime.now()
    out = call_with_supported_kwargs(run_func, **run_kwargs)
    elapsed = (datetime.now() - start_time).total_seconds()
    log(f"[STEP 7/7] Main validation finished in {elapsed:.1f}s")

    manifest = save_validation_outputs(out, run_dir, full_params, config_info)
    summary_df = summarize_run(out, run_dir, params)
    summary_df.to_csv(run_dir / "run_summary.csv", index=False)

    print("\n[OUTPUTS]")
    for k, fname in manifest.items():
        print(f"{k:24s} -> {fname}")
    print(f"run_summary              -> run_summary.csv")

    print("\n[SUMMARY]")
    display(summary_df)

    # Print a few useful tables.
    for key in ["windows", "test_summary", "summary", "test_trades", "selected_by_rerank", "window_errors"]:
        df = out.get(key)
        if isinstance(df, pd.DataFrame):
            print(f"\n[{key}] shape={df.shape}")
            if not df.empty:
                display(df.head(20))

    return summary_df, out, run_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="Optional external cfg_hybrid.py override. By default this script uses embedded config.")
    parser.add_argument("--full-config-defaults", action="store_true", help="Use embedded cfg values exactly instead of safe smoke-test defaults.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-candidates", type=int, default=None, help="Limit selected_pairs rows before running, useful for smoke tests.")
    parser.add_argument("--max-windows", type=int, default=None, help="Override N_SLIDING_WINDOWS for smoke tests.")
    parser.add_argument("--train-n-pairs", type=int, default=None, help="Override TRAIN_N_PAIRS.")
    parser.add_argument("--top-n-for-test", type=int, default=None, help="Override TOP_N_FOR_TEST.")
    parser.add_argument("--entry-z", type=float, default=None, help="Override TEST_STRATEGY_ENTRY_Z.")
    parser.add_argument("--exit-z", type=float, default=None, help="Override TEST_STRATEGY_EXIT_Z.")
    parser.add_argument("--cost-multiple", type=float, default=None, help="Override STRATEGY_COST_MULTIPLE.")
    parser.add_argument("--max-holding-bars", type=int, default=None, help="Override STRATEGY_MAX_HOLDING_BARS, e.g. 34*5 = 170 for 5 trading days on 15m Euronext bars.")
    parser.add_argument("--max-active-pairs", type=int, default=None, help="Override MAX_ACTIVE_TEST_PAIRS.")
    parser.add_argument("--max-asset-occurrences", type=int, default=None, help="Override MAX_ACTIVE_OCCURRENCES_PER_ASSET.")
    parser.add_argument("--n-jobs", type=int, default=None, help="Override N_JOBS.")
    args = parser.parse_args(argv)

    if args.config:
        config_info = load_external_config(args.config)
    else:
        config_info = {"config_path": "<embedded cfg_hybrid_fixed settings>", "applied_names": []}
        log("[CONFIG] using embedded cfg_hybrid_fixed settings; no external --config required")

    if not args.full_config_defaults:
        if args.max_candidates is None:
            args.max_candidates = int(globals().get("DEFAULT_SMOKE_MAX_CANDIDATES", 500))
        if args.max_windows is None:
            args.max_windows = int(globals().get("DEFAULT_SMOKE_MAX_WINDOWS", 2))
        if args.train_n_pairs is None:
            args.train_n_pairs = int(globals().get("DEFAULT_SMOKE_TRAIN_N_PAIRS", 50))
        if args.top_n_for_test is None:
            args.top_n_for_test = int(globals().get("DEFAULT_SMOKE_TOP_N_FOR_TEST", 30))
        if args.n_jobs is None:
            args.n_jobs = int(globals().get("DEFAULT_SMOKE_N_JOBS", 1))
        log("[CONFIG] smoke-test defaults active. Use --full-config-defaults for full embedded cfg values.")

    params = build_single_run_params(args)

    try:
        run_hybrid_single(params, args, config_info)
    except KeyboardInterrupt:
        log("[INTERRUPTED] Stopped by user with Ctrl+C")
        raise
    except Exception:
        print("\n[FATAL ERROR]", flush=True)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
