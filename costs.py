
# costs.py
#
# Cost model utilities for the ETF pair-trading research framework.
#
# Units
# -----
# - bps fields are in basis points: 1 bps = 0.01%.
# - commission_rate is decimal notional rate: 0.0005 = 5 bps.
# - all returned costs are in the trade currency, assumed equal to portfolio
#   reporting currency unless you add FX conversion outside this module.

from __future__ import annotations

from typing import Any, Mapping, MutableMapping
import math
import re

import numpy as np
import pandas as pd


# ============================================================
# Defaults
# ============================================================

DEFAULT_LEG_COST: dict[str, Any] = {
    "currency": "EUR",

    # Supported values: "fixed", "tiered", "bps", "zero".
    "pricing_mode": "fixed",

    # Explicit execution assumptions.
    "half_spread_bps": 2.5,
    "slippage_bps": 0.0,
    "external_fees_bps": 0.0,

    # Commission model.
    # commission_rate is decimal notional rate; 0.0005 = 5 bps.
    "commission_rate": 0.0005,
    "commission_min": None,
    "commission_max": None,
    "commission_fixed": 0.0,

    # Optional uncertainty band. If missing, low/high equal base commission.
    "commission_low_rate": None,
    "commission_high_rate": None,
    "commission_low_bps": None,
    "commission_high_bps": None,

    # Carry costs.
    "short_borrow_fee_annual_bps": 0.0,
    "margin_financing_annual_bps": 0.0,
}


# ============================================================
# Small helpers
# ============================================================

def _clean_key(k: Any) -> str:
    """Normalize heterogeneous column/key names to snake_case lowercase."""
    s = str(k).strip()
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_").lower()
    return s


def _is_missing(x: Any) -> bool:
    try:
        return bool(pd.isna(x))
    except Exception:
        return x is None


def _to_float(x: Any, default: float = 0.0) -> float:
    if x is None:
        return float(default)
    try:
        if pd.isna(x):
            return float(default)
    except Exception:
        pass

    try:
        y = float(x)
    except Exception:
        return float(default)

    if not math.isfinite(y):
        return float(default)
    return y


def _first_not_missing(d: Mapping[str, Any], names: list[str], default: Any = None) -> Any:
    for name in names:
        key = _clean_key(name)
        if key in d and not _is_missing(d[key]):
            return d[key]
    return default


def _rate_from_bps_or_rate(
    d: Mapping[str, Any],
    *,
    bps_names: list[str],
    rate_names: list[str],
    default_rate: float = 0.0,
) -> float:
    bps = _first_not_missing(d, bps_names, default=None)
    if bps is not None:
        return _to_float(bps, 0.0) / 10_000.0

    rate = _first_not_missing(d, rate_names, default=None)
    if rate is not None:
        return _to_float(rate, default_rate)

    return float(default_rate)


def _apply_min_max(value: float, min_value: Any = None, max_value: Any = None) -> float:
    out = float(value)
    if min_value is not None and not _is_missing(min_value):
        out = max(out, _to_float(min_value, 0.0))
    if max_value is not None and not _is_missing(max_value):
        cap = _to_float(max_value, np.inf)
        if math.isfinite(cap):
            out = min(out, cap)
    return float(out)


# ============================================================
# Leg-cost normalization / resolution
# ============================================================

def normalize_leg_cost(leg_cost: Mapping[str, Any] | pd.Series | None = None, **overrides) -> dict[str, Any]:
    """
    Normalize a leg-cost mapping.

    Accepts messy column names such as:
      Half_Spread_Bps, halfSpreadBps, Slippage_Bps,
      Short_Borrow_Fee_Annual_Bps, commission_bps, etc.

    Returns a plain dict with canonical snake_case keys.
    """
    raw: dict[str, Any] = {}

    if leg_cost is not None:
        if isinstance(leg_cost, pd.Series):
            raw.update(leg_cost.to_dict())
        elif isinstance(leg_cost, Mapping):
            raw.update(dict(leg_cost))
        else:
            raise TypeError("leg_cost must be a Mapping, pandas Series, or None.")

    raw.update({k: v for k, v in overrides.items() if v is not None})

    cleaned = {_clean_key(k): v for k, v in raw.items()}

    # Alias common variants into canonical names.
    aliases: dict[str, list[str]] = {
        "currency": ["currency", "ccy"],
        "pricing_mode": ["pricing_mode", "pricingmode", "commission_mode", "fee_mode"],

        "half_spread_bps": ["half_spread_bps", "halfspreadbps", "half_spread", "spread_half_bps"],
        "slippage_bps": ["slippage_bps", "slippagebps"],
        "external_fees_bps": ["external_fees_bps", "external_fee_bps", "fees_bps", "exchange_fees_bps"],

        "commission_rate": ["commission_rate", "commissionrate"],
        "commission_bps": ["commission_bps", "commissionbps"],
        "commission_min": ["commission_min", "min_commission", "minimum_commission"],
        "commission_max": ["commission_max", "max_commission", "maximum_commission"],
        "commission_fixed": ["commission_fixed", "fixed_commission", "commission_per_order"],

        "commission_low_rate": ["commission_low_rate", "low_commission_rate"],
        "commission_high_rate": ["commission_high_rate", "high_commission_rate"],
        "commission_low_bps": ["commission_low_bps", "low_commission_bps"],
        "commission_high_bps": ["commission_high_bps", "high_commission_bps"],

        "short_borrow_fee_annual_bps": [
            "short_borrow_fee_annual_bps",
            "borrow_fee_annual_bps",
            "short_fee_bps",
            "borrow_bps",
        ],
        "margin_financing_annual_bps": [
            "margin_financing_annual_bps",
            "financing_annual_bps",
            "margin_rate_bps",
        ],
        # Optional side-specific execution-cost estimates, typically read
        # from an IBKR/metadata cost table. These are ROUND-TRIP bps on
        # the traded notional and are used only by the entry filter.
        "long_round_trip_bps": [
            "long_round_trip_bps",
            "long_rt_bps",
            "long_bps",
            "long_total_bps",
        ],
        "short_round_trip_bps": [
            "short_round_trip_bps",
            "short_rt_bps",
            "short_bps",
            "short_total_bps",
        ],
    }

    out = dict(DEFAULT_LEG_COST)

    for canonical, names in aliases.items():
        val = _first_not_missing(cleaned, names, default=None)
        if val is not None:
            out[canonical] = val

    # Preserve extra cleaned keys as well, so diagnostics can inspect them.
    for k, v in cleaned.items():
        out.setdefault(k, v)

    # Type normalization.
    out["currency"] = str(out.get("currency", "EUR")).upper()
    out["pricing_mode"] = str(out.get("pricing_mode", "fixed")).lower()

    numeric_keys = [
        "half_spread_bps",
        "slippage_bps",
        "external_fees_bps",
        "commission_rate",
        "commission_bps",
        "commission_min",
        "commission_max",
        "commission_fixed",
        "commission_low_rate",
        "commission_high_rate",
        "commission_low_bps",
        "commission_high_bps",
        "short_borrow_fee_annual_bps",
        "margin_financing_annual_bps",
        "long_round_trip_bps",
        "short_round_trip_bps",
    ]

    for k in numeric_keys:
        if k in out and out[k] is not None and not _is_missing(out[k]):
            out[k] = _to_float(out[k], 0.0)
        elif k not in out:
            out[k] = DEFAULT_LEG_COST.get(k)

    return out


def resolve_leg_cost(
    asset: str,
    *,
    cost_by_asset: Mapping[str, Mapping[str, Any]] | pd.DataFrame | None = None,
    default_leg_cost: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Resolve cost settings for one asset.

    Resolution order:
      1. DEFAULT_LEG_COST
      2. default_leg_cost
      3. asset-specific entry in cost_by_asset

    cost_by_asset can be:
      - dict: {asset_name: cost_dict}
      - DataFrame indexed by asset
      - DataFrame with an Asset / Symbol / Ticker / ConId-like column
    """
    base = normalize_leg_cost(default_leg_cost)

    if cost_by_asset is None:
        return base

    asset_key = str(asset)

    asset_cost = None

    if isinstance(cost_by_asset, pd.DataFrame):
        df = cost_by_asset.copy()

        # First try index lookup.
        if asset_key in df.index:
            asset_cost = df.loc[asset_key]
            if isinstance(asset_cost, pd.DataFrame):
                asset_cost = asset_cost.iloc[-1]

        # Then try common asset-name columns.
        if asset_cost is None:
            for col in ["Asset", "asset", "Symbol", "symbol", "Ticker", "ticker", "ConId", "conid", "Column", "column"]:
                if col in df.columns:
                    m = df[df[col].astype(str) == asset_key]
                    if not m.empty:
                        asset_cost = m.iloc[-1]
                        break

    elif isinstance(cost_by_asset, Mapping):
        # Exact key first.
        if asset_key in cost_by_asset:
            asset_cost = cost_by_asset[asset_key]
        else:
            # Case-insensitive fallback.
            lower_map = {str(k).lower(): v for k, v in cost_by_asset.items()}
            asset_cost = lower_map.get(asset_key.lower())

    else:
        raise TypeError("cost_by_asset must be a Mapping, DataFrame, or None.")

    if asset_cost is None:
        return base

    out = dict(base)
    out.update(normalize_leg_cost(asset_cost))
    return normalize_leg_cost(out)


# ============================================================
# One-way trading cost
# ============================================================

def ibkr_europe_stock_etf_commission(
    trade_value: float,
    currency: str = "EUR",
    pricing_mode: str = "fixed",
    commission_rate: float = 0.0005,
    external_fees_bps: float = 0.0,
) -> float:
    """
    Approximate IBKR Europe stock/ETF commission helper.

    Pricing rules:
      fixed: max(fixed_min, commission_rate * notional)
      tiered: max(tiered_min, commission_rate * notional) + external fees
    """
    v = abs(_to_float(trade_value, 0.0))
    if v <= 0:
        return 0.0

    ccy = str(currency).upper()
    mode = str(pricing_mode).lower()

    fixed_min = {"EUR": 3.00, "GBP": 3.00, "USD": 4.00}.get(ccy, 3.00)
    tiered_min = {"EUR": 1.25, "GBP": 1.00, "USD": 1.70}.get(ccy, 1.25)

    rate_cost = v * _to_float(commission_rate, 0.0)

    if mode == "fixed":
        return float(max(fixed_min, rate_cost))

    if mode == "tiered":
        fee = v * _to_float(external_fees_bps, 0.0) / 10_000.0
        return float(max(tiered_min, rate_cost) + fee)

    if mode in ("bps", "explicit_bps", "custom"):
        return float(rate_cost)

    if mode in ("zero", "none", "no_cost"):
        return 0.0

    raise ValueError("pricing_mode must be one of: fixed, tiered, bps, explicit_bps, custom, zero.")


def _commission_from_cost_dict(
    trade_value: float,
    cost: Mapping[str, Any],
    *,
    variant: str = "base",
) -> float:
    v = abs(_to_float(trade_value, 0.0))
    if v <= 0:
        return 0.0

    mode = str(cost.get("pricing_mode", "fixed")).lower()

    if mode in ("zero", "none", "no_cost"):
        return 0.0

    if variant == "low":
        rate = _rate_from_bps_or_rate(
            cost,
            bps_names=["commission_low_bps", "low_commission_bps", "commission_bps"],
            rate_names=["commission_low_rate", "low_commission_rate", "commission_rate"],
            default_rate=_to_float(cost.get("commission_rate"), 0.0),
        )
    elif variant == "high":
        rate = _rate_from_bps_or_rate(
            cost,
            bps_names=["commission_high_bps", "high_commission_bps", "commission_bps"],
            rate_names=["commission_high_rate", "high_commission_rate", "commission_rate"],
            default_rate=_to_float(cost.get("commission_rate"), 0.0),
        )
    else:
        rate = _rate_from_bps_or_rate(
            cost,
            bps_names=["commission_bps"],
            rate_names=["commission_rate"],
            default_rate=_to_float(DEFAULT_LEG_COST["commission_rate"], 0.0),
        )

    fixed = _to_float(cost.get("commission_fixed"), 0.0)
    raw = fixed + v * rate

    if mode in ("fixed", "tiered"):
        # Use exchange/currency defaults unless user explicitly overrides commission_min.
        if cost.get("commission_min") is None or _is_missing(cost.get("commission_min")):
            ccy = str(cost.get("currency", "EUR")).upper()
            if mode == "fixed":
                min_comm = {"EUR": 3.00, "GBP": 3.00, "USD": 4.00}.get(ccy, 3.00)
            else:
                min_comm = {"EUR": 1.25, "GBP": 1.00, "USD": 1.70}.get(ccy, 1.25)
        else:
            min_comm = cost.get("commission_min")

        max_comm = cost.get("commission_max")
        return _apply_min_max(raw, min_comm, max_comm)

    # bps/custom mode only applies explicit min/max when supplied.
    return _apply_min_max(raw, cost.get("commission_min"), cost.get("commission_max"))


def one_way_trade_cost(
    trade_value: float,
    leg_cost: Mapping[str, Any] | pd.Series | None = None,
    **kwargs,
) -> dict[str, float]:
    """
    Estimate one-way cost for a trade notional.

    Parameters
    ----------
    trade_value:
        Absolute or signed trade notional. The absolute value is used.
    leg_cost:
        Optional cost mapping. This is the new engine-style call.
    **kwargs:
        Optional direct fields for simple direct calls.

    Returns
    -------
    dict with:
      commission, commission_low, commission_high,
      spread_cost, slippage_cost, external_fees,
      total_cost, total_cost_low, total_cost_high
    """
    v = abs(_to_float(trade_value, 0.0))

    cost = normalize_leg_cost(leg_cost, **kwargs)

    if v <= 0:
        return {
            "trade_value": 0.0,
            "commission": 0.0,
            "commission_low": 0.0,
            "commission_high": 0.0,
            "spread_cost": 0.0,
            "slippage_cost": 0.0,
            "external_fees": 0.0,
            "total_cost": 0.0,
            "total_cost_low": 0.0,
            "total_cost_high": 0.0,
        }

    if str(cost.get("pricing_mode", "")).lower() in ("zero", "none", "no_cost"):
        return {
            "trade_value": float(v),
            "commission": 0.0,
            "commission_low": 0.0,
            "commission_high": 0.0,
            "spread_cost": 0.0,
            "slippage_cost": 0.0,
            "external_fees": 0.0,
            "total_cost": 0.0,
            "total_cost_low": 0.0,
            "total_cost_high": 0.0,
        }

    commission = _commission_from_cost_dict(v, cost, variant="base")
    commission_low = _commission_from_cost_dict(v, cost, variant="low")
    commission_high = _commission_from_cost_dict(v, cost, variant="high")

    spread_cost = v * _to_float(cost.get("half_spread_bps"), 0.0) / 10_000.0
    slippage_cost = v * _to_float(cost.get("slippage_bps"), 0.0) / 10_000.0
    external_fees = v * _to_float(cost.get("external_fees_bps"), 0.0) / 10_000.0

    # Keep external fees as an explicit separate field in total_cost.
    common_non_commission = spread_cost + slippage_cost + external_fees

    return {
        "trade_value": float(v),

        "commission": float(commission),
        "commission_low": float(commission_low),
        "commission_high": float(commission_high),

        "spread_cost": float(spread_cost),
        "slippage_cost": float(slippage_cost),
        "external_fees": float(external_fees),

        "total_cost": float(commission + common_non_commission),
        "total_cost_low": float(commission_low + common_non_commission),
        "total_cost_high": float(commission_high + common_non_commission),
    }


# ============================================================
# Pair entry / round-trip cost
# ============================================================

def estimate_round_trip_trade_cost(
    *,
    signal_value: float,
    price_1: float,
    price_2: float,
    beta: float,
    allocated_capital: float,
    cost_asset1: Mapping[str, Any] | pd.Series | None = None,
    cost_asset2: Mapping[str, Any] | pd.Series | None = None,
    rounding: str = "floor",
    expected_holding_bars: float | None = None,
    expected_holding_calendar_days: float | None = None,
    trading_days_per_year: float = 252.0,
    include_expected_borrow: bool = True,
) -> dict[str, float]:
    """
    Estimate entry + exit cost for the entry filter.

    Fixes versus the simplified version:
    1. If a leg-cost dict contains long_round_trip_bps / short_round_trip_bps,
       those side-specific ROUND-TRIP bps are used for that leg.
    2. If include_expected_borrow=True, expected short-borrow carry is added
       for the leg(s) that would be short under the proposed signal.
    3. If side-specific bps are absent, the fallback remains 2 * one_way_trade_cost.

    expected_holding_bars uses a trading-day convention.
    expected_holding_calendar_days uses ACT/365.25.
    If both are supplied, expected_holding_calendar_days takes precedence.
    """
    # Import inside the function to avoid circular import at module import time.
    from pair_trading.entry_exit_rules import pair_target_quantities_on_entry

    target = pair_target_quantities_on_entry(
        signal_value=signal_value,
        price_1=price_1,
        price_2=price_2,
        beta=beta,
        allocated_capital=allocated_capital,
        rounding=rounding,
    )

    qty1 = int(target["qty_1"])
    qty2 = int(target["qty_2"])

    one_way_value_1 = abs(qty1) * _to_float(price_1, 0.0)
    one_way_value_2 = abs(qty2) * _to_float(price_2, 0.0)

    c1 = normalize_leg_cost(cost_asset1)
    c2 = normalize_leg_cost(cost_asset2)

    c1_entry = one_way_trade_cost(one_way_value_1, c1)
    c2_entry = one_way_trade_cost(one_way_value_2, c2)

    def _side_specific_rt_cost(
        abs_notional: float,
        qty: int,
        cost: Mapping[str, Any],
        fallback_one_way: Mapping[str, Any],
    ):
        """Return side-specific round-trip cost for one leg."""
        abs_notional = float(abs(abs_notional))
        qty = int(qty)

        if abs_notional <= 0 or qty == 0:
            return 0.0, False, np.nan

        side = "SHORT" if qty < 0 else "LONG"
        commission_mode = str(cost.get("commission_mode", "")).lower()

        # ------------------------------------------------------------
        # Preferred path: exact fixed commission + bps execution cost + short borrow holding bps.
        # ------------------------------------------------------------
        if commission_mode == "fixed_per_order":
            half_spread_bps = _to_float(
                cost.get("half_spread_bps_used", cost.get("half_spread_bps", 0.0)),
                0.0,
            )
            slippage_bps = _to_float(
                cost.get("slippage_bps_one_way_used", cost.get("slippage_bps", 0.0)),
                0.0,
            )
            external_fees_bps = _to_float(
                cost.get("external_fees_bps_one_way_used", cost.get("external_fees_bps", 0.0)),
                0.0,
            )

            fixed_commission = _to_float(
                cost.get(
                    "fixed_commission_per_order_eur",
                    cost.get("commission_fixed", cost.get("commission_per_order", 0.0)),
                ),
                0.0,
            )

            # Entry + exit trading cost for this leg.
            trading_bps = 2.0 * (half_spread_bps + slippage_bps + external_fees_bps)
            trading_cost = abs_notional * trading_bps / 10_000.0
            commission_cost = 2.0 * fixed_commission

            borrow_cost = 0.0
            if side == "SHORT":
                # Expected holding-period borrow assumption from the final cost CSV.
                borrow_fee_for_holding_bps = _to_float(
                    cost.get("borrow_fee_for_holding_bps", 0.0),
                    0.0,
                )
                borrow_cost = abs_notional * borrow_fee_for_holding_bps / 10_000.0

            amount = float(trading_cost + commission_cost + borrow_cost)
            eq_bps = float(amount / abs_notional * 10_000.0) if abs_notional > 0 else np.nan
            return amount, True, eq_bps

        # ------------------------------------------------------------
        # Fallback: use side-specific round-trip bps if available.
        # ------------------------------------------------------------
        bps_key = "short_round_trip_bps" if qty < 0 else "long_round_trip_bps"
        bps_raw = cost.get(bps_key, None)
        if bps_raw is not None and not _is_missing(bps_raw):
            bps = _to_float(bps_raw, np.nan)
            if math.isfinite(bps):
                return float(abs_notional * bps / 10_000.0), True, float(bps)

        # ------------------------------------------------------------
        # Last fallback: symmetric one-way model doubled.
        # ------------------------------------------------------------
        return float(2.0 * fallback_one_way["total_cost"]), False, np.nan


    rt_exec_1, used_side_1, side_bps_1 = _side_specific_rt_cost(one_way_value_1, qty1, c1, c1_entry)
    rt_exec_2, used_side_2, side_bps_2 = _side_specific_rt_cost(one_way_value_2, qty2, c2, c2_entry)

    # Component breakdown is available only for the fallback one-way model.
    # If side-specific bps are used, we keep total cost exact and component
    # fields as the fallback approximation for diagnostics.
    entry_cost = c1_entry["total_cost"] + c2_entry["total_cost"]
    entry_cost_low = c1_entry["total_cost_low"] + c2_entry["total_cost_low"]
    entry_cost_high = c1_entry["total_cost_high"] + c2_entry["total_cost_high"]

    entry_commission = c1_entry["commission"] + c2_entry["commission"]
    entry_spread = c1_entry["spread_cost"] + c2_entry["spread_cost"]
    entry_slippage = c1_entry["slippage_cost"] + c2_entry["slippage_cost"]
    entry_external = c1_entry["external_fees"] + c2_entry["external_fees"]

    execution_round_trip_cost = float(rt_exec_1 + rt_exec_2)

    expected_borrow_cost = 0.0
    if bool(include_expected_borrow):
        if expected_holding_calendar_days is not None and not _is_missing(expected_holding_calendar_days):
            yf = max(_to_float(expected_holding_calendar_days, 0.0), 0.0) / 365.25
        elif expected_holding_bars is not None and not _is_missing(expected_holding_bars):
            yf = max(_to_float(expected_holding_bars, 0.0), 0.0) / max(_to_float(trading_days_per_year, 252.0), 1.0)
        else:
            yf = 0.0

        if qty1 < 0:
            expected_borrow_cost += one_way_value_1 * _to_float(c1.get("short_borrow_fee_annual_bps"), 0.0) / 10_000.0 * yf
        if qty2 < 0:
            expected_borrow_cost += one_way_value_2 * _to_float(c2.get("short_borrow_fee_annual_bps"), 0.0) / 10_000.0 * yf

    total_round_trip_cost = float(execution_round_trip_cost + expected_borrow_cost)

    return {
        "qty_1": float(qty1),
        "qty_2": float(qty2),

        "one_way_trade_value_1": float(one_way_value_1),
        "one_way_trade_value_2": float(one_way_value_2),
        "one_way_total_trade_value": float(one_way_value_1 + one_way_value_2),

        "entry_cost_asset1": float(c1_entry["total_cost"]),
        "entry_cost_asset2": float(c2_entry["total_cost"]),
        "entry_total_cost": float(entry_cost),

        "execution_round_trip_cost_asset1": float(rt_exec_1),
        "execution_round_trip_cost_asset2": float(rt_exec_2),
        "execution_round_trip_cost": float(execution_round_trip_cost),
        "expected_borrow_cost": float(expected_borrow_cost),
        "total_round_trip_cost": float(total_round_trip_cost),
        "total_round_trip_cost_low": float(2.0 * entry_cost_low + expected_borrow_cost),
        "total_round_trip_cost_high": float(2.0 * entry_cost_high + expected_borrow_cost),

        "round_trip_commission": float(2.0 * entry_commission),
        "round_trip_spread_cost": float(2.0 * entry_spread),
        "round_trip_slippage_cost": float(2.0 * entry_slippage),
        "round_trip_external_fees": float(2.0 * entry_external),

        "used_side_specific_cost_asset1": bool(used_side_1),
        "used_side_specific_cost_asset2": bool(used_side_2),
        "side_specific_bps_asset1": float(side_bps_1) if math.isfinite(side_bps_1) else np.nan,
        "side_specific_bps_asset2": float(side_bps_2) if math.isfinite(side_bps_2) else np.nan,
    }


# ============================================================
# Carry / borrow / financing
# ============================================================

def _elapsed_year_fraction(
    prev_dt,
    dt,
    *,
    day_count: str = "calendar",
    trading_days_per_year: float = 252.0,
) -> float:
    mode = str(day_count).lower()

    if prev_dt is None or dt is None:
        return 0.0

    t0 = pd.Timestamp(prev_dt)
    t1 = pd.Timestamp(dt)

    if t1 <= t0:
        return 0.0

    if mode in ("calendar", "actual", "act365", "actual365"):
        days = (t1 - t0) / pd.Timedelta(days=1)
        return float(days / 365.25)

    if mode in ("trading", "bars", "business"):
        # One observed bar. For intraday, pass a larger trading_days_per_year
        # such as 252*78 for 5-minute bars.
        return float(1.0 / max(_to_float(trading_days_per_year, 252.0), 1.0))

    raise ValueError("day_count must be 'calendar' or 'trading'.")


def borrow_cost_for_short_notional(
    *,
    short_notional: float,
    leg_cost: Mapping[str, Any] | pd.Series | None = None,
    prev_dt=None,
    dt=None,
    day_count: str = "calendar",
    trading_days_per_year: float = 252.0,
) -> float:
    """
    Borrow cost charged on an existing short notional between prev_dt and dt.
    """
    v = abs(_to_float(short_notional, 0.0))
    if v <= 0:
        return 0.0

    cost = normalize_leg_cost(leg_cost)
    annual_bps = _to_float(cost.get("short_borrow_fee_annual_bps"), 0.0)
    if annual_bps <= 0:
        return 0.0

    yf = _elapsed_year_fraction(
        prev_dt,
        dt,
        day_count=day_count,
        trading_days_per_year=trading_days_per_year,
    )
    return float(v * annual_bps / 10_000.0 * yf)


def financing_cost_for_debit_notional(
    *,
    debit_notional: float,
    leg_cost: Mapping[str, Any] | pd.Series | None = None,
    prev_dt=None,
    dt=None,
    day_count: str = "calendar",
    trading_days_per_year: float = 252.0,
) -> float:
    """
    Optional margin/debit financing helper.

    The current pair_engine.py does not call this directly, but it is useful
    for notebook diagnostics or future portfolio-level financing.
    """
    v = max(_to_float(debit_notional, 0.0), 0.0)
    if v <= 0:
        return 0.0

    cost = normalize_leg_cost(leg_cost)
    annual_bps = _to_float(cost.get("margin_financing_annual_bps"), 0.0)
    if annual_bps <= 0:
        return 0.0

    yf = _elapsed_year_fraction(
        prev_dt,
        dt,
        day_count=day_count,
        trading_days_per_year=trading_days_per_year,
    )
    return float(v * annual_bps / 10_000.0 * yf)


# ============================================================
# Convenience builders
# ============================================================

def make_default_leg_cost(
    *,
    currency: str = "EUR",
    pricing_mode: str = "fixed",
    half_spread_bps: float = 2.5,
    slippage_bps: float = 0.0,
    commission_rate: float = 0.0005,
    external_fees_bps: float = 0.0,
    short_borrow_fee_annual_bps: float = 0.0,
    margin_financing_annual_bps: float = 0.0,
    commission_min: float | None = None,
    commission_max: float | None = None,
    commission_fixed: float | None = None,
) -> dict[str, Any]:
    """
    Build a default leg-cost dict for all assets.
    """
    return normalize_leg_cost({
        "currency": currency,
        "pricing_mode": pricing_mode,
        "half_spread_bps": half_spread_bps,
        "slippage_bps": slippage_bps,
        "commission_rate": commission_rate,
        "external_fees_bps": external_fees_bps,
        "short_borrow_fee_annual_bps": short_borrow_fee_annual_bps,
        "margin_financing_annual_bps": margin_financing_annual_bps,
        "commission_min": commission_min,
        "commission_max": commission_max,
        "commission_fixed": commission_fixed,
    })


def build_cost_by_asset(
    costs_df: pd.DataFrame,
    *,
    asset_col: str | None = None,
    default_leg_cost: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Convert a cost table to {asset: normalized_cost_dict}.

    If asset_col is None, the function tries common columns:
    Asset, asset, Symbol, symbol, Ticker, ticker, Column, column.
    If none exists, it uses the DataFrame index as the asset key.
    """
    if costs_df is None or len(costs_df) == 0:
        return {}

    df = costs_df.copy()

    if asset_col is None:
        for c in ["Asset", "asset", "Symbol", "symbol", "Ticker", "ticker", "Column", "column", "ConId", "conid"]:
            if c in df.columns:
                asset_col = c
                break

    out: dict[str, dict[str, Any]] = {}

    if asset_col is None:
        iterable = ((idx, row) for idx, row in df.iterrows())
    else:
        iterable = ((row[asset_col], row) for _, row in df.iterrows())

    for asset, row in iterable:
        if _is_missing(asset):
            continue

        base = normalize_leg_cost(default_leg_cost)
        row_cost = normalize_leg_cost(row)
        base.update(row_cost)
        out[str(asset)] = normalize_leg_cost(base)

    return out


def load_cost_by_asset_csv(
    path: str,
    *,
    asset_col: str | None = None,
    default_leg_cost: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Load a CSV cost table and convert it to cost_by_asset.
    """
    df = pd.read_csv(path)
    return build_cost_by_asset(
        df,
        asset_col=asset_col,
        default_leg_cost=default_leg_cost,
    )
