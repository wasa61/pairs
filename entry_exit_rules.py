# pair_trading/entry_exit_rules.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PairStrategyConfig:
    # All window-like fields are counted in bars.  The legacy names are kept
    # for backward compatibility with existing notebooks/configs.
    z_window: int = 126
    mean_method: str = "rolling"
    std_method: str = "ewm"
    ewm_adjust: bool = False

    entry_z: float = 2.0
    exit_z: float = 0.5

    cost_multiple: float = 2.0

    expected_profit_window: int | None = None
    expected_profit_mean_method: str | None = None
    expected_profit_ewm_adjust: bool | None = None

    coint_check_every_signal: bool = True
    coint_lookback: int = 120
    coint_pvalue_threshold: float = 0.05
    coint_min_obs: int = 90

    # Legacy name. Counted in trading bars, not calendar days.
    max_holding_days: int | None = 60
    # New explicit alias. If not None, it overrides max_holding_days.
    max_holding_bars: int | None = None

    # Legacy name. In the old code this was interpreted as calendar days when
    # provided; keep that behavior.
    expected_borrow_days: float | None = None
    # New explicit alias for trading bars. If provided, it is used only when
    # expected_borrow_days is None.
    expected_borrow_bars: float | None = None
    include_expected_borrow_in_entry_cost: bool = True

    stop_loss_eur: float | None = None
    stop_loss_pct_of_capital: float | None = 0.03

    use_log: bool = True
    rounding: str = "floor"
    force_close_at_end_signal: bool = False

    @property
    def max_holding_bars_effective(self) -> int | None:
        return self.max_holding_bars if self.max_holding_bars is not None else self.max_holding_days

    @property
    def expected_borrow_bars_effective(self) -> float | None:
        return self.expected_borrow_bars

    @property
    def expected_borrow_calendar_days_effective(self) -> float | None:
        return self.expected_borrow_days


def round_signed_quantity(raw_qty: float, rounding: str = "floor") -> int:
    if not np.isfinite(raw_qty):
        return 0

    rounding = str(rounding).lower()

    if rounding == "floor":
        return int(np.sign(raw_qty) * np.floor(abs(raw_qty)))
    if rounding == "round":
        return int(np.round(raw_qty))

    raise ValueError("rounding must be 'floor' or 'round'.")


def pair_target_quantities_on_entry(
    *,
    signal_value: float,
    price_1: float,
    price_2: float,
    beta: float,
    allocated_capital: float,
    rounding: str = "floor",
) -> dict[str, float | int]:
    sig = float(signal_value)

    if not np.isfinite(sig) or sig == 0.0:
        return {
            "qty_1": 0,
            "qty_2": 0,
            "raw_qty_1": np.nan,
            "raw_qty_2": np.nan,
            "target_notional_1": 0.0,
            "target_notional_2": 0.0,
        }

    p1 = float(price_1)
    p2 = float(price_2)
    b = float(beta)

    if not np.isfinite(p1) or p1 <= 0 or not np.isfinite(p2) or p2 <= 0:
        return {
            "qty_1": 0,
            "qty_2": 0,
            "raw_qty_1": np.nan,
            "raw_qty_2": np.nan,
            "target_notional_1": 0.0,
            "target_notional_2": 0.0,
        }

    denom = 1.0 + abs(b) if abs(b) > 0 else 1.0
    w1 = 1.0 / denom
    w2 = -b / denom

    target_notional_1 = sig * float(allocated_capital) * w1
    target_notional_2 = sig * float(allocated_capital) * w2

    raw_qty_1 = target_notional_1 / p1
    raw_qty_2 = target_notional_2 / p2

    return {
        "qty_1": int(round_signed_quantity(raw_qty_1, rounding)),
        "qty_2": int(round_signed_quantity(raw_qty_2, rounding)),
        "raw_qty_1": float(raw_qty_1),
        "raw_qty_2": float(raw_qty_2),
        "target_notional_1": float(target_notional_1),
        "target_notional_2": float(target_notional_2),
    }


def raw_entry_signal_from_zscore(zscore: float, config: PairStrategyConfig) -> float:
    if not np.isfinite(zscore):
        return 0.0

    if zscore <= -float(config.entry_z):
        return 1.0      # long spread = long asset1, short asset2

    if zscore >= float(config.entry_z):
        return -1.0     # short spread = short asset1, long asset2

    return 0.0


def evaluate_exit_rule(
    *,
    position_signal: float,
    zscore: float,
    holding_days: int,
    open_trade_gross_pnl: float,
    allocated_capital: float,
    config: PairStrategyConfig,
) -> dict[str, Any]:
    if float(position_signal) == 0.0:
        return {"should_exit": False, "exit_reason": ""}

    exit_reason = ""

    if np.isfinite(zscore):
        if position_signal > 0 and zscore >= -float(config.exit_z):
            exit_reason = "z_reversion_exit"
        elif position_signal < 0 and zscore <= float(config.exit_z):
            exit_reason = "z_reversion_exit"

    max_holding_bars = getattr(config, "max_holding_bars_effective", None)
    if max_holding_bars is None:
        max_holding_bars = getattr(config, "max_holding_bars", None)
    if max_holding_bars is None:
        max_holding_bars = getattr(config, "max_holding_days", None)

    if not exit_reason and max_holding_bars is not None:
        if int(holding_days) >= int(max_holding_bars):
            exit_reason = "max_holding_bars_exit"

    if not exit_reason and config.stop_loss_eur is not None:
        if float(open_trade_gross_pnl) <= -abs(float(config.stop_loss_eur)):
            exit_reason = "stop_loss_eur_exit"

    if not exit_reason and config.stop_loss_pct_of_capital is not None:
        stop_eur = abs(float(allocated_capital) * float(config.stop_loss_pct_of_capital))
        if float(open_trade_gross_pnl) <= -stop_eur:
            exit_reason = "stop_loss_pct_exit"

    return {
        "should_exit": bool(exit_reason),
        "exit_reason": exit_reason,
    }


def estimate_expected_reversion_pnl(
    *,
    signal_value: float,
    price_1: float,
    price_2: float,
    beta: float,
    spread_mean: float,
    allocated_capital: float,
    use_log: bool,
    rounding: str,
) -> dict[str, float | int]:
    target = pair_target_quantities_on_entry(
        signal_value=signal_value,
        price_1=price_1,
        price_2=price_2,
        beta=beta,
        allocated_capital=allocated_capital,
        rounding=rounding,
    )

    qty_1 = int(target["qty_1"])
    qty_2 = int(target["qty_2"])

    if qty_1 == 0 and qty_2 == 0:
        return {
            "expected_gross_pnl": 0.0,
            "target_price_1_at_mean": np.nan,
            "qty_1": qty_1,
            "qty_2": qty_2,
        }

    if use_log:
        target_price_1 = float(
            np.exp(float(spread_mean) + float(beta) * np.log(float(price_2)))
        )
    else:
        target_price_1 = float(float(spread_mean) + float(beta) * float(price_2))

    expected_gross_pnl = float(qty_1 * (target_price_1 - float(price_1)))
    expected_gross_pnl = max(expected_gross_pnl, 0.0)

    return {
        "expected_gross_pnl": expected_gross_pnl,
        "target_price_1_at_mean": target_price_1,
        "qty_1": qty_1,
        "qty_2": qty_2,
    }


def run_pre_entry_cointegration_check(
    *,
    pair_prices: pd.DataFrame,
    asset1: str,
    asset2: str,
    signal_date: pd.Timestamp,
    lookback: int = 120,
    min_obs: int = 90,
    pvalue_threshold: float = 0.05,
    use_log: bool = True,
    normalize_dates: bool = True,
) -> dict[str, Any]:
    from statsmodels.tsa.stattools import coint

    dt = pd.Timestamp(signal_date)
    if normalize_dates:
        dt = dt.normalize()

    hist = (
        pair_prices
        .loc[pair_prices.index < dt, [asset1, asset2]]
        .dropna()
        .tail(int(lookback))
    )

    if len(hist) < int(min_obs):
        return {
            "coint_pass": False,
            "coint_reason": "insufficient_history",
            "coint_pvalue": np.nan,
            "coint_stat": np.nan,
            "coint_nobs": int(len(hist)),
        }

    y = hist[asset1].astype(float)
    x = hist[asset2].astype(float)

    if use_log:
        y = np.log(y)
        x = np.log(x)

    try:
        stat, pvalue, _crit = coint(y, x)
    except Exception:
        return {
            "coint_pass": False,
            "coint_reason": "coint_failed",
            "coint_pvalue": np.nan,
            "coint_stat": np.nan,
            "coint_nobs": int(len(hist)),
        }

    ok = bool(np.isfinite(pvalue) and pvalue <= float(pvalue_threshold))

    return {
        "coint_pass": ok,
        "coint_reason": "pass" if ok else "pvalue_too_high",
        "coint_pvalue": float(pvalue) if np.isfinite(pvalue) else np.nan,
        "coint_stat": float(stat) if np.isfinite(stat) else np.nan,
        "coint_nobs": int(len(hist)),
    }


def evaluate_entry_rule(
    *,
    raw_signal: float,
    price_1: float,
    price_2: float,
    beta: float,
    expected_profit_spread_mean: float,
    allocated_capital: float,
    estimated_round_trip_cost: float,
    pair_prices: pd.DataFrame,
    asset1: str,
    asset2: str,
    signal_date: pd.Timestamp,
    config: PairStrategyConfig,
    normalize_dates: bool = True,
) -> dict[str, Any]:
    if float(raw_signal) == 0.0:
        return {
            "allow_entry": False,
            "reject_reason": "no_raw_signal",
        }

    if not np.isfinite(expected_profit_spread_mean):
        return {
            "allow_entry": False,
            "reject_reason": "expected_profit_mean_not_ready",
        }

    expected = estimate_expected_reversion_pnl(
        signal_value=raw_signal,
        price_1=price_1,
        price_2=price_2,
        beta=beta,
        spread_mean=float(expected_profit_spread_mean),
        allocated_capital=allocated_capital,
        use_log=config.use_log,
        rounding=config.rounding,
    )

    expected_pnl = float(expected["expected_gross_pnl"])
    round_trip_cost = float(estimated_round_trip_cost)
    pnl_to_cost = expected_pnl / round_trip_cost if round_trip_cost > 0 else np.inf

    cost_ok = bool(expected_pnl >= float(config.cost_multiple) * round_trip_cost)

    out = {
        "allow_entry": False,
        "reject_reason": "",
        "expected_gross_pnl": expected_pnl,
        "estimated_round_trip_cost": round_trip_cost,
        "expected_pnl_to_cost": pnl_to_cost,
        "qty_1": int(expected["qty_1"]),
        "qty_2": int(expected["qty_2"]),
        "coint_pass": False,
        "coint_pvalue": np.nan,
        "coint_stat": np.nan,
        "coint_nobs": 0,
    }

    if not cost_ok:
        out["reject_reason"] = "expected_pnl_below_cost_multiple"
        return out

    if bool(config.coint_check_every_signal):
        coint_result = run_pre_entry_cointegration_check(
            pair_prices=pair_prices,
            asset1=asset1,
            asset2=asset2,
            signal_date=signal_date,
            lookback=int(config.coint_lookback),
            min_obs=int(config.coint_min_obs),
            pvalue_threshold=float(config.coint_pvalue_threshold),
            use_log=config.use_log,
            normalize_dates=normalize_dates,
        )

        out["coint_pass"] = bool(coint_result["coint_pass"])
        out["coint_pvalue"] = coint_result["coint_pvalue"]
        out["coint_stat"] = coint_result["coint_stat"]
        out["coint_nobs"] = coint_result["coint_nobs"]

        if not bool(coint_result["coint_pass"]):
            out["reject_reason"] = f"coint_{coint_result['coint_reason']}"
            return out
    else:
        out["coint_pass"] = True

    out["allow_entry"] = True
    out["reject_reason"] = ""
    return out