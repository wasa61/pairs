# pair_trading/hybrid_pair.py
"""Utilities for mixed-frequency pair-trading backtests.

This module gives a compact, explicit path for the main use case:
    daily parameter prices + intraday execution prices
and also supports daily+daily or intraday+intraday by choosing the two inputs.

The walk-forward orchestration in backtest.py now exposes the same concepts via
param_prices / execution_prices, but this module is easier to unit-test and to
use for one-pair diagnostics.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from pair_trading.bar_config import BarConfig, DAILY_BARS
from pair_trading.costs import resolve_leg_cost
from pair_trading.entry_exit_rules import PairStrategyConfig
from pair_trading.pair_engine import run_pair_signal_backtest
from pair_trading.price_utils import normalize_pair_prices
from pair_trading.reranking import (
    estimate_pair_regression_params,
    generate_rule_based_pair_signal,
)


def estimate_parameter_snapshot(
    *,
    param_prices: pd.DataFrame,
    asset1: str,
    asset2: str,
    config: PairStrategyConfig,
    param_start=None,
    param_end=None,
    min_obs: int = 60,
    fallback_alpha: float | None = None,
    fallback_beta: float | None = None,
    param_bar_config: BarConfig = DAILY_BARS,
) -> dict[str, Any]:
    """Estimate alpha/beta/spread mean/std on the parameter price frequency."""
    est = estimate_pair_regression_params(
        prices=param_prices,
        asset1=asset1,
        asset2=asset2,
        start=param_start,
        end=param_end,
        use_log=bool(config.use_log),
        min_obs=int(min_obs),
        fallback_alpha=fallback_alpha,
        fallback_beta=fallback_beta,
        normalize_dates=bool(param_bar_config.normalize_dates),
    )
    return {
        "alpha": est.get("alpha", np.nan),
        "beta": est.get("beta", np.nan),
        "spread_mean": est.get("spread_mean", np.nan),
        "spread_std": est.get("spread_std", np.nan),
        "expected_profit_spread_mean": est.get("spread_mean", np.nan),
        "param_start": est.get("start", param_start),
        "param_end": est.get("end", param_end),
        "param_n_obs": est.get("n_obs", np.nan),
        "param_source": est.get("beta_source", "rolling_ols"),
        "param_error": est.get("estimation_error", ""),
        "raw_estimate": est,
    }


def run_hybrid_pair_backtest(
    *,
    param_prices: pd.DataFrame,
    execution_prices: pd.DataFrame,
    asset1: str,
    asset2: str,
    allocated_capital: float,
    config: PairStrategyConfig,
    default_leg_cost: Mapping[str, Any] | None = None,
    cost_by_asset: Mapping[str, Mapping[str, Any]] | None = None,
    param_start=None,
    param_end=None,
    execution_signal_start=None,
    execution_start=None,
    execution_end=None,
    param_min_obs: int = 60,
    fallback_alpha: float | None = None,
    fallback_beta: float | None = None,
    param_bar_config: BarConfig = DAILY_BARS,
    execution_bar_config: BarConfig = DAILY_BARS,
    borrow_day_count: str = "calendar",
    rounding: str | None = None,
    force_close_at_end: bool = True,
    allow_short: bool = True,
) -> dict[str, Any]:
    """Run one pair with separate parameter and execution price matrices.

    PnL is always computed on `execution_prices`; parameter prices only define
    the alpha/beta/spread distribution used to create the execution signal.
    """
    snapshot = estimate_parameter_snapshot(
        param_prices=param_prices,
        asset1=asset1,
        asset2=asset2,
        config=config,
        param_start=param_start,
        param_end=param_end,
        min_obs=int(param_min_obs),
        fallback_alpha=fallback_alpha,
        fallback_beta=fallback_beta,
        param_bar_config=param_bar_config,
    )

    beta = float(snapshot.get("beta", np.nan))
    if not np.isfinite(beta):
        raise ValueError(f"Parameter snapshot has non-finite beta: {snapshot}")

    exec_pair_prices = normalize_pair_prices(
        execution_prices,
        asset1,
        asset2,
        start=execution_signal_start,
        end=execution_end,
        normalize_dates=bool(execution_bar_config.normalize_dates),
    )

    c1 = resolve_leg_cost(asset1, cost_by_asset=cost_by_asset, default_leg_cost=default_leg_cost)
    c2 = resolve_leg_cost(asset2, cost_by_asset=cost_by_asset, default_leg_cost=default_leg_cost)

    strategy = generate_rule_based_pair_signal(
        pair_prices=exec_pair_prices,
        asset1=asset1,
        asset2=asset2,
        beta=beta,
        allocated_capital=float(allocated_capital),
        cost_asset1=c1,
        cost_asset2=c2,
        config=config,
        trade_start=execution_start,
        normalize_dates=bool(execution_bar_config.normalize_dates),
        parameter_snapshot=snapshot,
    )

    pair_data = {
        "pair_prices": exec_pair_prices,
        "asset1": asset1,
        "asset2": asset2,
        "beta": beta,
        "signal": strategy["signal"],
        "zscore": strategy["zscore"],
        "allocated_capital": float(allocated_capital),
        "pair_id": f"{asset1}||{asset2}",
        "pair_rank": 0,
        "metadata": {
            "parameter_snapshot": snapshot,
            "param_bar_config": getattr(param_bar_config, "__dict__", {}),
            "execution_bar_config": getattr(execution_bar_config, "__dict__", {}),
        },
    }

    engine_kwargs = execution_bar_config.engine_kwargs(
        borrow_day_count=borrow_day_count,
        rounding=config.rounding if rounding is None else rounding,
        force_close_at_end=force_close_at_end,
        allow_short=allow_short,
    )

    engine_out = run_pair_signal_backtest(
        pair_data=pair_data,
        default_leg_cost=default_leg_cost,
        cost_by_asset=cost_by_asset,
        start=execution_start,
        end=execution_end,
        **engine_kwargs,
    )

    engine_out["parameter_snapshot"] = snapshot
    engine_out["strategy_diagnostics"] = strategy["diagnostics"]
    engine_out["pair_data"] = pair_data
    return engine_out
