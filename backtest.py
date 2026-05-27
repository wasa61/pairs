"""
Clean walk-forward / dynamic-rerank backtest orchestration.

Design goals
------------
1. Keep the modular architecture: data windows, costs, signal generation, pair engine, reranking, and orchestration.
2. Use parallel_map_with_progress for pair-level parallel work.
3. Keep cap/state-machine logic serial because it is path-dependent.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping
import warnings

import numpy as np
import pandas as pd

from pair_trading.entry_exit_rules import PairStrategyConfig
from pair_trading.bar_config import BarConfig
from pair_trading.window_builder import (
    get_clean_bar_index,
    make_sliding_windows_from_prices,
    make_intra_test_rerank_windows_from_prices,
)
from pair_trading.costs import resolve_leg_cost
from pair_trading.pair_engine import run_pair_signal_backtest
from pair_trading.price_utils import normalize_pair_prices, slice_prepared_pair_prices
from pair_trading.row_utils import first_existing as _first_existing, float_or_nan as _float_or_nan
from pair_trading.reranking import (
    compute_pair_quality_filter_metrics,
    evaluate_pair_quality_filters,
    estimate_pair_regression_params,
    generate_rule_based_pair_signal,
    parallel_map_with_progress,
    rank_candidates_for_trading,
)


# ============================================================
# Small helpers
# ============================================================

def _empty_output() -> dict[str, Any]:
    return {
        "summary": pd.DataFrame(),
        "daily": pd.DataFrame(),
        "trades": pd.DataFrame(),
        "diagnostics": pd.DataFrame(),
        "portfolio_daily": pd.DataFrame(),
        "cap_log": pd.DataFrame(),
        "portfolio_cap_log": pd.DataFrame(),
        "selected_by_rerank": pd.DataFrame(),
        "rerank_windows": pd.DataFrame(),
        "rerank_schedule": pd.DataFrame(),
        "train_summary": pd.DataFrame(),
        "train_by_rerank": {},
        "errors": pd.DataFrame(),
        "by_pair": {},
        "pre_cap_by_pair": {},
    }


def _progress_iter(
    iterable,
    *,
    enabled: bool,
    total: int | None = None,
    desc: str | None = None,
    leave: bool = True,
):
    if not bool(enabled):
        return iterable
    try:
        from tqdm.auto import tqdm
        return tqdm(iterable, total=total, desc=desc, leave=leave, dynamic_ncols=True)
    except Exception:
        return iterable


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    frames = [x for x in frames if isinstance(x, pd.DataFrame) and not x.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _cell_key(x: Any) -> Any:
    if isinstance(x, (tuple, list, dict, set)):
        return repr(x)
    return x


def _to_ts(x) -> pd.Timestamp:
    return pd.Timestamp(x)


def _lookback_start_by_bars(index, anchor, bars: int) -> pd.Timestamp:
    idx = get_clean_bar_index(index)
    anchor_ts = pd.Timestamp(anchor)
    pos = int(idx.searchsorted(anchor_ts, side="left"))
    start_pos = max(0, pos - int(bars))
    return pd.Timestamp(idx[start_pos])


def _lookback_start_by_n_obs_inclusive(index, anchor, n_obs: int) -> pd.Timestamp:
    """
    Return start date so that [start, anchor] contains exactly n_obs bars
    when enough history exists.

    Use this for regression / beta estimation windows where n_obs means
    sample size, not warmup length.

    Example:
        n_obs = 63
        anchor = train_end
        output start gives exactly 63 observations including train_end.
    """
    idx = get_clean_bar_index(index)
    anchor_ts = pd.Timestamp(anchor)

    # Use the last available bar <= anchor_ts as the inclusive end.
    end_pos = int(idx.searchsorted(anchor_ts, side="right")) - 1

    if end_pos < 0:
        return pd.Timestamp(idx[0])

    start_pos = max(0, end_pos - int(n_obs) + 1)
    return pd.Timestamp(idx[start_pos])


def _row_assets(row: pd.Series) -> tuple[str, str]:
    a1 = _first_existing(row, ("Asset_1", "asset1", "Asset1", "Y", "Leg1"), None)
    a2 = _first_existing(row, ("Asset_2", "asset2", "Asset2", "X", "Leg2"), None)
    if a1 is None or a2 is None:
        raise ValueError("Cannot resolve Asset_1 / Asset_2 from row.")
    return str(a1), str(a2)


def _row_base_key(row: pd.Series, fallback: Any) -> Any:
    value = _first_existing(
        row,
        ("Base_Result_Index", "Result_Index", "result_index"),
        fallback,
    )
    if isinstance(value, np.integer):
        return int(value)
    return value


def _instance_key(base_key: Any, rerank_id: int) -> tuple[Any, int]:
    return (base_key, int(rerank_id))


def _base_key_from_item(item: Mapping[str, Any]) -> Any:
    return item.get("base_key", item.get("key"))


def _assets_from_item(item: Mapping[str, Any]) -> tuple[str, str]:
    pdct = item.get("pair_data", {}) or {}
    return str(pdct.get("asset1", "")), str(pdct.get("asset2", ""))


def _active_asset_counts(
    active_keys: set[Any],
    item_by_key: Mapping[Any, Mapping[str, Any]],
) -> Counter:
    out: Counter = Counter()
    for key in active_keys:
        a1, a2 = _assets_from_item(item_by_key[key])
        if a1:
            out[a1] += 1
        if a2:
            out[a2] += 1
    return out


def _rank_period_for_date(dt, rerank_periods: list[dict[str, Any]]) -> dict[str, Any]:
    ts = pd.Timestamp(dt)
    for p in rerank_periods:
        if pd.Timestamp(p["start"]) <= ts <= pd.Timestamp(p["end"]):
            return p
    return {}


def _normalize_signal_to_dates(s: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    out = pd.Series(s).copy()
    out.index = pd.to_datetime(out.index)
    out = out.sort_index()
    if out.index.has_duplicates:
        out = out.groupby(level=0).last()
    out = pd.to_numeric(out, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out.reindex(dates).fillna(0.0).astype(float)


def _date_index_between(prices: pd.DataFrame, start, end) -> pd.DatetimeIndex:
    idx = get_clean_bar_index(prices)
    return idx[(idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end))]


def _resolve_price_inputs(
    prices: pd.DataFrame | None = None,
    *,
    param_prices: pd.DataFrame | None = None,
    execution_prices: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (param_prices, execution_prices) with old `prices` fallback."""
    pp = param_prices if param_prices is not None else prices
    ep = execution_prices if execution_prices is not None else prices
    if pp is None or ep is None:
        raise ValueError("Pass prices=... or both param_prices=... and execution_prices=...")
    return pp, ep




def _resolve_frequency_configs(
    *,
    param_bar_config: BarConfig | None = None,
    execution_bar_config: BarConfig | None = None,
    param_normalize_dates: bool = True,
    execution_normalize_dates: bool = True,
    engine_kwargs: Mapping[str, Any] | None = None,
) -> tuple[bool, bool, dict[str, Any], dict[str, Any]]:
    """Resolve deprecated normalize booleans and BarConfig objects.

    Returns:
        param_normalize_dates, execution_normalize_dates,
        train_engine_kwargs, execution_engine_kwargs

    Important: train ranking runs on parameter bars, so it must not inherit
    intraday execution annualization / summary settings by accident.
    """
    base_engine_kwargs = dict(engine_kwargs or {})

    if param_bar_config is not None:
        param_normalize_dates = bool(param_bar_config.normalize_dates)
        train_engine_kwargs = {**param_bar_config.engine_kwargs(), **base_engine_kwargs}
    else:
        train_engine_kwargs = dict(base_engine_kwargs)
        train_engine_kwargs.setdefault("normalize_dates", bool(param_normalize_dates))

    if execution_bar_config is not None:
        execution_normalize_dates = bool(execution_bar_config.normalize_dates)
        execution_engine_kwargs = {**execution_bar_config.engine_kwargs(), **base_engine_kwargs}
    else:
        execution_engine_kwargs = dict(base_engine_kwargs)
        execution_engine_kwargs.setdefault("normalize_dates", bool(execution_normalize_dates))

    return (
        bool(param_normalize_dates),
        bool(execution_normalize_dates),
        train_engine_kwargs,
        execution_engine_kwargs,
    )

def _map_execution_start(index, ts) -> pd.Timestamp:
    """Map a parameter timestamp/date to the first execution bar on/after it."""
    idx = get_clean_bar_index(index)
    t = pd.Timestamp(ts)
    # If t is midnight and execution is intraday, this naturally returns the
    # first bar of that date.
    pos = int(idx.searchsorted(t, side="left"))
    if pos >= len(idx):
        return pd.Timestamp(idx[-1])
    return pd.Timestamp(idx[pos])


def _map_execution_end(index, ts) -> pd.Timestamp:
    """Map a parameter timestamp/date to the last execution bar on/before it.

    If `ts` is a midnight date and execution bars are intraday, include the full
    calendar date by using < date + 1 day.
    """
    idx = get_clean_bar_index(index)
    t = pd.Timestamp(ts)
    if t == t.normalize():
        end_exclusive = t.normalize() + pd.Timedelta(days=1)
        pos = int(idx.searchsorted(end_exclusive, side="left")) - 1
    else:
        pos = int(idx.searchsorted(t, side="right")) - 1
    if pos < 0:
        return pd.Timestamp(idx[0])
    return pd.Timestamp(idx[pos])


# ============================================================
# Train-summary to original-candidate selection
# ============================================================

def _resolve_result_row_by_key(results: pd.DataFrame, key: Any) -> pd.Series | None:
    if key in results.index:
        row = results.loc[key]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        return pd.Series(row, name=key)

    if "Result_Index" in results.columns:
        mask = results["Result_Index"].astype(str) == str(key)
        if mask.any():
            row = results.loc[mask].iloc[0]
            return pd.Series(row, name=row.name)

    return None


def _sort_train_summary_for_selection(train_summary: pd.DataFrame) -> pd.DataFrame:
    df = train_summary.copy()

    if "Robust_Rank" in df.columns:
        return df.sort_values("Robust_Rank", ascending=True, kind="mergesort")

    if "Final_Rank_Score" in df.columns:
        return df.sort_values("Final_Rank_Score", ascending=False, kind="mergesort")

    if "Total_Net_PnL" in df.columns:
        return df.sort_values("Total_Net_PnL", ascending=False, kind="mergesort")

    if "BT_Total_Net_PnL" in df.columns:
        return df.sort_values("BT_Total_Net_PnL", ascending=False, kind="mergesort")

    return df


def _select_test_rows_from_train_summary(
    *,
    results: pd.DataFrame,
    train_summary: pd.DataFrame,
    top_n_for_test: int | None,
    require_train_robust_filter_pass: bool,
) -> tuple[pd.DataFrame, list[Any]]:
    """Map train-summary rows back to original result rows.

    Important:
    The test snapshot must be built from original result rows, not from the
    train summary row itself. The train summary only defines ranking/order.
    """
    if train_summary is None or train_summary.empty:
        return pd.DataFrame(), []

    work = train_summary.copy()

    if require_train_robust_filter_pass and "Robust_Filter_Pass" in work.columns:
        work = work.loc[work["Robust_Filter_Pass"].astype(bool)].copy()

    work = _sort_train_summary_for_selection(work)

    if top_n_for_test is not None:
        work = work.head(int(top_n_for_test)).copy()

    if "Result_Index" in work.columns:
        keys = list(work["Result_Index"])
    else:
        keys = list(work.index)

    rows = []
    selected_keys = []
    for k in keys:
        row = _resolve_result_row_by_key(results, k)
        if row is None:
            continue
        row = row.copy()
        row["Result_Index"] = k
        rows.append(row)
        selected_keys.append(k)

    return (pd.DataFrame(rows).reset_index(drop=True) if rows else pd.DataFrame()), selected_keys


# ============================================================
# Portfolio reports
# ============================================================

def _make_portfolio_report(test_daily_all: pd.DataFrame) -> pd.DataFrame:
    if test_daily_all is None or test_daily_all.empty:
        return pd.DataFrame()

    df = test_daily_all.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    if "Window_ID" not in df.columns:
        df["Window_ID"] = 0

    for col in ["Daily_Gross_PnL", "Daily_Net_PnL", "Trading_Cost", "Borrow_Cost", "Position_Signal"]:
        if col not in df.columns:
            df[col] = 0.0

    wd = (
        df.groupby(["Window_ID", "Date"], as_index=False)
        .agg(
            Portfolio_Test_Gross_PnL=("Daily_Gross_PnL", "sum"),
            Portfolio_Test_Net_PnL=("Daily_Net_PnL", "sum"),
            Portfolio_Test_Trading_Cost=("Trading_Cost", "sum"),
            Portfolio_Test_Borrow_Cost=("Borrow_Cost", "sum"),
            Active_Pairs=("Position_Signal", lambda x: int((pd.to_numeric(x, errors="coerce").fillna(0.0) != 0.0).sum())),
        )
    )

    report = (
        wd.groupby("Window_ID", as_index=False)
        .agg(
            Test_Start=("Date", "min"),
            Test_End=("Date", "max"),
            Portfolio_Test_Gross_PnL=("Portfolio_Test_Gross_PnL", "sum"),
            Portfolio_Test_Net_PnL=("Portfolio_Test_Net_PnL", "sum"),
            Portfolio_Test_Trading_Cost=("Portfolio_Test_Trading_Cost", "sum"),
            Portfolio_Test_Borrow_Cost=("Portfolio_Test_Borrow_Cost", "sum"),
            Mean_Active_Pairs=("Active_Pairs", "mean"),
            Max_Active_Pairs=("Active_Pairs", "max"),
            Active_Days=("Active_Pairs", lambda x: int((pd.to_numeric(x, errors="coerce") > 0).sum())),
            N_Test_Days=("Date", "count"),
        )
    )
    report["Active_Day_Rate"] = report["Active_Days"] / report["N_Test_Days"].replace(0, np.nan)
    report["Cum_Portfolio_Test_Net_PnL"] = report["Portfolio_Test_Net_PnL"].cumsum()
    return report


# ============================================================
# Snapshot beta / quality
# ============================================================

def _estimate_beta_snapshot(
    *,
    row: pd.Series,
    prices: pd.DataFrame,
    asset1: str,
    asset2: str,
    cfg: PairStrategyConfig,
    start,
    end,
    min_obs: int,
    normalize_dates: bool = True,
) -> dict[str, Any]:
    fallback_beta = _float_or_nan(
        _first_existing(
            row,
            ("Original_Beta", "Original_Hedge_Ratio", "Hedge_Ratio", "hedge_ratio", "Beta", "beta", "Beta_Used"),
            np.nan,
        )
    )
    fallback_alpha = _float_or_nan(_first_existing(row, ("Original_Alpha", "Alpha", "alpha"), np.nan))

    est = estimate_pair_regression_params(
        prices=prices,
        asset1=asset1,
        asset2=asset2,
        start=start,
        end=end,
        use_log=bool(cfg.use_log),
        min_obs=int(min_obs),
        fallback_alpha=fallback_alpha if np.isfinite(fallback_alpha) else None,
        fallback_beta=fallback_beta if np.isfinite(fallback_beta) else None,
        normalize_dates=normalize_dates,
    )

    beta = _float_or_nan(est.get("beta", np.nan))
    if not np.isfinite(beta):
        est["beta"] = fallback_beta
        est["beta_source"] = "fallback_row_nonfinite_estimate"

    return est


def _enrich_selected_row_for_rerank(
    *,
    base_row: pd.Series,
    prices: pd.DataFrame,
    cfg_train: PairStrategyConfig,
    base_key: Any,
    current_rank: int,
    rerank_id: int,
    rerank_start,
    rerank_end,
    train_start,
    train_end,
    beta_lookback_start,
    beta_lookback_end,
    beta_min_obs: int,
    quality_filter_min_obs: int,
    beta_stability_lookback_bars: int,
    recent_shock_lookback_bars: int,
    max_normalized_gap_at_train_end: float | None,
    max_spread_mean_shift_std: float | None,
    max_beta_relative_change: float | None,
    max_recent_abs_return: float | None,
    normalize_dates: bool = True,
) -> pd.Series:
    row = pd.Series(base_row).copy()
    asset1, asset2 = _row_assets(row)

    inst_key = _instance_key(base_key, int(rerank_id))

    quality_est = _estimate_beta_snapshot(
        row=row,
        prices=prices,
        asset1=asset1,
        asset2=asset2,
        cfg=cfg_train,
        start=train_start,
        end=train_end,
        min_obs=int(quality_filter_min_obs),
        normalize_dates=normalize_dates,
    )
    quality_beta = _float_or_nan(quality_est.get("beta", np.nan))

    quality_metrics = compute_pair_quality_filter_metrics(
        prices=prices,
        asset1=asset1,
        asset2=asset2,
        train_start=train_start,
        train_end=train_end,
        beta_full=float(quality_beta),
        use_log=bool(cfg_train.use_log),
        beta_short_lookback_bars=int(beta_stability_lookback_bars),
        recent_shock_lookback_bars=int(recent_shock_lookback_bars),
        min_obs=int(quality_filter_min_obs),
        normalize_dates=normalize_dates,
    )
    quality_metrics.update({
        "Quality_Beta_Full": float(quality_beta) if np.isfinite(quality_beta) else np.nan,
        "Quality_Beta_Full_Source": quality_est.get("beta_source", np.nan),
        "Quality_Beta_Full_NObs": quality_est.get("n_obs", np.nan),
        "Quality_Beta_Full_Train_Start": pd.Timestamp(train_start),
        "Quality_Beta_Full_Train_End": pd.Timestamp(train_end),
    })

    quality_pass, quality_reason = evaluate_pair_quality_filters(
        quality_metrics,
        max_normalized_gap_at_train_end=max_normalized_gap_at_train_end,
        max_spread_mean_shift_std=max_spread_mean_shift_std,
        max_beta_relative_change=max_beta_relative_change,
        max_recent_abs_return=max_recent_abs_return,
    )

    trade_est = _estimate_beta_snapshot(
        row=row,
        prices=prices,
        asset1=asset1,
        asset2=asset2,
        cfg=cfg_train,
        start=beta_lookback_start,
        end=beta_lookback_end,
        min_obs=int(beta_min_obs),
        normalize_dates=normalize_dates,
    )
    trade_beta = _float_or_nan(trade_est.get("beta", np.nan))

    row["Result_Index"] = base_key
    row["Base_Result_Index"] = base_key
    row["Rerank_Instance_Key"] = inst_key
    row["Candidate_Key"] = repr(inst_key)
    row["Current_Rank"] = int(current_rank)

    row["Rerank_ID"] = int(rerank_id)
    row["Rerank_Start"] = pd.Timestamp(rerank_start)
    row["Rerank_End"] = pd.Timestamp(rerank_end)
    row["Rerank_Train_Start"] = pd.Timestamp(train_start)
    row["Rerank_Train_End"] = pd.Timestamp(train_end)

    row["Beta"] = float(trade_beta)
    row["Hedge_Ratio"] = float(trade_beta)
    row["Beta_Used"] = float(trade_beta)
    row["Alpha_Used"] = trade_est.get("alpha", np.nan)
    row["Beta_Source"] = trade_est.get("beta_source", np.nan)
    row["Beta_NObs"] = trade_est.get("n_obs", np.nan)
    row["Beta_Est_Start"] = trade_est.get("start", beta_lookback_start)
    row["Beta_Est_End"] = trade_est.get("end", beta_lookback_end)
    row["Beta_Est_NObs"] = trade_est.get("n_obs", np.nan)
    row["Beta_Est_R2"] = trade_est.get("r_squared", np.nan)
    row["Beta_Est_Spread_Mean"] = trade_est.get("spread_mean", np.nan)
    row["Beta_Est_Spread_Std"] = trade_est.get("spread_std", np.nan)
    row["Beta_Est_Error"] = trade_est.get("estimation_error", "")

    row["Quality_Filter_Pass"] = bool(quality_pass)
    row["Quality_Filter_Reason"] = str(quality_reason)
    row["Quality_Filter_Min_Obs"] = int(quality_filter_min_obs)
    for k, v in quality_metrics.items():
        row[k] = v

    return row


# ============================================================
# Full-block pair item build task
# ============================================================

def _build_pair_item_task(task: dict[str, Any]) -> dict[str, Any]:
    key = task["key"]
    row = pd.Series(task["row_dict"])
    pair_prices_source = task.get("pair_prices")
    prepare_error = task.get("prepare_error")
    cfg_test = task["cfg_test"]
    default_leg_cost = task["default_leg_cost"]
    cost_by_asset = task["cost_by_asset"]
    allocated_capital_per_pair = float(task["allocated_capital_per_pair"])
    test_signal_start = task["test_signal_start"]
    test_start = task["test_start"]
    test_end = task["test_end"]
    rank = int(task["rank"])
    normalize_dates = bool(task.get("normalize_dates", True))
    parameter_snapshot = task.get("parameter_snapshot")

    try:
        if prepare_error is not None:
            raise RuntimeError(str(prepare_error))

        asset1, asset2 = _row_assets(row)
        beta = float(_first_existing(row, ("Beta_Used", "Beta", "Hedge_Ratio", "hedge_ratio"), np.nan))
        if not np.isfinite(beta):
            raise ValueError(f"Non-finite beta for {asset1}/{asset2}: {beta}")

        # pair_prices_source is already a normalized two-column transport slice
        # created in the parent process.  Only enforce the date window here; do
        # not repeat sort/groupby/dropna/positive filtering in the worker.
        pair_prices = slice_prepared_pair_prices(
            pair_prices_source,
            start=test_signal_start,
            end=test_end,
            normalize_dates=normalize_dates,
        )

        c1 = resolve_leg_cost(asset1, cost_by_asset=cost_by_asset, default_leg_cost=default_leg_cost)
        c2 = resolve_leg_cost(asset2, cost_by_asset=cost_by_asset, default_leg_cost=default_leg_cost)

        strategy = generate_rule_based_pair_signal(
            pair_prices=pair_prices,
            asset1=asset1,
            asset2=asset2,
            beta=beta,
            allocated_capital=allocated_capital_per_pair,
            cost_asset1=c1,
            cost_asset2=c2,
            config=cfg_test,
            trade_start=test_start,
            normalize_dates=normalize_dates,
            parameter_snapshot=parameter_snapshot,
        )

        base_key = row.get("Base_Result_Index", row.get("Result_Index", key))
        metadata = {
            "source_result_row": row.to_dict(),
            "strategy_config": getattr(cfg_test, "__dict__", {}),
            "Base_Result_Index": base_key,
            "Rerank_Instance_Key": key,
            "Rerank_ID": row.get("Rerank_ID", np.nan),
            "Rerank_Start": row.get("Rerank_Start", pd.NaT),
            "Rerank_End": row.get("Rerank_End", pd.NaT),
            "Rerank_Train_Start": row.get("Rerank_Train_Start", pd.NaT),
            "Rerank_Train_End": row.get("Rerank_Train_End", pd.NaT),
            "Alpha_Used": row.get("Alpha_Used", np.nan),
            "Beta_Used": beta,
            "Beta_Source": row.get("Beta_Source", np.nan),
            "Beta_Est_Start": row.get("Beta_Est_Start", pd.NaT),
            "Beta_Est_End": row.get("Beta_Est_End", pd.NaT),
            "Beta_Est_NObs": row.get("Beta_Est_NObs", np.nan),
            "Beta_Est_R2": row.get("Beta_Est_R2", np.nan),
            "Beta_Est_Spread_Mean": row.get("Beta_Est_Spread_Mean", np.nan),
            "Beta_Est_Spread_Std": row.get("Beta_Est_Spread_Std", np.nan),
            "Beta_Est_Error": row.get("Beta_Est_Error", ""),
            "Signal_Parameter_Snapshot": parameter_snapshot or {},
        }

        pair_data = {
            "pair_prices": pair_prices,
            "asset1": asset1,
            "asset2": asset2,
            "beta": beta,
            "signal": strategy["signal"],
            "zscore": strategy.get("zscore"),
            "allocated_capital": allocated_capital_per_pair,
            "pair_id": key,
            "pair_rank": rank,
            "metadata": metadata,
        }

        return {
            "ok": True,
            "key": key,
            "base_key": base_key,
            "rank": rank,
            "row": row,
            "pair_data": pair_data,
            "strategy_diagnostics": strategy["diagnostics"],
            "error": None,
        }

    except Exception as exc:
        return {
            "ok": False,
            "key": key,
            "base_key": row.get("Base_Result_Index", row.get("Result_Index", key)),
            "rank": rank,
            "row": row,
            "pair_data": {},
            "strategy_diagnostics": pd.DataFrame(),
            "error": {
                "Candidate_Key": repr(key),
                "Result_Index": row.get("Base_Result_Index", row.get("Result_Index", np.nan)),
                "Stage": "build_full_block_signal",
                "Error": repr(exc),
            },
        }


# ============================================================
# Dynamic cap state machine
# ============================================================

def apply_dynamic_rerank_caps(
    pair_items: list[dict[str, Any]],
    *,
    rerank_periods: list[dict[str, Any]],
    max_active_pairs: int | None = 3,
    max_active_occurrences_per_asset: int | None = None,
    keep_open_positions_on_rerank: bool = True,
    allow_stale_signal_entry_on_rerank: bool = False,
) -> tuple[dict[Any, pd.Series], pd.DataFrame]:
    if not pair_items:
        return {}, pd.DataFrame()

    if max_active_pairs is None:
        max_active_pairs = 10**12
    max_active_pairs = int(max_active_pairs)
    if max_active_pairs <= 0:
        raise ValueError("max_active_pairs must be positive or None.")

    if max_active_occurrences_per_asset is not None:
        max_active_occurrences_per_asset = int(max_active_occurrences_per_asset)
        if max_active_occurrences_per_asset <= 0:
            raise ValueError("max_active_occurrences_per_asset must be positive or None.")

    item_by_key = {item["key"]: item for item in pair_items}
    keys = list(item_by_key.keys())

    all_dates = sorted(
        set().union(*[
            set(pd.to_datetime(item["pair_data"]["signal"].index))
            for item in pair_items
        ])
    )
    all_dates = pd.DatetimeIndex(all_dates)

    first_allowed = None
    if rerank_periods:
        first_allowed = min(pd.Timestamp(p["start"]) for p in rerank_periods)
        last_allowed = max(pd.Timestamp(p["end"]) for p in rerank_periods)
        all_dates = all_dates[(all_dates >= first_allowed) & (all_dates <= last_allowed)]

    orig_signal: dict[Any, pd.Series] = {}
    gated_signal: dict[Any, pd.Series] = {}
    # Fresh-entry mask: True only on bars where the strategy generator accepted
    # a NEW entry according to entry_z + cost/coint filters.  This prevents the
    # portfolio cap layer from opening a position later in an already-running
    # signal episode after the z-score has reverted below entry_z.
    entry_accepted_signal: dict[Any, pd.Series] = {}
    prev_track: dict[Any, float] = {key: 0.0 for key in keys}
    prev_global_signal: dict[Any, float] = {key: 0.0 for key in keys}
    was_eligible: dict[Any, bool] = {key: False for key in keys}

    for item in pair_items:
        key = item["key"]
        raw = pd.Series(item["pair_data"]["signal"]).copy()
        raw.index = pd.to_datetime(raw.index)
        raw = raw.sort_index().astype(float)

        if first_allowed is not None:
            prior = raw.loc[raw.index < first_allowed]
            if len(prior) > 0:
                prev_global_signal[key] = float(prior.iloc[-1])

        orig_signal[key] = _normalize_signal_to_dates(raw, all_dates)
        gated_signal[key] = pd.Series(0.0, index=all_dates, name="Signal")

        diag = item.get("strategy_diagnostics", pd.DataFrame())
        if isinstance(diag, pd.DataFrame) and (not diag.empty) and "Entry_Accepted" in diag.columns:
            d = diag.copy()
            # strategy_diagnostics normally keeps the bar timestamps in its index.
            # If a caller reset the index, fall back to Bar_Time / Date.
            if not isinstance(d.index, pd.DatetimeIndex):
                if "Bar_Time" in d.columns:
                    d.index = pd.to_datetime(d["Bar_Time"])
                elif "Date" in d.columns:
                    d.index = pd.to_datetime(d["Date"])
                else:
                    d.index = pd.to_datetime(d.index)
            else:
                d.index = pd.to_datetime(d.index)
            ea = pd.Series(d["Entry_Accepted"]).astype(bool)
            ea.index = pd.to_datetime(ea.index)
            ea = ea.sort_index()
            if ea.index.has_duplicates:
                ea = ea.groupby(level=0).last()
            entry_accepted_signal[key] = ea.reindex(all_dates).fillna(False).astype(bool)
        else:
            # Defensive fallback: only allow the first non-zero bar of a raw
            # signal episode.  This is less strict than Entry_Accepted because
            # it cannot see the entry filters, but still blocks stale entries.
            raw_norm = orig_signal[key]
            prev_raw = raw_norm.shift(1).fillna(0.0)
            entry_accepted_signal[key] = ((raw_norm != 0.0) & (prev_raw == 0.0)).astype(bool)

    accepted_active: set[Any] = set()
    rejected_episode: set[Any] = set()
    cap_rows: list[dict[str, Any]] = []

    for dt in all_dates:
        meta = _rank_period_for_date(dt, rerank_periods)
        current_rank_map = dict(meta.get("rank_map", {})) if meta else {}
        current_eligible = set(current_rank_map.keys())

        if not keep_open_positions_on_rerank:
            for key in list(accepted_active):
                if key not in current_eligible:
                    accepted_active.remove(key)
                    cap_rows.append({
                        "Date": dt,
                        "Result_Index": _base_key_from_item(item_by_key[key]),
                        "Candidate_Key": repr(key),
                        "Event": "rerank_forced_exit_not_in_current_rank",
                        "Active_Count_After": len(accepted_active),
                        "Rerank_ID": meta.get("rerank_id", np.nan),
                        "Rerank_Start": meta.get("start", pd.NaT),
                        "Rerank_End": meta.get("end", pd.NaT),
                        "Rerank_Train_Start": meta.get("train_start", pd.NaT),
                        "Rerank_Train_End": meta.get("train_end", pd.NaT),
                    })

        # 1) Existing positions continue until their own independent signal exits.
        for key in list(accepted_active):
            sig = float(orig_signal[key].at[dt])
            if sig == 0.0:
                accepted_active.remove(key)
                cap_rows.append({
                    "Date": dt,
                    "Result_Index": _base_key_from_item(item_by_key[key]),
                    "Candidate_Key": repr(key),
                    "Pair_Rank_Input": item_by_key[key].get("rank", np.nan),
                    "Current_Rank": current_rank_map.get(key, np.nan),
                    "Beta_Used": item_by_key[key].get("pair_data", {}).get("beta", np.nan),
                    "Event": "accepted_exit",
                    "Original_Signal": sig,
                    "Prev_Tracked_Signal": prev_track.get(key, 0.0),
                    "Previous_Global_Signal": prev_global_signal.get(key, 0.0),
                    "Allow_Stale_Signal_Entry_On_Rerank": bool(allow_stale_signal_entry_on_rerank),
                    "Eligible_Today": key in current_eligible,
                    "Became_Eligible_Today": False,
                    "Active_Count_After": len(accepted_active),
                    "Rerank_ID": meta.get("rerank_id", np.nan),
                    "Rerank_Start": meta.get("start", pd.NaT),
                    "Rerank_End": meta.get("end", pd.NaT),
                    "Rerank_Train_Start": meta.get("train_start", pd.NaT),
                    "Rerank_Train_End": meta.get("train_end", pd.NaT),
                })
            else:
                gated_signal[key].at[dt] = sig

        # 2) Rejected cap episodes remain blocked while eligible until raw signal returns to zero.
        for key in list(rejected_episode):
            sig = float(orig_signal[key].at[dt])

            if key not in current_eligible:
                rejected_episode.remove(key)
                continue

            if sig == 0.0:
                rejected_episode.remove(key)
                cap_rows.append({
                    "Date": dt,
                    "Result_Index": _base_key_from_item(item_by_key[key]),
                    "Candidate_Key": repr(key),
                    "Pair_Rank_Input": item_by_key[key].get("rank", np.nan),
                    "Current_Rank": current_rank_map.get(key, np.nan),
                    "Beta_Used": item_by_key[key].get("pair_data", {}).get("beta", np.nan),
                    "Event": "rejected_episode_finished",
                    "Original_Signal": sig,
                    "Prev_Tracked_Signal": prev_track.get(key, 0.0),
                    "Previous_Global_Signal": prev_global_signal.get(key, 0.0),
                    "Allow_Stale_Signal_Entry_On_Rerank": bool(allow_stale_signal_entry_on_rerank),
                    "Eligible_Today": True,
                    "Became_Eligible_Today": False,
                    "Active_Count_After": len(accepted_active),
                    "Rerank_ID": meta.get("rerank_id", np.nan),
                    "Rerank_Start": meta.get("start", pd.NaT),
                    "Rerank_End": meta.get("end", pd.NaT),
                    "Rerank_Train_Start": meta.get("train_start", pd.NaT),
                    "Rerank_Train_End": meta.get("train_end", pd.NaT),
                })

        active_base_keys = {_base_key_from_item(item_by_key[k]) for k in accepted_active}
        active_asset_counts = _active_asset_counts(accepted_active, item_by_key)

        # 3) New entries by current rerank order.
        candidates_today = []
        for key in keys:
            if key in accepted_active or key in rejected_episode:
                continue
            if key not in current_eligible:
                continue

            base_key = _base_key_from_item(item_by_key[key])
            if base_key in active_base_keys:
                continue

            sig = float(orig_signal[key].at[dt])
            if sig == 0.0:
                continue

            fresh_entry = bool(entry_accepted_signal.get(key, pd.Series(False, index=all_dates)).at[dt])
            if not fresh_entry:
                # A non-zero stateful signal without Entry_Accepted=True is a
                # stale/continuing episode.  Do not open a new capped position
                # here, even if portfolio capacity was unavailable earlier.
                continue

            prev = float(prev_track.get(key, 0.0))
            prev_global = float(prev_global_signal.get(key, 0.0))
            became_eligible_today = bool((key in current_eligible) and not was_eligible.get(key, False))

            # With the fresh-entry mask, new entries are only allowed on the
            # actual strategy entry bar.  allow_stale_signal_entry_on_rerank is
            # kept for diagnostics/backward config compatibility, but it can no
            # longer admit a continuing signal episode as a new position.
            is_new_entry = True

            if (
                not allow_stale_signal_entry_on_rerank
                and sig != 0.0
                and became_eligible_today
                and prev_global != 0.0
            ):
                # Important: stale signal is only logged. It is NOT added to rejected_episode.
                cap_rows.append({
                    "Date": dt,
                    "Result_Index": base_key,
                    "Candidate_Key": repr(key),
                    "Pair_Rank_Input": item_by_key[key].get("rank", np.nan),
                    "Current_Rank": current_rank_map.get(key, np.nan),
                    "Beta_Used": item_by_key[key].get("pair_data", {}).get("beta", np.nan),
                    "Event": "stale_signal_entry_skipped",
                    "Original_Signal": sig,
                    "Prev_Tracked_Signal": prev,
                    "Previous_Global_Signal": prev_global,
                    "Allow_Stale_Signal_Entry_On_Rerank": bool(allow_stale_signal_entry_on_rerank),
                    "Eligible_Today": True,
                    "Became_Eligible_Today": became_eligible_today,
                    "Active_Count_After": len(accepted_active),
                    "Rerank_ID": meta.get("rerank_id", np.nan),
                    "Rerank_Start": meta.get("start", pd.NaT),
                    "Rerank_End": meta.get("end", pd.NaT),
                    "Rerank_Train_Start": meta.get("train_start", pd.NaT),
                    "Rerank_Train_End": meta.get("train_end", pd.NaT),
                })

            if is_new_entry:
                candidates_today.append((
                    int(current_rank_map.get(key, 10**12)),
                    int(item_by_key[key].get("rank", 10**12)),
                    key,
                    sig,
                    prev,
                    prev_global,
                    became_eligible_today,
                ))

        candidates_today.sort(key=lambda x: (x[0], x[1], repr(x[2])))

        for current_rank, static_rank, key, sig, prev, prev_global, became_eligible_today in candidates_today:
            item = item_by_key[key]
            base_key = _base_key_from_item(item)
            candidate_assets = _assets_from_item(item)

            asset_cap_violations = []
            if max_active_occurrences_per_asset is not None:
                for asset in candidate_assets:
                    if asset and active_asset_counts.get(asset, 0) >= max_active_occurrences_per_asset:
                        asset_cap_violations.append(asset)

            if len(accepted_active) >= max_active_pairs:
                rejected_episode.add(key)
                cap_rows.append({
                    "Date": dt,
                    "Result_Index": base_key,
                    "Candidate_Key": repr(key),
                    "Pair_Rank_Input": static_rank,
                    "Current_Rank": current_rank,
                    "Beta_Used": item.get("pair_data", {}).get("beta", np.nan),
                    "Event": "rejected_by_max_active_cap",
                    "Original_Signal": sig,
                    "Prev_Tracked_Signal": prev,
                    "Previous_Global_Signal": prev_global,
                    "Allow_Stale_Signal_Entry_On_Rerank": bool(allow_stale_signal_entry_on_rerank),
                    "Eligible_Today": True,
                    "Became_Eligible_Today": became_eligible_today,
                    "Active_Count_After": len(accepted_active),
                    "Max_Active_Pairs": max_active_pairs,
                    "Max_Active_Occurrences_Per_Asset": max_active_occurrences_per_asset,
                    "Asset_Cap_Violations": ",".join(asset_cap_violations),
                    "Active_Asset_Counts": repr(dict(active_asset_counts)),
                    "Rerank_ID": meta.get("rerank_id", np.nan),
                    "Rerank_Start": meta.get("start", pd.NaT),
                    "Rerank_End": meta.get("end", pd.NaT),
                    "Rerank_Train_Start": meta.get("train_start", pd.NaT),
                    "Rerank_Train_End": meta.get("train_end", pd.NaT),
                })
                continue

            if asset_cap_violations:
                rejected_episode.add(key)
                cap_rows.append({
                    "Date": dt,
                    "Result_Index": base_key,
                    "Candidate_Key": repr(key),
                    "Pair_Rank_Input": static_rank,
                    "Current_Rank": current_rank,
                    "Beta_Used": item.get("pair_data", {}).get("beta", np.nan),
                    "Event": "rejected_by_active_asset_cap",
                    "Original_Signal": sig,
                    "Prev_Tracked_Signal": prev,
                    "Previous_Global_Signal": prev_global,
                    "Allow_Stale_Signal_Entry_On_Rerank": bool(allow_stale_signal_entry_on_rerank),
                    "Eligible_Today": True,
                    "Became_Eligible_Today": became_eligible_today,
                    "Active_Count_After": len(accepted_active),
                    "Max_Active_Pairs": max_active_pairs,
                    "Max_Active_Occurrences_Per_Asset": max_active_occurrences_per_asset,
                    "Asset_Cap_Violations": ",".join(asset_cap_violations),
                    "Active_Asset_Counts": repr(dict(active_asset_counts)),
                    "Rerank_ID": meta.get("rerank_id", np.nan),
                    "Rerank_Start": meta.get("start", pd.NaT),
                    "Rerank_End": meta.get("end", pd.NaT),
                    "Rerank_Train_Start": meta.get("train_start", pd.NaT),
                    "Rerank_Train_End": meta.get("train_end", pd.NaT),
                })
                continue

            accepted_active.add(key)
            for asset in candidate_assets:
                if asset:
                    active_asset_counts[asset] += 1

            gated_signal[key].at[dt] = sig
            cap_rows.append({
                "Date": dt,
                "Result_Index": base_key,
                "Candidate_Key": repr(key),
                "Pair_Rank_Input": static_rank,
                "Current_Rank": current_rank,
                "Beta_Used": item.get("pair_data", {}).get("beta", np.nan),
                "Event": "accepted_entry",
                "Original_Signal": sig,
                "Capped_Signal": sig,
                "Entry_Accepted": True,
                "Prev_Tracked_Signal": prev,
                "Previous_Global_Signal": prev_global,
                "Allow_Stale_Signal_Entry_On_Rerank": bool(allow_stale_signal_entry_on_rerank),
                "Eligible_Today": True,
                "Became_Eligible_Today": became_eligible_today,
                "Active_Count_After": len(accepted_active),
                "Max_Active_Pairs": max_active_pairs,
                "Max_Active_Occurrences_Per_Asset": max_active_occurrences_per_asset,
                "Asset_Cap_Violations": "",
                "Active_Asset_Counts": repr(dict(active_asset_counts)),
                "Rerank_ID": meta.get("rerank_id", np.nan),
                "Rerank_Start": meta.get("start", pd.NaT),
                "Rerank_End": meta.get("end", pd.NaT),
                "Rerank_Train_Start": meta.get("train_start", pd.NaT),
                "Rerank_Train_End": meta.get("train_end", pd.NaT),
            })

        # 4) Update state.
        active_now = set(accepted_active)
        for key in keys:
            eligible = key in current_eligible
            active = key in active_now
            current_sig = float(orig_signal[key].at[dt])

            if eligible or active:
                prev_track[key] = current_sig
            else:
                prev_track[key] = 0.0
                rejected_episode.discard(key)

            prev_global_signal[key] = current_sig
            was_eligible[key] = bool(eligible)

    cap_log = pd.DataFrame(cap_rows)
    if not cap_log.empty and "Date" in cap_log.columns:
        cap_log["Date"] = pd.to_datetime(cap_log["Date"])

    return gated_signal, cap_log


# ============================================================
# Engine task
# ============================================================

def _run_capped_engine_task(task: dict[str, Any]) -> dict[str, Any]:
    key = task["key"]
    item = task["item"]
    signal = task["signal"]
    default_leg_cost = task["default_leg_cost"]
    cost_by_asset = task["cost_by_asset"]
    start = task["start"]
    end = task["end"]
    engine_kwargs = task["engine_kwargs"]

    try:
        pair_data = dict(item["pair_data"])
        pair_data["signal"] = signal

        out = run_pair_signal_backtest(
            pair_data=pair_data,
            default_leg_cost=default_leg_cost,
            cost_by_asset=cost_by_asset,
            start=start,
            end=end,
            **engine_kwargs,
        )

        meta = pair_data.get("metadata", {}) or {}
        base_key = _base_key_from_item(item)

        summary = out["portfolio_summary"].copy()
        summary["Result_Index"] = _cell_key(base_key)
        summary["Candidate_Key"] = repr(key)
        summary["Rerank_Instance_Key"] = repr(key)
        summary["Pair_Rank_Input"] = item.get("rank", np.nan)
        summary["Asset_1"] = pair_data["asset1"]
        summary["Asset_2"] = pair_data["asset2"]
        summary["Beta"] = pair_data["beta"]
        summary["Beta_Used"] = meta.get("Beta_Used", pair_data["beta"])
        summary["Beta_Source"] = meta.get("Beta_Source", np.nan)
        summary["Rerank_ID"] = meta.get("Rerank_ID", np.nan)

        daily = out["pair_daily"].copy()
        if not daily.empty:
            daily["Result_Index"] = _cell_key(base_key)
            daily["Candidate_Key"] = repr(key)
            daily["Rerank_Instance_Key"] = repr(key)
            daily["Pair_Rank_Input"] = item.get("rank", np.nan)
            daily["Asset_1"] = pair_data["asset1"]
            daily["Asset_2"] = pair_data["asset2"]
            daily["Beta_Used"] = meta.get("Beta_Used", pair_data["beta"])
            daily["Beta_Source"] = meta.get("Beta_Source", np.nan)
            daily["Rerank_ID"] = meta.get("Rerank_ID", np.nan)

        trades = out["pair_trades"].copy()
        if not trades.empty:
            trades["Result_Index"] = _cell_key(base_key)
            trades["Candidate_Key"] = repr(key)
            trades["Rerank_Instance_Key"] = repr(key)
            trades["Pair_Rank_Input"] = item.get("rank", np.nan)
            trades["Asset_1"] = pair_data["asset1"]
            trades["Asset_2"] = pair_data["asset2"]
            trades["Beta_Used"] = meta.get("Beta_Used", pair_data["beta"])
            trades["Beta_Source"] = meta.get("Beta_Source", np.nan)
            trades["Rerank_ID"] = meta.get("Rerank_ID", np.nan)

        diag = item["strategy_diagnostics"].reset_index().rename(columns={"index": "Date"})
        if "Date" not in diag.columns and len(diag.columns) > 0:
            diag = diag.rename(columns={diag.columns[0]: "Date"})

        if not diag.empty:
            diag["Date"] = pd.to_datetime(diag["Date"])
            diag = diag.loc[(diag["Date"] >= pd.Timestamp(start)) & (diag["Date"] <= pd.Timestamp(end))].copy()
            diag["Result_Index"] = _cell_key(base_key)
            diag["Candidate_Key"] = repr(key)
            diag["Rerank_Instance_Key"] = repr(key)
            diag["Pair_Rank_Input"] = item.get("rank", np.nan)
            diag["Asset_1"] = pair_data["asset1"]
            diag["Asset_2"] = pair_data["asset2"]
            diag["Beta"] = pair_data["beta"]
            diag["Beta_Used"] = meta.get("Beta_Used", pair_data["beta"])
            diag["Beta_Source"] = meta.get("Beta_Source", np.nan)
            diag["Rerank_ID"] = meta.get("Rerank_ID", np.nan)
            diag["Capped_Signal"] = signal.reindex(diag["Date"]).fillna(0.0).to_numpy()

        return {
            "ok": True,
            "key": key,
            "summary": summary,
            "daily": daily,
            "trades": trades,
            "diagnostics": diag,
            "out": out,
            "error": None,
        }

    except Exception as exc:
        return {
            "ok": False,
            "key": key,
            "summary": pd.Series(dtype=float),
            "daily": pd.DataFrame(),
            "trades": pd.DataFrame(),
            "diagnostics": pd.DataFrame(),
            "out": None,
            "error": {
                "Candidate_Key": repr(key),
                "Stage": "run_capped_engine",
                "Error": repr(exc),
            },
        }


# ============================================================
# Dynamic rerank test runner
# ============================================================

def run_test_with_dynamic_rerank(
    *,
    candidates: pd.DataFrame,
    prices: pd.DataFrame | None = None,
    param_prices: pd.DataFrame | None = None,
    execution_prices: pd.DataFrame | None = None,
    param_normalize_dates: bool = True,
    execution_normalize_dates: bool = True,
    param_bar_config: BarConfig | None = None,
    execution_bar_config: BarConfig | None = None,
    use_parameter_snapshot_for_signal: bool = False,
    cfg_train: PairStrategyConfig,
    cfg_test: PairStrategyConfig,
    default_leg_cost: Mapping[str, Any] | None,
    cost_by_asset: Mapping[str, Mapping[str, Any]] | None,
    allocated_capital_per_pair: float,
    test_start,
    test_end,
    rerank_every_bars: int,
    rerank_lookback_bars: int,
    rerank_every_param_bars: int | None = None,
    rerank_lookback_param_bars: int | None = None,
    train_signal_warmup_bars: int,
    test_signal_warmup_bars: int,
    top_n_for_train: int | None,
    top_n_for_test: int,
    max_active_pairs: int,
    max_active_occurrences_per_asset: int | None = None,
    engine_kwargs: Mapping[str, Any] | None = None,
    train_sort_by: str | None = None,
    train_ascending: bool = False,
    robust_score_weights: Mapping[str, float] | None = None,
    min_robust_net_pnl: float | None = None,
    min_robust_sharpe: float | None = None,
    min_zero_crossings_per_year: float | None = 1.0,
    use_robust_filters_as_hard_gate: bool = False,
    require_train_robust_filter_pass: bool = False,
    allow_stale_signal_entry_on_rerank: bool = False,
    keep_open_positions_on_rerank: bool = True,
    force_close_at_test_end: bool = True,
    reestimate_beta_on_rerank: bool = True,
    beta_lookback_bars_for_rerank: int | None = None,
    beta_min_obs_for_rerank: int = 60,
    max_normalized_gap_at_train_end: float | None = None,
    max_spread_mean_shift_std: float | None = None,
    max_beta_relative_change: float | None = None,
    beta_stability_lookback_bars: int = 63,
    max_recent_abs_return: float | None = None,
    recent_shock_lookback_bars: int = 20,
    quality_filter_min_obs: int | None = None,
    n_jobs: int = -1,
    parallel_backend: str = "loky",
    continue_on_error: bool = True,
    show_progress: bool = False,
    show_pair_progress: bool = False,
) -> dict[str, Any]:
    if candidates is None or candidates.empty:
        return _empty_output()

    param_prices, execution_prices = _resolve_price_inputs(
        prices, param_prices=param_prices, execution_prices=execution_prices
    )

    if rerank_every_param_bars is not None:
        rerank_every_bars = int(rerank_every_param_bars)
    if rerank_lookback_param_bars is not None:
        rerank_lookback_bars = int(rerank_lookback_param_bars)

    (
        param_normalize_dates,
        execution_normalize_dates,
        train_engine_kwargs,
        execution_engine_kwargs,
    ) = _resolve_frequency_configs(
        param_bar_config=param_bar_config,
        execution_bar_config=execution_bar_config,
        param_normalize_dates=param_normalize_dates,
        execution_normalize_dates=execution_normalize_dates,
        engine_kwargs=engine_kwargs,
    )

    exec_test_start = _map_execution_start(execution_prices.index, test_start)
    exec_test_end = _map_execution_end(execution_prices.index, test_end)

    rerank_windows = make_intra_test_rerank_windows_from_prices(
        param_prices,
        test_start=test_start,
        test_end=test_end,
        rerank_every_bars=int(rerank_every_bars),
        rerank_lookback_bars=int(rerank_lookback_bars),
    )

    test_signal_start = _lookback_start_by_bars(execution_prices.index, exec_test_start, int(test_signal_warmup_bars))

    selected_rows_all: list[pd.DataFrame] = []
    train_summary_frames: list[pd.DataFrame] = []
    train_by_rerank: dict[int, dict[str, Any]] = {}
    rerank_periods: list[dict[str, Any]] = []
    build_tasks: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    rw_iter = _progress_iter(
        rerank_windows.iterrows(),
        enabled=bool(show_progress),
        total=len(rerank_windows),
        desc=f"Reranks {pd.Timestamp(test_start).date()}->{pd.Timestamp(test_end).date()}",
        leave=False,
    )

    for _, rw in rw_iter:
        rerank_id = int(rw["Rerank_ID"])
        r_start = pd.Timestamp(rw["Rerank_Start"])
        r_end = pd.Timestamp(rw["Rerank_End"])
        train_start = pd.Timestamp(rw["Train_Start"])
        train_end = pd.Timestamp(rw["Train_End"])

        if hasattr(rw_iter, "set_postfix_str"):
            rw_iter.set_postfix_str(f"R{rerank_id}: train {train_start.date()}->{train_end.date()}")

        beta_lb = int(beta_lookback_bars_for_rerank or rerank_lookback_bars)

        # For beta refresh, beta_lb means number of observations in the regression window.
        # Use exactly beta_lb bars including train_end.
        beta_lookback_start = _lookback_start_by_n_obs_inclusive(
            param_prices.index,
            train_end,
            beta_lb,
        )
        beta_lookback_end = train_end

        # Signal warmup means extra history before train_start.
        train_signal_start = _lookback_start_by_bars(
            param_prices.index,
            train_start,
            int(train_signal_warmup_bars),
        )

        try:
            train_out = rank_candidates_for_trading(
                candidates=candidates,
                prices=param_prices,
                allocated_capital_per_pair=float(allocated_capital_per_pair),
                default_leg_cost=default_leg_cost,
                cost_by_asset=cost_by_asset,
                config=cfg_train,
                signal_start=train_signal_start,
                trade_start=train_start,
                end=train_end,
                n_pairs=top_n_for_train,
                sort_by=train_sort_by,
                ascending=train_ascending,
                engine_kwargs=train_engine_kwargs,
                continue_on_error=continue_on_error,
                show_progress=bool(show_pair_progress),
                score_weights=robust_score_weights,
                min_net_pnl=min_robust_net_pnl,
                min_sharpe=min_robust_sharpe,
                min_zero_crossings_per_year=min_zero_crossings_per_year,
                use_filters_as_hard_gate=use_robust_filters_as_hard_gate,

                # Current behavior:
                # - train ranking uses the pair-selection beta from candidates/results
                # - beta refresh is applied later only when building each rerank test snapshot
                reestimate_beta=False,
                beta_lookback_start=None,
                beta_lookback_end=None,
                beta_min_obs=int(beta_min_obs_for_rerank),

                n_jobs=int(n_jobs),
                parallel_backend=parallel_backend,
                normalize_dates=param_normalize_dates,
            )
            ranked = train_out.get("summary", pd.DataFrame()).copy()
            if ranked.empty:
                rank_errors = train_out.get("errors", pd.DataFrame())
                if isinstance(rank_errors, pd.DataFrame) and not rank_errors.empty:
                    err_tmp = rank_errors.copy().head(50)
                    err_tmp["Rerank_ID"] = rerank_id
                    err_tmp["Rerank_Start"] = r_start
                    err_tmp["Rerank_End"] = r_end
                    err_tmp["Train_Start"] = train_start
                    err_tmp["Train_End"] = train_end
                    err_tmp["Stage"] = "dynamic_rerank_pair_ranking_error"
                    errors.extend(err_tmp.to_dict("records"))

                    top_errors = (
                        rank_errors["Error"]
                        .astype(str)
                        .value_counts(dropna=False)
                        .head(5)
                        .to_dict()
                        if "Error" in rank_errors.columns
                        else {}
                    )
                    raise ValueError(
                        "rank_candidates_for_trading returned empty summary; "
                        f"pair-level errors={len(rank_errors)}; top_errors={top_errors}"
                    )

                raise ValueError("rank_candidates_for_trading returned empty summary and no pair-level errors were returned.")

            ranked["Rerank_ID"] = rerank_id
            ranked["Rerank_Start"] = r_start
            ranked["Rerank_End"] = r_end
            ranked["Rerank_Train_Start"] = train_start
            ranked["Rerank_Train_End"] = train_end
            ranked["Rerank_Lookback_Bars"] = int(rerank_lookback_bars)
            ranked["Beta_Lookback_Bars_For_Rerank"] = int(beta_lb)
            ranked["Beta_Lookback_Start_For_Rerank"] = beta_lookback_start
            ranked["Beta_Lookback_End_For_Rerank"] = beta_lookback_end
            train_summary_frames.append(ranked)
            train_by_rerank[rerank_id] = train_out

            selected_df, selected_keys = _select_test_rows_from_train_summary(
                results=candidates,
                train_summary=ranked,
                top_n_for_test=top_n_for_test,
                require_train_robust_filter_pass=require_train_robust_filter_pass,
            )

            q_min_obs = int(quality_filter_min_obs or max(30, int(getattr(cfg_train, "coint_min_obs", 60))))

            rank_map: dict[Any, int] = {}
            selected_rows = []

            for current_rank, (_, base_row) in enumerate(selected_df.iterrows(), start=1):
                base_key = selected_keys[current_rank - 1] if current_rank - 1 < len(selected_keys) else base_row.name

                enriched = _enrich_selected_row_for_rerank(
                    base_row=pd.Series(base_row),
                    prices=param_prices,
                    cfg_train=cfg_train,
                    base_key=base_key,
                    current_rank=current_rank,
                    rerank_id=rerank_id,
                    rerank_start=r_start,
                    rerank_end=r_end,
                    train_start=train_start,
                    train_end=train_end,
                    beta_lookback_start=beta_lookback_start,
                    beta_lookback_end=beta_lookback_end,
                    beta_min_obs=int(beta_min_obs_for_rerank),
                    quality_filter_min_obs=q_min_obs,
                    beta_stability_lookback_bars=int(beta_stability_lookback_bars),
                    recent_shock_lookback_bars=int(recent_shock_lookback_bars),
                    max_normalized_gap_at_train_end=max_normalized_gap_at_train_end,
                    max_spread_mean_shift_std=max_spread_mean_shift_std,
                    max_beta_relative_change=max_beta_relative_change,
                    max_recent_abs_return=max_recent_abs_return,
                    normalize_dates=param_normalize_dates,
                )

                selected_rows.append(enriched)

                key = enriched["Rerank_Instance_Key"]
                if bool(enriched.get("Quality_Filter_Pass", True)):
                    rank_map[key] = int(current_rank)

                    pair_prices_for_task = None
                    prepare_error = None
                    try:
                        asset1_for_task, asset2_for_task = _row_assets(enriched)
                        pair_prices_for_task = normalize_pair_prices(
                            execution_prices,
                            asset1_for_task,
                            asset2_for_task,
                            start=test_signal_start,
                            end=exec_test_end,
                            normalize_dates=execution_normalize_dates,
                        )
                    except Exception as exc:
                        if not continue_on_error:
                            raise
                        prepare_error = repr(exc)

                    build_tasks.append({
                        "key": key,
                        "row_dict": enriched.to_dict(),
                        "pair_prices": pair_prices_for_task,
                        "prepare_error": prepare_error,
                        "cfg_test": cfg_test,
                        "default_leg_cost": default_leg_cost,
                        "cost_by_asset": cost_by_asset,
                        "allocated_capital_per_pair": float(allocated_capital_per_pair),
                        "test_signal_start": test_signal_start,
                        "test_start": exec_test_start,
                        "test_end": exec_test_end,
                        "rank": int(current_rank),
                        "normalize_dates": execution_normalize_dates,
                        "parameter_snapshot": (
                            {
                                "alpha": enriched.get("Alpha_Used", np.nan),
                                "beta": enriched.get("Beta_Used", enriched.get("Beta", np.nan)),
                                "spread_mean": enriched.get("Beta_Est_Spread_Mean", np.nan),
                                "spread_std": enriched.get("Beta_Est_Spread_Std", np.nan),
                            }
                            if bool(use_parameter_snapshot_for_signal) else None
                        ),
                    })

            if selected_rows:
                selected_rows_all.append(pd.DataFrame(selected_rows))

            rerank_periods.append({
                "rerank_id": rerank_id,
                "start": _map_execution_start(execution_prices.index, r_start),
                "end": _map_execution_end(execution_prices.index, r_end),
                "param_rerank_start": r_start,
                "param_rerank_end": r_end,
                "train_start": train_start,
                "train_end": train_end,
                "rank_map": rank_map,
            })

        except Exception as exc:
            errors.append({
                "Rerank_ID": rerank_id,
                "Rerank_Start": r_start,
                "Rerank_End": r_end,
                "Train_Start": train_start,
                "Train_End": train_end,
                "Stage": "dynamic_rerank_train_ranking",
                "Error": repr(exc),
            })
            if not continue_on_error:
                raise

    selected_by_rerank = _concat(selected_rows_all)
    train_summary = _concat(train_summary_frames)

    build_outputs = parallel_map_with_progress(
        _build_pair_item_task,
        build_tasks,
        n_jobs=int(n_jobs),
        parallel_backend=parallel_backend,
        show_progress=bool(show_pair_progress),
        desc="Build full-block test signals",
        leave=False,
    )

    pair_items = []
    for out in build_outputs:
        if out.get("ok", False):
            pair_items.append(out)
        else:
            if out.get("error") is not None:
                errors.append(out["error"])

    pair_items = sorted(pair_items, key=lambda x: (int(x.get("rank", 10**12)), repr(x.get("key"))))

    if not pair_items:
        result = _empty_output()
        result["selected_by_rerank"] = selected_by_rerank
        result["train_summary"] = train_summary
        result["rerank_windows"] = rerank_windows
        result["rerank_schedule"] = rerank_windows
        result["errors"] = pd.DataFrame(errors)
        result["train_by_rerank"] = train_by_rerank
        return result

    gated_signals, cap_log = apply_dynamic_rerank_caps(
        pair_items,
        rerank_periods=rerank_periods,
        max_active_pairs=max_active_pairs,
        max_active_occurrences_per_asset=max_active_occurrences_per_asset,
        keep_open_positions_on_rerank=keep_open_positions_on_rerank,
        allow_stale_signal_entry_on_rerank=allow_stale_signal_entry_on_rerank,
    )

    final_engine_kwargs = dict(execution_engine_kwargs)
    final_engine_kwargs.setdefault("rounding", cfg_test.rounding)
    final_engine_kwargs.setdefault("force_close_at_end", bool(force_close_at_test_end))
    final_engine_kwargs.setdefault("normalize_dates", bool(execution_normalize_dates))

    engine_tasks = [
        {
            "key": item["key"],
            "item": item,
            "signal": gated_signals.get(item["key"], pd.Series(0.0, index=pd.DatetimeIndex([]))),
            "default_leg_cost": default_leg_cost,
            "cost_by_asset": cost_by_asset,
            "start": exec_test_start,
            "end": exec_test_end,
            "engine_kwargs": final_engine_kwargs,
        }
        for item in pair_items
    ]

    engine_outputs = parallel_map_with_progress(
        _run_capped_engine_task,
        engine_tasks,
        n_jobs=int(n_jobs),
        parallel_backend=parallel_backend,
        show_progress=bool(show_pair_progress),
        desc="Run capped pair engines",
        leave=False,
    )

    summaries, daily_frames, trade_frames, diag_frames = [], [], [], []
    by_pair = {}

    for out in engine_outputs:
        if not out.get("ok", False):
            if out.get("error") is not None:
                errors.append(out["error"])
            continue

        summaries.append(out["summary"])
        if isinstance(out["daily"], pd.DataFrame) and not out["daily"].empty:
            daily_frames.append(out["daily"])
        if isinstance(out["trades"], pd.DataFrame) and not out["trades"].empty:
            trade_frames.append(out["trades"])
        if isinstance(out["diagnostics"], pd.DataFrame) and not out["diagnostics"].empty:
            diag_frames.append(out["diagnostics"])
        by_pair[out["key"]] = out.get("out")

    summary_df = pd.DataFrame(summaries)
    daily_df = _concat(daily_frames)
    trades_df = _concat(trade_frames)
    diagnostics_df = _concat(diag_frames)

    portfolio_daily = pd.DataFrame()
    if not daily_df.empty:
        tmp = daily_df.copy()
        tmp["Date"] = pd.to_datetime(tmp["Date"])
        portfolio_daily = (
            tmp.groupby("Date", as_index=False)
            .agg(
                Portfolio_Test_Gross_PnL=("Daily_Gross_PnL", "sum"),
                Portfolio_Test_Net_PnL=("Daily_Net_PnL", "sum"),
                Portfolio_Test_Trading_Cost=("Trading_Cost", "sum"),
                Portfolio_Test_Borrow_Cost=("Borrow_Cost", "sum"),
                Active_Pairs=("Position_Signal", lambda x: int((pd.to_numeric(x, errors="coerce").fillna(0.0) != 0.0).sum())),
            )
        )
        portfolio_daily["Cum_Portfolio_Test_Net_PnL"] = portfolio_daily["Portfolio_Test_Net_PnL"].cumsum()

    # For intraday execution, this remains the raw execution-bar portfolio
    # series for backward compatibility.  Also expose a daily-resampled view.
    portfolio_daily_resampled = pd.DataFrame()
    if not daily_df.empty:
        tmp2 = daily_df.copy()
        tmp2["Date"] = pd.to_datetime(tmp2["Date"])
        portfolio_daily_resampled = (
            tmp2.set_index("Date")
            .resample("D")
            .agg(
                Portfolio_Test_Gross_PnL=("Daily_Gross_PnL", "sum"),
                Portfolio_Test_Net_PnL=("Daily_Net_PnL", "sum"),
                Portfolio_Test_Trading_Cost=("Trading_Cost", "sum"),
                Portfolio_Test_Borrow_Cost=("Borrow_Cost", "sum"),
            )
            .reset_index()
        )
        portfolio_daily_resampled["Cum_Portfolio_Test_Net_PnL"] = portfolio_daily_resampled["Portfolio_Test_Net_PnL"].cumsum()

    return {
        "summary": summary_df,
        "daily": daily_df,
        "trades": trades_df,
        "diagnostics": diagnostics_df,
        "portfolio_daily": portfolio_daily,
        "cap_log": cap_log,
        "portfolio_daily_resampled": portfolio_daily_resampled,
        "portfolio_cap_log": cap_log,
        "selected_by_rerank": selected_by_rerank,
        "rerank_windows": rerank_windows,
        "rerank_schedule": rerank_windows,
        "train_summary": train_summary,
        "train_by_rerank": train_by_rerank,
        "errors": pd.DataFrame(errors),
        "by_pair": by_pair,
        "pre_cap_by_pair": {item["key"]: item for item in pair_items},
    }


# ============================================================
# Walk-forward runner
# ============================================================

def run_walkforward_backtest(
    *,
    candidates: pd.DataFrame,
    prices: pd.DataFrame | None = None,
    param_prices: pd.DataFrame | None = None,
    execution_prices: pd.DataFrame | None = None,
    param_normalize_dates: bool = True,
    execution_normalize_dates: bool = True,
    param_bar_config: BarConfig | None = None,
    execution_bar_config: BarConfig | None = None,
    use_parameter_snapshot_for_signal: bool = False,
    windows: pd.DataFrame,
    cfg_train: PairStrategyConfig,
    cfg_test: PairStrategyConfig,
    default_leg_cost: Mapping[str, Any] | None,
    cost_by_asset: Mapping[str, Mapping[str, Any]] | None,
    allocated_capital_per_pair: float,
    top_n_for_train: int | None,
    top_n_for_test: int,
    max_active_test_pairs: int,
    train_signal_warmup_bars: int,
    test_signal_warmup_bars: int,
    engine_kwargs: Mapping[str, Any] | None = None,
    train_sort_by: str | None = None,
    train_ascending: bool = False,
    robust_score_weights: Mapping[str, float] | None = None,
    min_robust_net_pnl: float | None = None,
    min_robust_sharpe: float | None = None,
    min_zero_crossings_per_year: float | None = 1.0,
    use_robust_filters_as_hard_gate: bool = False,
    require_train_robust_filter_pass: bool = False,
    rerank_pairs_during_test: bool = True,
    rerank_every_bars: int | None = None,
    rerank_lookback_bars: int | None = None,
    rerank_every_param_bars: int | None = None,
    rerank_lookback_param_bars: int | None = None,
    max_active_occurrences_per_asset: int | None = None,
    keep_open_positions_on_rerank: bool = True,
    allow_stale_signal_entry_on_rerank: bool = False,
    force_close_at_test_end: bool = True,
    reestimate_beta_on_rerank: bool = True,
    beta_lookback_bars_for_rerank: int | None = None,
    beta_min_obs_for_rerank: int = 60,
    max_normalized_gap_at_train_end: float | None = None,
    max_spread_mean_shift_std: float | None = None,
    max_beta_relative_change: float | None = None,
    beta_stability_lookback_bars: int = 63,
    max_recent_abs_return: float | None = None,
    recent_shock_lookback_bars: int = 20,
    quality_filter_min_obs: int | None = None,
    n_jobs: int = -1,
    parallel_backend: str = "loky",
    continue_on_error: bool = True,
    continue_on_window_error: bool = True,
    show_progress: bool = False,
    show_pair_progress: bool = False,
) -> dict[str, Any]:
    window_outputs: dict[int, dict[str, Any]] = {}

    train_frames, summary_frames, daily_frames, trade_frames, diag_frames = [], [], [], [], []
    cap_frames, selected_frames, rerank_frames = [], [], []
    window_errors = []

    if rerank_every_param_bars is not None:
        rerank_every_bars = int(rerank_every_param_bars)
    if rerank_lookback_param_bars is not None:
        rerank_lookback_bars = int(rerank_lookback_param_bars)

    (
        param_normalize_dates,
        execution_normalize_dates,
        train_engine_kwargs,
        execution_engine_kwargs,
    ) = _resolve_frequency_configs(
        param_bar_config=param_bar_config,
        execution_bar_config=execution_bar_config,
        param_normalize_dates=param_normalize_dates,
        execution_normalize_dates=execution_normalize_dates,
        engine_kwargs=engine_kwargs,
    )

    win_iter = _progress_iter(
        windows.iterrows(),
        enabled=bool(show_progress),
        total=len(windows),
        desc="Outer windows",
        leave=True,
    )

    for _, w in win_iter:
        window_id = int(w["Window_ID"])
        train_start = pd.Timestamp(w["Train_Start"])
        train_end = pd.Timestamp(w["Train_End"])
        test_start = pd.Timestamp(w["Test_Start"])
        test_end = pd.Timestamp(w["Test_End"])

        if hasattr(win_iter, "set_postfix_str"):
            win_iter.set_postfix_str(f"W{window_id}: test {test_start.date()}->{test_end.date()}")

        try:
            if rerank_pairs_during_test:
                rb = int(rerank_every_bars if rerank_every_bars is not None else w.get("Test_Bars", 1))
                lb = int(rerank_lookback_bars if rerank_lookback_bars is not None else w.get("Train_Bars", 1))
            else:
                rb = int(w.get("Test_Bars", 1))
                lb = int(w.get("Train_Bars", 1))

            test_out = run_test_with_dynamic_rerank(
                candidates=candidates,
                prices=None,
                param_prices=param_prices,
                execution_prices=execution_prices,
                param_normalize_dates=param_normalize_dates,
                execution_normalize_dates=execution_normalize_dates,
                param_bar_config=param_bar_config,
                execution_bar_config=execution_bar_config,
                use_parameter_snapshot_for_signal=use_parameter_snapshot_for_signal,
                cfg_train=cfg_train,
                cfg_test=cfg_test,
                default_leg_cost=default_leg_cost,
                cost_by_asset=cost_by_asset,
                allocated_capital_per_pair=float(allocated_capital_per_pair),
                test_start=test_start,
                test_end=test_end,
                rerank_every_bars=rb,
                rerank_lookback_bars=lb,
                train_signal_warmup_bars=int(train_signal_warmup_bars),
                test_signal_warmup_bars=int(test_signal_warmup_bars),
                top_n_for_train=top_n_for_train,
                top_n_for_test=int(top_n_for_test),
                max_active_pairs=int(max_active_test_pairs),
                max_active_occurrences_per_asset=max_active_occurrences_per_asset,
                engine_kwargs=engine_kwargs,
                train_sort_by=train_sort_by,
                train_ascending=train_ascending,
                robust_score_weights=robust_score_weights,
                min_robust_net_pnl=min_robust_net_pnl,
                min_robust_sharpe=min_robust_sharpe,
                min_zero_crossings_per_year=min_zero_crossings_per_year,
                use_robust_filters_as_hard_gate=use_robust_filters_as_hard_gate,
                require_train_robust_filter_pass=require_train_robust_filter_pass,
                allow_stale_signal_entry_on_rerank=allow_stale_signal_entry_on_rerank,
                keep_open_positions_on_rerank=keep_open_positions_on_rerank,
                force_close_at_test_end=force_close_at_test_end,
                reestimate_beta_on_rerank=reestimate_beta_on_rerank,
                beta_lookback_bars_for_rerank=beta_lookback_bars_for_rerank,
                beta_min_obs_for_rerank=int(beta_min_obs_for_rerank),
                max_normalized_gap_at_train_end=max_normalized_gap_at_train_end,
                max_spread_mean_shift_std=max_spread_mean_shift_std,
                max_beta_relative_change=max_beta_relative_change,
                beta_stability_lookback_bars=int(beta_stability_lookback_bars),
                max_recent_abs_return=max_recent_abs_return,
                recent_shock_lookback_bars=int(recent_shock_lookback_bars),
                quality_filter_min_obs=quality_filter_min_obs,
                n_jobs=int(n_jobs),
                parallel_backend=parallel_backend,
                continue_on_error=bool(continue_on_error),
                show_progress=show_progress,
                show_pair_progress=show_pair_progress,
            )

            for key, bucket in [
                ("train_summary", train_frames),
                ("summary", summary_frames),
                ("daily", daily_frames),
                ("trades", trade_frames),
                ("diagnostics", diag_frames),
                ("portfolio_cap_log", cap_frames),
                ("selected_by_rerank", selected_frames),
                ("rerank_windows", rerank_frames),
            ]:
                df = test_out.get(key, pd.DataFrame())
                if isinstance(df, pd.DataFrame) and not df.empty:
                    tmp = df.copy()
                    tmp["Window_ID"] = window_id
                    tmp["Outer_Train_Start"] = train_start
                    tmp["Outer_Train_End"] = train_end
                    tmp["Outer_Test_Start"] = test_start
                    tmp["Outer_Test_End"] = test_end
                    bucket.append(tmp)

            if isinstance(test_out.get("errors"), pd.DataFrame) and not test_out["errors"].empty:
                e = test_out["errors"].copy()
                e["Window_ID"] = window_id
                window_errors.extend(e.to_dict("records"))

            window_outputs[window_id] = {
                "window": w.to_dict(),
                "test": test_out,
            }

        except Exception as exc:
            window_errors.append({
                "Window_ID": window_id,
                "Train_Start": train_start,
                "Train_End": train_end,
                "Test_Start": test_start,
                "Test_End": test_end,
                "Stage": "outer_window",
                "Error": repr(exc),
            })
            if not continue_on_window_error:
                raise

    train_summary_all = _concat(train_frames)
    test_summary_all = _concat(summary_frames)
    test_daily_all = _concat(daily_frames)
    test_trades_all = _concat(trade_frames)
    test_diagnostics_all = _concat(diag_frames)
    portfolio_cap_log = _concat(cap_frames)
    selected_by_rerank_all = _concat(selected_frames)
    rerank_windows_all = _concat(rerank_frames)
    window_errors_df = pd.DataFrame(window_errors)

    portfolio_report = _make_portfolio_report(test_daily_all)

    if not portfolio_report.empty:
        portfolio_report["Rerank_Mode"] = bool(rerank_pairs_during_test)
        portfolio_report["Rerank_Every_Bars"] = rerank_every_bars
        portfolio_report["Rerank_Lookback_Bars"] = rerank_lookback_bars
        portfolio_report["Rerank_Every_Param_Bars"] = rerank_every_bars
        portfolio_report["Rerank_Lookback_Param_Bars"] = rerank_lookback_bars
        portfolio_report["Beta_Lookback_Bars_For_Rerank"] = beta_lookback_bars_for_rerank
        if not rerank_windows_all.empty and "Window_ID" in rerank_windows_all.columns:
            n_reranks = rerank_windows_all.groupby("Window_ID").size().rename("N_Reranks").reset_index()
            portfolio_report = portfolio_report.merge(n_reranks, on="Window_ID", how="left")
        else:
            portfolio_report["N_Reranks"] = np.nan

        if not windows.empty:
            meta = windows[["Window_ID", "Train_Start", "Train_End", "Test_Start", "Test_End"]].copy()
            portfolio_report = portfolio_report.merge(meta, on="Window_ID", how="left", suffixes=("", "_Window"))

    return {
        "windows": windows,
        "window_outputs": window_outputs,
        "train_summary": train_summary_all,
        "test_summary": test_summary_all,
        "summary": test_summary_all,
        "test_daily": test_daily_all,
        "test_trades": test_trades_all,
        "test_diagnostics": test_diagnostics_all,
        "portfolio_cap_log": portfolio_cap_log,
        "cap_log": portfolio_cap_log,
        "selected_by_rerank": selected_by_rerank_all,
        "rerank_windows": rerank_windows_all,
        "rerank_schedule": rerank_windows_all,
        "portfolio_report": portfolio_report,
        "final_test_pnl_report": portfolio_report,
        "comparison": pd.DataFrame(),
        "correlations": pd.DataFrame(),
        "raw_topn_summary": pd.DataFrame(),
        "capped_summary": pd.DataFrame(),
        "window_errors": window_errors_df,
        "settings": {
            "rerank_pairs_during_test": bool(rerank_pairs_during_test),
            "rerank_every_bars": rerank_every_bars,
            "rerank_lookback_bars": rerank_lookback_bars,
            "rerank_every_param_bars": rerank_every_bars,
            "rerank_lookback_param_bars": rerank_lookback_bars,
            "top_n_for_train": top_n_for_train,
            "top_n_for_test": top_n_for_test,
            "max_active_test_pairs": max_active_test_pairs,
            "max_active_occurrences_per_asset": max_active_occurrences_per_asset,
            "keep_open_positions_on_rerank": keep_open_positions_on_rerank,
            "allow_stale_signal_entry_on_rerank": allow_stale_signal_entry_on_rerank,
            "force_close_at_test_end": force_close_at_test_end,
            "reestimate_beta_on_rerank": reestimate_beta_on_rerank,
            "beta_lookback_bars_for_rerank": beta_lookback_bars_for_rerank,
            "beta_min_obs_for_rerank": beta_min_obs_for_rerank,
            "n_jobs": int(n_jobs),
            "parallel_backend": parallel_backend,
        },
    }


# ============================================================
# Public wrapper
# ============================================================

def run_sliding_window_robust_validation(
    *,
    results: pd.DataFrame | None = None,
    candidates: pd.DataFrame | None = None,
    prices: pd.DataFrame | None = None,
    param_prices: pd.DataFrame | None = None,
    execution_prices: pd.DataFrame | None = None,
    param_normalize_dates: bool = True,
    execution_normalize_dates: bool = True,
    param_bar_config: BarConfig | None = None,
    execution_bar_config: BarConfig | None = None,
    use_parameter_snapshot_for_signal: bool = False,
    train_bars: int,
    test_bars: int,
    step_bars: int,
    first_train_start,
    last_test_end=None,
    max_windows: int | None = None,
    train_n_pairs: int | None = None,
    top_n_for_test: int = 50,
    max_active_test_pairs: int = 3,
    max_active_occurrences_per_asset: int | None = None,
    allocated_capital_per_pair: float = 10_000.0,
    default_leg_cost: Mapping[str, Any] | None = None,
    cost_by_asset: Mapping[str, Mapping[str, Any]] | None = None,
    config: PairStrategyConfig | None = None,
    train_config: PairStrategyConfig | None = None,
    test_config: PairStrategyConfig | None = None,
    train_signal_warmup_bars: int = 126,
    test_signal_warmup_bars: int = 126,
    engine_kwargs: Mapping[str, Any] | None = None,
    train_sort_by: str | None = None,
    train_ascending: bool = False,
    robust_score_weights: Mapping[str, float] | None = None,
    min_robust_net_pnl: float | None = None,
    min_robust_sharpe: float | None = None,
    min_zero_crossings_per_year: float | None = 1.0,
    use_robust_filters_as_hard_gate: bool = False,
    require_train_robust_filter_pass: bool = False,
    rerank_pairs_during_test: bool = True,
    rerank_every_bars: int | None = None,
    rerank_lookback_bars: int | None = None,
    rerank_every_param_bars: int | None = None,
    rerank_lookback_param_bars: int | None = None,
    keep_open_positions_on_rerank: bool = True,
    allow_stale_signal_entry_on_rerank: bool = False,
    force_close_at_test_end: bool = True,
    reestimate_beta_on_rerank: bool = True,
    beta_lookback_bars_for_rerank: int | None = None,
    beta_min_obs_for_rerank: int = 60,
    max_normalized_gap_at_train_end: float | None = None,
    max_spread_mean_shift_std: float | None = None,
    max_beta_relative_change: float | None = None,
    beta_stability_lookback_bars: int = 63,
    max_recent_abs_return: float | None = None,
    recent_shock_lookback_bars: int = 20,
    quality_filter_min_obs: int | None = None,
    n_jobs: int = -1,
    parallel_backend: str = "loky",
    continue_on_error: bool = True,
    continue_on_window_error: bool = True,
    show_progress: bool = False,
    show_pair_progress: bool = False,
    strict_unknown_kwargs: bool = False,
    store_by_pair: bool = False,
    keep_window_details: bool = False,
    raw_topn_list=None,
    capped_target_n_list=None,
    max_asset_occurrences=None,
    drift_last_n_days: int = 60,
    corr_min_n: int = 5,
    **ignored_kwargs,
) -> dict[str, Any]:
    if ignored_kwargs:
        msg = (
            "Unsupported kwargs ignored by clean backtest.py: "
            f"{sorted(ignored_kwargs.keys())}"
        )
        if strict_unknown_kwargs:
            raise TypeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)

    cand = candidates if candidates is not None else results
    if cand is None:
        raise ValueError("Pass either results=... or candidates=...")

    cfg_base = config or test_config or train_config
    if cfg_base is None:
        raise ValueError("Pass config=... or train_config/test_config=...")

    cfg_train = train_config or cfg_base
    cfg_test = test_config or cfg_base

    param_prices, execution_prices = _resolve_price_inputs(
        prices, param_prices=param_prices, execution_prices=execution_prices
    )

    if rerank_every_param_bars is not None:
        rerank_every_bars = int(rerank_every_param_bars)
    if rerank_lookback_param_bars is not None:
        rerank_lookback_bars = int(rerank_lookback_param_bars)

    (
        param_normalize_dates,
        execution_normalize_dates,
        _train_engine_kwargs,
        _execution_engine_kwargs,
    ) = _resolve_frequency_configs(
        param_bar_config=param_bar_config,
        execution_bar_config=execution_bar_config,
        param_normalize_dates=param_normalize_dates,
        execution_normalize_dates=execution_normalize_dates,
        engine_kwargs=engine_kwargs,
    )

    windows = make_sliding_windows_from_prices(
        param_prices,
        first_start=first_train_start,
        train_bars=int(train_bars),
        test_bars=int(test_bars),
        step_bars=int(step_bars),
        last_end=last_test_end,
        max_windows=max_windows,
    )

    return run_walkforward_backtest(
        candidates=cand,
        prices=None,
        param_prices=param_prices,
        execution_prices=execution_prices,
        param_normalize_dates=param_normalize_dates,
        execution_normalize_dates=execution_normalize_dates,
        param_bar_config=param_bar_config,
        execution_bar_config=execution_bar_config,
        use_parameter_snapshot_for_signal=use_parameter_snapshot_for_signal,
        windows=windows,
        cfg_train=cfg_train,
        cfg_test=cfg_test,
        default_leg_cost=default_leg_cost,
        cost_by_asset=cost_by_asset,
        allocated_capital_per_pair=float(allocated_capital_per_pair),
        top_n_for_train=train_n_pairs,
        top_n_for_test=int(top_n_for_test),
        max_active_test_pairs=int(max_active_test_pairs),
        train_signal_warmup_bars=int(train_signal_warmup_bars),
        test_signal_warmup_bars=int(test_signal_warmup_bars),
        engine_kwargs=engine_kwargs,
        train_sort_by=train_sort_by,
        train_ascending=train_ascending,
        robust_score_weights=robust_score_weights,
        min_robust_net_pnl=min_robust_net_pnl,
        min_robust_sharpe=min_robust_sharpe,
        min_zero_crossings_per_year=min_zero_crossings_per_year,
        use_robust_filters_as_hard_gate=use_robust_filters_as_hard_gate,
        require_train_robust_filter_pass=require_train_robust_filter_pass,
        rerank_pairs_during_test=bool(rerank_pairs_during_test),
        rerank_every_bars=rerank_every_bars,
        rerank_lookback_bars=rerank_lookback_bars,
        rerank_every_param_bars=rerank_every_param_bars,
        rerank_lookback_param_bars=rerank_lookback_param_bars,
        max_active_occurrences_per_asset=max_active_occurrences_per_asset,
        keep_open_positions_on_rerank=keep_open_positions_on_rerank,
        allow_stale_signal_entry_on_rerank=allow_stale_signal_entry_on_rerank,
        force_close_at_test_end=force_close_at_test_end,
        reestimate_beta_on_rerank=reestimate_beta_on_rerank,
        beta_lookback_bars_for_rerank=beta_lookback_bars_for_rerank,
        beta_min_obs_for_rerank=beta_min_obs_for_rerank,
        max_normalized_gap_at_train_end=max_normalized_gap_at_train_end,
        max_spread_mean_shift_std=max_spread_mean_shift_std,
        max_beta_relative_change=max_beta_relative_change,
        beta_stability_lookback_bars=beta_stability_lookback_bars,
        max_recent_abs_return=max_recent_abs_return,
        recent_shock_lookback_bars=recent_shock_lookback_bars,
        quality_filter_min_obs=quality_filter_min_obs,
        n_jobs=int(n_jobs),
        parallel_backend=parallel_backend,
        continue_on_error=continue_on_error,
        continue_on_window_error=continue_on_window_error,
        show_progress=show_progress,
        show_pair_progress=show_pair_progress,
    )