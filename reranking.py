# pair_trading/reranking.py

from __future__ import annotations

from typing import Any, Mapping
import numpy as np
import pandas as pd
import statsmodels.api as sm

from pair_trading.entry_exit_rules import (
    PairStrategyConfig,
    raw_entry_signal_from_zscore,
    evaluate_entry_rule,
    evaluate_exit_rule,
)
from pair_trading.costs import (
    resolve_leg_cost,
    estimate_round_trip_trade_cost,
)
from pair_trading.pair_engine import run_pair_signal_backtest
from pair_trading.row_utils import first_existing as _first_existing
from pair_trading.price_utils import normalize_pair_prices, slice_prepared_pair_prices


# ============================================================
# Shared parallel + progress helpers
# ============================================================
#
# Design rule for these helpers:
#   - They MUST preserve task ordering on the output.  Callers downstream
#     rely on input order (`pair_rank`) to assemble dataframes deterministically.
#   - They MUST NOT affect numerical results.  Joblib parallel only changes
#     who runs which task, not the function itself.
#   - Expensive full price matrices should NOT be captured by worker closures.
#     Callers should pass only the pair-level two-column slice required by each
#     task.  `max_nbytes` remains useful for top-level numpy arrays, but it does
#     not make a captured pandas DataFrame cheap to pickle.


def _build_progress_bar(total: int, desc: str | None, leave: bool = True):
    """Return (pbar, has_tqdm).  pbar is None if tqdm is unavailable."""
    try:
        from tqdm.auto import tqdm
        return tqdm(total=int(total), desc=desc, leave=leave, dynamic_ncols=True), True
    except Exception:
        return None, False


def parallel_map_with_progress(
    func,
    tasks,
    *,
    n_jobs: int = 1,
    parallel_backend: str = "loky",
    show_progress: bool = False,
    desc: str | None = None,
    leave: bool = True,
    max_nbytes: str | int | None = "10M",
):
    """Run `func(task)` over `tasks` with optional joblib parallel + tqdm.

    Properties:
      - Returns a list in **input order** (same as `[func(t) for t in tasks]`).
      - Progress bar advances as each task **actually completes** in parallel
        mode, not when joblib schedules it.
      - Falls back gracefully if tqdm or joblib are unavailable.
      - For loky backend, large numpy arrays in `tasks` are memmapped via
        `max_nbytes`, avoiding redundant pickling of big DataFrames.

    Numerical equivalence to the serial version is guaranteed because:
      - The same `func` is called with the same arguments per task.
      - Output is re-aligned to input order before return.
    """
    task_list = list(tasks)
    total = len(task_list)
    if total == 0:
        return []

    n_jobs = int(n_jobs)
    use_parallel = (n_jobs != 1)

    # --- Serial path ---
    if not use_parallel:
        if show_progress:
            pbar, has_tqdm = _build_progress_bar(total=total, desc=desc, leave=leave)
            if has_tqdm:
                try:
                    out = []
                    for t in task_list:
                        out.append(func(t))
                        pbar.update(1)
                    return out
                finally:
                    pbar.close()
        return [func(t) for t in task_list]

    # --- Parallel path ---
    try:
        from joblib import Parallel, delayed
    except ImportError:
        # No joblib: degrade to serial silently.
        if show_progress:
            pbar, has_tqdm = _build_progress_bar(total=total, desc=desc, leave=leave)
            if has_tqdm:
                try:
                    out = []
                    for t in task_list:
                        out.append(func(t))
                        pbar.update(1)
                    return out
                finally:
                    pbar.close()
        return [func(t) for t in task_list]

    # We attach a stable index to each task so we can re-sort results
    # back into input order regardless of completion order.
    indexed_tasks = list(enumerate(task_list))

    def _wrapped(item):
        i, t = item
        return (i, func(t))

    parallel_kwargs: dict[str, Any] = {
        "n_jobs": n_jobs,
        "backend": parallel_backend,
    }
    if max_nbytes is not None:
        parallel_kwargs["max_nbytes"] = max_nbytes

    # Prefer joblib >= 1.3 generator mode: tqdm advances as tasks complete.
    used_generator = False
    if show_progress:
        try:
            gen = Parallel(return_as="generator", **parallel_kwargs)(
                delayed(_wrapped)(it) for it in indexed_tasks
            )
            used_generator = True
        except TypeError:
            # Older joblib doesn't support return_as='generator'.
            gen = None

        if used_generator:
            pbar, has_tqdm = _build_progress_bar(total=total, desc=desc, leave=leave)
            try:
                collected: list[tuple[int, Any]] = []
                for item in gen:
                    collected.append(item)
                    if has_tqdm:
                        pbar.update(1)
            finally:
                if has_tqdm:
                    pbar.close()
            collected.sort(key=lambda x: x[0])
            return [r for _, r in collected]

        # Fallback for old joblib: use tqdm_joblib monkey patch if available;
        # otherwise just run without per-task progress (we still log the desc).
        try:
            import contextlib
            from joblib import parallel_backend as _pb_ctx  # noqa: F401  (sanity import)
            try:
                # joblib >= 1.2 exposes tqdm_joblib; older versions don't.
                from joblib import tqdm_joblib  # type: ignore[attr-defined]
                pbar, has_tqdm = _build_progress_bar(total=total, desc=desc, leave=leave)
                if has_tqdm:
                    with tqdm_joblib(pbar):
                        collected = Parallel(**parallel_kwargs)(
                            delayed(_wrapped)(it) for it in indexed_tasks
                        )
                else:
                    collected = Parallel(**parallel_kwargs)(
                        delayed(_wrapped)(it) for it in indexed_tasks
                    )
            except Exception:
                collected = Parallel(**parallel_kwargs)(
                    delayed(_wrapped)(it) for it in indexed_tasks
                )
        except Exception:
            collected = Parallel(**parallel_kwargs)(
                delayed(_wrapped)(it) for it in indexed_tasks
            )

        collected = list(collected)
        collected.sort(key=lambda x: x[0])
        return [r for _, r in collected]

    # show_progress=False, parallel: just run, preserve order.
    collected = Parallel(**parallel_kwargs)(
        delayed(_wrapped)(it) for it in indexed_tasks
    )
    collected = list(collected)
    collected.sort(key=lambda x: x[0])
    return [r for _, r in collected]


# ============================================================
# Basic price / spread / zscore helpers
# ============================================================

def _to_ts_or_none(x, *, normalize_dates: bool = True):
    if x is None or x == "":
        return None
    ts = pd.Timestamp(x)
    return ts.normalize() if normalize_dates else ts


def _slice_start_for_task(*starts, normalize_dates: bool = True):
    """Return the earliest non-null start, or None if any required start is open.

    This preserves the current semantics of normalize_pair_prices(..., start=None):
    an open start means use all available history.  The helper is used only to
    create a smaller pair-level transport frame for a worker task.
    """
    usable = []
    for x in starts:
        if x is None or x == "":
            return None
        ts = pd.Timestamp(x)
        usable.append(ts.normalize() if normalize_dates else ts)
    return min(usable) if usable else None


def _slice_end_for_task(*ends, normalize_dates: bool = True):
    """Return the latest non-null end, or None if any required end is open."""
    usable = []
    for x in ends:
        if x is None or x == "":
            return None
        ts = pd.Timestamp(x)
        usable.append(ts.normalize() if normalize_dates else ts)
    return max(usable) if usable else None


def estimate_pair_regression_params(
    *,
    prices: pd.DataFrame,
    asset1: str,
    asset2: str,
    start=None,
    end=None,
    use_log: bool = True,
    min_obs: int = 60,
    fallback_alpha: float | None = None,
    fallback_beta: float | None = None,
    normalize_dates: bool = True,
) -> dict[str, Any]:
    """Estimate alpha/beta for one pair on a trailing lookback window.

    Regression direction is kept consistent with pair selection:
        Asset_1 = alpha + beta * Asset_2 + residual

    If estimation fails or has too few observations, the function returns the
    supplied fallback alpha/beta and marks Beta_Source accordingly.
    """
    start_ts = _to_ts_or_none(start, normalize_dates=normalize_dates)
    end_ts = _to_ts_or_none(end, normalize_dates=normalize_dates)

    def _fallback(reason: str, n_obs: int = 0) -> dict[str, Any]:
        return {
            "alpha": np.nan if fallback_alpha is None else float(fallback_alpha),
            "beta": np.nan if fallback_beta is None else float(fallback_beta),
            "n_obs": int(n_obs),
            "start": start_ts,
            "end": end_ts,
            "use_log": bool(use_log),
            "beta_source": f"fallback_row_{reason}",
            "estimation_error": reason,
        }

    try:
        pair_prices = normalize_pair_prices(
            prices, asset1, asset2, start=start_ts, end=end_ts, normalize_dates=normalize_dates
        )
    except Exception as exc:
        return _fallback(f"price_window_error:{exc}", 0)

    n_obs = int(len(pair_prices))
    if n_obs < int(min_obs):
        return _fallback("insufficient_obs", n_obs)

    try:
        if use_log:
            y = np.log(pair_prices[asset1].astype(float))
            x = np.log(pair_prices[asset2].astype(float))
        else:
            y = pair_prices[asset1].astype(float)
            x = pair_prices[asset2].astype(float)

        reg_df = pd.DataFrame({"y": y, "x": x}).replace([np.inf, -np.inf], np.nan).dropna()
        if len(reg_df) < int(min_obs):
            return _fallback("insufficient_reg_obs", len(reg_df))

        model = sm.OLS(reg_df["y"], sm.add_constant(reg_df["x"])).fit()
        alpha = float(model.params.iloc[0])
        beta = float(model.params.iloc[1])
        if not np.isfinite(beta):
            return _fallback("nonfinite_beta", len(reg_df))

        resid = model.resid
        return {
            "alpha": alpha,
            "beta": beta,
            "n_obs": int(len(reg_df)),
            "start": reg_df.index.min(),
            "end": reg_df.index.max(),
            "use_log": bool(use_log),
            "beta_source": "rolling_ols",
            "estimation_error": "",
            "r_squared": float(model.rsquared) if np.isfinite(model.rsquared) else np.nan,
            "spread_mean": float(resid.mean()) if len(resid) else np.nan,
            "spread_std": float(resid.std(ddof=1)) if len(resid) > 1 else np.nan,
        }
    except Exception as exc:
        return _fallback(f"ols_error:{exc}", n_obs)


def compute_spread(pair_prices, asset1, asset2, beta, use_log=True, alpha: float = 0.0):
    """Compute residual spread: y - alpha - beta*x.

    alpha defaults to 0.0 to preserve the previous behavior used by the legacy
    rolling-zscore strategy.  Hybrid daily-parameter/intraday-execution mode
    should pass the alpha estimated on the parameter window.
    """
    a = float(alpha) if np.isfinite(float(alpha)) else 0.0
    if use_log:
        spread = np.log(pair_prices[asset1]) - a - float(beta) * np.log(pair_prices[asset2])
    else:
        spread = pair_prices[asset1] - a - float(beta) * pair_prices[asset2]

    return spread.replace([np.inf, -np.inf], np.nan).rename("Spread")


def _mean(s, window, method, adjust):
    method = str(method).lower()
    if method == "rolling":
        return s.rolling(window=window, min_periods=window).mean()
    if method in ("ewm", "ema", "ewma"):
        return s.ewm(span=window, min_periods=window, adjust=adjust).mean()
    raise ValueError("mean_method must be rolling or ewm")


def _std(s, window, method, adjust):
    method = str(method).lower()
    if method == "rolling":
        return s.rolling(window=window, min_periods=window).std(ddof=1)
    if method in ("ewm", "ema", "ewma"):
        return s.ewm(span=window, min_periods=window, adjust=adjust).std(bias=False)
    raise ValueError("std_method must be rolling or ewm")


def build_signal_features(pair_prices, asset1, asset2, beta, config: PairStrategyConfig):
    spread = compute_spread(pair_prices, asset1, asset2, beta, use_log=config.use_log)

    spread_mean = _mean(spread, config.z_window, config.mean_method, config.ewm_adjust)
    spread_std = _std(spread, config.z_window, config.std_method, config.ewm_adjust)
    zscore = ((spread - spread_mean) / spread_std.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)

    ep_window = config.expected_profit_window or config.z_window
    ep_method = config.expected_profit_mean_method or config.mean_method
    ep_adjust = config.ewm_adjust if config.expected_profit_ewm_adjust is None else config.expected_profit_ewm_adjust
    expected_profit_mean = _mean(spread, ep_window, ep_method, ep_adjust)

    return pd.DataFrame({
        "Spread": spread,
        "Spread_Mean": spread_mean,
        "Spread_Std": spread_std,
        "ZScore": zscore,
        "Expected_Profit_Spread_Mean": expected_profit_mean,
    })


def build_signal_features_from_parameter_snapshot(
    pair_prices,
    asset1,
    asset2,
    *,
    alpha: float,
    beta: float,
    spread_mean: float,
    spread_std: float,
    expected_profit_spread_mean: float | None = None,
    use_log: bool = True,
) -> pd.DataFrame:
    """Build execution features using a frozen parameter-window snapshot.

    This is the key path for daily-parameter + minute-execution mode.  The
    execution prices provide the current spread, while alpha/beta/mean/std come
    from the parameter window.
    """
    spread = compute_spread(
        pair_prices, asset1, asset2, beta, use_log=use_log, alpha=alpha
    )
    smu = float(spread_mean)
    ssd = float(spread_std)
    if not np.isfinite(ssd) or ssd <= 0:
        zscore = pd.Series(np.nan, index=spread.index, name="ZScore")
    else:
        zscore = ((spread - smu) / ssd).replace([np.inf, -np.inf], np.nan)

    ep_mean = smu if expected_profit_spread_mean is None else float(expected_profit_spread_mean)
    return pd.DataFrame({
        "Spread": spread,
        "Spread_Mean": pd.Series(smu, index=spread.index),
        "Spread_Std": pd.Series(ssd, index=spread.index),
        "ZScore": zscore,
        "Expected_Profit_Spread_Mean": pd.Series(ep_mean, index=spread.index),
    })




# ============================================================
# Rerank-time pair quality filters
# ============================================================

def estimate_ols_beta_from_pair_frame(
    frame: pd.DataFrame,
    asset1: str,
    asset2: str,
    *,
    use_log: bool = True,
    min_obs: int = 30,
) -> tuple[float, str, int]:
    """Fast OLS slope estimate for Asset_1 = alpha + beta * Asset_2."""
    if frame is None or frame.empty:
        return np.nan, "beta_empty_frame", 0

    try:
        y = pd.to_numeric(frame[asset1], errors="coerce").astype(float)
        x = pd.to_numeric(frame[asset2], errors="coerce").astype(float)
        if use_log:
            y = np.log(y)
            x = np.log(x)
        xy = pd.concat([y.rename("y"), x.rename("x")], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
        nobs = int(len(xy))
        if nobs < int(min_obs):
            return np.nan, "beta_insufficient_finite_obs", nobs

        x_arr = xy["x"].to_numpy(dtype=float)
        y_arr = xy["y"].to_numpy(dtype=float)
        x_var = float(np.var(x_arr, ddof=1)) if len(x_arr) > 1 else np.nan
        if not np.isfinite(x_var) or x_var <= 1e-14:
            return np.nan, "beta_near_zero_x_variance", nobs

        beta = float(np.polyfit(x_arr, y_arr, 1)[0])
        if not np.isfinite(beta):
            return np.nan, "beta_nonfinite", nobs
        return beta, "ols", nobs
    except Exception as exc:
        return np.nan, f"beta_ols_failed:{repr(exc)}", 0


def compute_pair_quality_filter_metrics(
    *,
    prices: pd.DataFrame,
    asset1: str,
    asset2: str,
    train_start,
    train_end,
    beta_full: float,
    use_log: bool = True,
    beta_short_lookback_bars: int = 63,
    recent_shock_lookback_bars: int = 20,
    min_obs: int = 30,
    normalize_dates: bool = True,
) -> dict[str, Any]:
    """Compute rerank-time pair quality diagnostics.

    The four quality filters are intentionally not signal filters. They are
    stability gates for candidate snapshots created at each rerank:
      1. Normalized_Gap_Train_End: both legs normalized to 100 at train start,
         then absolute gap at train end.
      2. Spread_Mean_Shift_Std: absolute first-half/second-half spread mean
         shift, divided by full-window spread std.
      3. Beta_Relative_Change: short-window beta vs. full rerank-window beta.
      4. Recent_Max_Abs_Return: largest recent absolute daily return on either leg.
    """
    metrics: dict[str, Any] = {
        "Quality_Filter_NObs": 0,
        "Normalized_Gap_Train_End": np.nan,
        "Spread_Mean_Shift_Std": np.nan,
        "Beta_Short": np.nan,
        "Beta_Short_Source": "not_computed",
        "Beta_Short_NObs": 0,
        "Beta_Relative_Change": np.nan,
        "Recent_Max_Abs_Return": np.nan,
        "Quality_Filter_Error": "",
    }

    try:
        train = normalize_pair_prices(
            prices,
            asset1,
            asset2,
            start=train_start,
            end=train_end,
            normalize_dates=normalize_dates,
        ).dropna()
    except Exception as exc:
        metrics["Quality_Filter_Error"] = f"price_window_failed:{repr(exc)}"
        return metrics

    nobs = int(len(train))
    metrics["Quality_Filter_NObs"] = nobs
    if nobs < int(min_obs):
        metrics["Quality_Filter_Error"] = f"insufficient_obs:{nobs}"
        return metrics

    p1 = pd.to_numeric(train[asset1], errors="coerce").astype(float)
    p2 = pd.to_numeric(train[asset2], errors="coerce").astype(float)
    valid = pd.concat([p1.rename(asset1), p2.rename(asset2)], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    valid = valid[(valid[asset1] > 0) & (valid[asset2] > 0)]
    if len(valid) < int(min_obs):
        metrics["Quality_Filter_Error"] = f"insufficient_positive_obs:{len(valid)}"
        return metrics

    # 1) Normalized price gap at train end.
    norm1 = valid[asset1] / float(valid[asset1].iloc[0]) * 100.0
    norm2 = valid[asset2] / float(valid[asset2].iloc[0]) * 100.0
    metrics["Normalized_Gap_Train_End"] = float(abs(norm1.iloc[-1] - norm2.iloc[-1]))

    # 2) Spread mean drift between train halves, scaled by full-window spread std.
    spread = compute_spread(valid, asset1, asset2, beta_full, use_log=use_log).dropna()
    if len(spread) >= max(10, int(min_obs)):
        half = len(spread) // 2
        first = spread.iloc[:half]
        second = spread.iloc[half:]
        std = float(spread.std(ddof=1))
        if np.isfinite(std) and std > 1e-12 and len(first) > 0 and len(second) > 0:
            metrics["Spread_Mean_Shift_Std"] = float(abs(second.mean() - first.mean()) / std)

    # 3) Beta stability: short beta vs full rerank beta.
    beta_short_lookback_bars = int(beta_short_lookback_bars)
    if beta_short_lookback_bars > 0:
        short_frame = valid.tail(beta_short_lookback_bars)
        beta_short, beta_source, beta_nobs = estimate_ols_beta_from_pair_frame(
            short_frame,
            asset1,
            asset2,
            use_log=use_log,
            min_obs=min(int(min_obs), max(5, len(short_frame))),
        )
        metrics["Beta_Short"] = beta_short
        metrics["Beta_Short_Source"] = beta_source
        metrics["Beta_Short_NObs"] = int(beta_nobs)
        if np.isfinite(beta_short) and np.isfinite(beta_full):
            denom = max(abs(float(beta_full)), 1e-8)
            metrics["Beta_Relative_Change"] = float(abs(beta_short - float(beta_full)) / denom)

    # 4) Recent shock: max absolute simple return on either leg in recent train tail.
    recent_shock_lookback_bars = int(recent_shock_lookback_bars)
    if recent_shock_lookback_bars > 1:
        rets = valid[[asset1, asset2]].tail(recent_shock_lookback_bars + 1).pct_change().replace([np.inf, -np.inf], np.nan)
        if not rets.empty:
            v = rets.abs().max().max()
            metrics["Recent_Max_Abs_Return"] = float(v) if np.isfinite(v) else np.nan

    return metrics


def evaluate_pair_quality_filters(
    metrics: Mapping[str, Any],
    *,
    max_normalized_gap_at_train_end: float | None = None,
    max_spread_mean_shift_std: float | None = None,
    max_beta_relative_change: float | None = None,
    max_recent_abs_return: float | None = None,
) -> tuple[bool, str]:
    """Return (pass, reason) for rerank-time pair quality filters."""
    reasons: list[str] = []

    checks = [
        ("normalized_gap_too_wide", "Normalized_Gap_Train_End", max_normalized_gap_at_train_end),
        ("spread_drift_too_high", "Spread_Mean_Shift_Std", max_spread_mean_shift_std),
        ("beta_unstable", "Beta_Relative_Change", max_beta_relative_change),
        ("recent_shock_too_high", "Recent_Max_Abs_Return", max_recent_abs_return),
    ]

    for reason, key, threshold in checks:
        if threshold is None:
            continue
        val = metrics.get(key, np.nan)
        try:
            val_f = float(val)
        except Exception:
            reasons.append(f"{reason}:{key}=missing>{float(threshold):.6g}")
            continue
        if not np.isfinite(val_f):
            reasons.append(f"{reason}:{key}=nan>{float(threshold):.6g}")
        elif val_f > float(threshold):
            reasons.append(f"{reason}:{val_f:.6g}>{float(threshold):.6g}")

    if reasons:
        return False, ";".join(reasons)
    return True, "pass"


# ============================================================
# Signal generation with entry / exit rules
# ============================================================

def _safe_float(x, default=0.0) -> float:
    try:
        v = float(x)
        return v if np.isfinite(v) else float(default)
    except Exception:
        return float(default)


def _entry_filter_round_trip_cost(
    *,
    rt_cost: Mapping[str, Any],
    cost_asset1: Mapping[str, Any],
    cost_asset2: Mapping[str, Any],
) -> float:
    """
    Entry-filter round-trip cost used by the current strategy.

    It uses exact fixed commission per order, actual notional-based
    spread/slippage/external bps, and expected holding-period borrow bps on
    the short leg when that field is available.
    """

    def _fixed_commission(cost: Mapping[str, Any]) -> float:
        # Prefer explicit fixed commission field from current cost dict.
        v = _safe_float(cost.get("commission_fixed", np.nan), np.nan)
        if np.isfinite(v):
            return float(v)

        # Fallback to actual IBKR what-if commission if present.
        buy = _safe_float(cost.get("buy_commission", np.nan), np.nan)
        sell = _safe_float(cost.get("sell_commission", np.nan), np.nan)
        vals = [x for x in (buy, sell) if np.isfinite(x)]
        if vals:
            return float(np.nanmean(vals))

        return 0.0

    def _leg_cost(abs_notional: float, qty: int, cost: Mapping[str, Any]) -> float:
        abs_notional = float(abs(abs_notional))
        qty = int(qty)

        if abs_notional <= 0 or qty == 0:
            return 0.0

        half_spread_bps = _safe_float(
            cost.get("half_spread_bps_used", cost.get("half_spread_bps", 0.0)),
            0.0,
        )
        slippage_bps = _safe_float(
            cost.get("slippage_bps_one_way_used", cost.get("slippage_bps", 0.0)),
            0.0,
        )
        external_fees_bps = _safe_float(
            cost.get("external_fees_bps_one_way_used", cost.get("external_fees_bps", 0.0)),
            0.0,
        )

        # Entry + exit trading cost.
        trading_bps_round_trip = 2.0 * (
            half_spread_bps + slippage_bps + external_fees_bps
        )
        trading_cost = abs_notional * trading_bps_round_trip / 10_000.0

        # Entry + exit fixed commission for this leg.
        commission_cost = 2.0 * _fixed_commission(cost)

        borrow_cost = 0.0
        if qty < 0:
            borrow_bps = _safe_float(cost.get("borrow_fee_for_holding_bps", 0.0), 0.0)
            borrow_cost = abs_notional * borrow_bps / 10_000.0

        return float(trading_cost + commission_cost + borrow_cost)

    q1 = int(rt_cost.get("qty_1", 0))
    q2 = int(rt_cost.get("qty_2", 0))

    n1 = _safe_float(rt_cost.get("one_way_trade_value_1", 0.0), 0.0)
    n2 = _safe_float(rt_cost.get("one_way_trade_value_2", 0.0), 0.0)

    return float(
        _leg_cost(n1, q1, cost_asset1)
        + _leg_cost(n2, q2, cost_asset2)
    )


def generate_rule_based_pair_signal(
    *,
    pair_prices: pd.DataFrame,
    asset1: str,
    asset2: str,
    beta: float,
    allocated_capital: float,
    cost_asset1: Mapping[str, Any],
    cost_asset2: Mapping[str, Any],
    config: PairStrategyConfig,
    trade_start=None,
    normalize_dates: bool = True,
    parameter_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Generate filtered signal using explicit entry/exit rules.

    Entry:
      raw z-score signal
      + expected PnL / round-trip cost filter
      + optional pre-entry cointegration check

    Exit:
      z-score reversion
      + max holding days
      + EUR / pct stop loss

    Performance notes
    -----------------
    This function used to do ~13 `df.loc[dt, col] = ...` writes per bar plus
    `pair_prices.loc[dt, asset]` reads per bar.  Both paths take pandas through
    its slow scalar-indexing branch (5-20us each on modern pandas).  Over
    thousands of bars and thousands of pairs, that was the dominant cost.

    The current implementation:
      1. Materializes per-bar scalars into numpy arrays before the loop.
      2. Writes diagnostics into dedicated numpy arrays (or lists for object
         dtype), and assigns them back to the DataFrame columns in one shot
         after the loop.
      3. Keeps the entry/exit state machine identical (sequential dependency).

    Numerical equivalence vs. the previous version is preserved bit-for-bit:
      - Same inputs are passed to evaluate_entry_rule / evaluate_exit_rule /
        estimate_round_trip_trade_cost (no semantic change to those calls).
      - Final assembly into the DataFrame uses the same column dtypes.
    """
    pair_prices = normalize_pair_prices(
        pair_prices, asset1, asset2, normalize_dates=normalize_dates
    )
    if parameter_snapshot is not None:
        snap = dict(parameter_snapshot)
        alpha_for_signal = float(snap.get("alpha", snap.get("Alpha_Used", 0.0)) or 0.0)
        beta_for_signal = float(snap.get("beta", snap.get("Beta_Used", beta)))
        spread_mean_for_signal = float(snap.get("spread_mean", snap.get("Beta_Est_Spread_Mean", np.nan)))
        spread_std_for_signal = float(snap.get("spread_std", snap.get("Beta_Est_Spread_Std", np.nan)))
        ep_mean_for_signal = snap.get("expected_profit_spread_mean", spread_mean_for_signal)
        features = build_signal_features_from_parameter_snapshot(
            pair_prices,
            asset1,
            asset2,
            alpha=alpha_for_signal,
            beta=beta_for_signal,
            spread_mean=spread_mean_for_signal,
            spread_std=spread_std_for_signal,
            expected_profit_spread_mean=ep_mean_for_signal,
            use_log=config.use_log,
        )
        beta = beta_for_signal
    else:
        features = build_signal_features(pair_prices, asset1, asset2, beta, config)

    if trade_start is not None:
        trade_start_ts = pd.Timestamp(trade_start)
        if normalize_dates:
            trade_start_ts = trade_start_ts.normalize()
    else:
        trade_start_ts = None

    n = len(features)
    idx = features.index

    # ------------------------------------------------------------
    # Materialize per-bar inputs into numpy arrays.  Reads from
    # `pair_prices.loc[dt, asset]` and `row["ZScore"]` happen O(1)
    # via positional indexing inside the loop.
    # ------------------------------------------------------------
    prices_1 = pd.to_numeric(pair_prices[asset1].reindex(idx), errors="coerce").to_numpy(dtype=float)
    prices_2 = pd.to_numeric(pair_prices[asset2].reindex(idx), errors="coerce").to_numpy(dtype=float)
    zscore_arr = pd.to_numeric(features["ZScore"], errors="coerce").to_numpy(dtype=float)
    expected_profit_spread_mean_arr = pd.to_numeric(
        features["Expected_Profit_Spread_Mean"], errors="coerce"
    ).to_numpy(dtype=float)

    # Precompute is_warmup mask once.
    if trade_start_ts is not None:
        # idx is a DatetimeIndex; compare element-wise once.
        is_warmup_arr = np.asarray(pd.DatetimeIndex(idx) < trade_start_ts, dtype=bool)
    else:
        is_warmup_arr = np.zeros(n, dtype=bool)

    # Expected-cost / borrow flags depend only on config, not on bar.
    # max_holding_days is counted in trading bars.
    expected_borrow_days_cfg = getattr(config, "expected_borrow_calendar_days_effective", None)
    if expected_borrow_days_cfg is None:
        expected_borrow_days_cfg = getattr(config, "expected_borrow_days", None)
    expected_borrow_bars_cfg = getattr(config, "expected_borrow_bars_effective", None)
    if expected_borrow_bars_cfg is None:
        expected_borrow_bars_cfg = getattr(config, "expected_borrow_bars", None)
    max_holding_bars_cfg = getattr(config, "max_holding_bars_effective", None)
    if max_holding_bars_cfg is None:
        max_holding_bars_cfg = getattr(config, "max_holding_bars", None)
    if max_holding_bars_cfg is None:
        max_holding_bars_cfg = getattr(config, "max_holding_days", None)

    if expected_borrow_days_cfg is not None:
        cfg_expected_holding_calendar_days: float | None = float(expected_borrow_days_cfg)
        cfg_expected_holding_bars: float | None = None
    elif expected_borrow_bars_cfg is not None:
        cfg_expected_holding_calendar_days = None
        cfg_expected_holding_bars = float(expected_borrow_bars_cfg)
    elif max_holding_bars_cfg is not None:
        cfg_expected_holding_calendar_days = None
        cfg_expected_holding_bars = float(max_holding_bars_cfg)
    else:
        cfg_expected_holding_calendar_days = None
        cfg_expected_holding_bars = None
    include_expected_borrow = bool(getattr(config, "include_expected_borrow_in_entry_cost", True))

    # Calendar-day distance from each bar to every other bar, expressed
    # as days-since-epoch.  Allows O(1) holding_calendar_days via subtraction.
    # We cast to datetime64[D] so the underlying int64 is days, regardless of
    # the original pandas dtype unit (which may be ns or us depending on version).
    days_since_origin = (
        pd.DatetimeIndex(idx).normalize().to_numpy()
        .astype('datetime64[D]')
        .astype(np.int64)
    )

    # ------------------------------------------------------------
    # Per-bar output buffers.
    # ------------------------------------------------------------
    signal_arr = np.zeros(n, dtype=float)
    raw_signal_out = np.zeros(n, dtype=float)
    signal_out = np.zeros(n, dtype=float)
    entry_accepted_out = np.zeros(n, dtype=bool)
    # String columns kept as Python lists for object dtype diagnostics.
    entry_reject_reason_out: list[str] = [""] * n
    exit_reason_out: list[str] = [""] * n
    expected_gross_pnl_out = np.full(n, np.nan, dtype=float)
    estimated_rt_cost_out = np.full(n, np.nan, dtype=float)
    expected_pnl_to_cost_out = np.full(n, np.nan, dtype=float)
    # Coint_Pass kept object-dtype so bool / NaN values can coexist.
    coint_pass_out: list[Any] = [np.nan] * n
    coint_pvalue_out = np.full(n, np.nan, dtype=float)
    coint_nobs_out = np.full(n, np.nan, dtype=float)
    holding_days_out = np.zeros(n, dtype=np.int64)
    holding_bars_out = np.zeros(n, dtype=np.int64)
    holding_calendar_days_out = np.zeros(n, dtype=np.int64)
    open_trade_gross_pnl_out = np.zeros(n, dtype=float)

    # Optional entry-cost diagnostics are populated only when an entry attempt occurs.
    estimated_exec_rt_cost_out = np.full(n, np.nan, dtype=float)
    estimated_expected_borrow_cost_out = np.full(n, np.nan, dtype=float)
    used_side_specific_a1_out: list[Any] = [np.nan] * n
    used_side_specific_a2_out: list[Any] = [np.nan] * n

    # ------------------------------------------------------------
    # Sequential entry/exit state machine.  This loop is unavoidable:
    # whether bar i can enter depends on whether bar i-1, i-2, ... had
    # an open position carried over.
    # ------------------------------------------------------------
    position_signal = 0.0
    entry_bar_pos: int | None = None
    entry_qty1 = 0
    entry_qty2 = 0
    entry_price1 = np.nan
    entry_price2 = np.nan
    entry_days_since_origin: int | None = None
    # Track whether the optional entry-cost diagnostic columns should be emitted.
    any_entry_attempt = False

    for i in range(n):
        # Warmup bars short-circuit before any state transitions.
        if is_warmup_arr[i]:
            # Warmup bars keep signal=0 and skip state transitions.
            # We don't need to set anything in the per-bar output buffers
            # for Is_Warmup; we write the mask once after the loop.
            # signal_arr default is already 0.
            continue

        p1 = prices_1[i]
        p2 = prices_2[i]
        z_raw = zscore_arr[i]
        z = z_raw if np.isfinite(z_raw) else np.nan

        # Default per-bar holding / pnl values (only updated when in a position).
        holding_days = 0
        holding_bars = 0
        holding_calendar_days = 0
        open_trade_gross_pnl = 0.0

        if position_signal != 0.0 and entry_bar_pos is not None:
            holding_calendar_days = int(days_since_origin[i] - int(entry_days_since_origin))
            holding_bars = int(i - int(entry_bar_pos))
            holding_days = holding_bars
            open_trade_gross_pnl = (
                entry_qty1 * (p1 - entry_price1)
                + entry_qty2 * (p2 - entry_price2)
            )

            exit_decision = evaluate_exit_rule(
                position_signal=position_signal,
                zscore=z,
                holding_days=holding_days,
                open_trade_gross_pnl=open_trade_gross_pnl,
                allocated_capital=allocated_capital,
                config=config,
            )

            if exit_decision["should_exit"]:
                position_signal = 0.0
                entry_bar_pos = None
                entry_qty1 = 0
                entry_qty2 = 0
                entry_price1 = np.nan
                entry_price2 = np.nan
                entry_days_since_origin = None
                # On exit, keep Signal=0 and skip same-bar re-entry.
                signal_arr[i] = 0.0
                exit_reason_out[i] = exit_decision["exit_reason"]
                signal_out[i] = 0.0
                holding_days_out[i] = holding_days
                holding_bars_out[i] = holding_bars
                holding_calendar_days_out[i] = holding_calendar_days
                open_trade_gross_pnl_out[i] = open_trade_gross_pnl
                continue

        # Non-exit path: compute raw signal and possibly attempt entry.
        raw_signal = raw_entry_signal_from_zscore(z, config)
        raw_signal_out[i] = raw_signal

        if position_signal == 0.0 and raw_signal != 0.0:
            any_entry_attempt = True
            
            rt_cost = estimate_round_trip_trade_cost(
                signal_value=raw_signal,
                price_1=p1,
                price_2=p2,
                beta=beta,
                allocated_capital=allocated_capital,
                cost_asset1=cost_asset1,
                cost_asset2=cost_asset2,
                rounding=config.rounding,
                expected_holding_bars=cfg_expected_holding_bars,
                expected_holding_calendar_days=cfg_expected_holding_calendar_days,
                include_expected_borrow=include_expected_borrow,
            )

            # entry_filter_rt_cost = _entry_filter_round_trip_cost(
            #     rt_cost=rt_cost,
            #     cost_asset1=cost_asset1,
            #     cost_asset2=cost_asset2,
            # )
            entry_filter_rt_cost = float(rt_cost.get("total_round_trip_cost", np.nan))

            entry_decision = evaluate_entry_rule(
                raw_signal=raw_signal,
                price_1=p1,
                price_2=p2,
                beta=beta,
                expected_profit_spread_mean=float(expected_profit_spread_mean_arr[i]),
                allocated_capital=allocated_capital,
                estimated_round_trip_cost=float(entry_filter_rt_cost),
                pair_prices=pair_prices,
                asset1=asset1,
                asset2=asset2,
                signal_date=idx[i],
                config=config,
                normalize_dates=normalize_dates,
            )

            expected_gross_pnl_out[i] = entry_decision.get("expected_gross_pnl", np.nan)
            estimated_rt_cost_out[i] = entry_decision.get("estimated_round_trip_cost", np.nan)
            estimated_exec_rt_cost_out[i] = rt_cost.get("execution_round_trip_cost", np.nan)
            estimated_expected_borrow_cost_out[i] = rt_cost.get("expected_borrow_cost", np.nan)
            used_side_specific_a1_out[i] = rt_cost.get("used_side_specific_cost_asset1", False)
            used_side_specific_a2_out[i] = rt_cost.get("used_side_specific_cost_asset2", False)
            expected_pnl_to_cost_out[i] = entry_decision.get("expected_pnl_to_cost", np.nan)
            coint_pass_out[i] = entry_decision.get("coint_pass", np.nan)
            coint_pvalue_out[i] = entry_decision.get("coint_pvalue", np.nan)
            coint_nobs_out[i] = entry_decision.get("coint_nobs", np.nan)

            if entry_decision["allow_entry"]:
                position_signal = raw_signal
                entry_bar_pos = i
                entry_qty1 = int(entry_decision["qty_1"])
                entry_qty2 = int(entry_decision["qty_2"])
                entry_price1 = p1
                entry_price2 = p2
                entry_days_since_origin = int(days_since_origin[i])

                entry_accepted_out[i] = True
                signal_arr[i] = position_signal
            else:
                entry_reject_reason_out[i] = entry_decision["reject_reason"]
                signal_arr[i] = 0.0

        else:
            signal_arr[i] = position_signal

        signal_out[i] = signal_arr[i]
        holding_days_out[i] = holding_days
        holding_bars_out[i] = holding_bars
        holding_calendar_days_out[i] = holding_calendar_days
        open_trade_gross_pnl_out[i] = open_trade_gross_pnl

    # ------------------------------------------------------------
    # Assemble outputs in one shot.
    # ------------------------------------------------------------
    signal = pd.Series(signal_arr, index=idx, name="signal")
    diagnostics = features.copy()

    diagnostics["Raw_Signal"] = raw_signal_out
    diagnostics["Signal"] = signal_out
    diagnostics["Entry_Accepted"] = entry_accepted_out
    diagnostics["Entry_Reject_Reason"] = entry_reject_reason_out
    diagnostics["Exit_Reason"] = exit_reason_out
    diagnostics["Expected_Gross_PnL"] = expected_gross_pnl_out
    diagnostics["Estimated_Round_Trip_Cost"] = estimated_rt_cost_out
    diagnostics["Expected_PnL_To_Cost"] = expected_pnl_to_cost_out
    diagnostics["Coint_Pass"] = pd.Series(coint_pass_out, index=idx, dtype="object")
    diagnostics["Coint_PValue"] = coint_pvalue_out
    diagnostics["Coint_NObs"] = coint_nobs_out
    diagnostics["Holding_Days"] = holding_days_out
    diagnostics["Holding_Bars"] = holding_bars_out
    diagnostics["Holding_Calendar_Days"] = holding_calendar_days_out
    diagnostics["Open_Trade_Gross_PnL"] = open_trade_gross_pnl_out
    diagnostics["Is_Warmup"] = is_warmup_arr
    # Keep optional side-specific cost diagnostics event-dependent.
    any_entry_attempted = bool(any_entry_attempt)
    if any_entry_attempted:
        diagnostics["Estimated_Execution_Round_Trip_Cost"] = estimated_exec_rt_cost_out
        diagnostics["Estimated_Expected_Borrow_Cost"] = estimated_expected_borrow_cost_out
        diagnostics["Used_Side_Specific_Cost_Asset1"] = pd.Series(used_side_specific_a1_out, index=idx, dtype="object")
        diagnostics["Used_Side_Specific_Cost_Asset2"] = pd.Series(used_side_specific_a2_out, index=idx, dtype="object")

    if config.force_close_at_end_signal and len(signal) > 0:
        signal.iloc[-1] = 0.0
        diagnostics.iloc[-1, diagnostics.columns.get_loc("Signal")] = 0.0
        diagnostics.iloc[-1, diagnostics.columns.get_loc("Exit_Reason")] = "force_close_at_end_signal"

    return {
        "signal": signal.astype(float),
        "zscore": features["ZScore"],
        "diagnostics": diagnostics,
        "features": features,
    }


# ============================================================
# Single pair simulation
# ============================================================

def run_one_pair_ranking_backtest(
    *,
    row: pd.Series,
    prices: pd.DataFrame,
    allocated_capital: float,
    default_leg_cost: Mapping[str, Any] | None,
    cost_by_asset: Mapping[str, Mapping[str, Any]] | None,
    config: PairStrategyConfig,
    signal_start=None,
    trade_start=None,
    end=None,
    engine_kwargs: Mapping[str, Any] | None = None,
    pair_id=None,
    pair_rank=None,
    reestimate_beta: bool = False,
    beta_lookback_start=None,
    beta_lookback_end=None,
    beta_min_obs: int = 60,
    prices_are_prepared: bool = False,
    normalize_dates: bool = True,
    parameter_snapshot: Mapping[str, Any] | None = None,
    n_jobs: int = 1,
    parallel_backend: str = "loky",
) -> dict[str, Any]:

    row = pd.Series(row)
    asset1 = str(_first_existing(row, ("Asset_1", "asset1", "Asset1", "Y", "Leg1"), raise_if_missing=True, field_name="asset1"))
    asset2 = str(_first_existing(row, ("Asset_2", "asset2", "Asset2", "X", "Leg2"), raise_if_missing=True, field_name="asset2"))

    original_beta = float(_first_existing(row, ("Original_Hedge_Ratio", "Original_Beta", "Hedge_Ratio", "hedge_ratio", "Beta", "beta"), raise_if_missing=True, field_name="beta"))
    original_alpha_raw = _first_existing(row, ("Original_Alpha", "Alpha", "alpha"), default=np.nan)
    original_alpha = float(original_alpha_raw) if pd.notna(original_alpha_raw) else np.nan

    row_beta_raw = _first_existing(row, ("Beta_Used", "beta_used", "Beta", "beta", "Hedge_Ratio", "hedge_ratio"), default=original_beta)
    row_alpha_raw = _first_existing(row, ("Alpha_Used", "alpha_used", "Alpha", "alpha"), default=original_alpha)

    beta = float(row_beta_raw)
    alpha_used = float(row_alpha_raw) if pd.notna(row_alpha_raw) else np.nan

    beta_est = {
        "alpha": alpha_used,
        "beta": beta,
        "n_obs": _first_existing(row, ("Beta_Est_NObs", "beta_est_nobs"), default=np.nan),
        "start": _first_existing(row, ("Beta_Est_Start", "beta_est_start", "Beta_Lookback_Start"), default=pd.NaT),
        "end": _first_existing(row, ("Beta_Est_End", "beta_est_end", "Beta_Lookback_End"), default=pd.NaT),
        "use_log": bool(config.use_log),
        "beta_source": _first_existing(
            row,
            ("Beta_Source", "beta_source"),
            default=("row_beta_used" if "Beta_Used" in row.index and pd.notna(row.get("Beta_Used")) else "row_beta"),
        ),
        "estimation_error": _first_existing(row, ("Beta_Est_Error", "beta_est_error"), default=""),
        "r_squared": _first_existing(row, ("Beta_Est_R2", "beta_est_r2"), default=np.nan),
        "spread_mean": _first_existing(row, ("Beta_Est_Spread_Mean", "beta_est_spread_mean"), default=np.nan),
        "spread_std": _first_existing(row, ("Beta_Est_Spread_Std", "beta_est_spread_std"), default=np.nan),
    }

    if bool(reestimate_beta):
        beta_est = estimate_pair_regression_params(
            prices=prices,
            asset1=asset1,
            asset2=asset2,
            start=beta_lookback_start,
            end=beta_lookback_end,
            use_log=bool(config.use_log),
            min_obs=int(beta_min_obs),
            fallback_alpha=original_alpha if np.isfinite(original_alpha) else None,
            fallback_beta=original_beta,
            normalize_dates=normalize_dates,
        )
        if np.isfinite(beta_est.get("beta", np.nan)):
            beta = float(beta_est["beta"])
        else:
            beta = original_beta
            beta_est["beta"] = beta
            beta_est["beta_source"] = "fallback_row_nonfinite_estimate"
        alpha_used = float(beta_est.get("alpha", np.nan)) if pd.notna(beta_est.get("alpha", np.nan)) else np.nan

    if bool(prices_are_prepared):
        # Parent process already normalized and filtered this two-column price
        # slice.  Only enforce the signal date window here.
        pair_prices = slice_prepared_pair_prices(
            prices, start=signal_start, end=end, normalize_dates=normalize_dates
        )
    else:
        pair_prices = normalize_pair_prices(
            prices, asset1, asset2, start=signal_start, end=end, normalize_dates=normalize_dates
        )

    c1 = resolve_leg_cost(asset1, cost_by_asset=cost_by_asset, default_leg_cost=default_leg_cost)
    c2 = resolve_leg_cost(asset2, cost_by_asset=cost_by_asset, default_leg_cost=default_leg_cost)

    strategy = generate_rule_based_pair_signal(
        pair_prices=pair_prices,
        asset1=asset1,
        asset2=asset2,
        beta=beta,
        allocated_capital=allocated_capital,
        cost_asset1=c1,
        cost_asset2=c2,
        config=config,
        trade_start=trade_start,
        normalize_dates=normalize_dates,
        parameter_snapshot=parameter_snapshot,
    )

    economic_pair_key = _first_existing(
        row,
        ("Economic_Pair_Key", "economic_pair_key", "Pair_ID", "pair_id"),
        default=f"{asset1}||{asset2}",
    )
    rerank_instance_key = _first_existing(
        row,
        ("Rerank_Instance_Key", "rerank_instance_key"),
        default=pair_id,
    )
    base_result_index = _first_existing(
        row,
        ("Base_Result_Index", "base_result_index", "Original_Result_Index", "original_result_index"),
        default=pair_id,
    )
    row_reestimate_beta = _first_existing(
        row,
        ("Reestimate_Beta", "Reestimate_Beta_On_Rerank", "reestimate_beta"),
        default=bool(reestimate_beta),
    )

    beta_metadata = {
        "Original_Alpha": original_alpha,
        "Original_Beta": original_beta,
        "Original_Hedge_Ratio": original_beta,
        "Alpha_Used": alpha_used,
        "Beta_Used": beta,
        "Beta_Source": beta_est.get("beta_source"),
        "Beta_Est_Start": beta_est.get("start"),
        "Beta_Est_End": beta_est.get("end"),
        "Beta_Est_NObs": beta_est.get("n_obs"),
        "Beta_Est_R2": beta_est.get("r_squared", np.nan),
        "Beta_Est_Spread_Mean": beta_est.get("spread_mean", np.nan),
        "Beta_Est_Spread_Std": beta_est.get("spread_std", np.nan),
        "Beta_Est_Error": beta_est.get("estimation_error", ""),
        "Reestimate_Beta": bool(reestimate_beta) or bool(row_reestimate_beta),
        "Beta_Lookback_Start": beta_lookback_start,
        "Beta_Lookback_End": beta_lookback_end,
        "Beta_Min_Obs": int(beta_min_obs),
        "Base_Result_Index": base_result_index,
        "Economic_Pair_Key": economic_pair_key,
        "Rerank_Instance_Key": rerank_instance_key,
    }

    pair_data = {
        "pair_prices": pair_prices,
        "asset1": asset1,
        "asset2": asset2,
        "beta": beta,
        "signal": strategy["signal"],
        "zscore": strategy["zscore"],
        "allocated_capital": allocated_capital,
        "pair_id": row.name if pair_id is None else pair_id,
        "pair_rank": row.name if pair_rank is None else pair_rank,
        "metadata": {
            "source_result_row": row.to_dict(),
            "strategy_config": config.__dict__,
            "signal_start": str(signal_start),
            "trade_start": str(trade_start),
            "end": str(end),
            "normalize_dates": bool(normalize_dates),
            **beta_metadata,
        },
    }

    kwargs = dict(engine_kwargs or {})
    kwargs.setdefault("rounding", config.rounding)
    kwargs.setdefault("force_close_at_end", True)
    kwargs.setdefault("normalize_dates", normalize_dates)

    engine_out = run_pair_signal_backtest(
        pair_data=pair_data,
        default_leg_cost=default_leg_cost,
        cost_by_asset=cost_by_asset,
        start=trade_start,
        end=end,
        **kwargs,
    )

    engine_out["strategy_diagnostics"] = strategy["diagnostics"]
    engine_out["pair_data"] = pair_data

    return engine_out


# ============================================================
# Robust ranking
# ============================================================

def count_zero_crossings(z: pd.Series) -> int:
    z = pd.to_numeric(z, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(z) < 2:
        return 0

    sign = np.sign(z).replace(0.0, np.nan).dropna()
    if len(sign) < 2:
        return 0

    return int((sign * sign.shift(1) < 0).sum())


def _rank_pct_higher_better(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    if s.notna().sum() <= 1:
        return pd.Series(0.5, index=s.index)
    return s.rank(pct=True, ascending=True).fillna(0.0)


def _rank_pct_lower_better_abs(s: pd.Series) -> pd.Series:
    quality = -pd.to_numeric(s, errors="coerce").abs()
    return _rank_pct_higher_better(quality)


def add_robust_ranking(
    summary: pd.DataFrame,
    diagnostics: pd.DataFrame,
    *,
    score_weights: Mapping[str, float] | None = None,
    min_net_pnl: float | None = None,
    min_sharpe: float | None = None,
    min_zero_crossings_per_year: float | None = 1.0,
    use_filters_as_hard_gate: bool = False,
    trading_days_per_year: int = 252,
    drift_last_n_days: int = 60,
) -> pd.DataFrame:

    if summary is None or summary.empty:
        return pd.DataFrame()

    if score_weights is None:
        score_weights = {
            "pnl": 0.35,
            "sharpe": 0.25,
            "drawdown": 0.20,
            "zero_crossing": 0.10,
            "drift_risk": 0.10,
        }

    out = summary.copy()

    z_rows = []
    if diagnostics is not None and not diagnostics.empty:
        for idx, g in diagnostics.groupby("Result_Index", sort=False):
            g = g.sort_values("Date")
            z = pd.to_numeric(g["ZScore"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()

            n_obs = int(len(z))
            zc = count_zero_crossings(z)
            zc_per_year = zc / max(n_obs / trading_days_per_year, 1e-12)

            recent = z.tail(int(drift_last_n_days))
            if recent.empty:
                drift = np.nan
                last_z = np.nan
            else:
                abs_recent = recent.abs()
                last_z = float(z.iloc[-1])
                drift = (
                    abs(float(recent.mean()))
                    + 0.50 * float(abs_recent.mean())
                    + 0.50 * float((abs_recent > 2.0).mean())
                    + 0.25 * abs(last_z)
                )

            z_rows.append({
                "Result_Index": idx,
                "Zero_Crossings": zc,
                "Zero_Crossings_Per_Year": float(zc_per_year),
                "ZScore_NObs": n_obs,
                "Last_ZScore": last_z,
                "Drift_Risk_Raw": drift,
            })

    z_metrics = pd.DataFrame(z_rows)
    if not z_metrics.empty:
        out = out.merge(z_metrics, on="Result_Index", how="left")

    pnl = pd.to_numeric(out["Total_Net_PnL"], errors="coerce")
    sharpe = pd.to_numeric(out["Sharpe_on_Allocated_Capital"], errors="coerce")
    dd = pd.to_numeric(out["Max_Drawdown_Pct"], errors="coerce")
    zc = pd.to_numeric(out.get("Zero_Crossings_Per_Year", 0.0), errors="coerce").fillna(0.0)
    drift = pd.to_numeric(out.get("Drift_Risk_Raw", 0.0), errors="coerce")
    drift = drift.fillna(drift.median() if drift.notna().any() else 0.0)

    out["Rank_PnL_Pct"] = _rank_pct_higher_better(pnl)
    out["Rank_Sharpe_Pct"] = _rank_pct_higher_better(sharpe)
    out["Rank_Drawdown_Pct"] = _rank_pct_lower_better_abs(dd)
    out["Rank_ZeroCross_Pct"] = _rank_pct_higher_better(zc)
    out["Rank_DriftRisk_Pct"] = _rank_pct_higher_better(drift)

    w = dict(score_weights)

    out["Final_Rank_Score"] = (
        float(w.get("pnl", 0.0)) * out["Rank_PnL_Pct"]
        + float(w.get("sharpe", 0.0)) * out["Rank_Sharpe_Pct"]
        + float(w.get("drawdown", 0.0)) * out["Rank_Drawdown_Pct"]
        + float(w.get("zero_crossing", 0.0)) * out["Rank_ZeroCross_Pct"]
        - float(w.get("drift_risk", 0.0)) * out["Rank_DriftRisk_Pct"]
    )

    robust_filter = pd.Series(True, index=out.index)

    if min_net_pnl is not None:
        robust_filter &= pnl >= float(min_net_pnl)
    if min_sharpe is not None:
        robust_filter &= sharpe >= float(min_sharpe)
    if min_zero_crossings_per_year is not None:
        robust_filter &= zc >= float(min_zero_crossings_per_year)

    out["Robust_Filter_Pass"] = robust_filter.astype(bool)

    if use_filters_as_hard_gate:
        out["Final_Rank_Score_For_Sort"] = np.where(
            out["Robust_Filter_Pass"],
            out["Final_Rank_Score"],
            -np.inf,
        )
    else:
        out["Final_Rank_Score_For_Sort"] = out["Final_Rank_Score"]

    out = out.sort_values(
        ["Final_Rank_Score_For_Sort", "Final_Rank_Score"],
        ascending=[False, False],
    ).reset_index(drop=True)

    out["Robust_Rank"] = np.arange(1, len(out) + 1)

    return out


# ============================================================
# Public batch API
# ============================================================

def rank_candidates_for_trading(
    *,
    candidates: pd.DataFrame,
    prices: pd.DataFrame,
    allocated_capital_per_pair: float,
    default_leg_cost: Mapping[str, Any] | None,
    cost_by_asset: Mapping[str, Mapping[str, Any]] | None,
    config: PairStrategyConfig,
    signal_start=None,
    trade_start=None,
    end=None,
    n_pairs: int | None = None,
    sort_by: str | None = None,
    ascending: bool = False,
    engine_kwargs: Mapping[str, Any] | None = None,
    continue_on_error: bool = True,
    show_progress: bool = True,
    score_weights: Mapping[str, float] | None = None,
    min_net_pnl: float | None = None,
    min_sharpe: float | None = None,
    min_zero_crossings_per_year: float | None = 1.0,
    use_filters_as_hard_gate: bool = False,
    drift_last_n_days: int = 60,
    reestimate_beta: bool = False,
    beta_lookback_start=None,
    beta_lookback_end=None,
    beta_min_obs: int = 60,
    n_jobs: int = 1,
    parallel_backend: str = "loky",
    normalize_dates: bool = True,
) -> dict[str, Any]:

    if candidates is None or candidates.empty:
        return {
            "summary": pd.DataFrame(),
            "daily": pd.DataFrame(),
            "trades": pd.DataFrame(),
            "diagnostics": pd.DataFrame(),
            "errors": pd.DataFrame(),
            "by_pair": {},
        }

    work = candidates.copy()

    if sort_by is not None:
        work = work.sort_values(sort_by, ascending=ascending)

    if n_pairs is not None:
        work = work.head(int(n_pairs))

    summaries = []
    daily_frames = []
    trade_frames = []
    diag_frames = []
    errors = []
    by_pair = {}

    tasks = []
    for pair_rank, (idx, row) in enumerate(work.iterrows()):
        row = pd.Series(row, name=idx)
        try:
            asset1 = str(_first_existing(row, ("Asset_1", "asset1", "Asset1", "Y", "Leg1"), raise_if_missing=True, field_name="asset1"))
            asset2 = str(_first_existing(row, ("Asset_2", "asset2", "Asset2", "X", "Leg2"), raise_if_missing=True, field_name="asset2"))

            required_starts = [signal_start]
            required_ends = [end]
            if bool(reestimate_beta):
                required_starts.append(beta_lookback_start)
                required_ends.append(beta_lookback_end)

            pair_prices_for_task = normalize_pair_prices(
                prices,
                asset1,
                asset2,
                start=_slice_start_for_task(*required_starts, normalize_dates=normalize_dates),
                end=_slice_end_for_task(*required_ends, normalize_dates=normalize_dates),
                normalize_dates=normalize_dates,
            )

            tasks.append((pair_rank, idx, row, pair_prices_for_task, None))
        except Exception as exc:
            if not continue_on_error:
                raise
            # Preserve continue_on_error behavior: a bad pair becomes an
            # error result at the same input rank instead of aborting task build.
            tasks.append((pair_rank, idx, row, None, repr(exc)))

    def _run_task(task):
        pair_rank, idx, row, pair_prices_for_task, prepare_error = task
        if prepare_error is not None:
            return {"ok": False, "idx": idx, "pair_rank": pair_rank, "error": prepare_error}
        try:
            out = run_one_pair_ranking_backtest(
                row=row,
                prices=pair_prices_for_task,
                allocated_capital=float(allocated_capital_per_pair),
                default_leg_cost=default_leg_cost,
                cost_by_asset=cost_by_asset,
                config=config,
                signal_start=signal_start,
                trade_start=trade_start,
                end=end,
                engine_kwargs=engine_kwargs,
                pair_id=idx,
                pair_rank=pair_rank,
                reestimate_beta=reestimate_beta,
                beta_lookback_start=beta_lookback_start,
                beta_lookback_end=beta_lookback_end,
                beta_min_obs=beta_min_obs,
                prices_are_prepared=True,
                normalize_dates=normalize_dates,
            )
            return {"ok": True, "idx": idx, "pair_rank": pair_rank, "out": out}
        except Exception as exc:
            if not continue_on_error:
                raise
            return {"ok": False, "idx": idx, "pair_rank": pair_rank, "error": repr(exc)}

    # `parallel_map_with_progress` preserves task ordering (by `pair_rank`),
    # so downstream sort-by-pair-rank logic remains correct and numerical
    # results are identical to the previous serial / mis-progressed version.
    task_results = parallel_map_with_progress(
        _run_task,
        tasks,
        n_jobs=int(n_jobs),
        parallel_backend=parallel_backend,
        show_progress=bool(show_progress),
        desc="Ranking candidates by trading simulation",
        leave=False,
    )

    for res in sorted(task_results, key=lambda x: int(x.get("pair_rank", 0))):
        if not res.get("ok", False):
            errors.append({
                "Result_Index": res.get("idx"),
                "Pair_Rank_Input": res.get("pair_rank"),
                "Error": res.get("error"),
            })
            continue

        idx = res["idx"]
        pair_rank = int(res["pair_rank"])
        out = res["out"]

        summary = out["portfolio_summary"].copy()
        summary["Result_Index"] = idx
        summary["Pair_Rank_Input"] = pair_rank
        summary["Asset_1"] = out["pair_data"]["asset1"]
        summary["Asset_2"] = out["pair_data"]["asset2"]
        summary["Beta"] = out["pair_data"]["beta"]
        meta = out["pair_data"].get("metadata", {})
        for col in [
            "Original_Alpha", "Original_Beta", "Original_Hedge_Ratio",
            "Alpha_Used", "Beta_Used", "Beta_Source",
            "Beta_Est_Start", "Beta_Est_End", "Beta_Est_NObs",
            "Beta_Est_R2", "Beta_Est_Spread_Mean", "Beta_Est_Spread_Std",
            "Beta_Est_Error", "Reestimate_Beta", "Beta_Lookback_Start",
            "Beta_Lookback_End", "Beta_Min_Obs",
            "Base_Result_Index", "Economic_Pair_Key", "Rerank_Instance_Key",
        ]:
            summary[col] = meta.get(col, np.nan)

        summaries.append(summary)

        daily = out["pair_daily"].copy()
        if not daily.empty:
            daily["Result_Index"] = idx
            daily["Economic_Pair_Key"] = meta.get("Economic_Pair_Key", idx)
            daily["Rerank_Instance_Key"] = meta.get("Rerank_Instance_Key", idx)
            daily["Beta_Used"] = meta.get("Beta_Used", out["pair_data"]["beta"])
            daily["Beta_Source"] = meta.get("Beta_Source", np.nan)
            daily_frames.append(daily)

        trades = out["pair_trades"].copy()
        if not trades.empty:
            trades["Result_Index"] = idx
            trades["Economic_Pair_Key"] = meta.get("Economic_Pair_Key", idx)
            trades["Rerank_Instance_Key"] = meta.get("Rerank_Instance_Key", idx)
            trades["Beta_Used"] = meta.get("Beta_Used", out["pair_data"]["beta"])
            trades["Beta_Source"] = meta.get("Beta_Source", np.nan)
            trade_frames.append(trades)

        diag = out["strategy_diagnostics"].reset_index().rename(columns={"index": "Date"})
        if "Date" not in diag.columns:
            diag = diag.rename(columns={diag.columns[0]: "Date"})
        diag["Date"] = pd.to_datetime(diag["Date"]).dt.normalize()
        diag["Result_Index"] = idx
        diag["Pair_Rank_Input"] = pair_rank
        diag["Asset_1"] = out["pair_data"]["asset1"]
        diag["Asset_2"] = out["pair_data"]["asset2"]
        diag["Beta"] = out["pair_data"]["beta"]
        diag["Economic_Pair_Key"] = meta.get("Economic_Pair_Key", idx)
        diag["Rerank_Instance_Key"] = meta.get("Rerank_Instance_Key", idx)
        diag["Beta_Used"] = meta.get("Beta_Used", out["pair_data"]["beta"])
        diag["Alpha_Used"] = meta.get("Alpha_Used", np.nan)
        diag["Beta_Source"] = meta.get("Beta_Source", np.nan)
        diag["Beta_Est_Start"] = meta.get("Beta_Est_Start", pd.NaT)
        diag["Beta_Est_End"] = meta.get("Beta_Est_End", pd.NaT)
        diag["Beta_Est_NObs"] = meta.get("Beta_Est_NObs", np.nan)

        if trade_start is not None:
            diag = diag.loc[diag["Date"] >= pd.Timestamp(trade_start).normalize()].copy()
        if end is not None:
            diag = diag.loc[diag["Date"] <= pd.Timestamp(end).normalize()].copy()

        diag_frames.append(diag)
        by_pair[idx] = out

    summary_df = pd.DataFrame(summaries)
    daily_df = pd.concat(daily_frames, ignore_index=True) if daily_frames else pd.DataFrame()
    trades_df = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    diagnostics_df = pd.concat(diag_frames, ignore_index=True) if diag_frames else pd.DataFrame()
    errors_df = pd.DataFrame(errors)

    robust_summary = add_robust_ranking(
        summary=summary_df,
        diagnostics=diagnostics_df,
        score_weights=score_weights,
        min_net_pnl=min_net_pnl,
        min_sharpe=min_sharpe,
        min_zero_crossings_per_year=min_zero_crossings_per_year,
        use_filters_as_hard_gate=use_filters_as_hard_gate,
        drift_last_n_days=drift_last_n_days,
    )

    return {
        "summary": robust_summary,
        "raw_summary": summary_df,
        "daily": daily_df,
        "trades": trades_df,
        "diagnostics": diagnostics_df,
        "errors": errors_df,
        "by_pair": by_pair,
        "config": config,
    }