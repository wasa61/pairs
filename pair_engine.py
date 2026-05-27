# pair_trading/engine.py

from __future__ import annotations

from typing import Any, Mapping
import numpy as np
import pandas as pd

from pair_trading.costs import (
    resolve_leg_cost,
    one_way_trade_cost,
    borrow_cost_for_short_notional,
)
from pair_trading.entry_exit_rules import pair_target_quantities_on_entry
from pair_trading.price_utils import normalize_datetime_index, normalize_pair_prices


REQUIRED_PAIR_DATA_FIELDS = (
    "pair_prices",
    "asset1",
    "asset2",
    "beta",
    "signal",
    "allocated_capital",
)


def _normalize_signal(signal: pd.Series, *, normalize_dates: bool = True) -> pd.Series:
    s = signal.copy()
    s.index = normalize_datetime_index(s.index, normalize_dates=normalize_dates)
    s = s.sort_index()

    if s.index.has_duplicates:
        s = s.groupby(level=0).last()

    s = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
    s = s.fillna(0.0).astype(float)

    bad = sorted(set(s.unique()) - {-1.0, 0.0, 1.0})
    if bad:
        raise ValueError(f"signal must contain only -1, 0, +1. Got {bad[:10]}")

    return s


def _normalize_optional_series(x, *, normalize_dates: bool = True) -> pd.Series | None:
    if x is None:
        return None

    s = pd.Series(x).copy()
    if s.empty:
        return None

    s.index = normalize_datetime_index(s.index, normalize_dates=normalize_dates)
    s = s.sort_index()

    if s.index.has_duplicates:
        s = s.groupby(level=0).last()

    s = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return s.astype(float)


def _validate_pair_data(pair_data: Mapping[str, Any], *, normalize_dates: bool = True) -> dict[str, Any]:
    missing = [k for k in REQUIRED_PAIR_DATA_FIELDS if k not in pair_data]
    if missing:
        raise ValueError(f"pair_data missing required fields: {missing}")

    asset1 = str(pair_data["asset1"])
    asset2 = str(pair_data["asset2"])

    if asset1 == asset2:
        raise ValueError("asset1 and asset2 must be different.")

    beta = float(pair_data["beta"])
    if not np.isfinite(beta):
        raise ValueError("beta must be finite.")

    allocated_capital = float(pair_data["allocated_capital"])
    if not np.isfinite(allocated_capital) or allocated_capital <= 0:
        raise ValueError("allocated_capital must be positive.")

    prices = normalize_pair_prices(
        pair_data["pair_prices"],
        asset1,
        asset2,
        normalize_dates=normalize_dates,
    )
    signal = _normalize_signal(pair_data["signal"], normalize_dates=normalize_dates)
    zscore = _normalize_optional_series(pair_data.get("zscore"), normalize_dates=normalize_dates)

    return {
        "pair_prices": prices,
        "signal": signal,
        "zscore": zscore,
        "asset1": asset1,
        "asset2": asset2,
        "beta": beta,
        "allocated_capital": allocated_capital,
        "pair_id": pair_data.get("pair_id"),
        "pair_rank": pair_data.get("pair_rank"),
        "metadata": dict(pair_data.get("metadata", {})),
    }


def _make_summary(
    pair_daily: pd.DataFrame,
    pair_trades: pd.DataFrame,
    allocated_capital: float,
    trading_days_per_year: int = 252,
    summary_resample: str | None = None,
    summary_annualization: int = 252,
) -> pd.Series:
    """Build a pair summary.

    For intraday execution, pass summary_resample="D" so return statistics are
    computed on daily aggregated PnL rather than minute/bar PnL.  Total PnL and
    costs always use all raw execution bars.
    """
    if pair_daily.empty:
        return pd.Series(dtype=float)

    raw = pair_daily.copy()
    raw["Date"] = pd.to_datetime(raw["Date"])

    # Totals always come from raw execution bars.
    raw_net = pd.to_numeric(raw["Daily_Net_PnL"], errors="coerce").fillna(0.0)
    raw_gross = pd.to_numeric(raw["Daily_Gross_PnL"], errors="coerce").fillna(0.0)
    equity = pd.to_numeric(raw["Equity"], errors="coerce")
    peak = equity.cummax()
    dd = equity - peak
    dd_pct = dd / peak.replace(0, np.nan)

    # Return statistics can use raw bars or a resampled daily series.
    stat_annualization = int(trading_days_per_year)
    if summary_resample:
        stat = (
            raw.set_index("Date")
            .resample(str(summary_resample))
            .agg({"Daily_Net_PnL": "sum", "Daily_Gross_PnL": "sum"})
        )
        stat = stat.loc[stat[["Daily_Net_PnL", "Daily_Gross_PnL"]].abs().sum(axis=1).notna()]
        stat_net = pd.to_numeric(stat["Daily_Net_PnL"], errors="coerce").fillna(0.0)
        stat_annualization = int(summary_annualization)
    else:
        stat_net = raw_net

    ret = stat_net / float(allocated_capital)
    sharpe = np.nan
    if len(ret) > 1 and ret.std(ddof=1) > 0:
        sharpe = ret.mean() / ret.std(ddof=1) * np.sqrt(stat_annualization)

    return pd.Series({
        "Start_Date": raw["Date"].min(),
        "End_Date": raw["Date"].max(),
        "N_Days": int(len(ret)) if summary_resample else int(len(raw)),
        "N_Bars": int(len(raw)),
        "Summary_Resample": summary_resample or "bar",
        "Allocated_Capital": float(allocated_capital),

        "Total_Gross_PnL": float(raw_gross.sum()),
        "Total_Net_PnL": float(raw_net.sum()),

        "Total_Trading_Cost": float(raw["Trading_Cost"].sum()),
        "Total_Commission_Cost": float(raw["Commission_Cost"].sum()),
        "Total_Spread_Cost": float(raw["Spread_Cost"].sum()),
        "Total_Slippage_Cost": float(raw["Slippage_Cost"].sum()),
        "Total_External_Fees": float(raw["External_Fees"].sum()),
        "Total_Borrow_Cost": float(raw["Borrow_Cost"].sum()),

        "Final_Equity": float(equity.iloc[-1]),
        "Total_Return_on_Allocated_Capital": float(raw_net.sum() / allocated_capital),
        "Annualized_Return_on_Allocated_Capital": float(ret.mean() * stat_annualization),
        "Sharpe_on_Allocated_Capital": float(sharpe) if np.isfinite(sharpe) else np.nan,
        "Max_Drawdown": float(dd.min()),
        "Max_Drawdown_Pct": float(dd_pct.min()),

        "N_Trades": int(len(pair_trades)),
        "Total_Turnover": float(pair_trades["Trade_Value"].sum()) if not pair_trades.empty else 0.0,
        "Entry_Count": int((pair_trades["Action"] == "entry").sum()) if not pair_trades.empty else 0,
        "Exit_Count": int((pair_trades["Action"] == "exit").sum()) if not pair_trades.empty else 0,
        "Flip_Count": int((pair_trades["Action"] == "flip").sum()) if not pair_trades.empty else 0,
    })


def run_pair_signal_backtest(
    pair_data: Mapping[str, Any],
    *,
    default_leg_cost: Mapping[str, Any] | None = None,
    cost_by_asset: Mapping[str, Mapping[str, Any]] | None = None,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    rounding: str = "floor",
    borrow_day_count: str = "calendar",
    trading_days_per_year: int = 252,
    force_close_at_end: bool = False,
    allow_short: bool = True,
    normalize_dates: bool = True,
    signal_lag_bars: int = 0,
    summary_resample: str | None = None,
    summary_annualization: int = 252,
    borrow_safety_multiplier: float = 1.0,
) -> dict[str, Any]:
    """
    Single-pair execution engine.

    Inputs:
      pair_data["signal"] must already include entry/exit rule decisions.

    Engine responsibilities:
      - convert signal changes into integer positions
      - mark to market existing position
      - charge trading costs via costs.one_way_trade_cost()
      - charge borrow costs via costs.borrow_cost_for_short_notional()
      - output daily PnL, trades, summary
    """

    data = _validate_pair_data(pair_data, normalize_dates=normalize_dates)

    asset1 = data["asset1"]
    asset2 = data["asset2"]
    beta = data["beta"]
    capital = data["allocated_capital"]
    pair_id = data["pair_id"]
    pair_rank = data["pair_rank"]

    cost1 = resolve_leg_cost(
        asset1,
        cost_by_asset=cost_by_asset,
        default_leg_cost=default_leg_cost,
    )
    cost2 = resolve_leg_cost(
        asset2,
        cost_by_asset=cost_by_asset,
        default_leg_cost=default_leg_cost,
    )

    prices = data["pair_prices"]
    signal = data["signal"].copy()
    zscore = data["zscore"].copy() if data["zscore"] is not None else None

    # Signal-lag convention:
    #   raw signal at bar t is a decision made after observing bar t;
    #   shifted signal is the position executed/held on later bars.
    # To force-close at the final executable bar when lag > 0, the close
    # decision must be written on the last raw decision bar that can still
    # reach the final execution bar: index[-1 - lag].
    lag = int(signal_lag_bars)
    if lag < 0:
        raise ValueError("signal_lag_bars must be non-negative.")

    if force_close_at_end and len(signal) > 0:
        close_pos = max(0, len(signal) - 1 - max(lag, 0))
        signal.iloc[close_pos:] = 0.0

    zscore_at_execution_bar = zscore.copy() if zscore is not None else None

    if lag != 0:
        signal = signal.shift(lag).fillna(0.0)
        # For trade diagnostics, keep ZScore aligned with the decision that
        # generated the executed signal.  Also expose execution-bar ZScore below.
        if zscore is not None:
            zscore = zscore.shift(lag)

    df = prices.join(signal.rename("Signal"), how="inner")
    df["Signal"] = df["Signal"].fillna(0.0).astype(float)

    if zscore is not None:
        df = df.join(zscore.rename("ZScore"), how="left")
        df["ZScore_At_Decision_Bar"] = df["ZScore"]
    else:
        df["ZScore"] = np.nan
        df["ZScore_At_Decision_Bar"] = np.nan

    if zscore_at_execution_bar is not None:
        df = df.join(zscore_at_execution_bar.rename("ZScore_At_Execution_Bar"), how="left")
    else:
        df["ZScore_At_Execution_Bar"] = np.nan

    if start is not None:
        start_ts = pd.Timestamp(start)
        if normalize_dates:
            start_ts = start_ts.normalize()
        df = df.loc[df.index >= start_ts]
    if end is not None:
        end_ts = pd.Timestamp(end)
        if normalize_dates:
            end_ts = end_ts.normalize()
        df = df.loc[df.index <= end_ts]

    if df.empty:
        raise ValueError("No overlapping dates after start/end filtering.")

    df = df.sort_index()

    # Final safety close on the actual executable price index.  The earlier
    # raw-signal close handles signal_lag_bars, but if a pair has no price on
    # the global final bar, the close decision can be dropped by the price/signal
    # inner join.  This guarantees every pair closes on its own last valid bar.
    if force_close_at_end and len(df) > 0:
        df.iloc[-1, df.columns.get_loc("Signal")] = 0.0

    if not allow_short and (df["Signal"].abs() > 0).any():
        raise ValueError("allow_short=False is not supported for pair long/short signals.")

    qty1 = 0
    qty2 = 0
    position_signal = 0.0

    last_price1 = np.nan
    last_price2 = np.nan
    prev_dt = None

    cumulative_net_pnl = 0.0

    daily_rows = []
    trade_rows = []

    try:
        bmult = float(borrow_safety_multiplier)
        if not np.isfinite(bmult) or bmult < 0:
            bmult = 1.0
    except Exception:
        bmult = 1.0

    # Avoid pandas iterrows() in the hot loop.  The loop below keeps the exact
    # same state-machine logic and output rows, but reads scalar values from
    # numpy arrays instead of constructing one Series per bar.
    dates_arr = df.index
    price1_arr = df[asset1].to_numpy(dtype=float)
    price2_arr = df[asset2].to_numpy(dtype=float)
    signal_arr = df["Signal"].to_numpy(dtype=float)
    zscore_arr = df["ZScore"].to_numpy(dtype=float)
    zscore_exec_arr = df["ZScore_At_Execution_Bar"].to_numpy(dtype=float)

    for i, dt in enumerate(dates_arr):
        price1 = float(price1_arr[i])
        price2 = float(price2_arr[i])
        desired_signal = float(signal_arr[i])
        z_raw = zscore_arr[i]
        z = float(z_raw) if np.isfinite(z_raw) else np.nan
        z_exec_raw = zscore_exec_arr[i]
        z_exec = float(z_exec_raw) if np.isfinite(z_exec_raw) else np.nan

        daily_gross_pnl = 0.0
        borrow_cost = 0.0

        commission_cost = 0.0
        commission_low_cost = 0.0
        commission_high_cost = 0.0
        spread_cost = 0.0
        slippage_cost = 0.0
        external_fees = 0.0
        trading_cost = 0.0
        trading_cost_low = 0.0
        trading_cost_high = 0.0
        turnover = 0.0
        action = None

        if prev_dt is not None and np.isfinite(last_price1) and np.isfinite(last_price2):
            daily_gross_pnl += qty1 * (price1 - last_price1)
            daily_gross_pnl += qty2 * (price2 - last_price2)

            # Current borrow-cost convention:
            # charge borrow on current-bar short notional and apply the configured
            # strategy multiplier that has been used by the current research runs.
            borrow_notional1 = qty1 * price1
            borrow_notional2 = qty2 * price2

            cost1_for_borrow = dict(cost1)
            cost2_for_borrow = dict(cost2)

            try:
                cost1_for_borrow["short_borrow_fee_annual_bps"] = (
                    float(cost1_for_borrow.get("short_borrow_fee_annual_bps", 0.0)) * bmult
                )
            except Exception:
                pass

            try:
                cost2_for_borrow["short_borrow_fee_annual_bps"] = (
                    float(cost2_for_borrow.get("short_borrow_fee_annual_bps", 0.0)) * bmult
                )
            except Exception:
                pass

            if borrow_notional1 < 0:
                borrow_cost += borrow_cost_for_short_notional(
                    short_notional=abs(borrow_notional1),
                    leg_cost=cost1_for_borrow,
                    prev_dt=prev_dt,
                    dt=dt,
                    day_count=borrow_day_count,
                    trading_days_per_year=trading_days_per_year,
                )

            if borrow_notional2 < 0:
                borrow_cost += borrow_cost_for_short_notional(
                    short_notional=abs(borrow_notional2),
                    leg_cost=cost2_for_borrow,
                    prev_dt=prev_dt,
                    dt=dt,
                    day_count=borrow_day_count,
                    trading_days_per_year=trading_days_per_year,
                )

        # --------------------------------------------------------
        # 2. Trade only when signal changes.
        # --------------------------------------------------------
        raw_qty1 = np.nan
        raw_qty2 = np.nan
        target_notional1 = np.nan
        target_notional2 = np.nan

        if desired_signal != position_signal:
            target = pair_target_quantities_on_entry(
                signal_value=desired_signal,
                price_1=price1,
                price_2=price2,
                beta=beta,
                allocated_capital=capital,
                rounding=rounding,
            )

            new_qty1 = int(target["qty_1"])
            new_qty2 = int(target["qty_2"])
            raw_qty1 = float(target["raw_qty_1"]) if np.isfinite(target["raw_qty_1"]) else np.nan
            raw_qty2 = float(target["raw_qty_2"]) if np.isfinite(target["raw_qty_2"]) else np.nan
            target_notional1 = float(target["target_notional_1"])
            target_notional2 = float(target["target_notional_2"])

            if position_signal == 0.0 and desired_signal != 0.0:
                action = "entry"
            elif position_signal != 0.0 and desired_signal == 0.0:
                action = "exit"
            elif position_signal != 0.0 and desired_signal != 0.0 and np.sign(position_signal) != np.sign(desired_signal):
                action = "flip"
            else:
                action = "rebalance"

            delta_qty1 = new_qty1 - qty1
            delta_qty2 = new_qty2 - qty2

            trade_value1 = abs(delta_qty1) * price1
            trade_value2 = abs(delta_qty2) * price2

            c1 = one_way_trade_cost(trade_value1, cost1)
            c2 = one_way_trade_cost(trade_value2, cost2)

            commission_low_cost = c1.get("commission_low", 0.0) + c2.get("commission_low", 0.0)
            commission_cost = c1.get("commission", 0.0) + c2.get("commission", 0.0)
            commission_high_cost = c1.get("commission_high", 0.0) + c2.get("commission_high", 0.0)

            spread_cost = c1.get("spread_cost", 0.0) + c2.get("spread_cost", 0.0)
            slippage_cost = c1.get("slippage_cost", 0.0) + c2.get("slippage_cost", 0.0)
            external_fees = c1.get("external_fees", 0.0) + c2.get("external_fees", 0.0)

            trading_cost_low = c1.get("total_cost_low", 0.0) + c2.get("total_cost_low", 0.0)
            trading_cost = c1.get("total_cost", 0.0) + c2.get("total_cost", 0.0)
            trading_cost_high = c1.get("total_cost_high", 0.0) + c2.get("total_cost_high", 0.0)

            turnover = trade_value1 + trade_value2

            common = {
                "Date": dt,
                "Bar_Time": dt,
                "Action": action,
                "Pair_ID": pair_id,
                "Pair_Rank": pair_rank,
                "Asset_1": asset1,
                "Asset_2": asset2,
                "Beta": beta,
                "ZScore": z,
                "ZScore_At_Decision_Bar": z,
                "ZScore_At_Execution_Bar": z_exec,
                "Signal_Before": position_signal,
                "Signal_After": desired_signal,
            }

            if delta_qty1 != 0:
                trade_rows.append({
                    **common,
                    "Asset": asset1,
                    "Leg": "asset1",
                    "Old_Qty": qty1,
                    "New_Qty": new_qty1,
                    "Delta_Qty": delta_qty1,
                    "Price": price1,
                    "Trade_Value": trade_value1,
                    "Commission_Cost": c1.get("commission", 0.0),
                    "Commission_Low_Cost": c1.get("commission_low", 0.0),
                    "Commission_High_Cost": c1.get("commission_high", 0.0),
                    "Spread_Cost": c1.get("spread_cost", 0.0),
                    "Slippage_Cost": c1.get("slippage_cost", 0.0),
                    "External_Fees": c1.get("external_fees", 0.0),
                    "Total_Trading_Cost": c1.get("total_cost", 0.0),
                    "Half_Spread_Bps": cost1.get("half_spread_bps", np.nan),
                    "Slippage_Bps": cost1.get("slippage_bps", np.nan),
                    "Short_Borrow_Fee_Annual_Bps": cost1.get("short_borrow_fee_annual_bps", np.nan),
                    "Currency": cost1.get("currency", ""),
                    "Pricing_Mode": cost1.get("pricing_mode", ""),
                })

            if delta_qty2 != 0:
                trade_rows.append({
                    **common,
                    "Asset": asset2,
                    "Leg": "asset2",
                    "Old_Qty": qty2,
                    "New_Qty": new_qty2,
                    "Delta_Qty": delta_qty2,
                    "Price": price2,
                    "Trade_Value": trade_value2,
                    "Commission_Cost": c2.get("commission", 0.0),
                    "Commission_Low_Cost": c2.get("commission_low", 0.0),
                    "Commission_High_Cost": c2.get("commission_high", 0.0),
                    "Spread_Cost": c2.get("spread_cost", 0.0),
                    "Slippage_Cost": c2.get("slippage_cost", 0.0),
                    "External_Fees": c2.get("external_fees", 0.0),
                    "Total_Trading_Cost": c2.get("total_cost", 0.0),
                    "Half_Spread_Bps": cost2.get("half_spread_bps", np.nan),
                    "Slippage_Bps": cost2.get("slippage_bps", np.nan),
                    "Short_Borrow_Fee_Annual_Bps": cost2.get("short_borrow_fee_annual_bps", np.nan),
                    "Currency": cost2.get("currency", ""),
                    "Pricing_Mode": cost2.get("pricing_mode", ""),
                })

            qty1 = new_qty1
            qty2 = new_qty2
            position_signal = desired_signal

        # --------------------------------------------------------
        # 3. Daily net PnL.
        # --------------------------------------------------------
        daily_net_pnl = daily_gross_pnl - trading_cost - borrow_cost
        cumulative_net_pnl += daily_net_pnl
        equity = capital + cumulative_net_pnl

        notional1 = qty1 * price1
        notional2 = qty2 * price2

        long_exposure = max(notional1, 0.0) + max(notional2, 0.0)
        short_exposure = max(-notional1, 0.0) + max(-notional2, 0.0)

        daily_rows.append({
            "Date": dt,
            "Bar_Time": dt,
            "Pair_ID": pair_id,
            "Pair_Rank": pair_rank,
            "Asset_1": asset1,
            "Asset_2": asset2,
            "Beta": beta,

            "Price_1": price1,
            "Price_2": price2,
            "Signal": desired_signal,
            "ZScore": z,
            "ZScore_At_Decision_Bar": z,
            "ZScore_At_Execution_Bar": z_exec,
            "Position_Signal": position_signal,

            "Qty_1": qty1,
            "Qty_2": qty2,
            "Notional_1": notional1,
            "Notional_2": notional2,

            "Long_Exposure": long_exposure,
            "Short_Exposure": short_exposure,
            "Gross_Exposure": long_exposure + short_exposure,
            "Net_Exposure": long_exposure - short_exposure,

            "Daily_Gross_PnL": daily_gross_pnl,
            "Bar_Gross_PnL": daily_gross_pnl,
            "Borrow_Cost": borrow_cost,
            "Borrow_Safety_Multiplier": bmult,
            "Borrow_Fee_Annual_Bps_1": cost1.get("short_borrow_fee_annual_bps", np.nan),
            "Borrow_Fee_Annual_Bps_2": cost2.get("short_borrow_fee_annual_bps", np.nan),
            "Effective_Borrow_Fee_Annual_Bps_1": cost1_for_borrow.get("short_borrow_fee_annual_bps", np.nan) if prev_dt is not None else np.nan,
            "Effective_Borrow_Fee_Annual_Bps_2": cost2_for_borrow.get("short_borrow_fee_annual_bps", np.nan) if prev_dt is not None else np.nan,

            "Commission_Low_Cost": commission_low_cost,
            "Commission_Cost": commission_cost,
            "Commission_High_Cost": commission_high_cost,
            "Spread_Cost": spread_cost,
            "Slippage_Cost": slippage_cost,
            "External_Fees": external_fees,

            "Trading_Cost_Low": trading_cost_low,
            "Trading_Cost": trading_cost,
            "Trading_Cost_High": trading_cost_high,

            "Daily_Net_PnL": daily_net_pnl,
            "Bar_Net_PnL": daily_net_pnl,
            "Cum_Net_PnL": cumulative_net_pnl,
            "Equity": equity,
            "Daily_Return_on_Allocated_Capital": daily_net_pnl / capital,
            "Bar_Return_on_Allocated_Capital": daily_net_pnl / capital,

            "Turnover": turnover,
            "Action": action,
            "Raw_Qty_1": raw_qty1,
            "Raw_Qty_2": raw_qty2,
            "Target_Notional_1": target_notional1,
            "Target_Notional_2": target_notional2,
        })

        last_price1 = price1
        last_price2 = price2
        prev_dt = dt

    pair_daily = pd.DataFrame(daily_rows)
    if not pair_daily.empty:
        pair_daily["Date"] = pd.to_datetime(pair_daily["Date"])
        if "Bar_Time" not in pair_daily.columns:
            pair_daily["Bar_Time"] = pair_daily["Date"]
        pair_daily["Bar_Time"] = pd.to_datetime(pair_daily["Bar_Time"])
        pair_daily["Equity_Peak"] = pair_daily["Equity"].cummax()
        pair_daily["Drawdown"] = pair_daily["Equity"] - pair_daily["Equity_Peak"]
        pair_daily["Drawdown_Pct"] = pair_daily["Drawdown"] / pair_daily["Equity_Peak"].replace(0, np.nan)

    pair_trades = pd.DataFrame(trade_rows)
    if not pair_trades.empty:
        pair_trades["Date"] = pd.to_datetime(pair_trades["Date"])
        if "Bar_Time" not in pair_trades.columns:
            pair_trades["Bar_Time"] = pair_trades["Date"]
        pair_trades["Bar_Time"] = pd.to_datetime(pair_trades["Bar_Time"])
        pair_trades = pair_trades.sort_values(["Date", "Leg", "Asset"]).reset_index(drop=True)

    signal_frame = df.reset_index().rename(columns={"index": "Date"})
    if "Date" not in signal_frame.columns:
        signal_frame = signal_frame.rename(columns={signal_frame.columns[0]: "Date"})
    signal_frame["Bar_Time"] = pd.to_datetime(signal_frame["Date"])

    summary = _make_summary(
        pair_daily=pair_daily,
        pair_trades=pair_trades,
        allocated_capital=capital,
        trading_days_per_year=trading_days_per_year,
        summary_resample=summary_resample,
        summary_annualization=summary_annualization,
    )

    return {
        "portfolio_summary": summary,
        "pair_daily": pair_daily,
        "pair_trades": pair_trades,
        "signal_frame": signal_frame,
        "pair_data": dict(pair_data),
    }