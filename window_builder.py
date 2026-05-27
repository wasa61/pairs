# pair_trading/window_builder.py

from __future__ import annotations

import pandas as pd


def get_clean_bar_index(data) -> pd.DatetimeIndex:
    """
    Return sorted unique DatetimeIndex from prices/bars/index.

    Works for:
    - daily prices
    - hourly bars
    - minute bars

    It does not normalize dates, so intraday timestamps are preserved.
    """
    if isinstance(data, pd.DataFrame) or isinstance(data, pd.Series):
        idx = data.index
    else:
        idx = data

    idx = pd.DatetimeIndex(pd.to_datetime(idx))

    if idx.tz is not None:
        idx = idx.tz_convert(None)

    idx = idx.dropna().drop_duplicates().sort_values()

    if len(idx) == 0:
        raise ValueError("Empty datetime index.")

    return idx


def make_sliding_windows_from_index(
    index,
    *,
    first_start,
    train_bars: int,
    test_bars: int,
    step_bars: int,
    last_end=None,
    max_windows: int | None = None,
) -> pd.DataFrame:
    """
    Create sliding train/test windows by counting actual available bars.

    Parameters
    ----------
    index:
        DatetimeIndex or any object with datetime-like index.
    first_start:
        First training window start timestamp.
    train_bars:
        Number of bars in training window.
    test_bars:
        Number of bars in test window.
    step_bars:
        Shift length in bars between consecutive windows.
    last_end:
        Optional latest allowed test end timestamp.
    max_windows:
        Optional maximum number of windows.

    Returns
    -------
    DataFrame with:
        Window_ID
        Train_Start
        Train_End
        Test_Start
        Test_End
        Train_Bars
        Test_Bars
        Step_Bars
        Frequency_Inferred
    """
    idx = get_clean_bar_index(index)

    train_bars = int(train_bars)
    test_bars = int(test_bars)
    step_bars = int(step_bars)

    if train_bars <= 0:
        raise ValueError("train_bars must be positive.")
    if test_bars <= 0:
        raise ValueError("test_bars must be positive.")
    if step_bars <= 0:
        raise ValueError("step_bars must be positive.")

    first_start_ts = pd.Timestamp(first_start)

    start_pos = int(idx.searchsorted(first_start_ts, side="left"))

    if start_pos >= len(idx):
        raise ValueError(f"first_start={first_start_ts} is after the last available bar.")

    if last_end is None:
        last_allowed_pos = len(idx) - 1
    else:
        last_end_ts = pd.Timestamp(last_end)
        last_allowed_pos = int(idx.searchsorted(last_end_ts, side="right") - 1)

    if last_allowed_pos < start_pos:
        raise ValueError("last_end is before first_start in available index.")

    inferred_freq = pd.infer_freq(idx)

    rows = []
    window_id = 0
    pos = start_pos

    while True:
        train_start_pos = pos
        train_end_pos = pos + train_bars - 1
        test_start_pos = pos + train_bars
        test_end_pos = pos + train_bars + test_bars - 1

        if test_end_pos >= len(idx):
            break
        if test_end_pos > last_allowed_pos:
            break

        rows.append({
            "Window_ID": window_id,
            "Train_Start": idx[train_start_pos],
            "Train_End": idx[train_end_pos],
            "Test_Start": idx[test_start_pos],
            "Test_End": idx[test_end_pos],
            "Train_Bars": train_bars,
            "Test_Bars": test_bars,
            "Step_Bars": step_bars,
            "Train_Start_Pos": train_start_pos,
            "Train_End_Pos": train_end_pos,
            "Test_Start_Pos": test_start_pos,
            "Test_End_Pos": test_end_pos,
            "Frequency_Inferred": inferred_freq,
        })

        window_id += 1

        if max_windows is not None and window_id >= int(max_windows):
            break

        pos += step_bars

    windows = pd.DataFrame(rows)

    if windows.empty:
        raise ValueError(
            "No valid windows created. Try smaller train_bars/test_bars, "
            "earlier first_start, later last_end, or fewer max_windows."
        )

    return windows


def make_sliding_windows_from_prices(
    prices: pd.DataFrame,
    *,
    first_start,
    train_bars: int,
    test_bars: int,
    step_bars: int,
    last_end=None,
    max_windows: int | None = None,
) -> pd.DataFrame:
    """
    Convenience wrapper for price/bars DataFrame.
    """
    return make_sliding_windows_from_index(
        prices.index,
        first_start=first_start,
        train_bars=train_bars,
        test_bars=test_bars,
        step_bars=step_bars,
        last_end=last_end,
        max_windows=max_windows,
    )


def make_intra_test_rerank_windows_from_index(
    index,
    *,
    test_start,
    test_end,
    rerank_every_bars: int,
    rerank_lookback_bars: int,
) -> pd.DataFrame:
    """
    Create intra-test rerank periods.

    For each rerank date:
    - Rerank_Start is inside test window.
    - Rerank_End is before next rerank start or test_end.
    - Train_End is the bar strictly before Rerank_Start.
    - Train_Start is rerank_lookback_bars bars ending at Train_End.

    This works for daily and intraday bars.
    """
    idx = get_clean_bar_index(index)

    test_start_ts = pd.Timestamp(test_start)
    test_end_ts = pd.Timestamp(test_end)

    start_pos = int(idx.searchsorted(test_start_ts, side="left"))
    end_pos = int(idx.searchsorted(test_end_ts, side="right") - 1)

    if start_pos >= len(idx) or end_pos < start_pos:
        raise ValueError(f"Invalid test range: {test_start_ts} -> {test_end_ts}")

    rerank_every_bars = int(rerank_every_bars)
    rerank_lookback_bars = int(rerank_lookback_bars)

    if rerank_every_bars <= 0:
        raise ValueError("rerank_every_bars must be positive.")
    if rerank_lookback_bars <= 0:
        raise ValueError("rerank_lookback_bars must be positive.")

    refresh_positions = list(range(start_pos, end_pos + 1, rerank_every_bars))

    rows = []

    for rerank_id, refresh_pos in enumerate(refresh_positions):
        rerank_start_pos = refresh_pos

        if rerank_id + 1 < len(refresh_positions):
            rerank_end_pos = refresh_positions[rerank_id + 1] - 1
        else:
            rerank_end_pos = end_pos

        train_end_pos = rerank_start_pos - 1
        train_start_pos = train_end_pos - rerank_lookback_bars + 1

        if train_start_pos < 0:
            raise ValueError(
                f"Not enough history for rerank_lookback_bars={rerank_lookback_bars} "
                f"before {idx[rerank_start_pos]}."
            )

        rows.append({
            "Rerank_ID": rerank_id,
            "Rerank_Start": idx[rerank_start_pos],
            "Rerank_End": idx[rerank_end_pos],
            "Train_Start": idx[train_start_pos],
            "Train_End": idx[train_end_pos],
            "Rerank_Every_Bars": rerank_every_bars,
            "Rerank_Lookback_Bars": rerank_lookback_bars,
            "Rerank_Start_Pos": rerank_start_pos,
            "Rerank_End_Pos": rerank_end_pos,
            "Train_Start_Pos": train_start_pos,
            "Train_End_Pos": train_end_pos,
        })

    return pd.DataFrame(rows)


def make_intra_test_rerank_windows_from_prices(
    prices: pd.DataFrame,
    *,
    test_start,
    test_end,
    rerank_every_bars: int,
    rerank_lookback_bars: int,
) -> pd.DataFrame:
    return make_intra_test_rerank_windows_from_index(
        prices.index,
        test_start=test_start,
        test_end=test_end,
        rerank_every_bars=rerank_every_bars,
        rerank_lookback_bars=rerank_lookback_bars,
    )