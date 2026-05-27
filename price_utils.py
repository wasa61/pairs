# pair_trading/price_utils.py
"""
Shared price-index normalization and price slicing utilities.

Daily compatibility
-------------------
The defaults reproduce the old daily behavior:
- timestamps are normalized to midnight dates
- duplicate timestamps keep the last row
- +/-inf are converted to NaN
- pair-level prices require both legs to be present and positive

Intraday usage
--------------
Pass normalize_dates=False explicitly, or pass it from BarConfig.  Otherwise a
minute/hourly matrix will be collapsed to one row per date.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


def normalize_datetime_index(
    index: pd.Index,
    *,
    normalize_dates: bool = True,
    drop_tz: bool = True,
) -> pd.DatetimeIndex:
    """Return a clean DatetimeIndex with optional daily normalization."""
    idx = pd.DatetimeIndex(pd.to_datetime(index))

    if drop_tz and idx.tz is not None:
        # Preserve absolute time while making it timezone-naive.  This matches
        # old daily behavior.  For exchange-local intraday research, convert
        # before calling this function if you want a specific timezone.
        idx = idx.tz_convert(None)

    if normalize_dates:
        idx = idx.normalize()

    return pd.DatetimeIndex(idx)


def _coerce_ts(x: Any, *, normalize_dates: bool) -> pd.Timestamp:
    ts = pd.Timestamp(x)
    return ts.normalize() if normalize_dates else ts


def slice_price_matrix(
    prices: pd.DataFrame,
    *,
    start: Any = None,
    end: Any = None,
    normalize_dates: bool = True,
    drop_all_na_rows: bool = True,
    sort_index: bool = True,
    collapse_duplicates: bool = True,
) -> pd.DataFrame:
    """Normalize, clean, and slice a wide price matrix."""
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a pandas DataFrame.")

    out = prices.copy()
    out.index = normalize_datetime_index(out.index, normalize_dates=normalize_dates)

    if sort_index:
        out = out.sort_index()

    if collapse_duplicates and out.index.has_duplicates:
        out = out.groupby(level=0).last()

    out = out.replace([np.inf, -np.inf], np.nan)

    if start is not None:
        out = out.loc[out.index >= _coerce_ts(start, normalize_dates=normalize_dates)]
    if end is not None:
        out = out.loc[out.index <= _coerce_ts(end, normalize_dates=normalize_dates)]

    if drop_all_na_rows:
        out = out.dropna(axis=0, how="all")

    return out


def normalize_asset_prices(
    prices: pd.DataFrame,
    assets: Sequence[str] | None = None,
    start: Any = None,
    end: Any = None,
    *,
    normalize_dates: bool = True,
    require_positive: bool = True,
    dropna_how: str = "all",
    error_if_empty: bool = True,
    collapse_duplicates: bool = True,
) -> pd.DataFrame:
    """Return a clean N-asset price frame.

    This is the generic version used by non-pair strategies such as momentum.
    For pair trading, keep using normalize_pair_prices() which simply calls this
    function with two assets and dropna_how="any".
    """
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a pandas DataFrame.")

    if assets is None:
        assets = list(prices.columns)
    assets = [str(a) for a in assets]

    missing = [a for a in assets if a not in prices.columns]
    if missing:
        raise KeyError(f"Missing price columns: {missing}")

    out = slice_price_matrix(
        prices[assets],
        start=start,
        end=end,
        normalize_dates=normalize_dates,
        drop_all_na_rows=False,
        sort_index=True,
        collapse_duplicates=collapse_duplicates,
    )

    out = out.dropna(how=dropna_how)

    if require_positive:
        out = out.where(out > 0)
        out = out.dropna(how=dropna_how)

    if error_if_empty and out.empty:
        raise ValueError(f"No valid prices for assets={assets}")

    return out


def normalize_pair_prices(
    prices: pd.DataFrame,
    asset1: str,
    asset2: str,
    start: Any = None,
    end: Any = None,
    *,
    normalize_dates: bool = True,
    require_positive: bool = True,
    dropna_how: str = "any",
    error_if_empty: bool = True,
) -> pd.DataFrame:
    """Return a clean two-leg pair price frame.

    Defaults intentionally match the previous daily implementation.  For
    intraday research, pass normalize_dates=False.
    """
    return normalize_asset_prices(
        prices,
        [str(asset1), str(asset2)],
        start=start,
        end=end,
        normalize_dates=normalize_dates,
        require_positive=require_positive,
        dropna_how=dropna_how,
        error_if_empty=error_if_empty,
        collapse_duplicates=True,
    )


def slice_prepared_prices(
    prepared_prices: pd.DataFrame,
    *,
    start: Any = None,
    end: Any = None,
    normalize_dates: bool = True,
    copy: bool = True,
) -> pd.DataFrame:
    """Slice an already-normalized price frame without re-cleaning it."""
    out = prepared_prices.copy() if copy else prepared_prices

    if start is not None:
        out = out.loc[out.index >= _coerce_ts(start, normalize_dates=normalize_dates)]
    if end is not None:
        out = out.loc[out.index <= _coerce_ts(end, normalize_dates=normalize_dates)]

    return out


def slice_prepared_pair_prices(
    pair_prices: pd.DataFrame,
    *,
    start: Any = None,
    end: Any = None,
    normalize_dates: bool = True,
    copy: bool = True,
) -> pd.DataFrame:
    """Backward-compatible alias for two-leg frames."""
    return slice_prepared_prices(
        pair_prices,
        start=start,
        end=end,
        normalize_dates=normalize_dates,
        copy=copy,
    )


def load_price_matrix_from_hdf(
    h5_path: str | Path,
    h5_key: str = "etf/close",
    *,
    start: Any = None,
    end: Any = None,
    normalize_dates: bool = False,
    min_obs_ratio: float = 0.0,
    ffill_limit: int | None = None,
    keep_missing: bool = True,
) -> pd.DataFrame:
    """Load a wide price matrix from HDF5.

    Default normalize_dates=False is intentional: HDF files may contain daily or
    intraday bars.  Daily callers can pass normalize_dates=True explicitly.
    """
    prices = pd.read_hdf(h5_path, h5_key)
    prices = slice_price_matrix(
        prices,
        start=start,
        end=end,
        normalize_dates=normalize_dates,
        drop_all_na_rows=True,
        sort_index=True,
        collapse_duplicates=True,
    )

    if min_obs_ratio and float(min_obs_ratio) > 0:
        min_obs = max(1, int(len(prices) * float(min_obs_ratio)))
        prices = prices.dropna(axis=1, thresh=min_obs)

    if ffill_limit is not None:
        prices = prices.ffill(limit=int(ffill_limit))

    if not keep_missing:
        prices = prices.dropna(axis=1)

    return prices
