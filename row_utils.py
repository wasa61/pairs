"""Small row/column lookup helpers shared by orchestration modules."""

from __future__ import annotations

from typing import Any, Mapping, Sequence
import re

import numpy as np
import pandas as pd


def clean_key(x: Any) -> str:
    """Normalize heterogeneous labels for robust column/key matching."""
    s = str(x).strip()
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_").lower()
    return s


def is_missing(x: Any) -> bool:
    """Return True for pandas/numpy missing values and None."""
    try:
        return bool(pd.isna(x))
    except Exception:
        return x is None


def first_existing(
    row: pd.Series | Mapping[str, Any],
    names: Sequence[str],
    default: Any = np.nan,
    *,
    clean_names: bool = False,
    raise_if_missing: bool = False,
    field_name: str = "value",
) -> Any:
    """Return the first non-missing value among candidate keys."""
    data = row.to_dict() if isinstance(row, pd.Series) else dict(row)

    if clean_names:
        data = {clean_key(k): v for k, v in data.items()}
        candidates = [clean_key(x) for x in names]
    else:
        candidates = list(names)

    for name in candidates:
        if name in data and not is_missing(data[name]):
            return data[name]

    if raise_if_missing:
        raise ValueError(f"Could not find {field_name}. Tried: {list(names)}")

    return default


def find_first_existing_col(df: pd.DataFrame, names: Sequence[str]) -> str | None:
    """Return the first existing DataFrame column matching candidate names."""
    col_map = {clean_key(c): c for c in df.columns}
    for name in names:
        key = clean_key(name)
        if key in col_map:
            return col_map[key]
    return None


def float_or_nan(x: Any) -> float:
    """Convert a value to finite float, otherwise return NaN."""
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan
