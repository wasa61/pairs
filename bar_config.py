# pair_trading/bar_config.py
"""Bar-frequency configuration for daily / intraday research.

The goal is to make frequency assumptions explicit instead of scattering
`normalize_dates=True` and `trading_days_per_year=252` through the code.

Typical usage
-------------
Daily parameters + 5-minute execution:

    from pair_trading.bar_config import DAILY_BARS, make_intraday_bar_config

    param_bar_config = DAILY_BARS
    execution_bar_config = make_intraday_bar_config("5min", bars_per_day=78)

    engine_kwargs = execution_bar_config.engine_kwargs(
        borrow_day_count="calendar",
        force_close_at_end=True,
    )
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BarConfig:
    """Frequency-level assumptions used by parameter, signal, and PnL code.

    Parameters
    ----------
    name:
        Human-readable frequency name, e.g. "1d", "5min".
    normalize_dates:
        True collapses timestamps to dates. Use True only for daily bars.
        False preserves intraday timestamps.
    bars_per_day:
        Approximate number of bars per trading day. Euronext 5-minute RTH is
        commonly 78; 1-minute RTH is roughly 390.
    bars_per_year:
        Number of bars used when a calculation truly annualizes per-bar values.
    summary_resample:
        None means summary uses the raw bar rows. "D" means aggregate PnL to
        calendar day before computing annualized return / Sharpe.
    summary_annualization:
        Annualization factor used after summary_resample.  For daily summaries
        this is usually 252.  If summary_resample=None, use bars_per_year.
        If you resample to another frequency such as "H", set this explicitly.
    signal_lag_bars:
        Number of execution bars to lag the generated signal before trading.
        Intraday should usually be 1 to avoid close-to-close lookahead.
    """

    name: str = "1d"
    normalize_dates: bool = True
    bars_per_day: int = 1
    bars_per_year: int = 252
    summary_resample: str | None = None
    summary_annualization: int = 252
    signal_lag_bars: int = 0

    @property
    def trading_days_per_year(self) -> int:
        """Backward-compatible alias used by existing cost functions."""
        return int(self.bars_per_year)

    def engine_kwargs(self, **overrides: Any) -> dict[str, Any]:
        """Return kwargs suitable for pair_engine.run_pair_signal_backtest()."""
        out: dict[str, Any] = {
            "normalize_dates": bool(self.normalize_dates),
            "trading_days_per_year": int(self.bars_per_year),
            "summary_resample": self.summary_resample,
            "summary_annualization": int(self.summary_annualization),
            "signal_lag_bars": int(self.signal_lag_bars),
        }
        out.update(overrides)
        return out


DAILY_BARS = BarConfig(
    name="1d",
    normalize_dates=True,
    bars_per_day=1,
    bars_per_year=252,
    summary_resample=None,
    summary_annualization=252,
    signal_lag_bars=0,
)


def make_intraday_bar_config(
    name: str,
    *,
    bars_per_day: int,
    trading_days_per_year: int = 252,
    signal_lag_bars: int = 1,
    summary_resample: str | None = "D",
    summary_annualization: int | None = None,
) -> BarConfig:
    """Create an intraday BarConfig.

    Examples
    --------
    5-minute RTH: bars_per_day=78
    1-minute RTH: bars_per_day=390
    """
    bpd = int(bars_per_day)
    if bpd <= 0:
        raise ValueError("bars_per_day must be positive")

    bars_per_year = int(trading_days_per_year) * bpd

    if summary_annualization is None:
        # Common case: compute execution on intraday bars but evaluate return
        # statistics on daily aggregated PnL.  If no resampling is requested,
        # annualize raw bars.  For other resampling frequencies such as "H",
        # pass summary_annualization explicitly.
        if summary_resample is None:
            summary_annualization = bars_per_year
        elif str(summary_resample).upper() in {"D", "1D", "B", "1B"}:
            summary_annualization = int(trading_days_per_year)
        else:
            summary_annualization = bars_per_year

    return BarConfig(
        name=str(name),
        normalize_dates=False,
        bars_per_day=bpd,
        bars_per_year=bars_per_year,
        summary_resample=summary_resample,
        summary_annualization=int(summary_annualization),
        signal_lag_bars=int(signal_lag_bars),
    )


def bars_from_calendar_days(days: float, bars_per_day: int) -> int:
    """Convert a day count into a bar count using an explicit bars/day value."""
    return int(round(float(days) * int(bars_per_day)))
