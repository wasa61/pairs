"""
ETF Pair Selection / Research Utilities
======================================

本文件负责“选 pair”和基础研究工具，建议作为第 1 层使用。

主要流程
--------
1. 用 `load_price_matrix()` 读取 ETF 日线价格矩阵。
2. 可选：用 `filter_prices_before_find_pairs_pipeline()` 做产品级过滤。
3. 用 `find_pairs_pipeline()` 做聚类、相关性预筛、Engle-Granger 协整测试。
4. 用 `plot_top_pairs()` / `plot_pair_from_result()` 检查候选 pair。
5. 可选：用 `backtest_pair_signal_with_costs()` 对单个 pair 做快速成本敏感回测。

函数注释约定
------------
- 每个函数 docstring 第一行给出功能简介。
- 私有辅助函数以下划线开头，通常只供本文件或 pipeline 内部调用。
"""

from __future__ import annotations

from contextlib import contextmanager
from itertools import combinations
from pathlib import Path
import time
import re
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import statsmodels.api as sm
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import coint

from pair_trading.price_utils import slice_price_matrix

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None



# ============================================================
# 0. Paths and defaults
# ============================================================

HOST = "127.0.0.1"
PORT = 7497          # 7497 = paper TWS, 7496 = live TWS usually
CLIENT_ID = 1

DATA_DIR = Path("ibkr_euronext_etf_data")
RAW_DIR = DATA_DIR / "raw_bars"
DISCOVERY_DIR = DATA_DIR / "discovery"

DATA_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)
DISCOVERY_DIR.mkdir(parents=True, exist_ok=True)

OUT_H5 = DATA_DIR / "ibkr_euronext_etf_daily.h5"
OUT_LONG_PICKLE = DATA_DIR / "ibkr_euronext_etf_bars_long.pkl"
OUT_CONTRACTS_CSV = DATA_DIR / "ibkr_euronext_etf_contracts.csv"
OUT_QUALITY_CSV = DATA_DIR / "ibkr_euronext_etf_quality_summary.csv"
OUT_FETCH_ERRORS_CSV = DATA_DIR / "ibkr_euronext_etf_fetch_errors.csv"

OUT_SEED_CSV = DISCOVERY_DIR / "euronext_etf_seed.csv"
OUT_DISCOVERY_CSV = DISCOVERY_DIR / "ibkr_euronext_etf_discovered_contracts.csv"
OUT_ALL_CANDIDATES_CSV = DISCOVERY_DIR / "ibkr_euronext_etf_all_candidates.csv"
OUT_DISCOVERY_ERRORS_CSV = DISCOVERY_DIR / "ibkr_euronext_etf_discovery_errors.csv"

OUT_SELECTED_PAIRS_CSV = DISCOVERY_DIR / "etf_selected_pairs.csv"

RAW_CACHE_SUFFIX = ".pkl"
WHAT_TO_SHOW_PRIORITY = ["ADJUSTED_LAST", "TRADES"]
BAR_SIZE = "1 day"
DURATION_STR = "10 Y"
USE_RTH = True
SLEEP_SECONDS_DISCOVERY = 0.35
SLEEP_SECONDS_HIST = 1.8
MIN_BARS_TO_KEEP = 252
DEFAULT_CURRENCIES = ["EUR"]

EURONEXT_IB_EXCHANGE_HINTS = {
    "AEB",
    "SBF",
    "ENEXT.BE",
    "ENEXT.BR",
    "ENEXT.LS",
    "BVME.ETF",
    "BVME",
    "MIL",
    "MTAA",
    "OSL",
    "OSE",
    "SMART",
}


# ============================================================
# 1. Data loading and date-window handling
# ============================================================

def slice_price_window(
    df_prices: pd.DataFrame,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    drop_all_na_rows: bool = True,
) -> pd.DataFrame:
    """Return a clean date slice of a wide price matrix.

    Selection code keeps this function name, but the implementation now
    delegates to pair_trading.price_utils.slice_price_matrix.  We preserve the
    current selection behavior by not normalizing intraday timestamps and by not
    collapsing duplicate timestamps here.
    """
    return slice_price_matrix(
        df_prices,
        start=start,
        end=end,
        normalize_dates=False,
        drop_all_na_rows=drop_all_na_rows,
        sort_index=True,
        collapse_duplicates=False,
    )


def load_price_matrix(
    h5_path: str | Path = OUT_H5,
    min_obs_ratio: float = 0.40,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    ffill_limit: int = 5,
    keep_missing: bool = True,
    h5_key: str = "etf/close",
) -> pd.DataFrame:
    """
    Load the ETF close-price matrix from the HDF5 store.

    Parameters
    ----------
    start, end:
        Optional date window for loading prices. This only controls the price
        matrix returned by this function. `find_pairs_pipeline()` also has
        `selection_start` and `selection_end` so you can explicitly constrain
        the pair-selection window even if you load a longer price matrix for
        plotting or later backtesting.
    min_obs_ratio:
        Minimum valid-observation ratio after date slicing.
    ffill_limit:
        Small forward-fill limit to patch short data gaps. It does not fill
        long gaps or pre-listing missing values.
    keep_missing:
        If False, drop any asset with remaining missing values.
    """
    prices = pd.read_hdf(h5_path, h5_key)
    prices = slice_price_window(prices, start=start, end=end, drop_all_na_rows=True)

    if prices.empty:
        raise ValueError("No price rows after applying start/end filters.")

    min_obs = int(len(prices) * float(min_obs_ratio))
    min_obs = max(min_obs, 1)
    prices = prices.dropna(axis=1, thresh=min_obs)
    prices = prices.ffill(limit=ffill_limit)

    if not keep_missing:
        prices = prices.dropna(axis=1)

    return prices


# Important: do not load prices automatically at import time.
# Use e.g.
# prices = load_price_matrix(start="2021-01-01", end="2024-12-31")


# ============================================================
# 2. Utilities
# ============================================================

@contextmanager
def tqdm_joblib(tqdm_object):
    """Patch joblib so Parallel progress updates a tqdm progress bar."""
    if tqdm_object is None:
        yield None
        return

    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback

    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_callback
        tqdm_object.close()


def log_progress(message: str, verbose: bool = True) -> None:
    """按 `verbose` 开关打印带本地时间戳的进度信息。"""
    if verbose:
        now = time.strftime("%H:%M:%S")
        print(f"[{now}] {message}")


def _safe_log_prices(df: pd.DataFrame) -> pd.DataFrame:
    """清理无穷值和非正价格，并返回对数价格矩阵。"""
    out = df.copy()
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.where(out > 0)
    return np.log(out)


def calculate_half_life(series: pd.Series, min_obs: int = 60) -> float:
    """
    Estimate mean-reversion half-life from:
        Δs_t = a + lambda * s_{t-1} + error
        half_life = -ln(2) / lambda
    """
    s = pd.Series(series).replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < min_obs:
        return np.inf

    reg_df = pd.DataFrame({"lag": s.shift(1), "delta": s.diff()}).dropna()
    if len(reg_df) < min_obs:
        return np.inf

    try:
        model = sm.OLS(reg_df["delta"], sm.add_constant(reg_df["lag"])).fit()
        lambda_ = float(model.params["lag"])
        if lambda_ >= 0:
            return np.inf
        half_life = -np.log(2.0) / lambda_
        if not np.isfinite(half_life) or half_life <= 0:
            return np.inf
        return float(half_life)
    except Exception:
        return np.inf


def compute_spread_from_result(
    pair_df: pd.DataFrame,
    asset1: str,
    asset2: str,
    alpha: float,
    beta: float,
    use_log: bool = True,
) -> pd.Series:
    """Compute residual spread consistent with the stored regression direction."""
    clean = pair_df[[asset1, asset2]].replace([np.inf, -np.inf], np.nan).dropna()
    clean = clean[(clean[asset1] > 0) & (clean[asset2] > 0)]

    if use_log:
        y = np.log(clean[asset1])
        x = np.log(clean[asset2])
    else:
        y = clean[asset1]
        x = clean[asset2]

    spread = y - float(alpha) - float(beta) * x
    spread.name = f"spread_{asset1}_vs_{asset2}"
    return spread


def rolling_zscore(
    series: pd.Series,
    window: int = 126,
    min_periods: int | None = None,
) -> pd.Series:
    """基于滚动均值和滚动标准差计算 z-score。"""
    s = pd.Series(series).replace([np.inf, -np.inf], np.nan)
    if min_periods is None:
        min_periods = max(20, int(window) // 2)

    mean = s.rolling(window=window, min_periods=min_periods).mean()
    std = s.rolling(window=window, min_periods=min_periods).std()
    z = (s - mean) / std
    return z.replace([np.inf, -np.inf], np.nan)


def _canonical_pair_id(asset1: str, asset2: str) -> str:
    """生成顺序无关的 pair 标识，便于去重。"""
    a, b = sorted([str(asset1), str(asset2)])
    return f"{a}||{b}"


def _date_or_nan(x):
    """将日期输入转换为 `pd.Timestamp`，空值返回 `pd.NaT`。"""
    if x is None or pd.isna(x):
        return pd.NaT
    return pd.Timestamp(x)


# ============================================================
# 3. Pair-level cointegration tests
# ============================================================

def estimate_rolling_beta_stability(
    y: pd.Series,
    x: pd.Series,
    window: int = 252,
    min_periods: int | None = None,
) -> dict:
    """
    Fast rolling-beta stability diagnostic using rolling covariance / variance.

    For log-price regression, beta is elasticity. A highly unstable beta often
    signals regime shift, data-quality issues, or a fragile pair.
    """
    if min_periods is None:
        min_periods = max(60, int(window) // 2)

    y = pd.Series(y).astype(float)
    x = pd.Series(x).astype(float)
    cov = y.rolling(window=window, min_periods=min_periods).cov(x)
    var = x.rolling(window=window, min_periods=min_periods).var()
    rb = (cov / var).replace([np.inf, -np.inf], np.nan).dropna()

    if rb.empty:
        return {
            "Rolling_Beta_Median": np.nan,
            "Rolling_Beta_Std": np.nan,
            "Rolling_Beta_CV": np.nan,
            "Rolling_Beta_Min": np.nan,
            "Rolling_Beta_Max": np.nan,
            "Rolling_Beta_N": 0,
        }

    med = float(rb.median())
    std = float(rb.std(ddof=1)) if len(rb) > 1 else 0.0
    cv = std / abs(med) if abs(med) > 1e-12 else np.inf

    return {
        "Rolling_Beta_Median": med,
        "Rolling_Beta_Std": std,
        "Rolling_Beta_CV": float(cv),
        "Rolling_Beta_Min": float(rb.min()),
        "Rolling_Beta_Max": float(rb.max()),
        "Rolling_Beta_N": int(len(rb)),
    }


def test_pair_cointegration_v3(
    pair: tuple[str, str],
    df_prices: pd.DataFrame,
    p_value_threshold: float = 0.02,
    min_obs: int = 504,
    min_half_life: float = 2.0,
    max_half_life: float = 90.0,
    use_log: bool = True,
    min_abs_beta: float = 0.05,
    max_abs_beta: float = 20.0,
    min_spread_std: float = 1e-6,
    beta_stability_window: int = 252,
    max_beta_cv: float | None = 2.0,
) -> dict | None:
    """
    One-direction Engle-Granger test for an ETF pair.

    The direction matters:
        Asset_1 = alpha + beta * Asset_2 + residual

    If `find_pairs_pipeline(eg_bidirectional=True)` is used, both directions
    are tested and multiple-testing correction is applied across directions.
    """
    asset1, asset2 = pair

    if asset1 not in df_prices.columns or asset2 not in df_prices.columns:
        return None

    pair_df = df_prices[[asset1, asset2]].replace([np.inf, -np.inf], np.nan).dropna()
    pair_df = pair_df[(pair_df[asset1] > 0) & (pair_df[asset2] > 0)]

    if len(pair_df) < int(min_obs):
        return None

    if use_log:
        y = np.log(pair_df[asset1])
        x = np.log(pair_df[asset2])
    else:
        y = pair_df[asset1]
        x = pair_df[asset2]

    try:
        coint_stat, p_value, crit_values = coint(y, x, trend="c", autolag="aic")
    except Exception:
        return None

    if not np.isfinite(p_value) or float(p_value) > float(p_value_threshold):
        return None

    try:
        model = sm.OLS(y, sm.add_constant(x)).fit()
        alpha = float(model.params.iloc[0])
        beta = float(model.params.iloc[1])
        residuals = model.resid
    except Exception:
        return None

    if not np.isfinite(beta) or abs(beta) < float(min_abs_beta) or abs(beta) > float(max_abs_beta):
        return None

    spread_std = float(residuals.std(ddof=1))
    if not np.isfinite(spread_std) or spread_std < float(min_spread_std):
        return None

    half_life = calculate_half_life(residuals, min_obs=60)
    if not (float(min_half_life) <= half_life <= float(max_half_life)):
        return None

    beta_diag = estimate_rolling_beta_stability(
        y=y,
        x=x,
        window=beta_stability_window,
    )

    beta_cv = beta_diag["Rolling_Beta_CV"]
    if max_beta_cv is not None and np.isfinite(beta_cv):
        if beta_cv > float(max_beta_cv):
            return None

    ret = pair_df[[asset1, asset2]].pct_change().dropna()
    return_corr = ret.corr().iloc[0, 1] if len(ret) > 2 else np.nan

    spread_mean = float(residuals.mean())
    last_z = float((residuals.iloc[-1] - spread_mean) / spread_std) if spread_std > 0 else np.nan

    crit_1 = float(crit_values[0]) if crit_values is not None and len(crit_values) > 0 else np.nan
    crit_5 = float(crit_values[1]) if crit_values is not None and len(crit_values) > 1 else np.nan
    crit_10 = float(crit_values[2]) if crit_values is not None and len(crit_values) > 2 else np.nan

    return {
        "Pair_ID": _canonical_pair_id(asset1, asset2),
        "Asset_1": asset1,
        "Asset_2": asset2,
        "EG_Direction": f"{asset1} ~ {asset2}",
        "P_Value": float(p_value),
        "Coint_Stat": float(coint_stat),
        "Coint_Crit_1pct": crit_1,
        "Coint_Crit_5pct": crit_5,
        "Coint_Crit_10pct": crit_10,
        "Alpha": alpha,
        "Hedge_Ratio": beta,
        "Half_Life_Days": float(half_life),
        "Valid_Data_Points": int(len(pair_df)),
        "Return_Corr": float(return_corr),
        "Spread_Mean": spread_mean,
        "Spread_Std": spread_std,
        "Last_Z": last_z,
        "Start_Date": pair_df.index.min(),
        "End_Date": pair_df.index.max(),
        "Use_Log": bool(use_log),
        "Min_Abs_Beta_Filter": float(min_abs_beta),
        "Max_Abs_Beta_Filter": float(max_abs_beta),
        "Min_Spread_Std_Filter": float(min_spread_std),
        "Beta_Stability_Window": int(beta_stability_window),
        "Max_Beta_CV_Filter": np.nan if max_beta_cv is None else float(max_beta_cv),
        **beta_diag,
    }


def _make_directional_pairs(
    candidate_pairs: list[tuple[str, str]],
    eg_bidirectional: bool = True,
) -> list[tuple[str, str]]:
    """根据是否双向测试生成 Engle-Granger 方向性 pair 列表。"""
    if not eg_bidirectional:
        return list(candidate_pairs)

    out: list[tuple[str, str]] = []
    for a, b in candidate_pairs:
        out.append((a, b))
        out.append((b, a))
    return out


# ============================================================
# 4. Pipeline: date window -> clustering -> correlation -> EG
# ============================================================

def find_pairs_pipeline(
    df_prices: pd.DataFrame,
    n_clusters: int = 15,
    min_corr: float = 0.85,
    p_value_thresh: float = 0.02,
    q_value_thresh: float = 0.05,
    n_jobs: int = -1,
    lookback_days: int = 500,
    feature_ffill_limit: int = 2,
    min_feature_coverage: float = 0.95,
    min_return_coverage: float = 0.80,
    min_obs_coint: int = 504,
    min_half_life: float = 2.0,
    max_half_life: float = 90.0,
    use_log: bool = True,
    selection_start: str | pd.Timestamp | None = None,
    selection_end: str | pd.Timestamp | None = None,
    eg_bidirectional: bool = True,
    deduplicate_eg_directions: bool = True,
    min_abs_beta: float = 0.05,
    max_abs_beta: float = 20.0,
    min_spread_std: float = 1e-6,
    beta_stability_window: int = 252,
    max_beta_cv: float | None = 2.0,
    random_state: int = 42,
    verbose: bool = True,
    show_progress_bar: bool = True,
) -> pd.DataFrame:
    """
    Robust ETF pair-discovery pipeline.

    Key anti-leakage change
    -----------------------
    `selection_start` and `selection_end` explicitly limit the data used for:
    - clustering;
    - correlation pre-filter;
    - Engle-Granger test;
    - alpha/beta/half-life/ranking diagnostics.

    To run an out-of-sample backtest later, set `selection_end` before the
    backtest report period starts, and pass only the resulting `df_results` to
    `etf_backtest.py`.

    EG symmetry change
    ------------------
    If `eg_bidirectional=True`, both A~B and B~A are tested. FDR correction is
    applied across all valid directional tests. If `deduplicate_eg_directions`
    is True, only the best surviving direction per unordered pair is kept.
    """
    if not isinstance(df_prices, pd.DataFrame):
        raise TypeError("df_prices must be a pandas DataFrame.")
    if df_prices.shape[1] < 2:
        raise ValueError("Need at least two assets in df_prices.")

    t0 = time.time()

    df_prices_all = df_prices.sort_index().replace([np.inf, -np.inf], np.nan)
    df_select = slice_price_window(
        df_prices_all,
        start=selection_start,
        end=selection_end,
        drop_all_na_rows=True,
    )

    if df_select.empty:
        raise ValueError("No price data after applying selection_start/selection_end.")

    selection_start_actual = df_select.index.min()
    selection_end_actual = df_select.index.max()

    log_progress(
        f"Selection window: {selection_start_actual.date()} -> {selection_end_actual.date()} "
        f"({len(df_select)} rows)",
        verbose,
    )
    log_progress(f"Original input assets: {df_prices_all.shape[1]}", verbose)

    # ----------------------------
    # Feature stage only: limited ffill
    # ----------------------------
    df_feature = df_select.ffill(limit=feature_ffill_limit)
    df_recent = df_feature.tail(int(lookback_days))

    coverage = df_recent.notna().mean()
    valid_assets = coverage[coverage >= float(min_feature_coverage)].index.tolist()
    df_recent = df_recent[valid_assets]

    df_clean_prices = df_recent.dropna(axis=0, how="any")

    log_progress(f"Assets used for clustering: {df_clean_prices.shape[1]}", verbose)
    log_progress(f"Rows used for clustering: {df_clean_prices.shape[0]}", verbose)

    if df_clean_prices.shape[1] < 2:
        raise ValueError("Too few valid assets after feature-stage cleaning.")
    if df_clean_prices.shape[0] < 60:
        raise ValueError("Too few valid rows after feature-stage cleaning.")

    # ----------------------------
    # Returns for clustering and correlation filter
    # ----------------------------
    # Important: do NOT use plain `.dropna()` here. With thousands of ETFs,
    # requiring every asset to have a valid return on every date can easily
    # remove all rows before PCA. Instead, filter assets by return coverage and
    # fill the remaining standardized-return gaps with 0, which means "asset's
    # average return" after standardization. This is used only for clustering;
    # the final cointegration tests still use pairwise raw prices.
    if use_log:
        prices_for_returns = df_clean_prices.where(df_clean_prices > 0)
        df_returns = np.log(prices_for_returns).diff()
    else:
        df_returns = df_clean_prices.pct_change(fill_method=None)

    df_returns = df_returns.replace([np.inf, -np.inf], np.nan)
    df_returns = df_returns.dropna(axis=0, how="all")

    if df_returns.shape[0] < 20:
        raise ValueError(
            "Too few valid return rows after return computation. "
            "Try a longer selection window or inspect non-positive prices."
        )

    return_coverage = df_returns.notna().mean()
    valid_return_assets = return_coverage[
        return_coverage >= float(min_return_coverage)
    ].index.tolist()

    df_returns = df_returns[valid_return_assets]

    log_progress(
        f"Assets used after return coverage filter: {df_returns.shape[1]} "
        f"(min_return_coverage={float(min_return_coverage):.2f})",
        verbose,
    )
    log_progress(f"Rows available for return features: {df_returns.shape[0]}", verbose)

    if df_returns.shape[1] < 2:
        raise ValueError(
            "Too few valid assets after return coverage filtering. "
            "Try lowering min_return_coverage, e.g. 0.70, or inspect missing/zero prices."
        )

    ret_std = df_returns.std(ddof=0)
    valid_std_assets = ret_std[np.isfinite(ret_std) & (ret_std > 0)].index.tolist()
    df_returns = df_returns[valid_std_assets]

    if df_returns.shape[1] < 2:
        raise ValueError(
            "Too few valid assets after removing zero-volatility return series."
        )

    df_returns_z = df_returns.sub(df_returns.mean()).div(df_returns.std(ddof=0))
    df_returns_z = df_returns_z.replace([np.inf, -np.inf], np.nan)

    # Fill remaining sparse gaps with 0 after standardization.
    # This avoids destroying the whole time dimension in wide universes.
    df_returns_z = df_returns_z.fillna(0.0)

    if df_returns_z.shape[0] < 20:
        raise ValueError("Too few return feature rows for PCA.")
    if df_returns_z.shape[1] < 2:
        raise ValueError("Too few valid assets after return standardization.")

    feature_assets = df_returns_z.columns.tolist()
    X = df_returns_z.T.values

    if X.shape[1] < 1:
        raise ValueError(
            "No time features left for PCA. Try a longer selection window, "
            "lower min_return_coverage, or inspect zero/non-positive prices."
        )

    # ----------------------------
    # PCA + KMeans
    # ----------------------------
    log_progress("Running PCA feature extraction...", verbose)
    pca = PCA(n_components=0.90)
    pca_features = pca.fit_transform(X)
    log_progress(f"PCA components retained: {pca.n_components_}", verbose)

    max_reasonable_clusters = max(2, len(feature_assets) // 2)
    actual_clusters = min(int(n_clusters), max_reasonable_clusters, len(feature_assets))
    actual_clusters = max(2, actual_clusters)

    log_progress(f"Running KMeans with {actual_clusters} clusters...", verbose)
    kmeans = KMeans(n_clusters=actual_clusters, random_state=random_state, n_init="auto")
    labels = kmeans.fit_predict(pca_features)
    clusters = pd.Series(labels, index=feature_assets, name="Cluster")

    # ----------------------------
    # Correlation filter within clusters
    # ----------------------------
    log_progress("Generating within-cluster candidate pairs...", verbose)
    corr_matrix = df_returns[feature_assets].corr()
    candidate_pairs: list[tuple[str, str]] = []

    for cluster_id in sorted(clusters.unique()):
        cluster_assets = clusters[clusters == cluster_id].index.tolist()
        if len(cluster_assets) < 2:
            continue

        for asset1, asset2 in combinations(cluster_assets, 2):
            corr = corr_matrix.loc[asset1, asset2]
            if np.isfinite(corr) and abs(corr) >= float(min_corr):
                candidate_pairs.append((asset1, asset2))

    total_possible = len(feature_assets) * (len(feature_assets) - 1) // 2
    log_progress(
        f"Candidate unordered pairs after clustering + correlation filter: "
        f"{len(candidate_pairs)} / {total_possible}",
        verbose,
    )

    if len(candidate_pairs) == 0:
        return pd.DataFrame()

    directional_pairs = _make_directional_pairs(candidate_pairs, eg_bidirectional=eg_bidirectional)
    log_progress(
        f"Running Engle-Granger tests on {len(directional_pairs)} directional pairs...",
        verbose,
    )

    progress_bar = None
    if show_progress_bar and tqdm is not None:
        progress_bar = tqdm(
            total=len(directional_pairs),
            desc="Cointegration tests",
            unit="test",
            leave=True,
        )
    elif show_progress_bar and tqdm is None and verbose:
        log_progress("tqdm is not installed; falling back to text-only progress messages.", verbose)

    with tqdm_joblib(progress_bar):
        results = Parallel(n_jobs=n_jobs)(
            delayed(test_pair_cointegration_v3)(
                pair=pair,
                df_prices=df_select,
                p_value_threshold=p_value_thresh,
                min_obs=min_obs_coint,
                min_half_life=min_half_life,
                max_half_life=max_half_life,
                use_log=use_log,
                min_abs_beta=min_abs_beta,
                max_abs_beta=max_abs_beta,
                min_spread_std=min_spread_std,
                beta_stability_window=beta_stability_window,
                max_beta_cv=max_beta_cv,
            )
            for pair in directional_pairs
        )

    valid_results = [r for r in results if r is not None]
    df_results = pd.DataFrame(valid_results)

    if df_results.empty:
        log_progress("No valid pairs found after EG, half-life, beta, and spread filters.", verbose)
        return df_results

    # ----------------------------
    # Multiple-testing correction across directional tests
    # ----------------------------
    df_results["Q_Value"] = multipletests(df_results["P_Value"], method="fdr_bh")[1]
    df_results = df_results[df_results["Q_Value"] <= float(q_value_thresh)].copy()

    if df_results.empty:
        log_progress("No valid pairs left after FDR correction.", verbose)
        return df_results

    # Cluster info and selection-window metadata.
    df_results["Cluster_1"] = df_results["Asset_1"].map(clusters)
    df_results["Cluster_2"] = df_results["Asset_2"].map(clusters)
    df_results["Selection_Start"] = selection_start_actual
    df_results["Selection_End"] = selection_end_actual
    df_results["Selection_Rows"] = int(len(df_select))
    df_results["Feature_Lookback_Days"] = int(lookback_days)
    df_results["EG_Bidirectional"] = bool(eg_bidirectional)

    # Lower score is better. This is a ranking helper, not a trading signal.
    score = (
        df_results["Q_Value"].rank(pct=True)
        + df_results["Half_Life_Days"].rank(pct=True)
        - df_results["Return_Corr"].rank(pct=True)
    )

    if "Rolling_Beta_CV" in df_results.columns:
        beta_cv_rank = df_results["Rolling_Beta_CV"].replace([np.inf, -np.inf], np.nan)
        if beta_cv_rank.notna().any():
            score = score + beta_cv_rank.rank(pct=True)

    df_results["Rank_Score"] = score

    df_results = df_results.sort_values(["Rank_Score", "Q_Value", "P_Value"]).copy()

    if deduplicate_eg_directions:
        before = len(df_results)
        df_results = (
            df_results
            .sort_values(["Pair_ID", "Rank_Score", "Q_Value", "P_Value"])
            .groupby("Pair_ID", as_index=False, sort=False)
            .head(1)
            .sort_values(["Rank_Score", "Q_Value", "P_Value"])
            .reset_index(drop=True)
        )
        log_progress(f"Deduplicated EG directions: {before} -> {len(df_results)}", verbose)
    else:
        df_results = df_results.reset_index(drop=True)

    elapsed = time.time() - t0
    log_progress(f"Final selected pairs: {len(df_results)}", verbose)
    log_progress(f"Pipeline finished in {elapsed:.1f} seconds", verbose)
    return df_results


# ============================================================
# 5. Plotting
# ============================================================

def plot_pair_from_result(
    result_row: pd.Series,
    df_prices: pd.DataFrame,
    z_window: int = 126,
    use_log: bool | None = None,
    plot_start: str | pd.Timestamp | None = None,
    plot_end: str | pd.Timestamp | None = None,
) -> None:
    """Plot normalized prices and spread z-score for one selected pair."""
    asset1 = result_row["Asset_1"]
    asset2 = result_row["Asset_2"]
    alpha = float(result_row["Alpha"])
    beta = float(result_row["Hedge_Ratio"])

    if use_log is None:
        use_log = bool(result_row.get("Use_Log", True))

    prices_for_plot = slice_price_window(df_prices, start=plot_start, end=plot_end)
    pair_df = prices_for_plot[[asset1, asset2]].replace([np.inf, -np.inf], np.nan).dropna()
    pair_df = pair_df[(pair_df[asset1] > 0) & (pair_df[asset2] > 0)]

    if pair_df.empty:
        print(f"No aligned data for {asset1} vs {asset2}")
        return

    spread = compute_spread_from_result(
        pair_df=pair_df,
        asset1=asset1,
        asset2=asset2,
        alpha=alpha,
        beta=beta,
        use_log=use_log,
    )
    z = rolling_zscore(spread, window=z_window)

    norm1 = pair_df[asset1] / pair_df[asset1].iloc[0]
    norm2 = pair_df[asset2] / pair_df[asset2].iloc[0]

    title = (
        f"{asset1} vs {asset2} | {result_row.get('EG_Direction', '')} | "
        f"p={result_row['P_Value']:.2e}, q={result_row.get('Q_Value', np.nan):.2e}, "
        f"half-life={result_row['Half_Life_Days']:.1f}d"
    )

    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    axes[0].plot(norm1.index, norm1, label=f"{asset1} normalized")
    axes[0].plot(norm2.index, norm2, label=f"{asset2} normalized")
    axes[0].set_title("Normalized price comparison")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, linestyle=":", alpha=0.6)

    axes[1].plot(spread.index, spread, label="Cointegration residual spread")
    axes[1].axhline(spread.mean(), linestyle="-", label="Mean")
    axes[1].axhline(spread.mean() + 2 * spread.std(), linestyle=":", label="+2 std")
    axes[1].axhline(spread.mean() - 2 * spread.std(), linestyle=":", label="-2 std")
    axes[1].set_title("Residual spread, consistent with selected regression direction")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, linestyle=":", alpha=0.6)

    axes[2].plot(z.index, z, label=f"Rolling z-score, window={z_window}")
    for level in [2, 1, 0, -1, -2]:
        axes[2].axhline(level, linestyle=":" if level != 0 else "-", label=str(level))
    axes[2].set_title("Rolling z-score")
    axes[2].legend(loc="upper left")
    axes[2].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.show()


# def plot_top_pairs(
#     df_results: pd.DataFrame,
#     df_prices: pd.DataFrame,
#     num_pairs: int = 5,
#     z_window: int = 126,
#     use_log: bool | None = None,
#     plot_start: str | pd.Timestamp | None = None,
#     plot_end: str | pd.Timestamp | None = None,
# ) -> None:
#     if df_results is None or df_results.empty:
#         print("No valid pairs to plot.")
#         return

#     n = min(int(num_pairs), len(df_results))
#     for i in range(n):
#         plot_pair_from_result(
#             df_results.iloc[i],
#             df_prices,
#             z_window=z_window,
#             use_log=use_log,
#             plot_start=plot_start,
#             plot_end=plot_end,
#         )


def plot_top_pairs(
    df_results: pd.DataFrame,
    df_prices: pd.DataFrame,
    num_pairs: int = 5,
    z_window: int = 126,
    use_log: bool | None = None,
    plot_start: str | pd.Timestamp | None = None,
    plot_end: str | pd.Timestamp | None = None,
    ncols: int = 2,
    figsize_per_subplot: tuple[float, float] = (7.0, 3.2),
    normalize: bool = True,
) -> None:
    """
    Plot top pairs in a grid layout.

    Each subplot shows the two price series for one pair.
    By default prices are normalized to 1 at the first available date.

    Parameters
    ----------
    df_results:
        Pair result DataFrame. Must contain Asset_1 and Asset_2.
    df_prices:
        Wide price matrix.
    num_pairs:
        Number of top pairs to plot.
    plot_start, plot_end:
        Optional date range.
    ncols:
        Number of subplot columns. Default = 2.
    normalize:
        If True, plot prices normalized by first value.
    """
    import math
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    if df_results is None or df_results.empty:
        print("No valid pairs to plot.")
        return

    n = min(int(num_pairs), len(df_results))
    ncols = int(ncols)
    nrows = math.ceil(n / ncols)

    fig_width = figsize_per_subplot[0] * ncols
    fig_height = figsize_per_subplot[1] * nrows

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(fig_width, fig_height),
        sharex=False,
        sharey=False,
    )

    axes = np.array(axes).reshape(-1)

    prices = df_prices.copy()
    prices = prices.replace([np.inf, -np.inf], np.nan)

    if not isinstance(prices.index, pd.DatetimeIndex):
        prices.index = pd.to_datetime(prices.index)

    prices = prices.sort_index()

    if plot_start is not None:
        prices = prices.loc[prices.index >= pd.Timestamp(plot_start)]

    if plot_end is not None:
        prices = prices.loc[prices.index <= pd.Timestamp(plot_end)]

    for i in range(n):
        ax = axes[i]
        row = df_results.iloc[i]

        asset1 = row["Asset_1"]
        asset2 = row["Asset_2"]

        if asset1 not in prices.columns or asset2 not in prices.columns:
            ax.text(
                0.5,
                0.5,
                f"Missing price data:\n{asset1}\n{asset2}",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
            continue

        pair_px = prices[[asset1, asset2]].dropna()
        pair_px = pair_px[(pair_px[asset1] > 0) & (pair_px[asset2] > 0)]

        if pair_px.empty:
            ax.text(
                0.5,
                0.5,
                f"No aligned data:\n{asset1}\n{asset2}",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
            continue

        if normalize:
            plot_px = pair_px / pair_px.iloc[0]
            ylabel = "Normalized price"
        else:
            plot_px = pair_px
            ylabel = "Price"

        ax.plot(plot_px.index, plot_px[asset1], label=asset1)
        ax.plot(plot_px.index, plot_px[asset2], label=asset2)

        title_parts = [f"#{i + 1}: {asset1} vs {asset2}"]

        if "BT_Total_Net_PnL" in row.index:
            title_parts.append(f"BT net={row['BT_Total_Net_PnL']:.0f}")
        elif "Total_Net_PnL" in row.index:
            title_parts.append(f"net={row['Total_Net_PnL']:.0f}")

        if "Half_Life_Days" in row.index and pd.notna(row["Half_Life_Days"]):
            title_parts.append(f"HL={row['Half_Life_Days']:.1f}d")

        if "Q_Value" in row.index and pd.notna(row["Q_Value"]):
            title_parts.append(f"q={row['Q_Value']:.2e}")

        ax.set_title(" | ".join(title_parts), fontsize=9)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8, loc="best")

    # Hide unused axes
    for j in range(n, len(axes)):
        axes[j].set_axis_off()

    fig.suptitle(
        f"Top {n} selected ETF pairs",
        fontsize=14,
        fontweight="bold",
        y=1.002,
    )

    plt.tight_layout()
    plt.show()

# ============================================================
# 6. Optional simple signal construction and cost-aware pair test
# ============================================================

def make_pair_signal(
    result_row: pd.Series,
    df_prices: pd.DataFrame,
    z_window: int = 126,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    use_log: bool | None = None,
) -> pd.DataFrame:
    """
    Create a simple spread-position signal from one pair.

    Position convention:
    +1 = long spread  = long Asset_1, short beta * Asset_2
    -1 = short spread = short Asset_1, long beta * Asset_2
     0 = flat

    This function itself does not shift the signal. For realistic execution in
    a backtest, use `signal_lag_bars=1` in `backtest_pair_signal_with_costs()`
    or add a similar lag in `etf_backtest.py`.
    """
    asset1 = result_row["Asset_1"]
    asset2 = result_row["Asset_2"]
    alpha = float(result_row["Alpha"])
    beta = float(result_row["Hedge_Ratio"])

    if use_log is None:
        use_log = bool(result_row.get("Use_Log", True))

    pair_df = df_prices[[asset1, asset2]].replace([np.inf, -np.inf], np.nan).dropna()
    pair_df = pair_df[(pair_df[asset1] > 0) & (pair_df[asset2] > 0)]

    spread = compute_spread_from_result(pair_df, asset1, asset2, alpha, beta, use_log=use_log)
    z = rolling_zscore(spread, window=z_window)

    position = pd.Series(index=z.index, data=0.0)
    current = 0.0

    for t in z.index:
        zt = z.loc[t]
        if not np.isfinite(zt):
            position.loc[t] = current
            continue

        if current == 0.0:
            if zt <= -float(entry_z):
                current = 1.0
            elif zt >= float(entry_z):
                current = -1.0
        elif current == 1.0:
            if zt >= -float(exit_z):
                current = 0.0
        elif current == -1.0:
            if zt <= float(exit_z):
                current = 0.0

        position.loc[t] = current

    return pd.DataFrame({
        asset1: pair_df[asset1],
        asset2: pair_df[asset2],
        "spread": spread,
        "zscore": z,
        "spread_position": position,
    })


def ibkr_europe_stock_etf_commission(
    trade_value: float,
    currency: str = "EUR",
    pricing_mode: str = "fixed",
    commission_rate: float = 0.0005,
    external_fees_bps: float = 0.0,
) -> float:
    """Approximate one-way IBKR commission for European stocks/ETFs."""
    v = abs(float(trade_value))
    if v <= 0 or not np.isfinite(v):
        return 0.0

    ccy = currency.upper()
    mode = pricing_mode.lower()

    fixed_min = {"EUR": 3.00, "GBP": 3.00, "USD": 4.00}.get(ccy, 3.00)
    tiered_min = {"EUR": 1.25, "GBP": 1.00, "USD": 1.70}.get(ccy, 1.25)

    if mode == "fixed":
        commission = max(fixed_min, commission_rate * v)
    elif mode == "tiered":
        commission = max(tiered_min, commission_rate * v)
        commission += v * float(external_fees_bps) / 10_000.0
    else:
        raise ValueError("pricing_mode must be 'fixed' or 'tiered'.")

    return float(commission)


def one_way_trade_cost(
    trade_value: float,
    currency: str = "EUR",
    pricing_mode: str = "fixed",
    half_spread_bps: float = 2.5,
    slippage_bps: float = 0.0,
    commission_rate: float = 0.0005,
    external_fees_bps: float = 0.0,
) -> dict:
    """估算单边交易成本，包括佣金、价差和滑点。"""
    v = abs(float(trade_value))
    commission = ibkr_europe_stock_etf_commission(
        trade_value=v,
        currency=currency,
        pricing_mode=pricing_mode,
        commission_rate=commission_rate,
        external_fees_bps=external_fees_bps,
    )
    spread_cost = v * float(half_spread_bps) / 10_000.0
    slippage_cost = v * float(slippage_bps) / 10_000.0

    return {
        "commission": float(commission),
        "spread_cost": float(spread_cost),
        "slippage_cost": float(slippage_cost),
        "total_cost": float(commission + spread_cost + slippage_cost),
    }


def pair_position_notional_from_signal(
    signal: pd.Series,
    beta: float,
    gross_exposure: float = 10_000.0,
) -> pd.DataFrame:
    """把 spread 方向信号和 beta 转换成两腿目标 notional。"""
    beta_abs = abs(float(beta))
    denom = 1.0 + beta_abs if beta_abs > 0 else 1.0

    w1 = 1.0 / denom
    w2 = -float(beta) / denom

    target_1 = signal.astype(float) * float(gross_exposure) * w1
    target_2 = signal.astype(float) * float(gross_exposure) * w2

    return pd.DataFrame({
        "target_notional_1": target_1,
        "target_notional_2": target_2,
    })


def backtest_pair_signal_with_costs(
    result_row: pd.Series,
    df_prices: pd.DataFrame,
    gross_exposure: float = 10_000.0,
    z_window: int = 126,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    use_log: bool | None = None,
    signal_lag_bars: int = 1,
    currency: str = "EUR",
    pricing_mode: str = "fixed",
    half_spread_bps: float = 2.5,
    slippage_bps: float = 0.0,
    commission_rate: float = 0.0005,
    external_fees_bps: float = 0.0,
    short_borrow_fee_annual_bps: float = 0.0,
    margin_financing_annual_bps: float = 0.0,
    trading_days_per_year: int = 252,
) -> pd.DataFrame:
    """
    Simple cost-aware close-to-close pair backtest.

    By default `signal_lag_bars=1`: today's close-based signal is not assumed
    to trade at the same close. This makes the simple diagnostic backtest less
    optimistic. Set `signal_lag_bars=0` only for quick in-sample diagnostics.
    """
    asset1 = result_row["Asset_1"]
    asset2 = result_row["Asset_2"]
    beta = float(result_row["Hedge_Ratio"])

    signal_df = make_pair_signal(
        result_row=result_row,
        df_prices=df_prices,
        z_window=z_window,
        entry_z=entry_z,
        exit_z=exit_z,
        use_log=use_log,
    )

    pair_prices = signal_df[[asset1, asset2]].copy()
    returns = pair_prices.pct_change().fillna(0.0)

    executable_signal = signal_df["spread_position"].shift(int(signal_lag_bars)).fillna(0.0)

    targets = pair_position_notional_from_signal(
        signal=executable_signal,
        beta=beta,
        gross_exposure=gross_exposure,
    )
    targets.index = signal_df.index
    prev_targets = targets.shift(1).fillna(0.0)

    gross_pnl_1 = prev_targets["target_notional_1"] * returns[asset1]
    gross_pnl_2 = prev_targets["target_notional_2"] * returns[asset2]
    gross_pnl = gross_pnl_1 + gross_pnl_2

    delta_1 = targets["target_notional_1"] - prev_targets["target_notional_1"]
    delta_2 = targets["target_notional_2"] - prev_targets["target_notional_2"]
    turnover_1 = delta_1.abs()
    turnover_2 = delta_2.abs()
    total_turnover = turnover_1 + turnover_2

    commission_cost = pd.Series(0.0, index=signal_df.index)
    spread_cost = pd.Series(0.0, index=signal_df.index)
    slippage_cost = pd.Series(0.0, index=signal_df.index)

    for dt in signal_df.index:
        c1 = one_way_trade_cost(
            turnover_1.loc[dt],
            currency=currency,
            pricing_mode=pricing_mode,
            half_spread_bps=half_spread_bps,
            slippage_bps=slippage_bps,
            commission_rate=commission_rate,
            external_fees_bps=external_fees_bps,
        )
        c2 = one_way_trade_cost(
            turnover_2.loc[dt],
            currency=currency,
            pricing_mode=pricing_mode,
            half_spread_bps=half_spread_bps,
            slippage_bps=slippage_bps,
            commission_rate=commission_rate,
            external_fees_bps=external_fees_bps,
        )
        commission_cost.loc[dt] = c1["commission"] + c2["commission"]
        spread_cost.loc[dt] = c1["spread_cost"] + c2["spread_cost"]
        slippage_cost.loc[dt] = c1["slippage_cost"] + c2["slippage_cost"]

    short_notional = (-prev_targets).clip(lower=0).sum(axis=1)
    borrow_cost = short_notional * float(short_borrow_fee_annual_bps) / 10_000.0 / float(trading_days_per_year)

    long_notional = prev_targets.clip(lower=0).sum(axis=1)
    net_debit = (long_notional - short_notional).clip(lower=0)
    financing_cost = net_debit * float(margin_financing_annual_bps) / 10_000.0 / float(trading_days_per_year)

    total_cost = commission_cost + spread_cost + slippage_cost + borrow_cost + financing_cost
    net_pnl = gross_pnl - total_cost

    out = signal_df.copy()
    out["executable_spread_position"] = executable_signal
    out["signal_lag_bars"] = int(signal_lag_bars)
    out["target_notional_1"] = targets["target_notional_1"]
    out["target_notional_2"] = targets["target_notional_2"]
    out["gross_pnl_1"] = gross_pnl_1
    out["gross_pnl_2"] = gross_pnl_2
    out["gross_pnl"] = gross_pnl
    out["turnover_1"] = turnover_1
    out["turnover_2"] = turnover_2
    out["total_turnover"] = total_turnover
    out["commission_cost"] = commission_cost
    out["spread_cost"] = spread_cost
    out["slippage_cost"] = slippage_cost
    out["borrow_cost"] = borrow_cost
    out["financing_cost"] = financing_cost
    out["total_cost"] = total_cost
    out["net_pnl"] = net_pnl
    out["cum_gross_pnl"] = gross_pnl.cumsum()
    out["cum_net_pnl"] = net_pnl.cumsum()
    out["equity_net"] = float(gross_exposure) + out["cum_net_pnl"]
    out["net_return_on_gross"] = out["net_pnl"] / float(gross_exposure)

    return out


def summarize_cost_aware_backtest(
    bt: pd.DataFrame,
    trading_days_per_year: int = 252,
) -> pd.Series:
    """从单 pair 回测明细中汇总 PnL、成本、回撤和交易次数。"""
    if bt is None or bt.empty:
        return pd.Series(dtype=float)

    r = bt["net_return_on_gross"].replace([np.inf, -np.inf], np.nan).dropna()

    total_net_pnl = bt["net_pnl"].sum()
    total_gross_pnl = bt["gross_pnl"].sum()
    total_cost = bt["total_cost"].sum()
    total_turnover = bt["total_turnover"].sum()
    n_trading_days = len(bt)
    position_col = "executable_spread_position" if "executable_spread_position" in bt.columns else "spread_position"
    n_position_days = int((bt[position_col].abs() > 0).sum())
    n_trades = int((bt["total_turnover"] > 0).sum())

    ann_return = r.mean() * trading_days_per_year if len(r) else np.nan
    ann_vol = r.std(ddof=1) * np.sqrt(trading_days_per_year) if len(r) > 1 else np.nan
    sharpe = ann_return / ann_vol if ann_vol and ann_vol > 0 else np.nan

    equity = bt["equity_net"]
    drawdown = equity / equity.cummax() - 1.0

    return pd.Series({
        "Total_Gross_PnL": total_gross_pnl,
        "Total_Net_PnL": total_net_pnl,
        "Total_Cost": total_cost,
        "Commission_Cost": bt["commission_cost"].sum(),
        "Spread_Cost": bt["spread_cost"].sum(),
        "Slippage_Cost": bt["slippage_cost"].sum(),
        "Borrow_Cost": bt["borrow_cost"].sum(),
        "Financing_Cost": bt["financing_cost"].sum(),
        "Total_Turnover": total_turnover,
        "Cost_Per_Turnover_bps": 10_000.0 * total_cost / total_turnover if total_turnover > 0 else np.nan,
        "Trading_Days": n_trading_days,
        "Position_Days": n_position_days,
        "Trade_Days": n_trades,
        "Annualized_Return_on_Gross": ann_return,
        "Annualized_Vol_on_Gross": ann_vol,
        "Sharpe_on_Gross": sharpe,
        "Max_Drawdown": drawdown.min(),
    })


# ============================================================
# 7. Convenience runner and saving helpers
# ============================================================

def save_pair_results(
    df_results: pd.DataFrame,
    output_csv: str | Path = OUT_SELECTED_PAIRS_CSV,
) -> Path:
    """Save selected pairs to CSV with date columns serialized cleanly."""
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out = df_results.copy()

    for col in ["Start_Date", "End_Date", "Selection_Start", "Selection_End"]:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col]).dt.strftime("%Y-%m-%d")

    out.to_csv(output_csv, index=False)
    return output_csv


def run_pair_selection(
    h5_path: str | Path = OUT_H5,
    price_start: str | pd.Timestamp | None = None,
    price_end: str | pd.Timestamp | None = None,
    selection_start: str | pd.Timestamp | None = None,
    selection_end: str | pd.Timestamp | None = None,
    min_obs_ratio: float = 0.30,
    ffill_limit: int = 5,
    keep_missing: bool = True,
    save_csv: bool = True,
    output_csv: str | Path = OUT_SELECTED_PAIRS_CSV,
    **pipeline_kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load prices and run pair selection in one call.

    Parameters
    ----------
    price_start, price_end:
        Date window for loading the price matrix.
    selection_start, selection_end:
        Date window actually used for pair discovery. Use this as the training
        window if you will backtest out-of-sample afterwards.

    Returns
    -------
    results, prices
        `results` can be passed into `etf_backtest.py`; `prices` is the loaded
        price matrix, usually longer than the selection window.
    """
    prices = load_price_matrix(
        h5_path=h5_path,
        min_obs_ratio=min_obs_ratio,
        start=price_start,
        end=price_end,
        ffill_limit=ffill_limit,
        keep_missing=keep_missing,
    )

    results = find_pairs_pipeline(
        df_prices=prices,
        selection_start=selection_start,
        selection_end=selection_end,
        **pipeline_kwargs,
    )

    if save_csv and results is not None and not results.empty:
        path = save_pair_results(results, output_csv=output_csv)
        log_progress(f"Saved selected pairs to: {path}", verbose=pipeline_kwargs.get("verbose", True))

    return results, prices


# ============================================================
# 8. Example usage
# ============================================================

if __name__ == "__main__":
    # Example: select pairs only on the training window, then use the returned
    # `results` in etf_backtest.py for a later out-of-sample period.
    #
    # Adjust these dates to your research design.
    results, prices = run_pair_selection(
        price_start="2021-01-01",       # load enough history for later plotting/backtest
        price_end="2024-12-31",
        selection_start="2021-01-01",   # pair-selection training window
        selection_end="2024-12-31",
        min_obs_ratio=0.30,
        ffill_limit=5,
        keep_missing=True,
        save_csv=True,
        output_csv=OUT_SELECTED_PAIRS_CSV,
        n_clusters=15,
        min_corr=0.85,
        p_value_thresh=0.02,
        q_value_thresh=0.05,
        n_jobs=-1,
        lookback_days=500,
        feature_ffill_limit=2,
        min_feature_coverage=0.95,
        min_obs_coint=504,
        min_half_life=2.0,
        max_half_life=90.0,
        use_log=True,
        eg_bidirectional=True,
        deduplicate_eg_directions=True,
        min_abs_beta=0.05,
        max_abs_beta=20.0,
        min_spread_std=1e-6,
        beta_stability_window=252,
        max_beta_cv=2.0,
        random_state=42,
        verbose=True,
        show_progress_bar=True,
    )

    print(results.head(20))


def _base_ticker(asset: str) -> str:
    """
    Convert internal column name to base ticker.

    Example:
        WTI2L_EUR_599215804 -> WTI2L
        3ITL_EUR_137700252 -> 3ITL
    """
    return str(asset).split("_")[0].upper()


def filter_prices_before_find_pairs_pipeline(
    prices: pd.DataFrame,
    selection_start: str | pd.Timestamp | None = None,
    selection_end: str | pd.Timestamp | None = None,

    # Return-risk filters
    max_abs_daily_return_threshold: float = 0.08,
    annual_vol_threshold: float = 0.45,
    min_obs_for_risk_filter: int = 60,

    # Missing-data filters
    min_obs_ratio: float | None = None,

    # Optional product metadata, e.g. contracts_df
    metadata: pd.DataFrame | None = None,
    metadata_asset_col: str | None = None,

    # Manual overrides
    force_exclude_tickers: list[str] | None = None,
    force_include_tickers: list[str] | None = None,

    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Filter ETF/ETP price universe before find_pairs_pipeline().

    Main goal:
        Remove leveraged, inverse, commodity, oil/gas, ETC/ETN-like products
        before clustering / correlation / cointegration pair discovery.

    Important anti-leakage behavior:
        Risk statistics are computed only on selection_start -> selection_end.
        But the returned prices_filtered keeps the original full date range
        with bad columns removed.

    Returns
    -------
    prices_filtered:
        Same index as input prices, fewer columns.

    universe_report:
        Per-asset diagnostics explaining why assets were removed.
    """

    if prices is None or prices.empty:
        raise ValueError("prices is empty.")

    px_all = (
        prices
        .copy()
        .sort_index()
        .replace([np.inf, -np.inf], np.nan)
    )

    # ------------------------------------------------------------
    # 1. Use only selection window for diagnostics
    # ------------------------------------------------------------
    px_sel = px_all.copy()

    if selection_start is not None:
        px_sel = px_sel.loc[px_sel.index >= pd.Timestamp(selection_start)]

    if selection_end is not None:
        px_sel = px_sel.loc[px_sel.index <= pd.Timestamp(selection_end)]

    px_sel = px_sel.dropna(axis=0, how="all")

    if px_sel.empty:
        raise ValueError(
            "No price data inside selection_start / selection_end. "
            "Check your dates."
        )

    # ------------------------------------------------------------
    # 2. Pattern-based filters
    # ------------------------------------------------------------
    # These are intentionally conservative for a low-frequency ETF pair strategy.
    # You can loosen them later after inspecting removed assets.
    bad_ticker_regex = [
        # Explicit leveraged / inverse tickers seen in your results
        r"^3ITL$", r"^MIB3L$", r"^LEVMIB$",
        r"^3USL$", r"^3BAL$", r"^3BAS$",
        r"^LQQ$", r"^QQQ3$",

        # General leveraged suffixes / forms
        r"2L$", r"3L$", r"2S$", r"3S$",
        r"LEV", r"LEVER", r"SHORT", r"BEAR", r"INVERSE",

        # Oil / gas / commodity ETPs
        r"WTI", r"BRENT", r"BRNT", r"CRUD", r"OIL", r"LOIL",
        r"NGAS", r"NATGAS", r"NGXA", r"GAS",

        # Metals / broad commodities
        r"GOLD", r"SILV", r"COP", r"METL", r"PHYS",
    ]

    bad_name_keywords = [
        "leveraged",
        "daily leveraged",
        "2x",
        "3x",
        "short",
        "inverse",
        "bear",
        "ultrashort",
        "etn",
        "etc",
        "commodity",
        "commodities",
        "crude oil",
        "wti",
        "brent",
        "natural gas",
        "gas",
        "copper",
        "gold",
        "silver",
        "metal",
    ]

    force_exclude_tickers = set(
        str(x).upper() for x in (force_exclude_tickers or [])
    )

    force_include_tickers = set(
        str(x).upper() for x in (force_include_tickers or [])
    )

    report = pd.DataFrame(index=px_all.columns)
    report["Asset"] = report.index
    report["Base_Ticker"] = report["Asset"].map(_base_ticker)

    def _bad_by_ticker(asset: str) -> bool:
        t = _base_ticker(asset)

        if t in force_include_tickers:
            return False

        if t in force_exclude_tickers:
            return True

        return any(
            re.search(pat, t, flags=re.IGNORECASE)
            for pat in bad_ticker_regex
        )

    report["Bad_By_Ticker"] = report["Asset"].map(_bad_by_ticker)

    # ------------------------------------------------------------
    # 3. Optional metadata-name filter
    # ------------------------------------------------------------
    report["Bad_By_Metadata_Name"] = False
    report["Metadata_Text"] = ""

    if metadata is not None and not metadata.empty:
        md = metadata.copy()

        if metadata_asset_col is None:
            possible_asset_cols = [
                "Asset",
                "asset",
                "Column",
                "column",
                "Price_Column",
                "price_column",
                "LocalSymbol",
                "localSymbol",
                "symbol",
                "Symbol",
            ]

            for c in possible_asset_cols:
                if c in md.columns:
                    metadata_asset_col = c
                    break

        if metadata_asset_col is not None and metadata_asset_col in md.columns:
            text_cols = [
                c for c in md.columns
                if any(
                    key in c.lower()
                    for key in [
                        "name",
                        "description",
                        "longname",
                        "sec",
                        "category",
                        "type",
                        "symbol",
                        "localsymbol",
                    ]
                )
            ]

            if len(text_cols) > 0:
                md["_Base_Ticker"] = md[metadata_asset_col].map(_base_ticker)

                # md["_Metadata_Text"] = (
                #     md[text_cols]
                #     .astype(str)
                #     .agg(" ".join, axis=1)
                #     .str.lower()
                # )
                md["_Metadata_Text"] = (
                    md[text_cols]
                    .fillna("")
                    .apply(lambda col: col.map(lambda x: str(x)))
                    .apply(lambda row: " ".join(row.values), axis=1)
                    .str.lower()
                )

                # ticker_to_text = (
                #     md
                #     .groupby("_Base_Ticker")["_Metadata_Text"]
                #     .agg(" ".join)
                #     .to_dict()
                # )
                ticker_to_text = (
                    md
                    .groupby("_Base_Ticker")["_Metadata_Text"]
                    .apply(lambda s: " ".join(s.fillna("").map(str).values))
                    .to_dict()
                )
                report["Metadata_Text"] = report["Base_Ticker"].map(
                    ticker_to_text
                ).fillna("")

                report["Bad_By_Metadata_Name"] = report["Metadata_Text"].apply(
                    lambda s: any(k in s for k in bad_name_keywords)
                )

    # ------------------------------------------------------------
    # 4. Return-risk filter based only on selection window
    # ------------------------------------------------------------
    obs = px_sel.notna().sum()
    rets = px_sel.pct_change(fill_method=None)

    report["Obs_In_Selection_Window"] = report["Asset"].map(obs).fillna(0).astype(int)
    report["Selection_Start_Used"] = px_sel.index.min()
    report["Selection_End_Used"] = px_sel.index.max()

    report["Max_Abs_Daily_Return"] = report["Asset"].map(rets.abs().max())
    report["Annualized_Vol"] = report["Asset"].map(rets.std(ddof=1) * np.sqrt(252))

    report["Bad_By_Return_Risk"] = (
        (report["Obs_In_Selection_Window"] >= int(min_obs_for_risk_filter))
        & (
            (report["Max_Abs_Daily_Return"] >= float(max_abs_daily_return_threshold))
            | (report["Annualized_Vol"] >= float(annual_vol_threshold))
        )
    )

    # ------------------------------------------------------------
    # 5. Optional observation coverage filter
    # ------------------------------------------------------------
    report["Bad_By_Missing_Data"] = False

    if min_obs_ratio is not None:
        min_obs_required = int(np.ceil(len(px_sel) * float(min_obs_ratio)))
        report["Min_Obs_Required"] = min_obs_required
        report["Bad_By_Missing_Data"] = (
            report["Obs_In_Selection_Window"] < min_obs_required
        )
    else:
        report["Min_Obs_Required"] = np.nan

    # ------------------------------------------------------------
    # 6. Final decision
    # ------------------------------------------------------------
    report["Force_Included"] = report["Base_Ticker"].isin(force_include_tickers)

    report["Bad_Asset_Raw"] = (
        report["Bad_By_Ticker"]
        | report["Bad_By_Metadata_Name"]
        | report["Bad_By_Return_Risk"]
        | report["Bad_By_Missing_Data"]
    )

    # Force include overrides all automatic filters.
    report["Bad_Asset"] = report["Bad_Asset_Raw"] & (~report["Force_Included"])

    keep_assets = report.loc[~report["Bad_Asset"], "Asset"].tolist()
    prices_filtered = px_all[keep_assets].copy()

    # Human-readable reason
    def _reason(row):
        reasons = []

        if row["Bad_By_Ticker"]:
            reasons.append("ticker_pattern")

        if row["Bad_By_Metadata_Name"]:
            reasons.append("metadata_name")

        if row["Bad_By_Return_Risk"]:
            reasons.append("return_risk")

        if row["Bad_By_Missing_Data"]:
            reasons.append("missing_data")

        if row["Force_Included"]:
            reasons.append("force_included_override")

        return ",".join(reasons)

    report["Remove_Reason"] = report.apply(_reason, axis=1)

    report = report.reset_index(drop=True)

    if verbose:
        removed = report.loc[report["Bad_Asset"]].copy()

        print("========== Pre find_pairs_pipeline universe filter ==========")
        print(f"Selection window used : {px_sel.index.min().date()} -> {px_sel.index.max().date()}")
        print(f"Assets before         : {px_all.shape[1]}")
        print(f"Assets after          : {prices_filtered.shape[1]}")
        print(f"Assets removed        : {len(removed)}")

        print("\nRemoved reason counts:")
        reason_cols = [
            "Bad_By_Ticker",
            "Bad_By_Metadata_Name",
            "Bad_By_Return_Risk",
            "Bad_By_Missing_Data",
        ]

        for c in reason_cols:
            print(f"{c:25s}: {int(report[c].sum())}")

        if len(removed) > 0:
            show_cols = [
                "Asset",
                "Base_Ticker",
                "Remove_Reason",
                "Obs_In_Selection_Window",
                "Max_Abs_Daily_Return",
                "Annualized_Vol",
            ]

            print("\nRemoved examples:")
            print(
                removed[show_cols]
                .sort_values(
                    ["Remove_Reason", "Annualized_Vol", "Max_Abs_Daily_Return"],
                    ascending=[True, False, False],
                )
                .head(80)
                .to_string(index=False)
            )

        print("=============================================================")

    return prices_filtered, report

def filter_results_for_pair_trading_universe(
    results: pd.DataFrame,
    prices_for_pairs: pd.DataFrame | None = None,
    force_exclude_keywords: list[str] | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """对候选 pair 结果做最终可交易性和产品 universe 过滤。"""
    out = results.copy()

    mask = pd.Series(True, index=out.index)

    if prices_for_pairs is not None:
        valid_assets = set(prices_for_pairs.columns)
        mask &= out["Asset_1"].isin(valid_assets)
        mask &= out["Asset_2"].isin(valid_assets)

    if force_exclude_keywords:
        pattern = "|".join(force_exclude_keywords)
        bad_mask = (
            out["Asset_1"].astype(str).str.upper().str.contains(pattern, regex=True, na=False)
            | out["Asset_2"].astype(str).str.upper().str.contains(pattern, regex=True, na=False)
        )
        mask &= ~bad_mask

    removed = len(out) - int(mask.sum())

    if verbose:
        print(f"Results before filter: {len(out)}")
        print(f"Results after filter : {int(mask.sum())}")
        print(f"Removed pairs        : {removed}")

    return out.loc[mask].reset_index(drop=True)
