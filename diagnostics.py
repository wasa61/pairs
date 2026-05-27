# pair_trading/diagnostics.py
"""
Diagnostics, plots, CSV exports, and run-folder utilities for the pair-trading
walk-forward backtest.

This module intentionally keeps reporting concerns out of the backtest engine.
It provides utilities to:

- save sliding_validation outputs to CSV
- write output_files_manifest.csv
- write run parameter snapshots
- plot portfolio PnL / active-pair usage
- plot price curves for all test-traded pairs

Typical usage
-------------

    from pair_trading.diagnostics import (
        save_sliding_validation_outputs,
        write_run_parameter_files,
        plot_backtest_diagnostics,
        plot_all_traded_pair_price_curves,
    )

    save_result = save_sliding_validation_outputs(
        sliding_validation,
        output_dir=OUTPUT_DIR,
        parameters=PARAMS,
    )

    plot_index = plot_all_traded_pair_price_curves(
        sliding_validation=sliding_validation,
        prices=prices,
        output_dir=PRICE_PLOT_DIR,
        normalize_to=100.0,
        show_first_n=5,
    )

Design notes
------------
- The functions are defensive: missing/empty DataFrames are skipped rather than
  raising by default.
- All date handling preserves intraday timestamps where possible; no global
  `.normalize()` is applied in this file.
- Matplotlib defaults are used; no project-wide style or fixed colors are set.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
import json
import os
import platform
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# JSON / filesystem helpers
# ============================================================


def ensure_dir(path: str | Path) -> Path:
    """Create and return a directory path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def make_run_id(prefix: str = "pair_run", when: datetime | None = None) -> str:
    """Create a stable timestamp-based run id."""
    when = when or datetime.now()
    safe_ts = when.strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{safe_ts}"


def _json_safe_value(x: Any) -> Any:
    """Convert common Python / pandas / numpy objects to JSON-safe values."""
    if is_dataclass(x):
        return _json_safe_value(asdict(x))

    if isinstance(x, Path):
        return str(x)

    if isinstance(x, (pd.Timestamp, datetime)):
        if pd.isna(x):
            return None
        return pd.Timestamp(x).isoformat()

    if isinstance(x, pd.Timedelta):
        return str(x)

    if isinstance(x, np.generic):
        return _json_safe_value(x.item())

    if isinstance(x, float):
        if not np.isfinite(x):
            return None
        return float(x)

    if isinstance(x, (int, str, bool)) or x is None:
        return x

    if isinstance(x, Mapping):
        return {str(k): _json_safe_value(v) for k, v in x.items()}

    if isinstance(x, (list, tuple, set)):
        return [_json_safe_value(v) for v in x]

    if isinstance(x, pd.Series):
        return _json_safe_value(x.to_dict())

    if isinstance(x, pd.DataFrame):
        return {
            "type": "DataFrame",
            "rows": int(x.shape[0]),
            "cols": int(x.shape[1]),
            "columns": [str(c) for c in x.columns],
        }

    try:
        json.dumps(x)
        return x
    except TypeError:
        return repr(x)


def _flatten_dict(d: Mapping[str, Any], prefix: str = "") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            rows.extend(_flatten_dict(v, prefix=key))
        else:
            rows.append({"Parameter": key, "Value": _json_safe_value(v)})
    return rows


def collect_run_parameters(
    parameters: Mapping[str, Any] | None = None,
    *,
    extra_metadata: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    run_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Collect a machine-readable parameter snapshot.

    Parameters
    ----------
    parameters:
        Explicit parameter dictionary. Prefer this over passing `globals()`.
        If you do pass a large namespace, use `parameter_keys` in
        `write_run_parameter_files`.
    extra_metadata:
        Additional metadata to include, such as saved file names.
    run_id, run_dir:
        Optional run identifiers for the snapshot.
    """
    rid = str(run_id or make_run_id())
    rdir = Path(run_dir).resolve() if run_dir is not None else Path.cwd().resolve()

    metadata = {
        "RUN_ID": rid,
        "RUN_TIMESTAMP": datetime.now(timezone.utc).isoformat(),
        "RUN_DIR": str(rdir),
        "WORKING_DIRECTORY": str(Path.cwd().resolve()),
        "PYTHON_VERSION": sys.version.replace("\n", " "),
        "PLATFORM": platform.platform(),
        "PANDAS_VERSION": pd.__version__,
        "NUMPY_VERSION": np.__version__,
    }
    if extra_metadata:
        metadata.update({str(k): _json_safe_value(v) for k, v in extra_metadata.items()})

    params = {str(k): _json_safe_value(v) for k, v in dict(parameters or {}).items()}
    return {"metadata": metadata, "parameters": params}


def write_run_parameter_files(
    parameters: Mapping[str, Any] | None = None,
    *,
    output_dir: str | Path,
    run_id: str | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
    key_parameters: Sequence[str] | None = None,
    parameter_keys: Sequence[str] | None = None,
) -> dict[str, Path]:
    """Write JSON/CSV/TXT/Markdown parameter snapshots into `output_dir`.

    `parameter_keys` is useful when you pass a notebook `globals()` dictionary.
    Only those keys will be retained in the saved parameter payload.
    """
    out_dir = ensure_dir(output_dir)

    if parameters is not None and parameter_keys is not None:
        parameters = {k: parameters[k] for k in parameter_keys if k in parameters}

    payload = collect_run_parameters(
        parameters=parameters,
        extra_metadata=extra_metadata,
        run_id=run_id,
        run_dir=out_dir,
    )

    json_path = out_dir / "run_parameters.json"
    csv_path = out_dir / "run_parameters.csv"
    txt_path = out_dir / "run_parameters.txt"
    manifest_path = out_dir / "run_manifest.md"

    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )

    rows = []
    for section, values in payload.items():
        if isinstance(values, Mapping):
            for k, v in values.items():
                rows.append({"Section": section, "Parameter": k, "Value": _json_safe_value(v)})
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    lines = []
    lines.append(f"RUN_ID = {payload['metadata'].get('RUN_ID')}")
    lines.append(f"RUN_TIMESTAMP = {payload['metadata'].get('RUN_TIMESTAMP')}")
    lines.append(f"RUN_DIR = {payload['metadata'].get('RUN_DIR')}")
    lines.append("")
    for section, values in payload.items():
        lines.append(f"[{section}]")
        if isinstance(values, Mapping):
            for k, v in values.items():
                lines.append(f"{k} = {_json_safe_value(v)}")
        lines.append("")
    txt_path.write_text("\n".join(lines), encoding="utf-8")

    if key_parameters is None:
        key_parameters = [
            "TOP_N_FOR_TEST",
            "MAX_ACTIVE_TEST_PAIRS",
            "MAX_ACTIVE_OCCURRENCES_PER_ASSET",
            "ALLOCATED_CAPITAL_PER_PAIR",
            "TRAIN_BARS",
            "TEST_BARS",
            "STEP_BARS",
            "RERANK_EVERY_BARS",
            "RERANK_LOOKBACK_BARS",
            "TEST_STRATEGY_ENTRY_Z",
            "TEST_STRATEGY_EXIT_Z",
            "TEST_STRATEGY_Z_WINDOW",
            "TEST_EXPECTED_PROFIT_WINDOW",
            "STRATEGY_COST_MULTIPLE",
        ]

    manifest_lines = [
        f"# Pair-trading run: `{payload['metadata'].get('RUN_ID')}`",
        "",
        f"- Created: `{payload['metadata'].get('RUN_TIMESTAMP')}`",
        f"- Working directory: `{payload['metadata'].get('WORKING_DIRECTORY')}`",
        f"- Output directory: `{payload['metadata'].get('RUN_DIR')}`",
        "",
        "## Key parameters",
        "",
    ]
    for k in key_parameters:
        if k in payload["parameters"]:
            manifest_lines.append(f"- **{k}**: `{payload['parameters'][k]}`")

    manifest_lines.extend([
        "",
        "## Files",
        "",
        "- `run_parameters.json`: machine-readable parameter snapshot",
        "- `run_parameters.csv`: parameter table",
        "- `run_parameters.txt`: plain-text parameter dump",
        "- `output_files_manifest.csv`: CSV output inventory, if saved",
        "- `price_plots/`: traded-pair price plots, if generated",
    ])
    manifest_path.write_text("\n".join(manifest_lines), encoding="utf-8")

    return {
        "json": json_path,
        "csv": csv_path,
        "txt": txt_path,
        "manifest": manifest_path,
    }


# ============================================================
# CSV output layer
# ============================================================


DEFAULT_OUTPUT_MAP: dict[str, str] = {
    "windows": "sliding_windows.csv",
    "comparison": "sliding_comparison.csv",
    "correlations": "sliding_correlations.csv",
    "raw_topn_summary": "sliding_raw_topn_summary.csv",
    "capped_summary": "sliding_capped_summary.csv",
    "train_summary": "sliding_train_summary.csv",
    "test_summary": "sliding_test_summary.csv",
    "test_daily": "all_test_daily.csv",
    "daily": "all_test_daily.csv",
    "test_trades": "all_test_trades.csv",
    "trades": "all_test_trades.csv",
    "test_diagnostics": "all_test_diagnostics.csv",
    "diagnostics": "all_test_diagnostics.csv",
    "portfolio_cap_log": "sliding_portfolio_cap_log.csv",
    "cap_log": "sliding_portfolio_cap_log.csv",
    "portfolio_report": "final_test_pnl_report.csv",
    "final_test_pnl_report": "final_test_pnl_report.csv",
    "window_errors": "sliding_window_errors.csv",
    "rerank_schedule": "sliding_rerank_schedule.csv",
    "rerank_windows": "sliding_rerank_schedule.csv",
    "selected_by_rerank": "sliding_selected_by_rerank.csv",
}


def save_df(
    df: pd.DataFrame | None,
    filename: str,
    *,
    output_dir: str | Path,
    index: bool = False,
    skip_empty: bool = True,
    verbose: bool = True,
) -> dict[str, Any] | None:
    """Save a DataFrame and return one manifest row."""
    out_dir = ensure_dir(output_dir)
    path = out_dir / filename

    if not isinstance(df, pd.DataFrame):
        if verbose:
            print(f"Skipped non-DataFrame: {filename}")
        return None

    if df.empty and skip_empty:
        if verbose:
            print(f"Skipped empty: {filename}")
        return None

    df.to_csv(path, index=index)
    row = {
        "filename": filename,
        "path": str(path),
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
    }
    if verbose:
        print("Saved:", path, df.shape)
    return row


def _dedup_output_map(output_map: Mapping[str, str]) -> dict[str, str]:
    """Keep first key encountered for each output filename."""
    seen: set[str] = set()
    out: dict[str, str] = {}
    for key, filename in output_map.items():
        if filename in seen:
            continue
        seen.add(filename)
        out[key] = filename
    return out


def make_auxiliary_summaries(sliding_validation: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Create notebook-style aggregate diagnostics from a validation result."""
    out: dict[str, pd.DataFrame] = {}

    raw = sliding_validation.get("raw_topn_summary", pd.DataFrame())
    if isinstance(raw, pd.DataFrame) and not raw.empty and "Top_N" in raw.columns:
        agg_dict = {"Windows": ("Window_ID", "nunique")}
        for col in [
            "Cum_Test_PnL_All",
            "Active_Rate",
            "Zero_Trade_Rate",
            "Active_Win_Rate",
            "Avg_Test_PnL_Active",
        ]:
            if col in raw.columns:
                agg_dict[f"Mean_{col}"] = (col, "mean")
                if col == "Cum_Test_PnL_All":
                    agg_dict[f"Median_{col}"] = (col, "median")
                    agg_dict["Positive_Cum_PnL_Window_Rate"] = (
                        col,
                        lambda x: (pd.to_numeric(x, errors="coerce") > 0).mean(),
                    )
        out["raw_topn_aggregate"] = raw.groupby("Top_N", as_index=False).agg(**agg_dict)
    else:
        out["raw_topn_aggregate"] = pd.DataFrame()

    capped = sliding_validation.get("capped_summary", pd.DataFrame())
    if isinstance(capped, pd.DataFrame) and not capped.empty and "Target_N" in capped.columns:
        agg_dict = {"Windows": ("Window_ID", "nunique")}
        for col in [
            "Cum_Test_PnL_All",
            "Active_Rate",
            "Zero_Trade_Rate",
            "Active_Win_Rate",
            "Avg_Test_PnL_Active",
            "Skipped_N",
            "Max_Asset_Count",
        ]:
            if col in capped.columns:
                agg_dict[f"Mean_{col}"] = (col, "mean")
                if col == "Cum_Test_PnL_All":
                    agg_dict[f"Median_{col}"] = (col, "median")
                    agg_dict["Positive_Cum_PnL_Window_Rate"] = (
                        col,
                        lambda x: (pd.to_numeric(x, errors="coerce") > 0).mean(),
                    )
                if col == "Max_Asset_Count":
                    agg_dict["Max_Asset_Count_Max"] = (col, "max")
        out["capped_aggregate"] = capped.groupby("Target_N", as_index=False).agg(**agg_dict)
    else:
        out["capped_aggregate"] = pd.DataFrame()

    cap = sliding_validation.get("portfolio_cap_log", sliding_validation.get("cap_log", pd.DataFrame()))
    if isinstance(cap, pd.DataFrame) and not cap.empty:
        event_col = "Event" if "Event" in cap.columns else "Decision" if "Decision" in cap.columns else None
        if event_col is not None:
            out["portfolio_cap_event_counts"] = (
                cap[event_col]
                .astype(str)
                .value_counts(dropna=False)
                .rename_axis(event_col)
                .reset_index(name="count")
            )
        else:
            out["portfolio_cap_event_counts"] = pd.DataFrame()
    else:
        out["portfolio_cap_event_counts"] = pd.DataFrame()

    selected = sliding_validation.get("selected_by_rerank", pd.DataFrame())
    if isinstance(selected, pd.DataFrame) and not selected.empty:
        if "Beta_Source" in selected.columns:
            out["beta_source_counts"] = (
                selected["Beta_Source"]
                .astype(str)
                .value_counts(dropna=False)
                .rename_axis("Beta_Source")
                .reset_index(name="count")
            )
        else:
            out["beta_source_counts"] = pd.DataFrame()

        if {"Window_ID", "Rerank_ID", "Asset_1", "Asset_2"}.issubset(selected.columns):
            assets = pd.concat(
                [
                    selected[["Window_ID", "Rerank_ID", "Asset_1"]].rename(columns={"Asset_1": "Asset"}),
                    selected[["Window_ID", "Rerank_ID", "Asset_2"]].rename(columns={"Asset_2": "Asset"}),
                ],
                ignore_index=True,
            )
            out["asset_candidate_counts_by_rerank"] = (
                assets.groupby(["Window_ID", "Rerank_ID", "Asset"])
                .size()
                .reset_index(name="Candidate_Count")
                .sort_values("Candidate_Count", ascending=False)
            )
        else:
            out["asset_candidate_counts_by_rerank"] = pd.DataFrame()
    else:
        out["beta_source_counts"] = pd.DataFrame()
        out["asset_candidate_counts_by_rerank"] = pd.DataFrame()

    return out


def save_sliding_validation_outputs(
    sliding_validation: Mapping[str, Any],
    *,
    output_dir: str | Path,
    extra_frames: Mapping[str, pd.DataFrame] | None = None,
    output_map: Mapping[str, str] | None = None,
    include_auxiliary_summaries: bool = True,
    parameters: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
    refresh_parameter_files: bool = True,
    skip_empty: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Save standard sliding-validation CSV outputs and a manifest.

    Returns a dictionary with the manifest DataFrame and saved file paths.
    """
    out_dir = ensure_dir(output_dir)

    frames: dict[str, Any] = dict(sliding_validation)
    if include_auxiliary_summaries:
        frames.update(make_auxiliary_summaries(sliding_validation))
    if extra_frames:
        frames.update(dict(extra_frames))

    map_used = dict(output_map or DEFAULT_OUTPUT_MAP)
    if include_auxiliary_summaries:
        map_used.update({
            "raw_topn_aggregate": "raw_topn_aggregate.csv",
            "capped_aggregate": "capped_aggregate.csv",
            "portfolio_cap_event_counts": "portfolio_cap_event_counts.csv",
            "beta_source_counts": "beta_source_counts.csv",
            "asset_candidate_counts_by_rerank": "asset_candidate_counts_by_rerank.csv",
        })

    saved_rows: list[dict[str, Any]] = []
    written_filenames: set[str] = set()

    # Write aliases only once: e.g. portfolio_report and final_test_pnl_report
    # both map to final_test_pnl_report.csv.
    for key, filename in map_used.items():
        if filename in written_filenames:
            continue
        if key not in frames:
            continue
        manifest_row = save_df(
            frames.get(key),
            filename,
            output_dir=out_dir,
            skip_empty=skip_empty,
            verbose=verbose,
        )
        if manifest_row is not None:
            manifest_row["source_key"] = key
            saved_rows.append(manifest_row)
            written_filenames.add(filename)

    # Save settings dict separately if present.
    settings = sliding_validation.get("settings")
    if isinstance(settings, Mapping) and settings:
        settings_json = out_dir / "sliding_validation_settings.json"
        settings_json.write_text(
            json.dumps(_json_safe_value(settings), indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )
        saved_rows.append({
            "filename": settings_json.name,
            "path": str(settings_json),
            "rows": 1,
            "cols": len(settings),
            "source_key": "settings",
        })
        if verbose:
            print("Saved:", settings_json)

    manifest = pd.DataFrame(saved_rows)
    manifest_path = out_dir / "output_files_manifest.csv"
    if not manifest.empty:
        manifest.to_csv(manifest_path, index=False)
        if verbose:
            print("Saved:", manifest_path, manifest.shape)

    parameter_paths = {}
    if refresh_parameter_files:
        metadata = {
            "PARAMETER_SNAPSHOT_STAGE": "after_save_outputs",
            "N_SAVED_OUTPUT_FILES": int(len(saved_rows)),
            "SAVED_OUTPUT_FILENAMES": [str(r["filename"]) for r in saved_rows],
        }
        if extra_metadata:
            metadata.update({str(k): _json_safe_value(v) for k, v in extra_metadata.items()})
        parameter_paths = write_run_parameter_files(
            parameters=parameters,
            output_dir=out_dir,
            run_id=run_id,
            extra_metadata=metadata,
        )

    return {
        "output_dir": out_dir,
        "manifest": manifest,
        "manifest_path": manifest_path if not manifest.empty else None,
        "parameter_paths": parameter_paths,
    }


# ============================================================
# Plot helpers
# ============================================================


def _maybe_show_or_close(fig, *, show: bool) -> None:
    if show:
        plt.show()
    else:
        plt.close(fig)


def _safe_filename_part(x: Any, max_len: int = 120) -> str:
    s = str(x)
    s = re.sub(r"[^A-Za-z0-9._=-]+", "_", s).strip("_")
    return s[:max_len] if len(s) > max_len else s


def save_figure(fig, path: str | Path, *, dpi: int = 140, bbox_inches: str = "tight") -> Path:
    """Save a matplotlib Figure."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=dpi, bbox_inches=bbox_inches)
    return p


def plot_portfolio_test_pnl(
    portfolio_report: pd.DataFrame,
    *,
    output_dir: str | Path | None = None,
    prefix: str = "portfolio",
    show: bool = True,
    dpi: int = 140,
) -> dict[str, Path]:
    """Plot per-window and cumulative portfolio test net PnL."""
    paths: dict[str, Path] = {}
    if portfolio_report is None or portfolio_report.empty:
        return paths
    if "Window_ID" not in portfolio_report.columns or "Portfolio_Test_Net_PnL" not in portfolio_report.columns:
        return paths

    df = portfolio_report.sort_values("Window_ID").copy()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(df["Window_ID"], pd.to_numeric(df["Portfolio_Test_Net_PnL"], errors="coerce"), width=0.7)
    ax.axhline(0, linewidth=1)
    ax.set_xlabel("Window ID")
    ax.set_ylabel("Portfolio Test Net PnL")
    ax.set_title("Portfolio-level Test Net PnL by Window")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    if output_dir is not None:
        paths["window_pnl"] = save_figure(fig, Path(output_dir) / f"{prefix}_test_net_pnl_by_window.png", dpi=dpi)
    _maybe_show_or_close(fig, show=show)

    fig, ax = plt.subplots(figsize=(12, 5))
    y = pd.to_numeric(df["Portfolio_Test_Net_PnL"], errors="coerce").fillna(0.0).cumsum()
    ax.plot(df["Window_ID"], y, marker="o", linewidth=2)
    ax.axhline(0, linewidth=1)
    ax.set_xlabel("Window ID")
    ax.set_ylabel("Cumulative Portfolio Test Net PnL")
    ax.set_title("Cumulative Portfolio Test Net PnL across Sliding Windows")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if output_dir is not None:
        paths["cumulative_pnl"] = save_figure(fig, Path(output_dir) / f"{prefix}_cumulative_test_net_pnl.png", dpi=dpi)
    _maybe_show_or_close(fig, show=show)

    return paths


def plot_active_pair_usage(
    portfolio_report: pd.DataFrame,
    *,
    max_active_pairs: int | None = None,
    output_dir: str | Path | None = None,
    prefix: str = "portfolio",
    show: bool = True,
    dpi: int = 140,
) -> dict[str, Path]:
    """Plot active-pair usage by window when columns are available."""
    paths: dict[str, Path] = {}
    if portfolio_report is None or portfolio_report.empty or "Window_ID" not in portfolio_report.columns:
        return paths

    usage_cols = [c for c in ["Max_Active_Pairs", "Mean_Active_Pairs", "Mean_Active_Products", "Max_Active_Products"] if c in portfolio_report.columns]
    if not usage_cols:
        return paths

    df = portfolio_report.sort_values("Window_ID").copy()
    fig, ax = plt.subplots(figsize=(12, 5))
    for col in usage_cols:
        ax.plot(df["Window_ID"], pd.to_numeric(df[col], errors="coerce"), marker="o", label=col)
    if max_active_pairs is not None:
        ax.axhline(float(max_active_pairs), linewidth=1)
    ax.set_xlabel("Window ID")
    ax.set_ylabel("Active count")
    ax.set_title("Active pair/product usage by test window")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if output_dir is not None:
        paths["active_usage"] = save_figure(fig, Path(output_dir) / f"{prefix}_active_usage_by_window.png", dpi=dpi)
    _maybe_show_or_close(fig, show=show)

    return paths


def plot_raw_topn_pnl(
    raw_topn_summary: pd.DataFrame,
    *,
    top_n_values: Sequence[int] = (50, 100, 200, 500, 1000),
    output_dir: str | Path | None = None,
    prefix: str = "raw_topn",
    show: bool = True,
    dpi: int = 140,
) -> dict[str, Path]:
    """Plot raw Top-N test PnL curves."""
    paths: dict[str, Path] = {}
    if raw_topn_summary is None or raw_topn_summary.empty:
        return paths
    if not {"Top_N", "Window_ID", "Cum_Test_PnL_All"}.issubset(raw_topn_summary.columns):
        return paths

    fig, ax = plt.subplots(figsize=(14, 6))
    plotted = False
    for n in top_n_values:
        tmp = raw_topn_summary.loc[raw_topn_summary["Top_N"].eq(n)].sort_values("Window_ID")
        if tmp.empty:
            continue
        ax.plot(tmp["Window_ID"], pd.to_numeric(tmp["Cum_Test_PnL_All"], errors="coerce"), marker="o", label=f"Raw Top {n}")
        plotted = True
    if not plotted:
        plt.close(fig)
        return paths
    ax.axhline(0, linewidth=1)
    ax.set_xlabel("Window ID")
    ax.set_ylabel("Test Cum Net PnL")
    ax.set_title("Sliding-window raw Top-N Test PnL")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if output_dir is not None:
        paths["raw_topn"] = save_figure(fig, Path(output_dir) / f"{prefix}_test_pnl.png", dpi=dpi)
    _maybe_show_or_close(fig, show=show)
    return paths


def plot_backtest_diagnostics(
    sliding_validation: Mapping[str, Any],
    *,
    output_dir: str | Path | None = None,
    max_active_pairs: int | None = None,
    show: bool = True,
    dpi: int = 140,
) -> dict[str, Path]:
    """Create the standard notebook-level portfolio diagnostic plots."""
    paths: dict[str, Path] = {}
    out_dir = ensure_dir(output_dir) if output_dir is not None else None

    report = sliding_validation.get("portfolio_report", sliding_validation.get("final_test_pnl_report", pd.DataFrame()))
    if isinstance(report, pd.DataFrame):
        paths.update(plot_portfolio_test_pnl(report, output_dir=out_dir, show=show, dpi=dpi))
        paths.update(plot_active_pair_usage(report, max_active_pairs=max_active_pairs, output_dir=out_dir, show=show, dpi=dpi))

    raw = sliding_validation.get("raw_topn_summary", pd.DataFrame())
    if isinstance(raw, pd.DataFrame):
        paths.update(plot_raw_topn_pnl(raw, output_dir=out_dir, show=show, dpi=dpi))

    return paths


# ============================================================
# Traded-pair price curve plots
# ============================================================


def _window_lookup(windows: pd.DataFrame) -> dict[Any, pd.Series]:
    if windows is None or windows.empty or "Window_ID" not in windows.columns:
        return {}
    return {row["Window_ID"]: row for _, row in windows.iterrows()}


def _infer_pair_rows_from_trades(sliding_validation: Mapping[str, Any]) -> pd.DataFrame:
    """Return one row per traded Window_ID/Result_Index/Asset_1/Asset_2."""
    trades = sliding_validation.get("test_trades", sliding_validation.get("trades", pd.DataFrame()))
    if not isinstance(trades, pd.DataFrame) or trades.empty:
        return pd.DataFrame()

    needed = [c for c in ["Window_ID", "Result_Index", "Pair_ID", "Asset_1", "Asset_2"] if c in trades.columns]
    if not {"Asset_1", "Asset_2"}.issubset(trades.columns):
        return pd.DataFrame()

    pair_cols = [c for c in ["Window_ID", "Result_Index", "Pair_ID", "Asset_1", "Asset_2"] if c in trades.columns]
    rows = trades[pair_cols].drop_duplicates().copy()

    # Prefer rows that include Window_ID; if absent, create a single pseudo-window.
    if "Window_ID" not in rows.columns:
        rows["Window_ID"] = 0
    if "Result_Index" not in rows.columns:
        rows["Result_Index"] = np.arange(len(rows))
    if "Pair_ID" not in rows.columns:
        rows["Pair_ID"] = rows["Asset_1"].astype(str) + "||" + rows["Asset_2"].astype(str)

    return rows.sort_values(["Window_ID", "Result_Index", "Asset_1", "Asset_2"]).reset_index(drop=True)


def _slice_pair_prices(
    prices: pd.DataFrame,
    asset1: str,
    asset2: str,
    *,
    start=None,
    end=None,
) -> pd.DataFrame:
    if asset1 not in prices.columns or asset2 not in prices.columns:
        missing = [a for a in [asset1, asset2] if a not in prices.columns]
        raise KeyError(f"Missing price columns: {missing}")

    px = prices[[asset1, asset2]].copy()
    px.index = pd.to_datetime(px.index)
    px = px.sort_index().replace([np.inf, -np.inf], np.nan)
    px = px.dropna(how="any")
    px = px.loc[(px[asset1] > 0) & (px[asset2] > 0)]

    if start is not None and not pd.isna(start):
        px = px.loc[px.index >= pd.Timestamp(start)]
    if end is not None and not pd.isna(end):
        px = px.loc[px.index <= pd.Timestamp(end)]
    return px


def plot_pair_price_curve(
    *,
    prices: pd.DataFrame,
    asset1: str,
    asset2: str,
    output_path: str | Path | None = None,
    plot_start=None,
    plot_end=None,
    train_start=None,
    train_end=None,
    test_start=None,
    test_end=None,
    normalize_to: float | None = 100.0,
    title: str | None = None,
    show: bool = False,
    dpi: int = 140,
) -> dict[str, Any]:
    """Plot one traded pair's two price curves, optionally normalized."""
    px = _slice_pair_prices(prices, asset1, asset2, start=plot_start, end=plot_end)
    if px.empty:
        raise ValueError(f"No valid price data for {asset1} / {asset2} in requested window.")

    if normalize_to is not None:
        y = px.divide(px.iloc[0]).multiply(float(normalize_to))
        y_label = f"Normalized price, first valid bar = {normalize_to:g}"
    else:
        y = px
        y_label = "Price"

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(y.index, y[asset1], label=asset1, linewidth=1.8)
    ax.plot(y.index, y[asset2], label=asset2, linewidth=1.8)

    # Mark important boundaries using default matplotlib colors/styles only.
    for label, dt, linestyle in [
        ("Train start", train_start, ":"),
        ("Train end", train_end, "--"),
        ("Test start", test_start, "-"),
        ("Test end", test_end, "--"),
    ]:
        if dt is not None and not pd.isna(dt):
            ts = pd.Timestamp(dt)
            if y.index.min() <= ts <= y.index.max():
                ax.axvline(ts, linestyle=linestyle, linewidth=1, alpha=0.8, label=label)

    ax.set_title(title or f"{asset1} vs {asset2}")
    ax.set_ylabel(y_label)
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    saved_path = None
    if output_path is not None:
        saved_path = save_figure(fig, output_path, dpi=dpi)
    _maybe_show_or_close(fig, show=show)

    return {
        "Plot_Path": str(saved_path) if saved_path is not None else None,
        "Plot_Start": px.index.min(),
        "Plot_End": px.index.max(),
        "N_Price_Bars": int(len(px)),
    }


def plot_all_traded_pair_price_curves(
    *,
    sliding_validation: Mapping[str, Any],
    prices: pd.DataFrame,
    output_dir: str | Path,
    normalize_to: float | None = 100.0,
    max_plots_per_window: int | None = None,
    show_first_n: int = 0,
    include_train_window: bool = True,
    file_format: str = "png",
    dpi: int = 140,
    verbose: bool = True,
) -> pd.DataFrame:
    """Plot price curves for all pairs that actually traded in test.

    The index returned by this function is intended to be saved as
    `traded_pair_price_plot_index.csv`.
    """
    out_dir = ensure_dir(output_dir)
    pair_rows = _infer_pair_rows_from_trades(sliding_validation)
    windows = sliding_validation.get("windows", pd.DataFrame())
    w_lookup = _window_lookup(windows if isinstance(windows, pd.DataFrame) else pd.DataFrame())

    if pair_rows.empty:
        if verbose:
            print("No traded test pairs found; price plot index is empty.")
        return pd.DataFrame(columns=[
            "Window_ID", "Result_Index", "Pair_ID", "Asset_1", "Asset_2",
            "Plot_Path", "Plot_Start", "Plot_End", "N_Price_Bars", "Error",
        ])

    rows: list[dict[str, Any]] = []
    plot_counter = 0

    for window_id, g in pair_rows.groupby("Window_ID", sort=True):
        g = g.sort_values(["Result_Index", "Asset_1", "Asset_2"]).copy()
        if max_plots_per_window is not None:
            g = g.head(int(max_plots_per_window)).copy()

        w = w_lookup.get(window_id)
        if w is not None:
            train_start = w.get("Train_Start", pd.NaT)
            train_end = w.get("Train_End", pd.NaT)
            test_start = w.get("Test_Start", pd.NaT)
            test_end = w.get("Test_End", pd.NaT)
        else:
            train_start = train_end = test_start = test_end = pd.NaT

        plot_start = train_start if include_train_window and not pd.isna(train_start) else test_start
        plot_end = test_end

        for _, r in g.iterrows():
            asset1 = str(r["Asset_1"])
            asset2 = str(r["Asset_2"])
            result_index = r.get("Result_Index", "unknown")
            pair_id = r.get("Pair_ID", f"{asset1}||{asset2}")

            filename = (
                f"window_{_safe_filename_part(window_id)}__"
                f"result_{_safe_filename_part(result_index)}__"
                f"{_safe_filename_part(asset1)}__vs__{_safe_filename_part(asset2)}.{file_format}"
            )
            path = out_dir / f"window_{_safe_filename_part(window_id)}" / filename
            show = plot_counter < int(show_first_n or 0)

            base_row = {
                "Window_ID": window_id,
                "Result_Index": result_index,
                "Pair_ID": pair_id,
                "Asset_1": asset1,
                "Asset_2": asset2,
                "Train_Start": train_start,
                "Train_End": train_end,
                "Test_Start": test_start,
                "Test_End": test_end,
                "Normalize_To": normalize_to,
            }

            try:
                info = plot_pair_price_curve(
                    prices=prices,
                    asset1=asset1,
                    asset2=asset2,
                    output_path=path,
                    plot_start=plot_start,
                    plot_end=plot_end,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                    normalize_to=normalize_to,
                    title=f"Window {window_id} | {asset1} vs {asset2}",
                    show=show,
                    dpi=dpi,
                )
                rows.append({**base_row, **info, "Error": ""})
                plot_counter += 1
            except Exception as exc:
                rows.append({
                    **base_row,
                    "Plot_Path": None,
                    "Plot_Start": pd.NaT,
                    "Plot_End": pd.NaT,
                    "N_Price_Bars": 0,
                    "Error": repr(exc),
                })
                if verbose:
                    print(f"[PRICE PLOT WARNING] {asset1} / {asset2}: {exc!r}")

    index_df = pd.DataFrame(rows)
    index_path = out_dir / "traded_pair_price_plot_index.csv"
    index_df.to_csv(index_path, index=False)
    if verbose:
        n_ok = int(index_df["Plot_Path"].notna().sum()) if "Plot_Path" in index_df.columns else 0
        print(f"Saved {n_ok} price plots. Index: {index_path}")
    return index_df


def save_price_plot_index_to_output_dir(
    plot_index: pd.DataFrame,
    *,
    output_dir: str | Path,
    filename: str = "traded_pair_price_plot_index.csv",
) -> Path | None:
    """Save a copy of the price-plot index into the main output directory."""
    if not isinstance(plot_index, pd.DataFrame) or plot_index.empty:
        return None
    out_dir = ensure_dir(output_dir)
    path = out_dir / filename
    plot_index.to_csv(path, index=False)
    return path


# ============================================================
# Convenience one-call report
# ============================================================


def write_full_diagnostics_report(
    *,
    sliding_validation: Mapping[str, Any],
    prices: pd.DataFrame | None = None,
    output_dir: str | Path,
    price_plot_dir: str | Path | None = None,
    parameters: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    max_active_pairs: int | None = None,
    plot_price_curves: bool = True,
    normalize_to: float | None = 100.0,
    max_price_plots_per_window: int | None = None,
    show_first_n_price_plots: int = 0,
    show_summary_plots: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Save CSVs, manifest, parameter files, summary plots, and price plots."""
    out_dir = ensure_dir(output_dir)
    plot_paths = plot_backtest_diagnostics(
        sliding_validation,
        output_dir=out_dir,
        max_active_pairs=max_active_pairs,
        show=show_summary_plots,
    )

    price_plot_index = pd.DataFrame()
    if plot_price_curves and prices is not None:
        pp_dir = ensure_dir(price_plot_dir or (out_dir / "price_plots"))
        price_plot_index = plot_all_traded_pair_price_curves(
            sliding_validation=sliding_validation,
            prices=prices,
            output_dir=pp_dir,
            normalize_to=normalize_to,
            max_plots_per_window=max_price_plots_per_window,
            show_first_n=show_first_n_price_plots,
            verbose=verbose,
        )
        save_price_plot_index_to_output_dir(price_plot_index, output_dir=out_dir)

    extra_frames = {}
    if isinstance(price_plot_index, pd.DataFrame) and not price_plot_index.empty:
        extra_frames["traded_pair_price_plot_index"] = price_plot_index

    # Add plot paths as metadata, then save CSV outputs and parameter snapshots.
    save_result = save_sliding_validation_outputs(
        sliding_validation,
        output_dir=out_dir,
        extra_frames=extra_frames,
        output_map={**DEFAULT_OUTPUT_MAP, "traded_pair_price_plot_index": "traded_pair_price_plot_index.csv"},
        parameters=parameters,
        run_id=run_id,
        extra_metadata={
            "SUMMARY_PLOT_PATHS": {k: str(v) for k, v in plot_paths.items()},
        },
        verbose=verbose,
    )

    # Refresh parameters with plot metadata after all outputs are known.
    parameter_paths = write_run_parameter_files(
        parameters=parameters,
        output_dir=out_dir,
        run_id=run_id,
        extra_metadata={
            "PARAMETER_SNAPSHOT_STAGE": "after_full_diagnostics_report",
            "N_PRICE_PLOTS": int(price_plot_index["Plot_Path"].notna().sum()) if not price_plot_index.empty and "Plot_Path" in price_plot_index.columns else 0,
            "PRICE_PLOT_DIR": str(price_plot_dir or (out_dir / "price_plots")),
            "SUMMARY_PLOT_PATHS": {k: str(v) for k, v in plot_paths.items()},
        },
    )

    return {
        "output_dir": out_dir,
        "plot_paths": plot_paths,
        "price_plot_index": price_plot_index,
        "save_result": save_result,
        "parameter_paths": parameter_paths,
    }
