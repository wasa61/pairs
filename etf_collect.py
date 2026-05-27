from __future__ import annotations
from pathlib import Path
from typing import Any, Iterable
import re
import time
import traceback

import numpy as np
import pandas as pd
from ib_insync import IB, Contract, util


# ============================================================
# 0. Notebook loop setup
# ============================================================

_IB_LOOP_SETUP_DONE = False


def setup_ib_insync_for_notebook(force: bool = False) -> None:
    """
    Run once in Jupyter / VS Code Interactive.

    In notebooks, ib_insync's blocking API needs the notebook event loop patched.
    Do not call this repeatedly unless force=True.
    """
    global _IB_LOOP_SETUP_DONE

    if _IB_LOOP_SETUP_DONE and not force:
        print("[LOOP] already configured; skip")
        return

    import nest_asyncio

    nest_asyncio.apply()

    try:
        util.startLoop()
    except RuntimeError as e:
        msg = str(e).lower()
        if "already" not in msg and "running" not in msg:
            raise

    _IB_LOOP_SETUP_DONE = True
    print("[LOOP] nest_asyncio.apply() + util.startLoop() done")


# ============================================================
# 1. Basic config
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
    "AEB",          # Amsterdam
    "SBF",          # Paris
    "ENEXT.BE",     # Brussels, depending on IBKR naming
    "ENEXT.BR",
    "ENEXT.LS",     # Lisbon, depending on IBKR naming
    "BVME.ETF",     # Milan ETFPlus
    "BVME",
    "MIL",
    "MTAA",
    "OSL",          # Oslo, depending on IBKR naming
    "OSE",
    "SMART",
}


# ============================================================
# 2. Utility functions
# ============================================================

def safe_str(x: Any) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    return str(x).strip()


def normalize_col_name(x: Any) -> str:
    x = safe_str(x).lower()
    x = re.sub(r"\s+", "_", x)
    x = re.sub(r"[^\w]+", "_", x)
    return x.strip("_")


def first_existing_col(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    col_map = {normalize_col_name(c): c for c in df.columns}
    for c in candidates:
        nc = normalize_col_name(c)
        if nc in col_map:
            return col_map[nc]
    return None


def clean_symbol(x: Any) -> str:
    return safe_str(x).upper().replace(" ", "")


def clean_isin(x: Any) -> str:
    s = safe_str(x).upper()
    s = re.sub(r"[^A-Z0-9]", "", s)
    return s if len(s) == 12 else ""


def clean_currency(x: Any) -> str:
    return safe_str(x).upper()


def to_currency_list(currencies: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if currencies is None:
        return DEFAULT_CURRENCIES.copy()
    if isinstance(currencies, str):
        return [x.strip().upper() for x in currencies.split(",") if x.strip()]
    return [safe_str(x).upper() for x in currencies if safe_str(x)]


def row_has_euronext_venue(row: dict[str, Any] | pd.Series) -> bool:
    if isinstance(row, pd.Series):
        row = row.to_dict()

    text = ",".join([
        safe_str(row.get("exchange", "")).upper(),
        safe_str(row.get("primaryExchange", "")).upper(),
        safe_str(row.get("validExchanges", "")).upper(),
    ])
    return any(x in text for x in EURONEXT_IB_EXCHANGE_HINTS if x != "SMART")


# ============================================================
# 3. Seed universe
# ============================================================

def load_euronext_seed_file(path: str | Path) -> pd.DataFrame:
    """
    Load Euronext tracker/ETF CSV/XLSX.

    Recommended columns:
        symbol, isin, name, currency, market
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    elif path.suffix.lower() in [".csv", ".txt"]:
        last_error = None
        df = None
        for sep in [",", ";", "|", "\t"]:
            try:
                candidate = pd.read_csv(path, sep=sep)
                if candidate.shape[1] > 1:
                    df = candidate
                    break
            except Exception as e:
                last_error = e
        if df is None:
            raise RuntimeError(f"Could not read seed file: {last_error}")
    elif path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported seed file type: {path.suffix}")

    if df.empty:
        return pd.DataFrame(columns=["symbol", "isin", "name", "currency", "market", "source"])

    symbol_col = first_existing_col(
        df,
        [
            "symbol", "trading_symbol", "trading symbol", "ticker", "mnemonic",
            "euronext_code", "euronext code", "code",
        ],
    )
    isin_col = first_existing_col(df, ["isin", "isin_code", "isin code"])
    name_col = first_existing_col(
        df,
        [
            "name", "instrument_name", "instrument name", "etf_name", "etf name",
            "etf_trading_name", "short_designation", "designation", "label",
            "product_name", "product name",
        ],
    )
    currency_col = first_existing_col(df, ["currency", "trading_currency", "trading currency", "ccy"])
    market_col = first_existing_col(
        df,
        ["market", "trading_location", "trading location", "location", "mic", "market_of_reference", "place"],
    )

    out = pd.DataFrame()
    out["symbol"] = df[symbol_col].map(clean_symbol) if symbol_col else ""
    out["isin"] = df[isin_col].map(clean_isin) if isin_col else ""
    out["name"] = df[name_col].map(safe_str) if name_col else ""
    out["currency"] = df[currency_col].map(clean_currency) if currency_col else ""
    out["market"] = df[market_col].map(safe_str) if market_col else ""
    out["source"] = str(path)

    out = out[(out["symbol"].ne("")) | (out["isin"].ne(""))].copy()
    out = out.drop_duplicates(["symbol", "isin", "currency", "market"], keep="first")
    out = out.reset_index(drop=True)
    return out


# def get_bootstrap_seed() -> pd.DataFrame:
#     data = [
#         ("IWDA", "IE00B4L5Y983", "iShares Core MSCI World UCITS ETF", "EUR", "Euronext Amsterdam"),
#         ("VWRL", "IE00B3RBWM25", "Vanguard FTSE All-World UCITS ETF", "EUR", "Euronext Amsterdam"),
#         ("VUSA", "IE00B3XXRP09", "Vanguard S&P 500 UCITS ETF", "EUR", "Euronext Amsterdam"),
#         ("CSPX", "IE00B5BMR087", "iShares Core S&P 500 UCITS ETF", "EUR", "Euronext Amsterdam"),
#         ("EMIM", "IE00BKM4GZ66", "iShares Core MSCI EM IMI UCITS ETF", "EUR", "Euronext Amsterdam"),
#         ("CW8", "LU1681043599", "Amundi MSCI World UCITS ETF", "EUR", "Euronext Paris"),
#         ("PUST", "LU1829221024", "Amundi Nasdaq-100 UCITS ETF", "EUR", "Euronext Paris"),
#         ("VUAA", "IE00BFMXXD54", "Vanguard S&P 500 UCITS ETF", "EUR", "Euronext Milan"),
#         ("SWDA", "IE00B4L5Y983", "iShares Core MSCI World UCITS ETF", "EUR", "Euronext Milan"),
#         ("EXSA", "DE0002635307", "iShares STOXX Europe 600 UCITS ETF", "EUR", "Euronext Amsterdam"),
#     ]

#     return pd.DataFrame(
#         data,
#         columns=["symbol", "isin", "name", "currency", "market"],
#     ).assign(source="bootstrap")


def build_seed(
    seed_file: str | Path | None = None,
    currencies: str | list[str] | None = None,
    use_bootstrap_if_no_file: bool = True,
) -> pd.DataFrame:
    currencies_list = to_currency_list(currencies)

    if seed_file is not None:
        seed = load_euronext_seed_file(seed_file)
    elif use_bootstrap_if_no_file:
        seed = get_bootstrap_seed()
    else:
        seed = pd.DataFrame(columns=["symbol", "isin", "name", "currency", "market", "source"])

    for col in ["symbol", "isin", "name", "currency", "market", "source"]:
        if col not in seed.columns:
            seed[col] = ""

    seed["symbol"] = seed["symbol"].map(clean_symbol)
    seed["isin"] = seed["isin"].map(clean_isin)
    seed["name"] = seed["name"].map(safe_str)
    seed["currency"] = seed["currency"].map(clean_currency)
    seed["market"] = seed["market"].map(safe_str)

    if currencies_list:
        seed = seed[(seed["currency"].isin(currencies_list)) | (seed["currency"].eq(""))].copy()

    seed = seed[(seed["symbol"].ne("")) | (seed["isin"].ne(""))].copy()
    seed = seed.drop_duplicates(["symbol", "isin", "currency", "market"], keep="first")
    seed = seed.reset_index(drop=True)

    seed.to_csv(OUT_SEED_CSV, index=False)
    print(f"[SEED] rows={len(seed)} saved={OUT_SEED_CSV}")
    return seed


def filter_for_research_etfs(seed: pd.DataFrame) -> pd.DataFrame:
    """
    Remove leveraged/inverse, crypto ETPs, certificates, ETNs and ETCs.
    """
    if seed.empty:
        return seed.copy()

    df = seed.copy()
    text = (
        df["symbol"].astype(str) + " " +
        df["name"].astype(str) + " " +
        df["market"].astype(str)
    ).str.upper()

    exclude_patterns = [
        r"(^|\s|[-+])\d+X(\s|$)",
        r"\bLEVERAGED\b",
        r"\bINVERSE\b",
        r"\bDAILY\s+SHORT\b",
        r"^-\d+X",
        r"\bSHORT\s+(QQQ|SPY|TSLA|NVDA|AMZN|MSFT|GOOG|GOOGL|META|PLTR|DIS)\b",
        r"\b21S\b",
        r"\b21SHARES\b",
        r"\bBITCOIN\b",
        r"\bBTC\b",
        r"\bETHEREUM\b",
        r"\bETH\b",
        r"\bCRYPTO\b",
        r"\bBINANCE\b",
        r"\bAAVE\b",
        r"\bSOLANA\b",
        r"\bCARDANO\b",
        r"\bPOLKADOT\b",
        r"\bHODL\b",
        r"\bLIDO\b",
        r"\bETN\b",
        r"\bETC\b",
        r"\bCERTIFICATE\b",
        r"\bTURBO\b",
        r"\bWARRANT\b",
    ]

    mask_exclude = pd.Series(False, index=df.index)
    for pat in exclude_patterns:
        mask_exclude = mask_exclude | text.str.contains(pat, regex=True, na=False)

    filtered = df.loc[~mask_exclude].reset_index(drop=True)
    print(f"[SEED FILTER] before={len(df)}, after={len(filtered)}, removed={int(mask_exclude.sum())}")
    return filtered


# ============================================================
# 4. IBKR connection
# ============================================================

def connect_ib(
    host: str = HOST,
    port: int = PORT,
    client_id: int = CLIENT_ID,
    readonly: bool = True,
    timeout: float = 15,
) -> IB:
    ib = IB()
    ib.connect(host, port, clientId=client_id, timeout=timeout, readonly=readonly)
    print(f"[CONNECTED] {host}:{port}, clientId={client_id}, readonly={readonly}")
    return ib


def disconnect_ib(ib: IB) -> None:
    try:
        if ib is not None and ib.isConnected():
            ib.disconnect()
            print("[DISCONNECTED]")
    except Exception as e:
        print(f"[DISCONNECT WARNING] {e}")


# ============================================================
# 5. Contract discovery
# ============================================================

def contract_to_basic_row(c: Contract) -> dict[str, Any]:
    return {
        "conId": getattr(c, "conId", None),
        "symbol": getattr(c, "symbol", ""),
        "localSymbol": getattr(c, "localSymbol", ""),
        "secType": getattr(c, "secType", ""),
        "exchange": getattr(c, "exchange", ""),
        "primaryExchange": getattr(c, "primaryExchange", ""),
        "currency": getattr(c, "currency", ""),
        "tradingClass": getattr(c, "tradingClass", ""),
        "secIdType": getattr(c, "secIdType", ""),
        "secId": getattr(c, "secId", ""),
    }


def contract_details_to_row(cd: Any, seed_row: pd.Series, method: str) -> dict[str, Any]:
    c = cd.contract

    row = contract_to_basic_row(c)
    row.update({
        "validExchanges": getattr(cd, "validExchanges", ""),
        "longName": getattr(cd, "longName", ""),
        "category": getattr(cd, "category", ""),
        "subcategory": getattr(cd, "subcategory", ""),
        "industry": getattr(cd, "industry", ""),
        "discovery_method": method,

        "seed_symbol": seed_row.get("symbol", ""),
        "seed_isin": seed_row.get("isin", ""),
        "seed_name": seed_row.get("name", ""),
        "seed_currency": seed_row.get("currency", ""),
        "seed_market": seed_row.get("market", ""),
        "seed_source": seed_row.get("source", ""),
    })
    return row


def req_contract_details_safely(ib: IB, contract: Contract) -> list[Any]:
    try:
        details = ib.reqContractDetails(contract)
        return details or []
    except Exception:
        return []


def score_candidate(row: dict[str, Any]) -> int:
    score = 0

    seed_symbol = clean_symbol(row.get("seed_symbol", ""))
    seed_isin = clean_isin(row.get("seed_isin", ""))
    seed_currency = clean_currency(row.get("seed_currency", ""))

    symbol = clean_symbol(row.get("symbol", ""))
    local_symbol = clean_symbol(row.get("localSymbol", ""))
    currency = clean_currency(row.get("currency", ""))

    exchange = safe_str(row.get("exchange", "")).upper()
    primary = safe_str(row.get("primaryExchange", "")).upper()
    valid_exchanges = safe_str(row.get("validExchanges", "")).upper()
    sec_type = safe_str(row.get("secType", "")).upper()

    if row.get("conId"):
        score += 100

    if sec_type == "STK":
        score += 20

    if seed_currency and currency == seed_currency:
        score += 30

    if seed_symbol and (symbol == seed_symbol or local_symbol == seed_symbol):
        score += 30

    if seed_isin and row.get("discovery_method") == "isin":
        score += 30

    if primary in EURONEXT_IB_EXCHANGE_HINTS:
        score += 20

    if exchange in EURONEXT_IB_EXCHANGE_HINTS:
        score += 10

    if any(x in valid_exchanges for x in EURONEXT_IB_EXCHANGE_HINTS if x != "SMART"):
        score += 20

    if row_has_euronext_venue(row):
        score += 25

    return score


def discover_by_isin(
    ib: IB,
    seed_row: pd.Series,
    currencies: str | list[str] | None = None,
) -> list[dict[str, Any]]:
    isin = clean_isin(seed_row.get("isin", ""))
    if not isin:
        return []

    currencies_list = to_currency_list(currencies)
    seed_currency = clean_currency(seed_row.get("currency", ""))

    currency_candidates: list[str] = []
    if seed_currency:
        currency_candidates.append(seed_currency)
    for ccy in currencies_list:
        if ccy not in currency_candidates:
            currency_candidates.append(ccy)
    if not currency_candidates:
        currency_candidates = ["EUR"]

    rows: list[dict[str, Any]] = []

    for ccy in currency_candidates:
        contract = Contract(
            secType="STK",
            exchange="SMART",
            currency=ccy,
            secIdType="ISIN",
            secId=isin,
        )

        details = req_contract_details_safely(ib, contract)
        for cd in details:
            rows.append(contract_details_to_row(cd, seed_row, method="isin"))

        time.sleep(SLEEP_SECONDS_DISCOVERY)

    return rows


def discover_by_symbol(
    ib: IB,
    seed_row: pd.Series,
    currencies: str | list[str] | None = None,
) -> list[dict[str, Any]]:
    symbol = clean_symbol(seed_row.get("symbol", ""))
    if not symbol:
        return []

    rows: list[dict[str, Any]] = []
    currencies_list = to_currency_list(currencies)
    seed_currency = clean_currency(seed_row.get("currency", ""))

    allowed_currencies = set(currencies_list)
    if seed_currency:
        allowed_currencies.add(seed_currency)

    try:
        descs = ib.reqMatchingSymbols(symbol)
    except Exception:
        return rows

    for d in descs:
        c = d.contract

        if safe_str(getattr(c, "secType", "")).upper() != "STK":
            continue

        c_currency = clean_currency(getattr(c, "currency", ""))

        # Avoid noisy global candidates like MXN/BRL/INR/TWD when only EUR is needed.
        if allowed_currencies and c_currency and c_currency not in allowed_currencies:
            continue

        if getattr(c, "conId", 0):
            q_currency = c_currency or seed_currency or (currencies_list[0] if currencies_list else "EUR")
            q = Contract(
                secType="STK",
                conId=int(c.conId),
                exchange="SMART",
                currency=q_currency,
            )

            details = req_contract_details_safely(ib, q)
            if details:
                for cd in details:
                    rows.append(contract_details_to_row(cd, seed_row, method="symbol"))
                continue

        row = contract_to_basic_row(c)
        row.update({
            "validExchanges": "",
            "longName": "",
            "category": "",
            "subcategory": "",
            "industry": "",
            "discovery_method": "symbol_sample",

            "seed_symbol": seed_row.get("symbol", ""),
            "seed_isin": seed_row.get("isin", ""),
            "seed_name": seed_row.get("name", ""),
            "seed_currency": seed_row.get("currency", ""),
            "seed_market": seed_row.get("market", ""),
            "seed_source": seed_row.get("source", ""),
        })
        rows.append(row)

    time.sleep(SLEEP_SECONDS_DISCOVERY)
    return rows


def choose_best_candidate(
    rows: list[dict[str, Any]],
    currencies: str | list[str] | None = None,
    prefer_euronext_venue: bool = True,
) -> dict[str, Any] | None:
    if not rows:
        return None

    df = pd.DataFrame(rows)
    if df.empty:
        return None

    df = df.drop_duplicates(["conId", "currency", "primaryExchange"], keep="first").copy()

    if "secType" in df.columns:
        df = df[df["secType"].astype(str).str.upper().eq("STK")].copy()

    if df.empty:
        return None

    currencies_list = to_currency_list(currencies)
    if currencies_list and "currency" in df.columns:
        df_ccy = df[df["currency"].astype(str).str.upper().isin(currencies_list)].copy()
        if not df_ccy.empty:
            df = df_ccy

    df["conId"] = pd.to_numeric(df["conId"], errors="coerce")
    df = df[df["conId"].notna()].copy()

    if df.empty:
        return None

    if prefer_euronext_venue:
        venue_mask = df.apply(row_has_euronext_venue, axis=1)
        if venue_mask.any():
            df = df.loc[venue_mask].copy()

    df["score"] = df.apply(lambda r: score_candidate(r.to_dict()), axis=1)
    df = df.sort_values(["score", "currency", "primaryExchange", "localSymbol"], ascending=[False, True, True, True])

    return df.iloc[0].to_dict()


def discover_contracts_for_seed(
    ib: IB,
    seed: pd.DataFrame,
    currencies: str | list[str] | None = None,
    max_items: int | None = None,
    overwrite_discovery: bool = False,
    prefer_euronext_venue: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if OUT_DISCOVERY_CSV.exists() and not overwrite_discovery:
        print(f"[DISCOVERY] loading existing {OUT_DISCOVERY_CSV}")
        chosen = pd.read_csv(OUT_DISCOVERY_CSV)
        all_candidates = pd.read_csv(OUT_ALL_CANDIDATES_CSV) if OUT_ALL_CANDIDATES_CSV.exists() else pd.DataFrame()
        errors = pd.read_csv(OUT_DISCOVERY_ERRORS_CSV) if OUT_DISCOVERY_ERRORS_CSV.exists() else pd.DataFrame()
        return chosen, all_candidates, errors

    seed_work = seed.copy()
    if max_items is not None:
        seed_work = seed_work.head(max_items).copy()

    chosen_rows: list[dict[str, Any]] = []
    all_candidate_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []

    for i, (_, seed_row) in enumerate(seed_work.iterrows(), start=1):
        label = seed_row.get("symbol", "") or seed_row.get("isin", "")
        print("\n" + "=" * 100)
        print(f"[DISCOVER {i}/{len(seed_work)}] {label} | {seed_row.get('name', '')} | {seed_row.get('market', '')}")

        try:
            candidates: list[dict[str, Any]] = []
            candidates.extend(discover_by_isin(ib, seed_row, currencies=currencies))
            candidates.extend(discover_by_symbol(ib, seed_row, currencies=currencies))

            seed_currency = clean_currency(seed_row.get("currency", ""))
            if seed_currency:
                ccy_candidates = [
                    r for r in candidates
                    if clean_currency(r.get("currency", "")) == seed_currency
                ]
                if ccy_candidates:
                    candidates = ccy_candidates

            for r in candidates:
                r["has_euronext_venue"] = row_has_euronext_venue(r)
                r["score"] = score_candidate(r)
                all_candidate_rows.append(r)

            best = choose_best_candidate(
                candidates,
                currencies=currencies,
                prefer_euronext_venue=prefer_euronext_venue,
            )

            if best is None:
                error_rows.append({
                    "seed_symbol": seed_row.get("symbol", ""),
                    "seed_isin": seed_row.get("isin", ""),
                    "seed_name": seed_row.get("name", ""),
                    "seed_currency": seed_row.get("currency", ""),
                    "seed_market": seed_row.get("market", ""),
                    "stage": "discovery",
                    "error": "No suitable IBKR contract found",
                })
                print("[DISCOVER FAILED]")
                continue

            best["has_euronext_venue"] = row_has_euronext_venue(best)
            chosen_rows.append(best)

            print(
                "[DISCOVER OK]",
                f"conId={int(best['conId'])}",
                f"symbol={best.get('symbol', '')}",
                f"localSymbol={best.get('localSymbol', '')}",
                f"currency={best.get('currency', '')}",
                f"primaryExchange={best.get('primaryExchange', '')}",
                f"has_euronext_venue={best.get('has_euronext_venue', '')}",
                f"score={best.get('score', '')}",
            )

        except Exception as e:
            error_rows.append({
                "seed_symbol": seed_row.get("symbol", ""),
                "seed_isin": seed_row.get("isin", ""),
                "seed_name": seed_row.get("name", ""),
                "seed_currency": seed_row.get("currency", ""),
                "seed_market": seed_row.get("market", ""),
                "stage": "discovery_exception",
                "error": str(e),
                "traceback": traceback.format_exc(),
            })
            print(f"[DISCOVER ERROR] {label}: {e}")

    chosen = pd.DataFrame(chosen_rows)
    all_candidates = pd.DataFrame(all_candidate_rows)
    errors = pd.DataFrame(error_rows)

    if not chosen.empty:
        chosen["conId"] = pd.to_numeric(chosen["conId"], errors="coerce")
        chosen = chosen.dropna(subset=["conId"]).copy()
        chosen["conId"] = chosen["conId"].astype("int64")
        chosen = chosen.drop_duplicates(["conId", "currency"], keep="first").reset_index(drop=True)
        chosen.to_csv(OUT_DISCOVERY_CSV, index=False)

    if not all_candidates.empty:
        all_candidates.to_csv(OUT_ALL_CANDIDATES_CSV, index=False)

    if not errors.empty:
        errors.to_csv(OUT_DISCOVERY_ERRORS_CSV, index=False)

    print("\n[DISCOVERY SUMMARY]")
    print(f"Chosen contracts: {len(chosen)}")
    print(f"All candidates:   {len(all_candidates)}")
    print(f"Errors:           {len(errors)}")
    print(f"Saved chosen:     {OUT_DISCOVERY_CSV}")

    return chosen, all_candidates, errors


# ============================================================
# 6. Historical bars
# ============================================================

def hist_contract_from_row(row: pd.Series | dict[str, Any]) -> Contract:
    if isinstance(row, pd.Series):
        row = row.to_dict()

    con_id = int(row["conId"])
    currency = clean_currency(row.get("currency", "")) or clean_currency(row.get("seed_currency", "")) or "EUR"

    return Contract(
        secType="STK",
        conId=con_id,
        exchange="SMART",
        currency=currency,
    )


def bars_to_df(
    bars: list[Any],
    contract_row: pd.Series | dict[str, Any],
    what_to_show: str,
) -> pd.DataFrame:
    if not bars:
        return pd.DataFrame()

    if isinstance(contract_row, pd.Series):
        row = contract_row.to_dict()
    else:
        row = dict(contract_row)

    df = util.df(bars)
    if df.empty:
        return df

    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)

    ticker = (
        safe_str(row.get("localSymbol", "")) or
        safe_str(row.get("symbol", "")) or
        safe_str(row.get("seed_symbol", ""))
    )
    con_id = int(row["conId"])
    currency = clean_currency(row.get("currency", "")) or clean_currency(row.get("seed_currency", "")) or "EUR"

    df["conId"] = con_id
    df["symbol"] = safe_str(row.get("symbol", ""))
    df["localSymbol"] = safe_str(row.get("localSymbol", ""))
    df["tradingClass"] = safe_str(row.get("tradingClass", ""))
    df["exchange"] = safe_str(row.get("exchange", ""))
    df["primaryExchange"] = safe_str(row.get("primaryExchange", ""))
    df["currency"] = currency
    df["longName"] = safe_str(row.get("longName", ""))
    df["seed_symbol"] = safe_str(row.get("seed_symbol", ""))
    df["seed_isin"] = safe_str(row.get("seed_isin", ""))
    df["seed_name"] = safe_str(row.get("seed_name", ""))
    df["seed_market"] = safe_str(row.get("seed_market", ""))
    df["whatToShow"] = what_to_show
    df["has_euronext_venue"] = bool(row.get("has_euronext_venue", False))

    df["ticker"] = ticker
    df["ticker_id"] = f"{ticker}_{currency}_{con_id}"

    return df


def fetch_daily_bars_for_contract(
    ib: IB,
    contract_row: pd.Series | dict[str, Any],
    duration_str: str = DURATION_STR,
    bar_size: str = BAR_SIZE,
    what_to_show_priority: list[str] | None = None,
    use_rth: bool = USE_RTH,
    retries: int = 1,
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    if isinstance(contract_row, pd.Series):
        row = contract_row.to_dict()
    else:
        row = dict(contract_row)

    contract = hist_contract_from_row(row)

    ticker = (
        safe_str(row.get("localSymbol", "")) or
        safe_str(row.get("symbol", "")) or
        safe_str(row.get("seed_symbol", "")) or
        str(row.get("conId", ""))
    )

    what_list = what_to_show_priority or WHAT_TO_SHOW_PRIORITY
    last_error = None

    for what_to_show in what_list:
        for attempt in range(retries + 1):
            try:
                bars = ib.reqHistoricalData(
                    contract,
                    endDateTime="",
                    durationStr=duration_str,
                    barSizeSetting=bar_size,
                    whatToShow=what_to_show,
                    useRTH=use_rth,
                    formatDate=1,
                    keepUpToDate=False,
                )

                df = bars_to_df(bars, row, what_to_show)

                if not df.empty:
                    print(
                        f"[DATA OK] {df['ticker_id'].iloc[0]} | rows={len(df)} | "
                        f"{df['date'].min().date()} -> {df['date'].max().date()} | whatToShow={what_to_show}"
                    )
                    return df, None

                last_error = f"No bars returned for {what_to_show}"
                print(f"[EMPTY] {ticker}, whatToShow={what_to_show}")

            except Exception as e:
                last_error = str(e)
                print(f"[HIST ERROR] {ticker}, whatToShow={what_to_show}, attempt={attempt + 1}: {e}")
                time.sleep(SLEEP_SECONDS_HIST * (attempt + 1))

    error = {
        "conId": row.get("conId"),
        "symbol": row.get("symbol", ""),
        "localSymbol": row.get("localSymbol", ""),
        "currency": row.get("currency", ""),
        "seed_symbol": row.get("seed_symbol", ""),
        "seed_isin": row.get("seed_isin", ""),
        "seed_name": row.get("seed_name", ""),
        "stage": "historical_data",
        "error": last_error or "Unknown error",
    }
    return pd.DataFrame(), error


def save_raw_bars_cache(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)


def read_raw_bars_cache(path: Path) -> pd.DataFrame:
    return pd.read_pickle(path)


def collect_historical_bars(
    ib: IB,
    contracts_df: pd.DataFrame,
    overwrite_bars: bool = False,
    max_items: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if contracts_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    contracts_work = contracts_df.copy()

    if max_items is not None:
        contracts_work = contracts_work.head(max_items).copy()

    all_bars: list[pd.DataFrame] = []
    error_rows: list[dict[str, Any]] = []

    for i, (_, row) in enumerate(contracts_work.iterrows(), start=1):
        ticker = (
            safe_str(row.get("localSymbol", "")) or
            safe_str(row.get("symbol", "")) or
            safe_str(row.get("seed_symbol", ""))
        )
        con_id = int(row["conId"])
        currency = clean_currency(row.get("currency", "")) or clean_currency(row.get("seed_currency", "")) or "EUR"

        ticker_id = f"{ticker}_{currency}_{con_id}"
        raw_path = RAW_DIR / f"{ticker_id}{RAW_CACHE_SUFFIX}"

        print("\n" + "=" * 100)
        print(f"[FETCH {i}/{len(contracts_work)}] {ticker_id} | {safe_str(row.get('longName', ''))}")

        if raw_path.exists() and not overwrite_bars:
            try:
                cached = read_raw_bars_cache(raw_path)
                if not cached.empty:
                    print(f"[CACHE] {ticker_id}, rows={len(cached)}")
                    all_bars.append(cached)
                    continue
            except Exception as e:
                print(f"[CACHE READ ERROR] {raw_path}: {e}")

        bars, err = fetch_daily_bars_for_contract(ib, row)

        if err is not None:
            error_rows.append(err)
            continue

        if len(bars) < MIN_BARS_TO_KEEP:
            error_rows.append({
                "conId": con_id,
                "symbol": row.get("symbol", ""),
                "localSymbol": row.get("localSymbol", ""),
                "currency": currency,
                "seed_symbol": row.get("seed_symbol", ""),
                "seed_isin": row.get("seed_isin", ""),
                "seed_name": row.get("seed_name", ""),
                "stage": "quality_filter",
                "error": f"Too few bars: {len(bars)}",
            })
            print(f"[DROP] too few bars: {len(bars)}")
            continue

        try:
            save_raw_bars_cache(bars, raw_path)
            print(f"[CACHE SAVED] {raw_path}")
        except Exception as e:
            error_rows.append({
                "conId": con_id,
                "symbol": row.get("symbol", ""),
                "localSymbol": row.get("localSymbol", ""),
                "currency": currency,
                "seed_symbol": row.get("seed_symbol", ""),
                "seed_isin": row.get("seed_isin", ""),
                "seed_name": row.get("seed_name", ""),
                "stage": "cache_write",
                "error": str(e),
            })
            print(f"[CACHE WRITE ERROR] {ticker_id}: {e}")

        all_bars.append(bars)
        time.sleep(SLEEP_SECONDS_HIST)

    bars_long = pd.concat(all_bars, ignore_index=True) if all_bars else pd.DataFrame()
    fetch_errors = pd.DataFrame(error_rows)

    if not fetch_errors.empty:
        fetch_errors.to_csv(OUT_FETCH_ERRORS_CSV, index=False)

    return bars_long, fetch_errors


# ============================================================
# 7. Clean / save / load
# ============================================================

def clean_bars_long(bars_long: pd.DataFrame) -> pd.DataFrame:
    if bars_long.empty:
        return bars_long.copy()

    df = bars_long.copy()

    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df = df.sort_values(["ticker_id", "date"])
    df = df.drop_duplicates(["ticker_id", "date"], keep="last")

    numeric_cols = ["open", "high", "low", "close", "volume", "average", "barCount"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "close" in df.columns and "volume" in df.columns:
        df["dollar_volume"] = df["close"] * df["volume"]
    else:
        df["dollar_volume"] = np.nan

    return df


def make_wide_matrices(bars_long: pd.DataFrame) -> dict[str, pd.DataFrame]:
    df = clean_bars_long(bars_long)

    matrices: dict[str, pd.DataFrame] = {}
    if df.empty:
        return matrices

    for field in ["open", "high", "low", "close", "volume", "dollar_volume"]:
        if field in df.columns:
            mat = (
                df.pivot(index="date", columns="ticker_id", values=field)
                  .sort_index()
                  .sort_index(axis=1)
            )
            matrices[field] = mat

    return matrices



def make_hdf_safe_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert pandas extension dtypes to HDF/PyTables-safe dtypes.

    PyTables cannot write pandas nullable extension arrays such as Int64/IntegerArray
    in fixed format. This helper converts:
    - nullable integer columns to int64 if no NA, otherwise float64
    - nullable boolean columns to bool if no NA, otherwise object
    - string/category/object-like columns to plain object strings where needed
    """
    if df is None or df.empty:
        return df

    out = df.copy()

    for col in out.columns:
        s = out[col]

        # Pandas extension dtypes: Int64, boolean, string[python], etc.
        if pd.api.types.is_extension_array_dtype(s.dtype):
            if pd.api.types.is_integer_dtype(s.dtype):
                if s.isna().any():
                    out[col] = s.astype("float64")
                else:
                    out[col] = s.astype("int64")

            elif pd.api.types.is_bool_dtype(s.dtype):
                if s.isna().any():
                    out[col] = s.astype("object")
                else:
                    out[col] = s.astype("bool")

            else:
                out[col] = s.astype("object")

        # Category is not always safe in mixed metadata frames.
        elif pd.api.types.is_categorical_dtype(s.dtype):
            out[col] = s.astype("object")

    return out


def save_metadata_pickle(df: pd.DataFrame, path: Path) -> None:
    """
    Save metadata exactly as pandas sees it. This is safer than HDF for mixed dtypes.
    """
    if df is not None and not df.empty:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(path)



def save_dataset(
    bars_long: pd.DataFrame,
    contracts_df: pd.DataFrame,
    discovery_errors_df: pd.DataFrame | None = None,
    fetch_errors_df: pd.DataFrame | None = None,
    out_h5: Path = OUT_H5,
) -> dict[str, pd.DataFrame]:
    """
    Save all outputs.

    Important implementation detail:
    - Raw bars and metadata are saved as pickle/CSV.
    - HDF is mainly for numeric research matrices.
    - Metadata frames are converted through make_hdf_safe_df() before HDF write
      to avoid PyTables errors with pandas nullable Int64/IntegerArray dtypes.
    """
    bars_long = clean_bars_long(bars_long)
    matrices = make_wide_matrices(bars_long)

    # Exact pandas-native outputs
    if not bars_long.empty:
        bars_long.to_pickle(OUT_LONG_PICKLE)

    if contracts_df is not None and not contracts_df.empty:
        contracts_df.to_csv(OUT_CONTRACTS_CSV, index=False)
        save_metadata_pickle(contracts_df, DATA_DIR / "ibkr_euronext_etf_contracts.pkl")

    if discovery_errors_df is not None and not discovery_errors_df.empty:
        discovery_errors_df.to_csv(OUT_DISCOVERY_ERRORS_CSV, index=False)
        save_metadata_pickle(discovery_errors_df, DISCOVERY_DIR / "ibkr_euronext_etf_discovery_errors.pkl")

    if fetch_errors_df is not None and not fetch_errors_df.empty:
        fetch_errors_df.to_csv(OUT_FETCH_ERRORS_CSV, index=False)
        save_metadata_pickle(fetch_errors_df, DATA_DIR / "ibkr_euronext_etf_fetch_errors.pkl")

    # HDF: store numeric matrices and HDF-safe metadata.
    with pd.HDFStore(out_h5, mode="w") as store:
        if not bars_long.empty:
            # bars_long is useful, but mixed object columns can be fragile.
            # We save a safe copy in HDF and the exact original as pickle.
            store.put("etf/bars", make_hdf_safe_df(bars_long), format="fixed")

        if contracts_df is not None and not contracts_df.empty:
            store.put("etf/contracts", make_hdf_safe_df(contracts_df), format="fixed")

        if discovery_errors_df is not None and not discovery_errors_df.empty:
            store.put("etf/discovery_errors", make_hdf_safe_df(discovery_errors_df), format="fixed")

        if fetch_errors_df is not None and not fetch_errors_df.empty:
            store.put("etf/fetch_errors", make_hdf_safe_df(fetch_errors_df), format="fixed")

        for field, mat in matrices.items():
            store.put(f"etf/{field}", mat, format="fixed")

    print("\n[SAVED]")
    print(f"Long bars:   {OUT_LONG_PICKLE}")
    print(f"Contracts:   {OUT_CONTRACTS_CSV}")
    print(f"HDF dataset: {out_h5}")

    for field, mat in matrices.items():
        print(f"{field:14s}: shape={mat.shape}")

    if not bars_long.empty:
        summary = (
            bars_long.groupby("ticker_id")
            .agg(
                start=("date", "min"),
                end=("date", "max"),
                n=("date", "size"),
                currency=("currency", "first"),
                whatToShow=("whatToShow", "first"),
                name=("longName", "first"),
                seed_name=("seed_name", "first"),
                seed_market=("seed_market", "first"),
                has_euronext_venue=("has_euronext_venue", "first"),
            )
            .sort_values(["n", "ticker_id"], ascending=[False, True])
        )
        summary.to_csv(OUT_QUALITY_CSV)
        print(f"Quality:     {OUT_QUALITY_CSV}")

    return matrices



def load_price_matrix(
    h5_path: str | Path = OUT_H5,
    min_obs_ratio: float = 0.40,
    start: str | None = None,
    end: str | None = None,
    ffill_limit: int = 5,
    keep_missing: bool = True,
) -> pd.DataFrame:
    prices = pd.read_hdf(h5_path, "etf/close")
    prices = prices.sort_index()

    if start is not None:
        prices = prices.loc[prices.index >= pd.Timestamp(start)]

    if end is not None:
        prices = prices.loc[prices.index <= pd.Timestamp(end)]

    # 删除全为空的日期
    prices = prices.dropna(axis=0, how="all")

    # 根据每列有效样本数筛选，而不是要求全程无缺失
    min_obs = int(len(prices) * min_obs_ratio)
    prices = prices.dropna(axis=1, thresh=min_obs)

    # 只向前填补短缺口，不填补上市前缺失
    prices = prices.ffill(limit=ffill_limit)

    if not keep_missing:
        # 只有你真的需要完整矩阵时才打开这个
        prices = prices.dropna(axis=1)

    return prices


def load_volume_matrix(
    h5_path: str | Path = OUT_H5,
    min_obs_ratio: float = 0.70,
    start: str | None = None,
    end: str | None = None,
    ffill_limit: int = 5,
) -> pd.DataFrame:
    volume = pd.read_hdf(h5_path, "etf/volume")
    volume = volume.sort_index()

    if start is not None:
        volume = volume.loc[volume.index >= pd.Timestamp(start)]

    if end is not None:
        volume = volume.loc[volume.index <= pd.Timestamp(end)]

    min_obs = int(len(volume) * min_obs_ratio)
    volume = volume.dropna(axis=1, thresh=min_obs)
    volume = volume.ffill(limit=ffill_limit)
    volume = volume.dropna(axis=1)

    return volume


# ============================================================
# 8. Notebook-friendly main
# ============================================================

def run_notebook(
    seed_file: str | Path | None = None,
    currencies: str | list[str] | None = "EUR",
    max_seed_items: int | None = 50,
    max_fetch_items: int | None = 20,
    overwrite_discovery: bool = False,
    overwrite_bars: bool = False,
    filter_research_etfs: bool = True,
    prefer_euronext_venue: bool = True,
    host: str = HOST,
    port: int = PORT,
    client_id: int = CLIENT_ID,
    readonly: bool = True,
    call_setup_loop: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Notebook entry point.

    Recommended first cell:
        setup_ib_insync_for_notebook()

    Test run:
        seed, contracts, bars, errors = run_notebook(
            seed_file="Euronext_Trackers.csv",
            max_seed_items=50,
            max_fetch_items=20,
            overwrite_discovery=True,
            overwrite_bars=True,
            call_setup_loop=False,
        )
    """
    if call_setup_loop:
        setup_ib_insync_for_notebook()

    seed = build_seed(
        seed_file=seed_file,
        currencies=currencies,
        use_bootstrap_if_no_file=True,
    )

    if filter_research_etfs:
        seed = filter_for_research_etfs(seed)

    ib = connect_ib(
        host=host,
        port=port,
        client_id=client_id,
        readonly=readonly,
    )

    try:
        contracts_df, all_candidates_df, discovery_errors_df = discover_contracts_for_seed(
            ib=ib,
            seed=seed,
            currencies=currencies,
            max_items=max_seed_items,
            overwrite_discovery=overwrite_discovery,
            prefer_euronext_venue=prefer_euronext_venue,
        )

        bars_long, fetch_errors_df = collect_historical_bars(
            ib=ib,
            contracts_df=contracts_df,
            overwrite_bars=overwrite_bars,
            max_items=max_fetch_items,
        )

    finally:
        disconnect_ib(ib)

    save_dataset(
        bars_long=bars_long,
        contracts_df=contracts_df,
        discovery_errors_df=discovery_errors_df,
        fetch_errors_df=fetch_errors_df,
    )

    return seed, contracts_df, bars_long, fetch_errors_df


if __name__ == "__main__":
    setup_ib_insync_for_notebook()
    seed, contracts_df, bars_long, errors_df = run_notebook(
        seed_file="Euronext_Trackers.csv",
        currencies="EUR",
        max_seed_items=None,
        max_fetch_items=None,
        overwrite_discovery=True,
        overwrite_bars=True,
        filter_research_etfs=True,
        prefer_euronext_venue=True,
        client_id=1,
        call_setup_loop=False,
    )