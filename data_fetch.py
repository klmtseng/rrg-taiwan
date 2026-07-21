"""
data_fetch.py — FinMind data layer for rrg-taiwan.

Confirmed FinMind datasets (tested 2026-07-21):
  - TaiwanStockInfo        : industry classification, no data_id needed
  - TaiwanStockPrice       : daily OHLCV per stock, data_id = stock_id
  - TaiwanStockTotalReturnIndex : TAIEX total return index, data_id = 'TAIEX'

Cache: all raw fetches cached to rrg-taiwan/data/ as parquet files.
Naming: data/<dataset>__<data_id>.parquet
Never writes to Q_Fin cache.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

import pandas as pd

BASE_URL = "https://api.finmindtrade.com/api/v4/data"
SLEEP_S: float = 1.2
RETRIES: int = 2

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)


class FinMindError(RuntimeError):
    pass


def _fetch_raw(
    dataset: str,
    data_id: str = "",
    start_date: str = "2022-01-01",
) -> list[dict]:
    """Low-level fetch — no cache."""
    params: dict = {"dataset": dataset, "start_date": start_date}
    if data_id:
        params["data_id"] = data_id
    url = BASE_URL + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 rrg-taiwan/0.1"}
    )
    last_exc: Optional[Exception] = None
    for attempt in range(RETRIES + 1):
        if attempt > 0:
            backoff = SLEEP_S * (2 ** attempt)
            print(f"  [FinMind] retry {attempt}/{RETRIES} for {dataset}/{data_id}, waiting {backoff:.1f}s")
            time.sleep(backoff)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code == 402:
                # Free-tier quota exhausted — treat this stock as unavailable
                print(f"  [FinMind] 402 quota hit for {dataset}/{data_id} — skipping (free tier limit)")
                time.sleep(SLEEP_S)
                return []
            last_exc = exc
            time.sleep(SLEEP_S)
            continue
        except Exception as exc:
            last_exc = exc
            time.sleep(SLEEP_S)
            continue
        time.sleep(SLEEP_S)
        if body.get("status") != 200:
            raise FinMindError(
                f"FinMind {dataset}/{data_id}: status={body.get('status')!r}, msg={body.get('msg')!r}"
            )
        return body.get("data", [])
    raise last_exc  # type: ignore[misc]


def _cache_path(dataset: str, data_id: str) -> Path:
    safe_id = data_id.replace("/", "_") if data_id else "ALL"
    return DATA_DIR / f"{dataset}__{safe_id}.parquet"


def fetch_cached(
    dataset: str,
    data_id: str = "",
    start_date: str = "2022-01-01",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch + cache to parquet.  Returns a DataFrame."""
    cache = _cache_path(dataset, data_id)
    if cache.exists() and not force_refresh:
        return pd.read_parquet(cache)
    rows = _fetch_raw(dataset, data_id, start_date)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df.to_parquet(cache, index=False)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# High-level helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_benchmark(start_date: str = "2022-01-01") -> pd.Series:
    """
    Return TAIEX total-return index as a daily Series indexed by date.
    Dataset: TaiwanStockTotalReturnIndex / TAIEX
    Column 'price' is the index value.
    """
    df = fetch_cached("TaiwanStockTotalReturnIndex", "TAIEX", start_date)
    df["date"] = pd.to_datetime(df["date"])
    s = df.set_index("date")["price"].sort_index().astype(float)
    s.name = "TAIEX"
    return s


def get_stock_info() -> pd.DataFrame:
    """
    Return TaiwanStockInfo — used to group stocks by industry.
    Columns: industry_category, stock_id, stock_name, type, date.
    Filters to TWSE (type='twse') and excludes ETF/ETN/Index rows.
    """
    df = fetch_cached("TaiwanStockInfo", "", "2020-01-01")
    # keep TWSE stocks, drop meta-categories
    EXCLUDE = {"ETF", "ETN", "Index", "大盤", "存託憑證", "創新板股票", "創新版股票"}
    df = df[
        (df["type"] == "twse")
        & (~df["industry_category"].isin(EXCLUDE))
    ].copy()
    return df


def get_stock_close(stock_id: str, start_date: str = "2022-01-01") -> pd.Series:
    """
    Return daily close price for one stock, indexed by date.
    Uses unadjusted TaiwanStockPrice (no adj-close endpoint available on free tier).
    """
    df = fetch_cached("TaiwanStockPrice", stock_id, start_date)
    if df.empty:
        return pd.Series(dtype=float, name=stock_id)
    df["date"] = pd.to_datetime(df["date"])
    s = df.set_index("date")["close"].sort_index().astype(float)
    s.name = stock_id
    return s


def build_sector_prices(
    stock_info: pd.DataFrame,
    start_date: str = "2022-01-01",
    max_stocks_per_sector: int = 30,
    sleep_between: float = 1.0,
) -> dict[str, pd.Series]:
    """
    For each industry, fetch constituent stocks and compute an equal-weighted
    average daily close price (proxy for a sector index).

    Returns dict: industry_name -> pd.Series (daily price, date-indexed)

    Rate-limited: sleeps between API calls, limited to max_stocks_per_sector
    per industry to stay within free-tier limits.
    """
    industries = sorted(stock_info["industry_category"].unique())
    sector_prices: dict[str, pd.Series] = {}

    for industry in industries:
        members = (
            stock_info[stock_info["industry_category"] == industry]["stock_id"]
            .unique()
            .tolist()
        )
        # cap per sector
        members = members[:max_stocks_per_sector]

        closes: list[pd.Series] = []
        for sid in members:
            s = get_stock_close(sid, start_date)
            if not s.empty and len(s) > 50:
                closes.append(s)
            time.sleep(sleep_between)

        if not closes:
            print(f"  [skip] {industry}: no data fetched")
            continue

        combined = pd.concat(closes, axis=1)
        # equal-weight mean (ignore NaN so missing trading days don't zero out)
        avg = combined.mean(axis=1)
        avg.name = industry
        sector_prices[industry] = avg
        print(f"  [ok] {industry}: {len(closes)}/{len(members)} stocks")

    return sector_prices
