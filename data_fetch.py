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


def get_stock_adjusted_close(
    stock_id: str,
    start_date: str = "2022-01-01",
) -> pd.Series:
    """
    Return dividend-adjusted (total-return) daily close for one stock.

    Adjustment口徑: 「往前回推法」(Backward adjustment / chain-linked factor)
    ─────────────────────────────────────────────────────────────────────────
    每次除息日往前累乘調整因子,使歷史價格等效「股利再投入」序列。

    步驟:
      1. 取 TaiwanStockPrice 原始收盤 close[t]
      2. 取 TaiwanStockDividend:
           CashExDividendTradingDate   — 現金除息日
           CashEarningsDistribution    — 現金股利(每股,元)
           StockExDividendTradingDate  — 股票除息日
           StockEarningsDistribution   — 股票股利(每千股股數)
      3. 對每個除息事件計算調整因子 f:
           現金股利: f = (close_前一日 - cash_div) / close_前一日
                       等同於 close_前一日 / (close_前一日 + cash_div) 的倒數 approach
           股票股利: f = 1 / (1 + stock_div / 1000)
                       (stock_div 單位是每千股獲配股數)
           同日有多種分派則因子相乘。
      4. 從最新往最舊逐步累乘 factor,歷史 close 乘以累積 factor 得到還原價。
         最新一筆還原 close = 原始 close(factor=1)。

    無股利資料時: 直接回傳原始 close,並印出警告(已知偏誤,不拋例外)。

    Parameters
    ----------
    stock_id   : 股票代號,e.g. '2330'
    start_date : 資料起始日(YYYY-MM-DD)

    Returns
    -------
    pd.Series — 日期索引、還原收盤價;欄位 name = stock_id
    """
    # ─── 1. Raw close ───────────────────────────────────────────────────────
    raw = get_stock_close(stock_id, start_date)
    if raw.empty:
        return raw

    # ─── 2. Dividend data ───────────────────────────────────────────────────
    div_df = fetch_cached("TaiwanStockDividend", stock_id, start_date)

    if div_df.empty:
        print(f"  [adj] {stock_id}: no dividend data — returning unadjusted close (known bias)")
        return raw

    # Normalise column names (FinMind may vary casing)
    div_df.columns = [c.strip() for c in div_df.columns]

    # ─── 3. Build factor series ─────────────────────────────────────────────
    # Each entry: (date, factor)
    factor_events: dict[pd.Timestamp, float] = {}

    def _add_factor(date_str: str, f: float) -> None:
        try:
            dt = pd.Timestamp(date_str)
        except Exception:
            return
        if pd.isna(dt):
            return
        if dt not in factor_events:
            factor_events[dt] = 1.0
        factor_events[dt] *= f

    for _, row in div_df.iterrows():
        # Cash dividend
        try:
            ex_date_cash = str(row.get("CashExDividendTradingDate", ""))
            cash_div = float(row.get("CashEarningsDistribution", 0) or 0)
            if ex_date_cash and ex_date_cash not in ("nan", "None", "") and cash_div > 0:
                # Factor: price BEFORE ex-date was (P + D); after is P
                # To backward-adjust: multiply history by P/(P+D) for each prior point
                # We need close of ex_date - 1 business day, but we approximate with
                # ex_date's own raw close if available (close approximation).
                ex_ts = pd.Timestamp(ex_date_cash)
                # Find closest available close at or after ex_date
                available = raw[raw.index >= ex_ts]
                if available.empty:
                    continue
                close_ref = float(available.iloc[0])
                if close_ref <= 0:
                    continue
                # The stock dropped by cash_div on ex_date; prior close = close_ref + cash_div
                # Adjustment factor for all history before ex_date:
                # adj_price = raw_price * (close_ref / (close_ref + cash_div))
                f_cash = close_ref / (close_ref + cash_div)
                _add_factor(ex_date_cash, f_cash)
        except Exception:
            pass

        # Stock dividend
        try:
            ex_date_stock = str(row.get("StockExDividendTradingDate", ""))
            stock_div = float(row.get("StockEarningsDistribution", 0) or 0)
            if ex_date_stock and ex_date_stock not in ("nan", "None", "") and stock_div > 0:
                # stock_div = shares per 1000 shares
                # Effective multiplier on share count = 1 + stock_div/1000
                # Price is divided by same factor on ex-date
                # Backward adjust: history *= 1/(1 + stock_div/1000)
                f_stock = 1.0 / (1.0 + stock_div / 1000.0)
                _add_factor(ex_date_stock, f_stock)
        except Exception:
            pass

    if not factor_events:
        return raw

    # ─── 4. Apply cumulative backward adjustment ─────────────────────────────
    # Multi-event backward chain:
    #   Walk event dates from newest to oldest.
    #   For each event at ex_dt, accumulate a running cumulative factor.
    #   All close dates strictly before ex_dt are multiplied by the current
    #   cumulative factor.
    #
    # Example with two events at T2 > T1:
    #   - dates >= T2 : factor = 1.0   (unchanged)
    #   - T1 <= dates < T2 : factor = f2
    #   - dates < T1 : factor = f2 * f1
    #
    # This correctly preserves the total-return chain.
    close_adj = raw.copy().astype(float)
    event_dates_sorted = sorted(factor_events.keys(), reverse=True)  # newest first

    cum = 1.0
    for ex_dt in event_dates_sorted:
        f = factor_events[ex_dt]
        cum *= f
        mask = close_adj.index < ex_dt
        close_adj.loc[mask] = raw.loc[mask] * cum

    close_adj.name = stock_id
    return close_adj


def build_sector_index(
    universe: "pd.DataFrame",
    start_date: str = "2022-01-01",
    max_stocks_per_sector: int = 30,
    sleep_between: float = 1.0,
    use_adjusted: bool = True,
) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    """
    Build equal-weight total-return sector indices from point-in-time (PIT) constituents.

    Fixes P1-1 (報酬等權) and P1-2 (含息一致):

    P1-1 fix — Equal-weight RETURNS (not price levels):
      Each calendar day: compute pct_change per stock, then equal-weight average.
      Cumulate from start to get index rebase-100.
      Low-price stocks and high-price stocks contribute equally — no price-level bias.

    P1-2 fix — Dividend-adjusted (total-return) prices:
      Uses get_stock_adjusted_close() so stock returns include cash/stock dividends,
      consistent with TAIEX TotalReturnIndex used as benchmark.
      Docstring: sector index = adjusted-price equal-weight returns, benchmark = TotalReturn TAIEX.

    P2-1 — Coverage honesty:
      Returns n_members dict: industry -> pd.Series of actual constituent count per day.
      Caller should report actual daily count, not static total.

    PIT membership:
      If `universe` is provided with listing_proxy and delisting_date columns,
      each day only counts stocks that were listed (listing_proxy <= date)
      and not yet delisted (delisting_date is NaT or delisting_date > date).
      If universe lacks these columns, falls back to static membership.

    Parameters
    ----------
    universe          : DataFrame with columns stock_id, industry_category,
                        and optionally listing_proxy, delisting_date.
    start_date        : Earliest data to fetch.
    max_stocks_per_sector : Cap per sector (free-tier safety).
    sleep_between     : Seconds to sleep between API calls.
    use_adjusted      : If True, use get_stock_adjusted_close(); else use raw close.

    Returns
    -------
    (sector_indices, n_members)
      sector_indices : dict industry_name -> pd.Series (index rebase-100, date-indexed)
      n_members      : dict industry_name -> pd.Series (int count per date)
    """
    has_pit = "listing_proxy" in universe.columns and "delisting_date" in universe.columns

    industries = sorted(universe["industry_category"].unique())
    sector_indices: dict[str, pd.Series] = {}
    n_members_out: dict[str, pd.Series] = {}

    for industry in industries:
        members_info = universe[universe["industry_category"] == industry].copy()
        members_list = members_info["stock_id"].unique().tolist()
        members_list = members_list[:max_stocks_per_sector]

        # Fetch adjusted (or raw) close for each member
        price_data: dict[str, pd.Series] = {}
        for sid in members_list:
            if use_adjusted:
                s = get_stock_adjusted_close(sid, start_date)
            else:
                s = get_stock_close(sid, start_date)
            if not s.empty and len(s) > 50:
                price_data[sid] = s
            time.sleep(sleep_between)

        if not price_data:
            print(f"  [skip] {industry}: no data fetched")
            continue

        price_df = pd.concat(price_data, axis=1)
        price_df.columns = list(price_data.keys())

        # PIT mask: on each date, zero out members not yet listed or already delisted
        if has_pit:
            listing_map = members_info.set_index("stock_id")["listing_proxy"].to_dict()
            delisting_map = members_info.set_index("stock_id")["delisting_date"].to_dict()

            for date_idx in price_df.index:
                for sid in price_df.columns:
                    listing_d = listing_map.get(sid)
                    delisting_d = delisting_map.get(sid)
                    # Exclude if not yet listed
                    if pd.notna(listing_d) and pd.Timestamp(date_idx) < pd.Timestamp(listing_d):
                        price_df.loc[date_idx, sid] = float("nan")
                    # Exclude if already delisted
                    if pd.notna(delisting_d) and pd.Timestamp(date_idx) >= pd.Timestamp(delisting_d):
                        price_df.loc[date_idx, sid] = float("nan")

        # Count active members per day (P2-1 coverage honesty)
        n_active = price_df.notna().sum(axis=1)
        n_members_out[industry] = n_active.rename(industry)

        # Equal-weight return index (P1-1 fix):
        #   pct_change each stock → daily equal-weight mean return → cumproduct rebase-100
        returns = price_df.pct_change(fill_method=None)  # NaN for missing/no-data days
        eq_return = returns.mean(axis=1, skipna=True)
        # Rebase to 100 at start_date: cumulative product of (1 + daily_return)
        index_vals = (1 + eq_return.fillna(0)).cumprod() * 100
        # Set first point to 100 explicitly
        if not index_vals.empty:
            first_valid = index_vals.first_valid_index()
            if first_valid is not None:
                scale = 100.0 / index_vals[first_valid]
                index_vals = index_vals * scale

        index_vals.name = industry
        sector_indices[industry] = index_vals
        n_actual = int(n_active.max()) if not n_active.empty else 0
        print(f"  [ok] {industry}: {len(price_data)}/{len(members_list)} stocks fetched, "
              f"max daily members={n_actual}")

    return sector_indices, n_members_out


def build_sector_prices(
    stock_info: pd.DataFrame,
    start_date: str = "2022-01-01",
    max_stocks_per_sector: int = 30,
    sleep_between: float = 1.0,
) -> dict[str, pd.Series]:
    """
    DEPRECATED: Sector index built from equal-weighted average PRICE LEVEL.

    This function is retained for backward compatibility so run_rrg.py can still import it.
    It has two known biases:
      - High-price stocks dominate the average (P1-1: not fixed here)
      - Uses unadjusted close (P1-2: not fixed here)

    Use build_sector_index() for the corrected equal-weight RETURN index.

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
