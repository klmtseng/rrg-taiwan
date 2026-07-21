"""
universe.py — Point-in-time 台股宇宙建構器

宇宙定義:
  - 當前上市 TWSE 股票(TaiwanStockInfo,type=twse,排除 ETF/ETN/Index 等)
  - TaiwanStockDelisting 下市股(補存活者偏誤)

輸出: data/universe.parquet
欄位:
  stock_id          : str
  stock_name        : str
  industry_category : str   ← 注意:此為 FinMind 當前分類快照,非歷史 PIT
  listing_proxy     : date  ← TaiwanStockPrice 最早有資料日(代理上市日;非真正 IPO 日)
  delisting_date    : date or None  ← 下市日;現存股為 None
  is_delisted       : bool

前視分類偏誤揭露:
  FinMind TaiwanStockInfo 僅提供當前 industry_category 快照,無歷史版本。
  2021 年 TWSE 產業分類改制後,新增「數位雲端」「綠能環保」等類別;
  用本欄位回測 2021 年前資料時,部分股票所屬類別於當時並不存在。
  回測期建議限定 2022-01-01 起,偏誤相對可控但仍存在,需在研究報告中誠實揭露。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from data_fetch import fetch_cached, get_stock_info, _cache_path, DATA_DIR

# Stocks must have listed from at least this date to be included in backtest universe
UNIVERSE_START = "2022-01-01"


def build_universe(
    start_date: str = UNIVERSE_START,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Build a point-in-time universe of Taiwan stocks.

    Returns a DataFrame with columns:
      stock_id, stock_name, industry_category, listing_proxy, delisting_date, is_delisted

    listing_proxy is the earliest date in TaiwanStockPrice (used as IPO-date proxy).
    delisting_date is from TaiwanStockDelisting (None for currently listed stocks).

    Note: industry_category is FinMind's current snapshot — forward-looking
    classification bias cannot be eliminated on the free tier.
    """
    print("[universe] Building stock universe …")

    # ── 1. Currently listed TWSE stocks ──────────────────────────────────────
    info = get_stock_info()  # already filtered to twse, excludes ETF/ETN/Index etc
    # Deduplicate: keep the most recent record per stock_id if multiple rows
    info_latest = (
        info.sort_values("date", ascending=False)
        .drop_duplicates(subset="stock_id", keep="first")
        [["stock_id", "stock_name", "industry_category"]]
        .copy()
    )
    info_latest["is_delisted"] = False
    info_latest["delisting_date"] = pd.NaT
    print(f"  Currently listed TWSE stocks: {len(info_latest)}")

    # ── 2. Delisted stocks (TaiwanStockDelisting) ────────────────────────────
    print("  Fetching TaiwanStockDelisting …")
    delisted_df = fetch_cached(
        "TaiwanStockDelisting",
        data_id="",
        start_date="2001-01-01",
        force_refresh=force_refresh,
    )

    if delisted_df.empty:
        print("  [warn] TaiwanStockDelisting returned empty — quota hit or dataset unavailable")
        print("         Proceeding with current-listings only universe")
        delisted_rows: pd.DataFrame = pd.DataFrame(
            columns=["stock_id", "stock_name", "industry_category", "is_delisted", "delisting_date"]
        )
    else:
        delisted_df["date"] = pd.to_datetime(delisted_df["date"])
        # Only include stocks delisted from start_date onwards (relevant to backtest window)
        delisted_rel = delisted_df[
            delisted_df["date"] >= pd.Timestamp(start_date)
        ].copy()
        # Deduplicate by stock_id (keep earliest delisting if multiple entries)
        delisted_rel = (
            delisted_rel.sort_values("date")
            .drop_duplicates(subset="stock_id", keep="first")
        )
        print(f"  Delisted stocks (delisting >= {start_date}): {len(delisted_rel)}")

        # Assign industry from current listed info where available; else "未知/已下市"
        id_to_industry = info_latest.set_index("stock_id")["industry_category"].to_dict()
        delisted_rows = pd.DataFrame({
            "stock_id": delisted_rel["stock_id"].values,
            "stock_name": delisted_rel["stock_name"].values,
            "industry_category": [
                id_to_industry.get(sid, "未知/已下市")
                for sid in delisted_rel["stock_id"]
            ],
            "is_delisted": True,
            "delisting_date": delisted_rel["date"].values,
        })

    # ── 3. Merge (current + delisted), remove duplicates ────────────────────
    # A stock delisted AFTER the start_date may also appear in TaiwanStockInfo
    # (if FinMind hasn't removed it yet). Prefer the delisted entry.
    universe = pd.concat(
        [info_latest, delisted_rows],
        ignore_index=True,
    )
    # Keep delisted record where both exist
    universe = universe.sort_values("is_delisted", ascending=False).drop_duplicates(
        subset="stock_id", keep="first"
    )
    universe = universe.reset_index(drop=True)

    # ── 4. Listing proxy: earliest TaiwanStockPrice date per stock ───────────
    print("  Inferring listing proxy from cached TaiwanStockPrice …")
    listing_proxies: dict[str, pd.Timestamp] = {}
    price_dir = DATA_DIR
    for parquet_file in sorted(price_dir.glob("TaiwanStockPrice__*.parquet")):
        sid = parquet_file.stem.replace("TaiwanStockPrice__", "")
        try:
            df = pd.read_parquet(parquet_file)
            if df.empty or "date" not in df.columns:
                continue
            earliest = pd.to_datetime(df["date"]).min()
            listing_proxies[sid] = earliest
        except Exception:
            pass
    print(f"  Listing proxies found for {len(listing_proxies)} stocks")

    universe["listing_proxy"] = universe["stock_id"].map(listing_proxies)
    universe["listing_proxy"] = pd.to_datetime(universe["listing_proxy"])
    universe["delisting_date"] = pd.to_datetime(universe["delisting_date"])

    # ── 5. Save ──────────────────────────────────────────────────────────────
    out_path = DATA_DIR / "universe.parquet"
    universe.to_parquet(out_path, index=False)

    n_listed = int((~universe["is_delisted"]).sum())
    n_delisted = int(universe["is_delisted"].sum())
    print(f"\n  Universe saved → {out_path}")
    print(f"  Total: {len(universe)} stocks  (現存: {n_listed}, 下市: {n_delisted})")

    return universe


def load_universe() -> pd.DataFrame:
    """Load pre-built universe from parquet (run build_universe first)."""
    path = DATA_DIR / "universe.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Universe not found at {path}. Run build_universe() or universe.py first."
        )
    df = pd.read_parquet(path)
    df["listing_proxy"] = pd.to_datetime(df["listing_proxy"])
    df["delisting_date"] = pd.to_datetime(df["delisting_date"])
    return df


def active_members(universe: pd.DataFrame, as_of_date: str | pd.Timestamp) -> pd.DataFrame:
    """
    Return stocks that were active (listed) on as_of_date.

    Point-in-time filter:
      - listing_proxy <= as_of_date  (has price data by that date)
      - delisting_date is NaT  OR  delisting_date > as_of_date
    """
    as_of = pd.Timestamp(as_of_date)
    mask_listed = (
        universe["listing_proxy"].notna()
        & (universe["listing_proxy"] <= as_of)
    )
    mask_not_delisted = (
        universe["delisting_date"].isna()
        | (universe["delisting_date"] > as_of)
    )
    return universe[mask_listed & mask_not_delisted].copy()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build Taiwan stock universe parquet")
    parser.add_argument("--start", default=UNIVERSE_START, help="Min relevant listing date")
    parser.add_argument("--force-refresh", action="store_true", help="Force re-fetch from FinMind")
    args = parser.parse_args()

    u = build_universe(start_date=args.start, force_refresh=args.force_refresh)
    print(u.head(5).to_string())
