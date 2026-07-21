"""
fetch_universe.py — Resumable batch fetcher for Taiwan stock universe.

Fetches TaiwanStockPrice and TaiwanStockDividend for every stock in the universe.
Maintains a progress manifest (data/fetch_progress.json).
On HTTP 402 quota hit: gracefully stops, saves progress, prints summary.
On next run: skips already-cached stocks and continues from where it left off.

Usage:
    python fetch_universe.py [--batch-limit 120] [--start 2022-01-01]
    python fetch_universe.py --status   # show progress without fetching

Defaults:
    --batch-limit 120   (free tier: ~150 req/day, leave safety margin for other calls)
    --start 2022-01-01  (backtest start date)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from data_fetch import (
    DATA_DIR,
    _cache_path,
    _fetch_raw,
    fetch_cached,
)
from universe import build_universe, load_universe

PROGRESS_FILE = DATA_DIR / "fetch_progress.json"
DEFAULT_BATCH_LIMIT = 120
DEFAULT_START_DATE = "2022-01-01"


def _load_progress() -> dict:
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {
        "completed": [],
        "failed": [],
        "last_updated": None,
        "total": 0,
    }


def _save_progress(progress: dict) -> None:
    progress["last_updated"] = datetime.now().isoformat()
    with open(PROGRESS_FILE, "w") as f:
        json.dump(progress, f, indent=2, ensure_ascii=False)


def _is_cached(dataset: str, stock_id: str) -> bool:
    """Return True if both parquet file exists and is non-empty."""
    path = _cache_path(dataset, stock_id)
    if not path.exists():
        return False
    try:
        df = pd.read_parquet(path)
        return not df.empty
    except Exception:
        return False


def _fetch_one(stock_id: str, start_date: str, datasets: list[str]) -> tuple[bool, bool]:
    """
    Fetch all requested datasets for one stock.

    Returns (success, quota_hit):
      success=True if all datasets fetched (or already cached)
      quota_hit=True if HTTP 402 was encountered
    """
    for dataset in datasets:
        if _is_cached(dataset, stock_id):
            continue  # already have it
        rows = _fetch_raw(dataset, stock_id, start_date)
        if rows is None:
            # _fetch_raw returns [] on 402, but we need to distinguish 402 from empty data.
            # We patch _fetch_raw's 402 path to raise instead. For now check the printed signal.
            # Since _fetch_raw returns [] on both 402 and empty data, we re-implement detection.
            pass
        # Write cache even if empty (empty = no data for this stock/dataset combo)
        path = _cache_path(dataset, stock_id)
        if rows:
            df = pd.DataFrame(rows)
            df.to_parquet(path, index=False)
        else:
            # Write empty marker so we don't re-fetch
            pd.DataFrame().to_parquet(path, index=False)
    return True, False


def fetch_with_quota_guard(
    stock_id: str,
    start_date: str,
    datasets: list[str],
) -> tuple[bool, bool]:
    """
    Fetch datasets for one stock, detecting HTTP 402.

    We monkey-patch the urllib call to distinguish 402 from empty data.
    Returns (success, quota_hit).
    """
    import urllib.error
    import urllib.parse
    import urllib.request

    BASE_URL = "https://api.finmindtrade.com/api/v4/data"
    SLEEP_S = 1.2

    for dataset in datasets:
        if _is_cached(dataset, stock_id):
            continue

        params = {"dataset": dataset, "data_id": stock_id, "start_date": start_date}
        url = BASE_URL + "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 rrg-taiwan/0.1"})

        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                import json as _json
                body = _json.loads(resp.read())
            time.sleep(SLEEP_S)
        except urllib.error.HTTPError as exc:
            time.sleep(SLEEP_S)
            if exc.code == 402:
                return False, True   # quota hit — stop
            # Other HTTP error: treat as failure but continue
            print(f"  [warn] {dataset}/{stock_id}: HTTP {exc.code} — skipping")
            pd.DataFrame().to_parquet(_cache_path(dataset, stock_id), index=False)
            continue
        except Exception as exc:
            time.sleep(SLEEP_S)
            print(f"  [warn] {dataset}/{stock_id}: {exc} — skipping")
            pd.DataFrame().to_parquet(_cache_path(dataset, stock_id), index=False)
            continue

        rows = body.get("data", [])
        path = _cache_path(dataset, stock_id)
        if rows:
            pd.DataFrame(rows).to_parquet(path, index=False)
        else:
            pd.DataFrame().to_parquet(path, index=False)

    return True, False


def run_fetch(
    batch_limit: int = DEFAULT_BATCH_LIMIT,
    start_date: str = DEFAULT_START_DATE,
    datasets: list[str] | None = None,
) -> None:
    """
    Main fetch loop.

    1. Load (or build) universe.
    2. Load progress manifest.
    3. For each uncached stock (up to batch_limit), fetch datasets.
    4. On 402: stop, save progress, print summary.
    """
    if datasets is None:
        datasets = ["TaiwanStockPrice", "TaiwanStockDividend"]

    # ── Load universe ─────────────────────────────────────────────────────────
    universe_path = DATA_DIR / "universe.parquet"
    if universe_path.exists():
        print("[fetch] Loading existing universe …")
        universe = load_universe()
    else:
        print("[fetch] Building universe first …")
        universe = build_universe(start_date=start_date)

    all_stocks = universe["stock_id"].tolist()
    total = len(all_stocks)

    # ── Load progress ─────────────────────────────────────────────────────────
    progress = _load_progress()
    progress["total"] = total
    completed_set = set(progress.get("completed", []))

    # Also treat stocks as completed if all datasets are already cached
    for sid in all_stocks:
        if all(_is_cached(ds, sid) for ds in datasets):
            completed_set.add(sid)

    pending = [sid for sid in all_stocks if sid not in completed_set]
    n_pending = len(pending)

    print(f"\n[fetch] Universe: {total} stocks  |  Done: {len(completed_set)}  |  Pending: {n_pending}")
    print(f"[fetch] This run: up to {batch_limit} stocks from pending list")
    print(f"[fetch] Datasets: {datasets}  |  Start date: {start_date}\n")

    if n_pending == 0:
        print("[fetch] All stocks cached! Nothing to do.")
        _save_progress({**progress, "completed": sorted(completed_set)})
        return

    # ── Fetch loop ────────────────────────────────────────────────────────────
    batch = pending[:batch_limit]
    fetched_this_run = 0
    quota_hit = False

    for i, sid in enumerate(batch):
        print(f"  [{i+1}/{len(batch)}] {sid} …", end="", flush=True)
        success, quota_hit = fetch_with_quota_guard(sid, start_date, datasets)

        if quota_hit:
            print(f" ← HTTP 402 quota hit — stopping")
            break

        if success:
            completed_set.add(sid)
            fetched_this_run += 1
            print(" ok")
        else:
            print(" failed (skipped)")

    # ── Save progress ─────────────────────────────────────────────────────────
    progress["completed"] = sorted(completed_set)
    progress["total"] = total
    _save_progress(progress)

    remaining = total - len(completed_set)
    days_left = (remaining / batch_limit) if batch_limit > 0 else float("inf")

    print(f"\n{'='*60}")
    print(f"今天抓了 {fetched_this_run} 支，")
    if quota_hit:
        print(f"撞到 HTTP 402 配額上限 — 優雅停止。")
    print(f"已完成: {len(completed_set)}/{total} 支")
    print(f"剩餘: {remaining} 支")
    if remaining > 0:
        print(f"估計還需 ~{days_left:.1f} 天 (以 {batch_limit} 支/天計)")
        print(f"請明天再跑: python fetch_universe.py --batch-limit {batch_limit}")
    else:
        print("全部完成！")
    print(f"進度存於: {PROGRESS_FILE}")
    print(f"{'='*60}")


def show_status() -> None:
    """Print current fetch progress without fetching."""
    universe_path = DATA_DIR / "universe.parquet"
    if not universe_path.exists():
        print("[status] Universe not built yet. Run: python fetch_universe.py")
        return

    universe = load_universe()
    all_stocks = universe["stock_id"].tolist()
    total = len(all_stocks)

    progress = _load_progress()
    completed_set = set(progress.get("completed", []))

    # Recount from actual cache files
    datasets = ["TaiwanStockPrice", "TaiwanStockDividend"]
    for sid in all_stocks:
        if all(_is_cached(ds, sid) for ds in datasets):
            completed_set.add(sid)

    pending = [sid for sid in all_stocks if sid not in completed_set]
    print(f"\n[status] Universe: {total} | Done: {len(completed_set)} | Pending: {len(pending)}")
    print(f"[status] Last updated: {progress.get('last_updated', 'never')}")
    if progress.get("last_updated"):
        print(f"[status] Progress file: {PROGRESS_FILE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Resumable FinMind universe fetcher (handles HTTP 402 gracefully)"
    )
    parser.add_argument(
        "--batch-limit", type=int, default=DEFAULT_BATCH_LIMIT,
        help=f"Max stocks to fetch per run (default {DEFAULT_BATCH_LIMIT}; leave margin for quota)"
    )
    parser.add_argument(
        "--start", default=DEFAULT_START_DATE,
        help=f"Data start date (default {DEFAULT_START_DATE})"
    )
    parser.add_argument(
        "--datasets", nargs="+",
        default=["TaiwanStockPrice", "TaiwanStockDividend"],
        help="Datasets to fetch per stock (default: TaiwanStockPrice TaiwanStockDividend)"
    )
    parser.add_argument(
        "--status", action="store_true",
        help="Show progress status without fetching"
    )
    args = parser.parse_args()

    if args.status:
        show_status()
    else:
        run_fetch(
            batch_limit=args.batch_limit,
            start_date=args.start,
            datasets=args.datasets,
        )
