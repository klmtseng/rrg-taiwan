"""
run_rrg.py — Main runner: fetch data → compute RRG → output CSV + PNG.

Usage:
    python run_rrg.py [--period 120] [--lookback 10] [--start 2022-01-01]
                      [--benchmark TAIEX] [--tail 8] [--force-refresh]

Outputs (written to output/):
    rrg_snapshot_<date>.csv  — full sector snapshot
    rrg_<date>.png           — RRG scatter with trailing path

XQ parameter equivalents:
    period=120  (JdK window, XQ uses 120-day)
    lookback=10 (「剛進入」look-back)
    benchmark   (加權指數 = TAIEX)
    weekly      (XQ is weekly; we work in daily then resample to weekly)
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # headless
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Add project root to path so rrg and data_fetch can be imported directly
sys.path.insert(0, str(Path(__file__).parent))

from data_fetch import (
    build_sector_prices,
    get_benchmark,
    get_stock_info,
)
from rrg import classify_quadrant, compute_rrg_series, just_entered_leading

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

QUADRANT_COLORS = {
    "領先": "#2ecc71",   # green
    "轉弱": "#e67e22",   # orange
    "落後": "#e74c3c",   # red
    "改善": "#3498db",   # blue
    "N/A":  "#999999",   # grey
}


# ─────────────────────────────────────────────────────────────────────────────
# Weekly resampling
# ─────────────────────────────────────────────────────────────────────────────

def to_weekly(s: pd.Series) -> pd.Series:
    """Resample daily close to weekly (last trading day of each week)."""
    return s.resample("W").last().dropna()


# ─────────────────────────────────────────────────────────────────────────────
# CSV output
# ─────────────────────────────────────────────────────────────────────────────

def build_snapshot(
    sector_prices: dict[str, pd.Series],
    benchmark: pd.Series,
    period: int,
    lookback: int,
    as_of_date: pd.Timestamp,
) -> pd.DataFrame:
    """Compute RRG for each sector and return a snapshot DataFrame."""
    rows = []
    for sector, prices in sector_prices.items():
        w_prices = to_weekly(prices)
        w_bench = to_weekly(benchmark)

        df = compute_rrg_series(w_prices, w_bench, period=period, lookback=lookback)
        df = df[df.index <= as_of_date]
        if df.empty:
            continue

        latest = df.iloc[-1]
        rows.append(
            {
                "sector": sector,
                "rs_ratio": round(float(latest["rs_ratio"]), 3),
                "rs_momentum": round(float(latest["rs_momentum"]), 3),
                "quadrant": latest["quadrant"],
                "just_entered_leading": bool(latest["just_entered_leading"]),
                "n_stocks": None,  # filled later
            }
        )
    return pd.DataFrame(rows).sort_values("rs_ratio", ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# PNG output
# ─────────────────────────────────────────────────────────────────────────────

def plot_rrg(
    sector_prices: dict[str, pd.Series],
    benchmark: pd.Series,
    period: int,
    lookback: int,
    as_of_date: pd.Timestamp,
    tail_weeks: int = 8,
    out_path: Path | None = None,
) -> Path:
    """Generate RRG scatter plot with trailing paths."""
    fig, ax = plt.subplots(figsize=(12, 10))

    # Quadrant backgrounds
    ax.axhline(100, color="black", lw=0.8, alpha=0.6)
    ax.axvline(100, color="black", lw=0.8, alpha=0.6)

    # Coloured quadrant regions (light fill)
    ax.fill_between([100, 130], [100, 100], [130, 130], color="#2ecc71", alpha=0.06)
    ax.fill_between([100, 130], [70, 70], [100, 100], color="#e67e22", alpha=0.06)
    ax.fill_between([70, 100], [70, 70], [100, 100], color="#e74c3c", alpha=0.06)
    ax.fill_between([70, 100], [100, 100], [130, 130], color="#3498db", alpha=0.06)

    for sector, prices in sector_prices.items():
        w_prices = to_weekly(prices)
        w_bench = to_weekly(benchmark)

        df = compute_rrg_series(w_prices, w_bench, period=period, lookback=lookback)
        df = df[df.index <= as_of_date].dropna(subset=["rs_ratio", "rs_momentum"])
        if len(df) < 2:
            continue

        tail = df.tail(tail_weeks + 1)
        xs = tail["rs_ratio"].values
        ys = tail["rs_momentum"].values

        latest_q = tail.iloc[-1]["quadrant"]
        color = QUADRANT_COLORS.get(latest_q, "#999999")
        jel = bool(tail.iloc[-1]["just_entered_leading"])

        # draw trail
        ax.plot(xs[:-1], ys[:-1], color=color, alpha=0.3, lw=1.2)
        # draw current point
        marker = "*" if jel else "o"
        ms = 14 if jel else 7
        ax.plot(xs[-1], ys[-1], marker=marker, color=color, ms=ms, zorder=5)

        # label
        ax.annotate(
            sector,
            xy=(xs[-1], ys[-1]),
            fontsize=6.5,
            xytext=(3, 3),
            textcoords="offset points",
            color=color,
        )

    # Quadrant labels
    ax.text(115, 128, "領先 Q1", fontsize=10, color="#2ecc71", alpha=0.8, ha="center")
    ax.text(115, 72, "轉弱 Q2", fontsize=10, color="#e67e22", alpha=0.8, ha="center")
    ax.text(85, 72, "落後 Q3", fontsize=10, color="#e74c3c", alpha=0.8, ha="center")
    ax.text(85, 128, "改善 Q4", fontsize=10, color="#3498db", alpha=0.8, ha="center")

    ax.set_xlabel("RS-Ratio (>100 = 相對強)", fontsize=11)
    ax.set_ylabel("RS-Momentum (>100 = 動能轉強)", fontsize=11)
    title_date = as_of_date.strftime("%Y-%m-%d")
    ax.set_title(f"台股產業 RRG  —  {title_date}\n(★ = 剛進入第一象限)", fontsize=13)
    ax.set_xlim(72, 128)
    ax.set_ylim(72, 128)
    ax.grid(True, alpha=0.15)

    # Legend
    patches = [
        mpatches.Patch(color=c, label=q, alpha=0.8)
        for q, c in QUADRANT_COLORS.items()
        if q != "N/A"
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=9)

    plt.tight_layout()
    if out_path is None:
        out_path = OUTPUT_DIR / f"rrg_{title_date}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Taiwan RRG — sector rotation snapshot")
    parser.add_argument("--period", type=int, default=120,
                        help="JdK RS-Ratio window in weeks (default 120 = ~120 weeks ≈ XQ param)")
    parser.add_argument("--lookback", type=int, default=10,
                        help="'Just entered leading' look-back in weeks (default 10)")
    parser.add_argument("--start", default="2021-01-01",
                        help="Data start date (YYYY-MM-DD, default 2021-01-01)")
    parser.add_argument("--tail", type=int, default=8,
                        help="Number of trailing weeks to show in plot (default 8)")
    parser.add_argument("--force-refresh", action="store_true",
                        help="Ignore parquet cache and re-fetch from FinMind")
    parser.add_argument("--max-stocks", type=int, default=15,
                        help="Max stocks per sector to fetch (default 15; free tier safe)")
    args = parser.parse_args()

    as_of_date = pd.Timestamp(date.today())
    today_str = date.today().strftime("%Y-%m-%d")

    print("=== Taiwan RRG Runner ===")
    print(f"Period: {args.period} weeks | Lookback: {args.lookback} weeks | As-of: {today_str}")
    print()

    # 1. Benchmark
    print("[1/4] Fetching TAIEX benchmark …")
    benchmark = get_benchmark(start_date=args.start)
    print(f"  TAIEX rows: {len(benchmark)}, date range: {benchmark.index[0].date()} → {benchmark.index[-1].date()}")

    # 2. Stock info
    print("[2/4] Fetching stock classification …")
    stock_info = get_stock_info()
    industries = sorted(stock_info["industry_category"].unique())
    print(f"  {len(industries)} industries, {len(stock_info)} stocks")

    # 3. Sector price series
    print(f"[3/4] Building sector prices (≤{args.max_stocks} stocks/sector) …")
    sector_prices = build_sector_prices(
        stock_info,
        start_date=args.start,
        max_stocks_per_sector=args.max_stocks,
        sleep_between=1.0,
    )
    print(f"  Built {len(sector_prices)} sector price series")

    if not sector_prices:
        print("ERROR: no sector prices built — check network / FinMind API")
        sys.exit(1)

    # 4. RRG snapshot
    print("[4/4] Computing RRG …")
    snap = build_snapshot(sector_prices, benchmark, args.period, args.lookback, as_of_date)

    # Add stock count
    for idx, row in snap.iterrows():
        s = row["sector"]
        n = len(stock_info[stock_info["industry_category"] == s])
        snap.at[idx, "n_stocks"] = n

    # CSV
    csv_path = OUTPUT_DIR / f"rrg_snapshot_{today_str}.csv"
    snap.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n  CSV → {csv_path}")

    # PNG
    png_path = plot_rrg(
        sector_prices, benchmark, args.period, args.lookback,
        as_of_date, tail_weeks=args.tail
    )
    print(f"  PNG → {png_path}")

    # Print results
    print("\n── RRG Snapshot (top rows) ─────────────────────────────────────────")
    print(snap.head(10).to_string(index=False))

    leading_jel = snap[snap["just_entered_leading"] == True]  # noqa: E712
    print("\n── 剛進入第一象限 (Just Entered Leading) ──────────────────────────────")
    if leading_jel.empty:
        print("  (none — no sector recently crossed into Q1)")
    else:
        print(leading_jel[["sector", "rs_ratio", "rs_momentum"]].to_string(index=False))

    print(f"\nDone. Output in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
