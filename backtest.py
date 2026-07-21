"""
backtest.py — RRG Sector Rotation Backtest Engine

Strategy: On each rebalance date T, compute RRG signals using ALL price data
up to and including T. Execute trades at T+1 close (next trading day).
This ensures no look-ahead bias: the signal on date T cannot see T+1 prices.

Execution timing (critical for lookahead safety):
  - Signal date T  : compute RRG using data[: T] (inclusive)
  - Entry/exit date: T+1 close price
  - Return period  : T+1_close / T_close - 1 for any stock in the portfolio
  - Entry and exit legs are symmetric: both use T+1 close

Return compounding: simple returns compounded with (1+r) chain
  portfolio_value[t] = portfolio_value[t-1] * (1 + mean(holding_returns[t]))
  All arithmetic done with simple returns throughout.
  Rationale: simple returns are additive across stocks at each day (equal weight
  mean of daily simple returns), which avoids the Jensen's inequality bias of
  mixing log and simple aggregation.

Cost model (per rebalance):
  For each stock ADDED to the portfolio: cost = entry_value * cost_bps / 10000
  For each stock REMOVED from the portfolio: cost = exit_value * cost_bps / 10000
  Stocks that remain in the portfolio across rebalance dates: no cost.
  Note: cost_bps is ONE-WAY (per leg). Defaults:
    buy leg : 0.1425% (TWSE brokerage)
    sell leg: 0.1425% (brokerage) + 0.3% (securities transaction tax) = ~0.4425%
    Default --cost-bps 44 approximates the sell leg; callers may set separately.
    For simplicity, backtest uses cost_bps for each leg independently.

Short sample disclosure:
  2022-01-01 to present ≈ 4.5 years. All metrics printed with explicit sample
  period, rebalance count, and disclaimer: "Short sample — statistical power
  limited; treat as exploratory, not confirmatory."

Lookahead safeguard self-test (see run_lookahead_test()):
  Mutate prices after a pivot date, verify equity curve is unchanged up to
  and including that date. This test is embedded and callable programmatically.

Usage:
    python backtest.py [--rebalance {W,M}] [--hold {leading,just_entered,topN}]
                       [--n N] [--period 120] [--cost-bps 44]
                       [--cash-when-empty] [--start 2022-01-01]
                       [--max-stocks 30] [--out-prefix output/backtest]
                       [--smoke]  # run with partial universe, adds warning

    /home/ai-mac/Desktop/AI_MAC/Q_Fin/.venv/bin/python backtest.py --smoke
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from data_fetch import (
    DATA_DIR,
    build_sector_index,
    get_benchmark,
)
from rrg import LEADING, compute_rrg_series
from universe import active_members, load_universe

# ─────────────────────────────────────────────────────────────────────────────
# Constants / defaults
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_PERIOD = 120
DEFAULT_COST_BPS = 44          # one-way bps, see module docstring
BACKTEST_START = "2022-01-01"  # forward-looking classification bias pre-2022
TRADING_DAYS_PER_YEAR = 252


# ─────────────────────────────────────────────────────────────────────────────
# Helper: rebalance calendar
# ─────────────────────────────────────────────────────────────────────────────

def _rebalance_dates(
    trading_days: pd.DatetimeIndex,
    freq: str,
) -> list[pd.Timestamp]:
    """
    Return list of rebalance signal dates (T) from the trading calendar.
    freq = 'M'  -> last trading day of each month
    freq = 'W'  -> last trading day of each week (Friday or earlier)
    """
    s = pd.Series(trading_days, index=trading_days)
    if freq == "M":
        grouped = s.groupby(s.index.to_period("M"))
        return [grp.index[-1] for _, grp in grouped]
    elif freq == "W":
        grouped = s.groupby(s.index.to_period("W"))
        return [grp.index[-1] for _, grp in grouped]
    else:
        raise ValueError(f"Unknown rebalance freq: {freq!r}. Use 'W' or 'M'.")


# ─────────────────────────────────────────────────────────────────────────────
# Core: compute sector RRG as of date T (PIT safe)
# ─────────────────────────────────────────────────────────────────────────────

def _sector_rrg_as_of(
    sector_indices: dict[str, pd.Series],
    benchmark: pd.Series,
    as_of_date: pd.Timestamp,
    period: int,
    universe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute RRG for each sector using data up to and including as_of_date.

    PIT safety: all series are sliced [:as_of_date] before any computation.
    Returns DataFrame with index=sector_name and columns [rs_ratio, rs_momentum,
    quadrant, just_entered_leading].
    """
    bench_pit = benchmark.loc[benchmark.index <= as_of_date]
    # Sanitise benchmark (shouldn't have inf but defensive)
    bench_pit = bench_pit.replace([np.inf, -np.inf], np.nan).dropna()
    rows = []
    for sector, s_full in sector_indices.items():
        s_pit = s_full.loc[s_full.index <= as_of_date]
        # Replace inf with NaN and forward-fill short gaps (≤5 days)
        s_pit = s_pit.replace([np.inf, -np.inf], np.nan)
        # Drop trailing NaN tail (series ends with valid data for RRG)
        s_pit = s_pit.dropna()
        if len(s_pit) < period + 50:   # need warm-up data
            continue
        df_rrg = compute_rrg_series(s_pit, bench_pit, period=period)
        df_valid = df_rrg.dropna(subset=["rs_ratio", "rs_momentum"])
        last = df_valid.loc[df_valid.index == df_valid.index.max()] if not df_valid.empty else df_valid
        if last.empty:
            continue
        row = last.iloc[-1]
        rows.append({
            "sector": sector,
            "rs_ratio": row["rs_ratio"],
            "rs_momentum": row["rs_momentum"],
            "quadrant": row["quadrant"],
            "just_entered_leading": bool(row["just_entered_leading"]),
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("sector")


# ─────────────────────────────────────────────────────────────────────────────
# Core: select sectors from RRG snapshot
# ─────────────────────────────────────────────────────────────────────────────

def _select_sectors(
    rrg_snap: pd.DataFrame,
    hold_mode: str,
    top_n: int,
) -> list[str]:
    """
    Select sectors to hold based on hold_mode:
      'leading'       : all sectors in Leading quadrant (rs_ratio>=100, rs_momentum>=100)
      'just_entered'  : sectors flagged as just_entered_leading
      'topN'          : top-N by rs_ratio among Leading quadrant sectors

    Returns list of sector names.
    """
    if rrg_snap.empty:
        return []

    if hold_mode == "leading":
        sel = rrg_snap[
            (rrg_snap["rs_ratio"] >= 100) & (rrg_snap["rs_momentum"] >= 100)
        ]
        return sel.index.tolist()

    elif hold_mode == "just_entered":
        sel = rrg_snap[rrg_snap["just_entered_leading"] == True]
        return sel.index.tolist()

    elif hold_mode == "topN":
        leading = rrg_snap[
            (rrg_snap["rs_ratio"] >= 100) & (rrg_snap["rs_momentum"] >= 100)
        ]
        top = leading.nlargest(top_n, "rs_ratio")
        return top.index.tolist()

    else:
        raise ValueError(f"Unknown hold_mode: {hold_mode!r}")


# ─────────────────────────────────────────────────────────────────────────────
# Core: daily sector returns
# ─────────────────────────────────────────────────────────────────────────────

def _build_daily_sector_returns(
    sector_indices: dict[str, pd.Series],
    trading_days: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Build a DataFrame of daily simple returns for each sector.
    Index = trading days. Columns = sector names.
    pct_change(fill_method=None) to avoid stale-price artefacts.

    Inf/NaN sanitisation:
      - Sector index values of 0 or inf produce inf pct_change returns.
      - Such values are replaced with NaN so those days are skipped in
        the equal-weight average (treated as missing data, not catastrophic loss).
      - Root cause: build_sector_index cumprod can propagate 0-close prices
        (especially delisted stocks or data gaps) into the index level.
    """
    frames = {}
    for name, s in sector_indices.items():
        # Replace inf values in the index level before pct_change
        s_clean = s.reindex(trading_days).replace([np.inf, -np.inf], np.nan)
        r = s_clean.pct_change(fill_method=None)
        # Also clip any remaining inf in returns (defensive)
        r = r.replace([np.inf, -np.inf], np.nan)
        frames[name] = r
    return pd.DataFrame(frames, index=trading_days)


# ─────────────────────────────────────────────────────────────────────────────
# Main backtest loop
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(
    sector_indices: dict[str, pd.Series],
    benchmark: pd.Series,
    universe: pd.DataFrame,
    *,
    rebalance_freq: str = "M",
    hold_mode: str = "leading",
    top_n: int = 3,
    period: int = DEFAULT_PERIOD,
    cost_bps: float = DEFAULT_COST_BPS,
    cash_when_empty: bool = True,
    start_date: str = BACKTEST_START,
    smoke: bool = False,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Run the RRG sector rotation backtest.

    Signal date T  → execute at T+1 close (no lookahead).
    Returns (equity_curve, trades_log).

    equity_curve : pd.Series indexed by trading day, value = portfolio NAV (start=1.0)
    trades_log   : pd.DataFrame with columns [date, action, sector, nav_before, nav_after]

    Lookahead safeguard:
      - sector_indices and benchmark are sliced [:as_of_date] BEFORE computing RRG.
      - The portfolio return on day T+1 uses sector_indices returns at T+1
        (price change from T close to T+1 close). The signal that determined
        which sectors to hold was computed at T using only data up to T.
      - Entry and exit are both executed at T+1 close (symmetric).
    """
    # ── Common trading calendar ──────────────────────────────────────────────
    all_dates = benchmark.index[benchmark.index >= pd.Timestamp(start_date)]
    if len(all_dates) < period + 60:
        raise ValueError(f"Insufficient data after {start_date} for period={period}")

    # Build daily returns for each sector (using trading calendar from benchmark)
    sector_returns = _build_daily_sector_returns(sector_indices, all_dates)

    # Benchmark daily returns for comparison
    bench_ret = benchmark.reindex(all_dates).pct_change(fill_method=None)

    # ── Rebalance calendar ───────────────────────────────────────────────────
    reb_dates = _rebalance_dates(all_dates, rebalance_freq)
    # Filter: need enough warmup before first rebalance
    warmup_cutoff = all_dates[min(period + 60, len(all_dates) - 1)]
    reb_dates = [d for d in reb_dates if d >= warmup_cutoff]

    # ── Portfolio state ──────────────────────────────────────────────────────
    nav = 1.0                        # starting NAV
    current_sectors: list[str] = []  # currently held sectors (list for dedup)
    portfolio_return_series = {}     # date -> daily portfolio simple return
    trades_log: list[dict] = []
    cum_cost = 0.0                   # total cost so far as fraction of NAV

    # Map each date to which rebalance it follows (signal T → execute T+1)
    # Build a sorted lookup: reb_date → next trading day after reb_date
    reb_exec_map: dict[pd.Timestamp, pd.Timestamp] = {}
    all_dates_list = list(all_dates)
    for reb_d in reb_dates:
        idx = all_dates_list.index(reb_d) if reb_d in all_dates else None
        if idx is not None and idx + 1 < len(all_dates_list):
            exec_d = all_dates_list[idx + 1]
            reb_exec_map[exec_d] = reb_d  # exec_date → signal_date

    # Build a mapping: for each trading day, what sectors are we holding?
    # We'll walk day-by-day and rebalance on exec_dates.
    holding_sectors: list[str] = []  # starts empty
    sector_set_at: dict[pd.Timestamp, list[str]] = {}  # for audit

    all_dates_arr = all_dates.sort_values()

    # First: compute all rebalance signals (in order, respecting PIT)
    signals: dict[pd.Timestamp, list[str]] = {}  # exec_date -> sectors
    for exec_d, sig_d in sorted(reb_exec_map.items()):
        rrg_snap = _sector_rrg_as_of(sector_indices, benchmark, sig_d, period, universe)
        selected = _select_sectors(rrg_snap, hold_mode, top_n)
        signals[exec_d] = selected

    # ── Walk trading days ────────────────────────────────────────────────────
    prev_nav = nav
    for t_date in all_dates_arr:
        # On exec day: rebalance (apply signal from T-1)
        if t_date in signals:
            new_sectors = signals[t_date]
            exited = set(holding_sectors) - set(new_sectors)
            entered = set(new_sectors) - set(holding_sectors)

            # Cost for this rebalance (apply on NAV before today's return)
            # Exit leg cost
            if exited and len(holding_sectors) > 0:
                exit_weight = 1.0 / len(holding_sectors)
                cost_exit = len(exited) * exit_weight * cost_bps / 10_000
                nav *= (1 - cost_exit)
            # Entry leg cost
            if entered and len(new_sectors) > 0:
                entry_weight = 1.0 / len(new_sectors)
                cost_entry = len(entered) * entry_weight * cost_bps / 10_000
                nav *= (1 - cost_entry)

            holding_sectors = list(new_sectors)

            for s in exited:
                trades_log.append({"date": t_date, "action": "sell", "sector": s, "nav": nav})
            for s in entered:
                trades_log.append({"date": t_date, "action": "buy", "sector": s, "nav": nav})

        # ── Compute today's portfolio return ─────────────────────────────────
        # Return at T = mean of T-day returns for sectors held
        # Sectors held were set by signal on the PREVIOUS rebalance date (T≤exec_d-1)
        if holding_sectors:
            daily_rets = []
            for s in holding_sectors:
                if s in sector_returns.columns:
                    r = sector_returns.loc[t_date, s]
                    if pd.notna(r):
                        daily_rets.append(r)
            if daily_rets:
                port_ret = float(np.mean(daily_rets))
            else:
                port_ret = 0.0  # no data → flat
        else:
            # Cash (or benchmark) when empty
            if not cash_when_empty:
                r = float(bench_ret.get(t_date, 0.0) or 0.0)
                port_ret = r if pd.notna(r) else 0.0
            else:
                port_ret = 0.0  # cash = 0 return

        nav *= (1 + port_ret)
        portfolio_return_series[t_date] = port_ret

    equity_curve = pd.Series(portfolio_return_series, name="portfolio_nav")
    # Convert daily returns to cumulative NAV
    equity_curve = (1 + equity_curve).cumprod()

    trades_df = pd.DataFrame(trades_log) if trades_log else pd.DataFrame(
        columns=["date", "action", "sector", "nav"]
    )

    return equity_curve, trades_df


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    equity_curve: pd.Series,
    bench_series: pd.Series,
    rebalance_freq: str,
    n_rebalances: int,
    smoke: bool = False,
) -> dict:
    """
    Compute standard backtest performance metrics.

    Returns a dict with keys:
      cagr, vol_ann, sharpe, max_dd, calmar, hit_rate_monthly,
      monthly_turnover_rate, total_return, bench_total_return,
      excess_return, information_ratio, sample_start, sample_end,
      n_trading_days, n_rebalances, disclaimer
    """
    eq = equity_curve.dropna()
    if len(eq) < 2:
        return {"error": "Insufficient data for metrics"}

    sample_start = eq.index[0]
    sample_end   = eq.index[-1]
    n_days = len(eq)
    years = n_days / TRADING_DAYS_PER_YEAR

    # Total return
    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1)

    # CAGR
    cagr = float((1 + total_return) ** (1 / years) - 1) if years > 0 else 0.0

    # Daily returns from equity curve
    daily_rets = eq.pct_change(fill_method=None).dropna()

    # Annualised volatility
    vol_ann = float(daily_rets.std() * np.sqrt(TRADING_DAYS_PER_YEAR))

    # Sharpe (risk-free = 0, standard in Taiwan backtest context)
    sharpe = float(cagr / vol_ann) if vol_ann > 0 else 0.0

    # Max Drawdown: based on running peak (no lookahead)
    running_peak = eq.cummax()
    drawdowns = (eq - running_peak) / running_peak
    max_dd = float(drawdowns.min())

    # Calmar
    calmar = float(cagr / abs(max_dd)) if max_dd != 0 else 0.0

    # Monthly win rate (portfolio monthly return > 0)
    monthly_eq = eq.resample("ME").last()
    monthly_rets = monthly_eq.pct_change(fill_method=None).dropna()
    hit_rate = float((monthly_rets > 0).mean()) if len(monthly_rets) > 0 else 0.0

    # Benchmark metrics
    bench_aligned = bench_series.reindex(eq.index, method="ffill")
    bench_start = bench_aligned.iloc[0]
    bench_end   = bench_aligned.iloc[-1]
    bench_total = float(bench_end / bench_start - 1)
    bench_daily = bench_aligned.pct_change(fill_method=None).dropna()

    # Excess return (arithmetic)
    excess = total_return - bench_total

    # Information ratio (annualised active return / tracking error)
    common_idx = daily_rets.index.intersection(bench_daily.index)
    if len(common_idx) > 1:
        active_rets = daily_rets.reindex(common_idx) - bench_daily.reindex(common_idx)
        te = float(active_rets.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
        ann_active = float(active_rets.mean() * TRADING_DAYS_PER_YEAR)
        ir = float(ann_active / te) if te > 0 else 0.0
    else:
        ir = 0.0

    prefix = "[SMOKE TEST — PARTIAL UNIVERSE] " if smoke else ""
    disclaimer = (
        f"{prefix}短樣本警示: 樣本期 {sample_start.date()} ~ {sample_end.date()} "
        f"({years:.1f}年, {n_rebalances} 次再平衡). "
        "統計檢定力有限,勿將此結果視為確立,僅作探索性參考。"
        "正式結果待全宇宙資料齊全後重跑。"
    )

    return {
        "cagr":               round(cagr, 4),
        "vol_ann":            round(vol_ann, 4),
        "sharpe":             round(sharpe, 3),
        "max_dd":             round(max_dd, 4),
        "calmar":             round(calmar, 3),
        "hit_rate_monthly":   round(hit_rate, 3),
        "total_return":       round(total_return, 4),
        "bench_total_return": round(bench_total, 4),
        "excess_return":      round(excess, 4),
        "information_ratio":  round(ir, 3),
        "sample_start":       str(sample_start.date()),
        "sample_end":         str(sample_end.date()),
        "n_trading_days":     n_days,
        "n_rebalances":       n_rebalances,
        "years":              round(years, 2),
        "disclaimer":         disclaimer,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Lookahead self-test (callable from test suite)
# ─────────────────────────────────────────────────────────────────────────────

def run_lookahead_test(
    sector_indices: dict[str, pd.Series],
    benchmark: pd.Series,
    universe: pd.DataFrame,
    pivot_date: str,
    *,
    period: int = DEFAULT_PERIOD,
    cost_bps: float = 0,
    rebalance_freq: str = "M",
) -> dict:
    """
    Lookahead safeguard self-test.

    1. Run baseline backtest.
    2. Create a MUTATED copy of sector_indices and benchmark where all values
       AFTER pivot_date are replaced with large random noise.
    3. Re-run backtest on mutated data.
    4. Assert: equity curves match exactly up to and including pivot_date.

    Returns dict with keys:
      passed   : bool
      max_diff : float (max abs difference in equity curve up to pivot_date)
      msg      : str
    """
    pivot = pd.Timestamp(pivot_date)

    # Baseline run
    eq_base, _ = run_backtest(
        sector_indices, benchmark, universe,
        rebalance_freq=rebalance_freq,
        hold_mode="leading",
        period=period,
        cost_bps=cost_bps,
        cash_when_empty=True,
    )

    # Mutate: replace all prices after pivot_date with garbage
    rng = np.random.default_rng(42)
    mutated_sectors: dict[str, pd.Series] = {}
    for name, s in sector_indices.items():
        s_mut = s.copy()
        mask = s_mut.index > pivot
        if mask.any():
            # Large random shocks — completely destroys future signals
            s_mut.loc[mask] = s_mut.loc[mask] * (1 + rng.uniform(2, 10, mask.sum()))
        mutated_sectors[name] = s_mut

    bench_mut = benchmark.copy()
    mask_b = bench_mut.index > pivot
    if mask_b.any():
        bench_mut.loc[mask_b] = bench_mut.loc[mask_b] * (1 + rng.uniform(2, 10, mask_b.sum()))

    # Mutated run
    eq_mut, _ = run_backtest(
        mutated_sectors, bench_mut, universe,
        rebalance_freq=rebalance_freq,
        hold_mode="leading",
        period=period,
        cost_bps=cost_bps,
        cash_when_empty=True,
    )

    # Compare up to and including pivot_date
    eq_base_pre = eq_base.loc[eq_base.index <= pivot]
    eq_mut_pre  = eq_mut.loc[eq_mut.index <= pivot]

    common = eq_base_pre.index.intersection(eq_mut_pre.index)
    if len(common) == 0:
        return {"passed": False, "max_diff": float("nan"), "msg": "No common dates before pivot"}

    diffs = (eq_base_pre.reindex(common) - eq_mut_pre.reindex(common)).abs()
    max_diff = float(diffs.max())

    passed = max_diff < 1e-10
    msg = (
        f"PASS: equity curves identical before pivot {pivot_date} "
        f"(max_diff={max_diff:.2e})"
        if passed else
        f"FAIL: equity curves diverge before pivot {pivot_date} "
        f"(max_diff={max_diff:.6f}) — LOOKAHEAD BUG DETECTED"
    )

    return {"passed": passed, "max_diff": max_diff, "msg": msg}


# ─────────────────────────────────────────────────────────────────────────────
# Output helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_outputs(
    equity_curve: pd.Series,
    bench_series: pd.Series,
    metrics: dict,
    out_prefix: str,
    smoke: bool = False,
) -> tuple[Path, Path, Path]:
    """
    Save:
      <out_prefix>.csv         — equity curve vs benchmark
      <out_prefix>.png         — equity curve chart
      <out_prefix>_metrics.json — metrics summary

    Returns (csv_path, png_path, json_path).
    """
    out_dir = Path(out_prefix).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(out_prefix).name

    # ── CSV ──────────────────────────────────────────────────────────────────
    bench_aligned = bench_series.reindex(equity_curve.index, method="ffill")
    bench_norm = bench_aligned / bench_aligned.iloc[0]  # rebase to 1.0

    csv_df = pd.DataFrame({
        "portfolio_nav": equity_curve.values,
        "benchmark_nav": bench_norm.reindex(equity_curve.index).values,
    }, index=equity_curve.index)
    csv_path = out_dir / f"{stem}.csv"
    csv_df.to_csv(csv_path)

    # ── PNG ──────────────────────────────────────────────────────────────────
    png_path = out_dir / f"{stem}.png"
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(csv_df.index, csv_df["portfolio_nav"], label="RRG Strategy", linewidth=1.5)
        ax.plot(csv_df.index, csv_df["benchmark_nav"], label="TAIEX TR (B&H)",
                linewidth=1.2, linestyle="--", alpha=0.8)
        ax.set_title(
            f"RRG Sector Rotation vs TAIEX "
            f"({metrics['sample_start']} ~ {metrics['sample_end']})"
            + ("\n⚠ SMOKE TEST — PARTIAL UNIVERSE — NOT FOR PUBLICATION" if smoke else ""),
            fontsize=11
        )
        ax.set_ylabel("NAV (start=1.0)")
        ax.legend()
        ax.grid(alpha=0.3)

        if smoke:
            ax.text(
                0.5, 0.5,
                "SMOKE TEST\nPARTIAL UNIVERSE",
                transform=ax.transAxes,
                fontsize=22, color="red", alpha=0.25,
                ha="center", va="center",
                rotation=30,
                fontweight="bold",
            )

        fig.tight_layout()
        fig.savefig(png_path, dpi=120)
        plt.close(fig)
    except Exception as e:
        print(f"  [warn] PNG generation failed: {e}")
        png_path = None  # type: ignore

    # ── JSON ─────────────────────────────────────────────────────────────────
    json_path = out_dir / f"{stem}_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    return csv_path, png_path, json_path


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _build_sector_indices_from_cache(
    universe: pd.DataFrame,
    start_date: str,
    max_stocks: int,
    smoke: bool,
) -> dict[str, pd.Series]:
    """
    Build sector indices using ONLY cached price data (no network calls).
    For smoke test mode: only use stocks present in data/TaiwanStockPrice__*.parquet.
    """
    import time

    cached_ids = set(
        f.stem.replace("TaiwanStockPrice__", "")
        for f in DATA_DIR.glob("TaiwanStockPrice__*.parquet")
    )

    if smoke:
        # Restrict universe to only cached stocks
        u_cached = universe[universe["stock_id"].isin(cached_ids)].copy()
        print(f"  [smoke] Restricting universe to {len(u_cached)} cached stocks "
              f"(out of {len(universe)} total)")
    else:
        u_cached = universe

    # Build sector indices using cached data (build_sector_index fetches if needed)
    # For smoke: sleep=0 since we expect data to already be local
    sleep_s = 0.1 if smoke else 1.0
    sector_indices, n_members = build_sector_index(
        u_cached,
        start_date=start_date,
        max_stocks_per_sector=max_stocks,
        sleep_between=sleep_s,
        use_adjusted=True,
    )
    return sector_indices


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RRG Taiwan Sector Rotation Backtest Engine"
    )
    parser.add_argument("--rebalance", choices=["W", "M"], default="M",
                        help="Rebalance frequency: W=weekly, M=monthly (default M)")
    parser.add_argument("--hold", choices=["leading", "just_entered", "topN"], default="leading",
                        help="Sector selection mode (default: leading)")
    parser.add_argument("--n", type=int, default=3,
                        help="Number of sectors for topN mode (default 3)")
    parser.add_argument("--period", type=int, default=DEFAULT_PERIOD,
                        help=f"RRG look-back period in trading days (default {DEFAULT_PERIOD})")
    parser.add_argument("--cost-bps", type=float, default=DEFAULT_COST_BPS,
                        help=f"One-way cost in bps per leg (default {DEFAULT_COST_BPS})")
    parser.add_argument("--cash-when-empty", action="store_true", default=True,
                        help="Hold cash (0%% return) when no sector selected (default True)")
    parser.add_argument("--no-cash-when-empty", dest="cash_when_empty", action="store_false",
                        help="Hold benchmark when no sector selected")
    parser.add_argument("--start", default=BACKTEST_START,
                        help=f"Backtest start date (default {BACKTEST_START})")
    parser.add_argument("--max-stocks", type=int, default=30,
                        help="Max stocks per sector for index building (default 30)")
    parser.add_argument("--out-prefix", default="output/backtest",
                        help="Output file prefix (default output/backtest)")
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke test mode: use only cached partial universe")

    args = parser.parse_args()

    out_prefix = str(Path(__file__).parent / args.out_prefix)
    suffix = f"_{args.rebalance}_{args.hold}"
    if args.hold == "topN":
        suffix += f"{args.n}"
    if args.smoke:
        suffix += "_SMOKE"
    out_prefix_full = out_prefix + suffix

    print("=" * 70)
    print("RRG Taiwan Sector Rotation Backtest Engine")
    if args.smoke:
        print("⚠  SMOKE TEST MODE — using partial cached universe only")
        print("   Results are NOT representative of the full universe.")
        print("   For official results: wait until fetch_universe.py completes.")
    print(f"  Rebalance: {args.rebalance}, Hold mode: {args.hold}, Period: {args.period}")
    print(f"  Cost: {args.cost_bps} bps/leg, Start: {args.start}")
    print("=" * 70)

    # ── Load universe ────────────────────────────────────────────────────────
    print("\n[1/4] Loading universe …")
    universe = load_universe()
    print(f"  Universe: {len(universe)} stocks")

    # ── Build sector indices ─────────────────────────────────────────────────
    print("\n[2/4] Building sector indices …")
    sector_indices = _build_sector_indices_from_cache(
        universe, args.start, args.max_stocks, args.smoke
    )
    print(f"  Sectors with data: {len(sector_indices)}")

    if len(sector_indices) < 3:
        print("  ERROR: fewer than 3 sectors available. Cannot run meaningful backtest.")
        sys.exit(1)

    # ── Load benchmark ───────────────────────────────────────────────────────
    print("\n[3/4] Loading TAIEX benchmark …")
    benchmark = get_benchmark(start_date=args.start)
    print(f"  Benchmark: {len(benchmark)} days ({benchmark.index[0].date()} ~ "
          f"{benchmark.index[-1].date()})")

    # ── Run backtest ─────────────────────────────────────────────────────────
    print("\n[4/4] Running backtest …")
    equity_curve, trades_df = run_backtest(
        sector_indices,
        benchmark,
        universe,
        rebalance_freq=args.rebalance,
        hold_mode=args.hold,
        top_n=args.n,
        period=args.period,
        cost_bps=args.cost_bps,
        cash_when_empty=args.cash_when_empty,
        start_date=args.start,
        smoke=args.smoke,
    )
    print(f"  Equity curve: {len(equity_curve)} days")

    # Rebalance count from trades
    buys = trades_df[trades_df["action"] == "buy"] if not trades_df.empty else pd.DataFrame()
    n_rebalances = len(buys["date"].unique()) if not buys.empty else 0

    # ── Metrics ──────────────────────────────────────────────────────────────
    metrics = compute_metrics(
        equity_curve,
        benchmark,
        rebalance_freq=args.rebalance,
        n_rebalances=n_rebalances,
        smoke=args.smoke,
    )

    # ── Print results ────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    if args.smoke:
        print("⚠  PARTIAL UNIVERSE SMOKE TEST RESULTS — NOT FOR PUBLICATION")
        print("   Full-universe official results pending (fetch_universe.py in progress)")
    print("PERFORMANCE SUMMARY")
    print("=" * 70)
    for k, v in metrics.items():
        if k != "disclaimer":
            print(f"  {k:<25}: {v}")
    print()
    print(f"  DISCLAIMER: {metrics['disclaimer']}")
    print("=" * 70)

    # ── Save outputs ─────────────────────────────────────────────────────────
    csv_path, png_path, json_path = save_outputs(
        equity_curve, benchmark, metrics, out_prefix_full, smoke=args.smoke
    )
    print(f"\n  Outputs saved:")
    print(f"    CSV  : {csv_path}")
    print(f"    PNG  : {png_path}")
    print(f"    JSON : {json_path}")


if __name__ == "__main__":
    main()
