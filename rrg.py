"""
rrg.py — Core RRG (Relative Rotation Graph) computation library.

Formula: MOFI RRG — recovered from mofiinvestment.com/tools/project_rx/ inline JS
(author註明與 rrg_export.xs XScript 完全相同; 2026-07-21).

Data frequency: DAILY (not weekly).  period=120 means 120 trading-day window.
momp (momentum look-back) is derived from MOMP table (日數), e.g. period=120 → momp=30.

Pipeline for one sector:
  rs[i]    = sector_close[i] / benchmark_close[i]          # raw relative strength
  ema[i]   = rs[i]*k + ema[i-1]*(1-k),  k=2/(period+1)    # ① EMA(period) pre-smooth
  ratio    = rollZ(ema, period)                             # ② RS-Ratio
  chg[i]   = ratio[i] - ratio[i-momp]                      # ③ momp-period difference
  mom      = rollZmom(chg, period)                          # ④ RS-Momentum

rollZ(a, n):
  out[i] = 100 + (a[i] - mean(window_n)) / std_sample(window_n)

rollZmom(a, n):
  out[i] = 100 + a[i] / std_sample(window_n)   # ← a[i] NOT subtracted by mean

Just-entered-leading (MOFI definition):
  取最後 12 點; 現在 x>=100 且 y>=100 且 最後 12 點的起點 x<100

Quadrants:
  Leading   : RS_Ratio >= 100  AND RS_Momentum >= 100
  Weakening : RS_Ratio >= 100  AND RS_Momentum <  100
  Lagging   : RS_Ratio <  100  AND RS_Momentum <  100
  Improving : RS_Ratio <  100  AND RS_Momentum >= 100
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# MOFI constants
# ─────────────────────────────────────────────────────────────────────────────

MOMP: dict[int, int] = {20: 5, 60: 15, 120: 30, 240: 60}
# momp for periods not in table: default to period // 4
_DEFAULT_MOMP_DIVISOR = 4


def _momp_for(period: int) -> int:
    """Return the momentum look-back (days) for the given period."""
    return MOMP.get(period, max(1, period // _DEFAULT_MOMP_DIVISOR))


# ─────────────────────────────────────────────────────────────────────────────
# Core math helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ema(series: np.ndarray, period: int) -> np.ndarray:
    """Wilder-style EMA with k=2/(period+1), initialised at first value."""
    k = 2.0 / (period + 1)
    out = np.empty_like(series, dtype=float)
    out[0] = series[0]
    for i in range(1, len(series)):
        out[i] = series[i] * k + out[i - 1] * (1.0 - k)
    return out


def _roll_z(a: np.ndarray, n: int) -> np.ndarray:
    """
    RS-Ratio normalisation:
      out[i] = 100 + (a[i] - mean(window)) / std_sample(window)
    Window = [i-n+1 .. i].  First n-1 values are NaN.
    """
    out = np.full(len(a), np.nan)
    for i in range(n - 1, len(a)):
        w = a[i - n + 1: i + 1]
        mu = np.mean(w)
        sigma = np.std(w, ddof=1)
        if sigma == 0:
            out[i] = np.nan
        else:
            out[i] = 100.0 + (a[i] - mu) / sigma
    return out


def _roll_z_mom(a: np.ndarray, n: int) -> np.ndarray:
    """
    RS-Momentum normalisation (MOFI: a[i] NOT subtracted by mean):
      out[i] = 100 + a[i] / std_sample(window)
    std is still computed from the full window (mean-centred internally), but
    the numerator is the raw a[i] — not demeaned.
    """
    out = np.full(len(a), np.nan)
    for i in range(n - 1, len(a)):
        w = a[i - n + 1: i + 1]
        sigma = np.std(w, ddof=1)
        if sigma == 0:
            out[i] = np.nan
        else:
            out[i] = 100.0 + a[i] / sigma
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def rrg_series(
    series: pd.Series,
    benchmark: pd.Series,
    period: int = 120,
) -> tuple[pd.Series, pd.Series]:
    """
    Compute MOFI RS-Ratio and RS-Momentum for *series* vs *benchmark*.

    Parameters
    ----------
    series    : daily close of the target (DatetimeIndex)
    benchmark : daily close of the benchmark (DatetimeIndex)
    period    : look-back window in trading days (default 120)

    Returns
    -------
    (rs_ratio_series, rs_momentum_series) — both pd.Series with same DatetimeIndex.
    """
    idx = series.index.intersection(benchmark.index)
    s = series.reindex(idx).astype(float).values
    b = benchmark.reindex(idx).astype(float).values

    # ① RS = target / benchmark; EMA(period) pre-smooth
    rs_raw = s / b
    ema = _ema(rs_raw, period)

    momp = _momp_for(period)

    # ② RS-Ratio = rollZ(ema, period)
    ratio_arr = _roll_z(ema, period)

    # ③ chg = ratio[i] - ratio[i - momp]
    chg = np.full(len(ratio_arr), np.nan)
    for i in range(momp, len(ratio_arr)):
        if not np.isnan(ratio_arr[i]) and not np.isnan(ratio_arr[i - momp]):
            chg[i] = ratio_arr[i] - ratio_arr[i - momp]

    # ④ RS-Momentum = rollZmom(chg, period)
    mom_arr = _roll_z_mom(chg, period)

    ratio_s = pd.Series(ratio_arr, index=idx, name="rs_ratio")
    mom_s = pd.Series(mom_arr, index=idx, name="rs_momentum")
    return ratio_s, mom_s


# ─────────────────────────────────────────────────────────────────────────────
# Kept for backward compat (wraps rrg_series)
# ─────────────────────────────────────────────────────────────────────────────

def rs_ratio(
    series: pd.Series,
    benchmark: pd.Series,
    period: int = 120,
) -> pd.Series:
    """Return RS-Ratio series (MOFI formula)."""
    r, _ = rrg_series(series, benchmark, period)
    return r


def rs_momentum(
    rs_ratio_series: pd.Series,
    period: int = 120,
    _benchmark: pd.Series | None = None,
) -> pd.Series:
    """
    NOTE: This function is kept for backward compatibility in tests.
    In the MOFI pipeline rs_momentum must be computed jointly with rs_ratio
    (it depends on intermediate chg values). Standalone call is a no-op stub
    that returns NaN-filled series to prevent silent misuse.
    Use compute_rrg_series() or rrg_series() instead.
    """
    return pd.Series(
        np.full(len(rs_ratio_series), np.nan),
        index=rs_ratio_series.index,
        name="rs_momentum",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Quadrant classification
# ─────────────────────────────────────────────────────────────────────────────

LEADING   = "領先"
WEAKENING = "轉弱"
LAGGING   = "落後"
IMPROVING = "改善"


def classify_quadrant(ratio: float, mom: float) -> str:
    """
    Map a single (RS-Ratio, RS-Momentum) point to one of the four quadrants.
    Returns one of: '領先', '轉弱', '落後', '改善', or 'N/A' when NaN.
    """
    if pd.isna(ratio) or pd.isna(mom):
        return "N/A"
    if ratio >= 100 and mom >= 100:
        return LEADING
    if ratio >= 100 and mom < 100:
        return WEAKENING
    if ratio < 100 and mom < 100:
        return LAGGING
    # ratio < 100 and mom >= 100
    return IMPROVING


# ─────────────────────────────────────────────────────────────────────────────
# "Just entered leading" detector  (MOFI definition)
# ─────────────────────────────────────────────────────────────────────────────

_JEL_TAIL = 12  # fixed 12-point window per MOFI JS annotation


def just_entered_leading(
    ratio_series: pd.Series,
    mom_series: pd.Series,
    lookback: int = _JEL_TAIL,   # kept for API compat; MOFI uses 12
) -> pd.Series:
    """
    MOFI definition (JS source, 2026-07-21):
      isTurningStrong: 現在 x>=100 且 y>=100,且最後 12 點起點 x<100.

    The `lookback` parameter is ignored; MOFI always uses 12 points.
    It is retained in the signature to avoid breaking callers.
    """
    tail_len = _JEL_TAIL
    ratio = ratio_series.values.astype(float)
    mom = mom_series.values.astype(float)
    n = len(ratio)

    out = np.zeros(n, dtype=bool)
    for i in range(n):
        cur_x = ratio[i]
        cur_y = mom[i]
        if np.isnan(cur_x) or np.isnan(cur_y):
            continue
        if cur_x >= 100 and cur_y >= 100:
            # tail = last 12 points ending at i (inclusive)
            start = max(0, i - tail_len + 1)
            tail_x = ratio[start: i + 1]
            # first point in this tail must have x < 100
            first_x = tail_x[0]
            if not np.isnan(first_x) and first_x < 100:
                out[i] = True

    return pd.Series(out, index=ratio_series.index, name="just_entered_leading")


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: compute RRG frame for a single sector
# ─────────────────────────────────────────────────────────────────────────────

def compute_rrg_series(
    sector_prices: pd.Series,
    benchmark_prices: pd.Series,
    period: int = 120,
    lookback: int = _JEL_TAIL,
) -> pd.DataFrame:
    """
    Full MOFI pipeline for one sector.

    Data frequency: DAILY.  period=120 means 120-day window.

    Returns a DataFrame with columns:
      rs_ratio, rs_momentum, quadrant, just_entered_leading
    """
    rr, rm = rrg_series(sector_prices, benchmark_prices, period)
    quad = pd.Series(
        [classify_quadrant(r, m) for r, m in zip(rr, rm)],
        index=rr.index,
        name="quadrant",
    )
    jel = just_entered_leading(rr, rm, lookback)

    return pd.concat([rr, rm, quad, jel], axis=1)
