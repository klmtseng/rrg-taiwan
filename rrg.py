"""
rrg.py — Core RRG (Relative Rotation Graph) computation library.

Formula used: JdK RS-Ratio / RS-Momentum (mainstream variant).

RS-Ratio:
  1. RS = close_target / close_benchmark  (ratio, in price space)
  2. RS_sma = rolling mean of RS over `period` bars
  3. RS_std = rolling std  of RS over `period` bars
  4. z  = (RS - RS_sma) / RS_std          (z-score, zero-centred)
  5. RS_Ratio = z * SCALE + 100           (re-centred at 100)

  SCALE is chosen so that ±1 z-score maps to ~2 points (i.e. SCALE=2).
  This matches the most common open-source JdK implementation (Investopedia
  and stockcharts community documentation).  XQ's exact scale is unknown.

RS-Momentum:
  Same procedure applied to RS_Ratio itself (z-score of RS_Ratio series
  over the same period, rescaled to 100 centre), capturing the *rate of
  change* of relative strength.

Quadrants:
  Leading   : RS_Ratio > 100  AND RS_Momentum > 100
  Weakening : RS_Ratio > 100  AND RS_Momentum < 100
  Lagging   : RS_Ratio < 100  AND RS_Momentum < 100
  Improving : RS_Ratio < 100  AND RS_Momentum > 100

"Just entered leading": in the latest observation the sector is in Leading,
  but somewhere within the past `lookback` bars it was NOT in Leading.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SCALE: float = 2.0   # z-score → RS-Ratio point scale (1 sigma = 2 pts)

# ─────────────────────────────────────────────────────────────────────────────
# Core math
# ─────────────────────────────────────────────────────────────────────────────

def rs_ratio(
    series: pd.Series,
    benchmark: pd.Series,
    period: int = 120,
) -> pd.Series:
    """
    Compute JdK RS-Ratio for *series* vs *benchmark*.

    Parameters
    ----------
    series    : price series of the target (index = date, values = close)
    benchmark : price series of the benchmark (same index)
    period    : look-back window (bars)

    Returns
    -------
    pd.Series of RS-Ratio values (centred at 100), same index as inputs.
    """
    # Align on common dates
    idx = series.index.intersection(benchmark.index)
    s = series.reindex(idx).astype(float)
    b = benchmark.reindex(idx).astype(float)

    rs = s / b                                # raw relative strength
    rs_sma = rs.rolling(period, min_periods=max(period // 4, 10)).mean()
    rs_std = rs.rolling(period, min_periods=max(period // 4, 10)).std(ddof=1)

    # avoid division by zero for perfectly flat RS
    rs_std = rs_std.replace(0, np.nan)

    z = (rs - rs_sma) / rs_std
    return (z * SCALE + 100.0).rename("rs_ratio")


def rs_momentum(rs_ratio_series: pd.Series, period: int = 120) -> pd.Series:
    """
    Compute RS-Momentum as the JdK z-score of RS-Ratio itself.

    Uses the same period window so the two axes stay on the same scale.
    """
    s = rs_ratio_series.astype(float)
    sma = s.rolling(period, min_periods=max(period // 4, 10)).mean()
    std = s.rolling(period, min_periods=max(period // 4, 10)).std(ddof=1)
    std = std.replace(0, np.nan)

    z = (s - sma) / std
    return (z * SCALE + 100.0).rename("rs_momentum")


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
# "Just entered leading" detector
# ─────────────────────────────────────────────────────────────────────────────

def just_entered_leading(
    ratio_series: pd.Series,
    mom_series: pd.Series,
    lookback: int = 10,
) -> pd.Series:
    """
    Return a boolean Series (same index) that is True on dates where:
      - the sector IS currently in the Leading quadrant, AND
      - at least one of the previous `lookback` bars was NOT Leading.

    This matches the XQ logic "剛進入第一象限 (recent cross into Q1)".
    """
    is_leading = pd.Series(
        [classify_quadrant(r, m) == LEADING
         for r, m in zip(ratio_series, mom_series)],
        index=ratio_series.index,
        dtype=bool,
    )
    # For each date, was there a non-leading day in the past `lookback` days?
    any_non_leading_recently = (
        (~is_leading)
        .rolling(lookback, min_periods=1)
        .max()           # 1 = at least one True (non-leading) in window
        .astype(bool)
    )
    return (is_leading & any_non_leading_recently).rename("just_entered_leading")


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: compute RRG frame for a single sector given daily price arrays
# ─────────────────────────────────────────────────────────────────────────────

def compute_rrg_series(
    sector_prices: pd.Series,
    benchmark_prices: pd.Series,
    period: int = 120,
    lookback: int = 10,
) -> pd.DataFrame:
    """
    Full pipeline for one sector.  Returns a DataFrame with columns:
      rs_ratio, rs_momentum, quadrant, just_entered_leading
    """
    rr = rs_ratio(sector_prices, benchmark_prices, period)
    rm = rs_momentum(rr, period)
    quad = pd.Series(
        [classify_quadrant(r, m) for r, m in zip(rr, rm)],
        index=rr.index,
        name="quadrant",
    )
    jel = just_entered_leading(rr, rm, lookback)

    return pd.concat([rr, rm, quad, jel], axis=1)
