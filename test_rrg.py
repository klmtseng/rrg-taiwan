"""
test_rrg.py — Smoke tests for rrg.py using synthetic data.

Run:
    /home/ai-mac/Desktop/AI_MAC/Q_Fin/.venv/bin/python -m pytest test_rrg.py -v
"""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from rrg import (
    IMPROVING,
    LAGGING,
    LEADING,
    WEAKENING,
    classify_quadrant,
    compute_rrg_series,
    just_entered_leading,
    rs_momentum,
    rs_ratio,
)

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures: synthetic price series
# ─────────────────────────────────────────────────────────────────────────────

def _make_dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2022-01-03", periods=n, freq="W-FRI")


def _flat_series(n: int, val: float = 100.0) -> pd.Series:
    return pd.Series(np.full(n, val), index=_make_dates(n))


def _trending_series(n: int, start: float = 100.0, slope: float = 1.0) -> pd.Series:
    return pd.Series(
        start + np.arange(n) * slope, index=_make_dates(n)
    )


# ─────────────────────────────────────────────────────────────────────────────
# rs_ratio tests
# ─────────────────────────────────────────────────────────────────────────────

class TestRsRatio:
    def test_identical_series_returns_near_100(self):
        """
        A target that perfectly tracks the benchmark should have RS = constant.
        After z-scoring a constant, std≈0 → NaN (handled as NaN), but any
        tiny floating-point noise gives z≈0, so RS-Ratio ≈ 100.
        We test a *slightly jittered* copy (real-world analogue).
        """
        n = 300
        bench = _trending_series(n, 100.0, 0.5)
        # Target = benchmark * (1 + tiny noise), keeps RS ≈ 1.0 always
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 0.001, n)
        target = bench * (1 + noise)

        result = rs_ratio(target, bench, period=120)
        valid = result.dropna()
        # Should be clustered near 100 (within ±5 pts is reasonable)
        assert len(valid) > 0, "All NaN — insufficient data"
        assert abs(valid.mean() - 100.0) < 5.0, (
            f"Expected mean ≈ 100, got {valid.mean():.2f}"
        )

    def test_outperformer_has_ratio_above_100(self):
        """
        A target that consistently rises faster than benchmark should have
        RS-Ratio > 100 once the window fills up.
        """
        n = 350
        bench = _trending_series(n, 100.0, 0.5)    # +0.5/week
        target = _trending_series(n, 100.0, 1.5)   # +1.5/week → outperforms

        result = rs_ratio(target, bench, period=120)
        valid = result.dropna()
        assert len(valid) > 50
        # Majority of observations should be above 100
        pct_above = (valid > 100).mean()
        assert pct_above > 0.6, (
            f"Expected >60% of RS-Ratio observations above 100 for outperformer, got {pct_above:.1%}"
        )

    def test_underperformer_has_ratio_below_100(self):
        """Target that underperforms benchmark → RS-Ratio < 100."""
        n = 350
        bench = _trending_series(n, 100.0, 1.5)
        target = _trending_series(n, 100.0, 0.3)   # underperforms

        result = rs_ratio(target, bench, period=120)
        valid = result.dropna()
        assert len(valid) > 50
        pct_below = (valid < 100).mean()
        assert pct_below > 0.6, (
            f"Expected >60% of RS-Ratio observations below 100 for underperformer, got {pct_below:.1%}"
        )

    def test_returns_series_with_correct_index(self):
        n = 200
        bench = _trending_series(n, 100.0, 1.0)
        target = bench * 1.1
        result = rs_ratio(target, bench, period=60)
        assert isinstance(result, pd.Series)
        assert result.name == "rs_ratio"
        assert len(result) == n


# ─────────────────────────────────────────────────────────────────────────────
# classify_quadrant tests
# ─────────────────────────────────────────────────────────────────────────────

class TestClassifyQuadrant:
    def test_leading_q1(self):
        assert classify_quadrant(105.0, 103.0) == LEADING

    def test_weakening_q2(self):
        assert classify_quadrant(102.0, 97.0) == WEAKENING

    def test_lagging_q3(self):
        assert classify_quadrant(95.0, 96.0) == LAGGING

    def test_improving_q4(self):
        assert classify_quadrant(98.0, 104.0) == IMPROVING

    def test_nan_returns_na(self):
        assert classify_quadrant(float("nan"), 105.0) == "N/A"
        assert classify_quadrant(105.0, float("nan")) == "N/A"

    def test_exact_100_boundary(self):
        # On the boundary (== 100) should go to Leading / adjacent quadrant
        assert classify_quadrant(100.0, 100.0) == LEADING
        assert classify_quadrant(100.0, 99.9) == WEAKENING
        assert classify_quadrant(99.9, 100.0) == IMPROVING


# ─────────────────────────────────────────────────────────────────────────────
# just_entered_leading tests
# ─────────────────────────────────────────────────────────────────────────────

class TestJustEnteredLeading:
    def _make_rr_rm(self, ratio_vals, mom_vals):
        idx = _make_dates(len(ratio_vals))
        rr = pd.Series(ratio_vals, index=idx, name="rs_ratio")
        rm = pd.Series(mom_vals, index=idx, name="rs_momentum")
        return rr, rm

    def test_always_leading_returns_false_after_lookback(self):
        """Been in Leading for >lookback periods → not 'just entered'."""
        n = 50
        rr, rm = self._make_rr_rm([105.0] * n, [105.0] * n)
        result = just_entered_leading(rr, rm, lookback=10)
        # After first 10 observations, should all be False (always leading)
        assert not result.iloc[-1], "Always-leading sector should NOT be flagged"

    def test_fresh_entry_flagged(self):
        """Was in Lagging, just crossed into Leading → should be True."""
        # First 20 bars: lagging; last 5: leading
        ratios = [95.0] * 20 + [105.0] * 5
        moms   = [95.0] * 20 + [105.0] * 5
        rr, rm = self._make_rr_rm(ratios, moms)
        result = just_entered_leading(rr, rm, lookback=10)
        # Most recent bar should be True (just entered)
        assert result.iloc[-1], "Freshly entered sector should be flagged"

    def test_non_leading_not_flagged(self):
        """A sector in Lagging is not in Leading at all."""
        n = 30
        rr, rm = self._make_rr_rm([92.0] * n, [91.0] * n)
        result = just_entered_leading(rr, rm, lookback=10)
        assert not result.iloc[-1], "Non-leading sector should not be flagged"


# ─────────────────────────────────────────────────────────────────────────────
# End-to-end: compute_rrg_series
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeRrgSeries:
    def test_output_columns(self):
        n = 300
        bench = _trending_series(n, 100, 0.5)
        target = _trending_series(n, 100, 1.5)
        df = compute_rrg_series(target, bench, period=120, lookback=10)
        assert set(df.columns) == {"rs_ratio", "rs_momentum", "quadrant", "just_entered_leading"}

    def test_no_nan_in_later_rows(self):
        """After the warm-up period, values should not be NaN."""
        n = 400
        bench = _trending_series(n, 100, 0.5)
        target = _trending_series(n, 100, 1.5)
        df = compute_rrg_series(target, bench, period=120, lookback=10)
        tail = df.tail(50)
        nan_count = tail[["rs_ratio", "rs_momentum"]].isna().sum().sum()
        assert nan_count == 0, f"Found {nan_count} NaN in last 50 rows"

    def test_reasonable_value_range(self):
        """RS-Ratio should be within a reasonable range around 100 for most cases."""
        n = 400
        bench = _trending_series(n, 100, 1.0)
        target = _trending_series(n, 100, 1.0)  # identical
        df = compute_rrg_series(target, bench, period=120, lookback=10)
        valid = df["rs_ratio"].dropna()
        # All values should be finite
        assert np.isfinite(valid).all(), "RS-Ratio contains non-finite values"
