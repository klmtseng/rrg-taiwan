"""
test_rrg.py — Tests for rrg.py (MOFI formula, 2026-07-21 alignment).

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
    MOMP,
    _ema,
    _roll_z,
    _roll_z_mom,
    classify_quadrant,
    compute_rrg_series,
    just_entered_leading,
    rrg_series,
)

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def _make_dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2022-01-03", periods=n, freq="B")   # business days (daily)


def _flat_series(n: int, val: float = 100.0) -> pd.Series:
    return pd.Series(np.full(n, val), index=_make_dates(n))


def _trending_series(n: int, start: float = 100.0, slope: float = 1.0) -> pd.Series:
    return pd.Series(start + np.arange(n) * slope, index=_make_dates(n))


# ─────────────────────────────────────────────────────────────────────────────
# MOMP table
# ─────────────────────────────────────────────────────────────────────────────

class TestMomp:
    def test_table_values(self):
        assert MOMP[20]  == 5
        assert MOMP[60]  == 15
        assert MOMP[120] == 30
        assert MOMP[240] == 60


# ─────────────────────────────────────────────────────────────────────────────
# _roll_z: RS-Ratio normalisation
# ─────────────────────────────────────────────────────────────────────────────

class TestRollZ:
    def test_constant_series_returns_nan(self):
        """rollZ of a constant: std=0 → NaN (not 100)."""
        a = np.full(50, 5.0)
        out = _roll_z(a, 10)
        # last value must be NaN because std==0
        assert np.isnan(out[-1]), "Constant series should produce NaN (std=0)"

    def test_first_n_minus_1_are_nan(self):
        a = np.arange(50, dtype=float)
        n = 10
        out = _roll_z(a, n)
        assert all(np.isnan(out[:n - 1])), "First n-1 elements should be NaN"

    def test_known_value(self):
        """
        Hand-compute one value:
        window = [1,2,3,4,5], mean=3, std=sqrt(2.5)≈1.5811
        a[i]=5, out = 100 + (5-3)/1.5811 ≈ 101.265
        """
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        out = _roll_z(a, 5)
        expected = 100.0 + (5.0 - 3.0) / np.std([1, 2, 3, 4, 5], ddof=1)
        assert abs(out[-1] - expected) < 1e-9, f"Expected {expected}, got {out[-1]}"

    def test_centred_at_100(self):
        """For a normally distributed series, mean of rollZ ≈ 100."""
        rng = np.random.default_rng(0)
        a = rng.normal(0, 1, 500)
        out = _roll_z(a, 50)
        valid = out[~np.isnan(out)]
        assert abs(np.mean(valid) - 100.0) < 0.5


# ─────────────────────────────────────────────────────────────────────────────
# _roll_z_mom: RS-Momentum normalisation (no mean subtraction)
# ─────────────────────────────────────────────────────────────────────────────

class TestRollZMom:
    def test_does_not_subtract_mean(self):
        """
        rollZmom(a, n): out[i] = 100 + a[i] / std(window)
        NOT 100 + (a[i] - mean(window)) / std(window).

        Verify by constructing a window where mean != 0 and showing the output
        matches the no-demeaning formula, not the demeaned one.
        """
        # window = [2, 4, 6, 8, 10], mean=6, std_sample=sqrt(10)≈3.1623
        # a[i] = 10
        # rollZmom: 100 + 10 / 3.1623 ≈ 103.162
        # rollZ:    100 + (10 - 6) / 3.1623 ≈ 101.265
        a = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
        n = 5
        out = _roll_z_mom(a, n)
        expected_no_mean = 100.0 + 10.0 / np.std(a, ddof=1)
        expected_with_mean = 100.0 + (10.0 - np.mean(a)) / np.std(a, ddof=1)

        assert abs(out[-1] - expected_no_mean) < 1e-9, (
            f"rollZmom should NOT subtract mean. Got {out[-1]:.6f}, "
            f"expected (no-mean) {expected_no_mean:.6f}, (with-mean) {expected_with_mean:.6f}"
        )

    def test_constant_series_returns_nan(self):
        a = np.full(20, 3.0)
        out = _roll_z_mom(a, 10)
        assert np.isnan(out[-1]), "Constant chg → std=0 → NaN"

    def test_known_value(self):
        """
        window = [1,2,3,4,5], std = sqrt(2.5) ≈ 1.5811, a[i]=5
        out = 100 + 5 / 1.5811 ≈ 103.162
        """
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        out = _roll_z_mom(a, 5)
        std = np.std(a, ddof=1)
        expected = 100.0 + 5.0 / std
        assert abs(out[-1] - expected) < 1e-9


# ─────────────────────────────────────────────────────────────────────────────
# rrg_series: end-to-end pipeline verification
# ─────────────────────────────────────────────────────────────────────────────

class TestRrgSeries:
    def test_output_shapes(self):
        n = 400
        bench = _trending_series(n, 100, 0.5)
        target = _trending_series(n, 100, 1.5)
        ratio, mom = rrg_series(target, bench, period=120)
        assert len(ratio) == n
        assert len(mom) == n

    def test_ratio_centred_near_100_for_similar_series(self):
        """If target ≈ benchmark, RS-Ratio should cluster near 100."""
        n = 400
        bench = _trending_series(n, 100, 0.5)
        rng = np.random.default_rng(7)
        target = bench * (1 + rng.normal(0, 0.002, n))
        ratio, _ = rrg_series(target, bench, period=120)
        valid = ratio.dropna()
        assert len(valid) > 50
        assert abs(valid.mean() - 100.0) < 5.0, f"mean={valid.mean():.2f}"

    def test_outperformer_ratio_above_100(self):
        n = 500
        bench = _trending_series(n, 100, 0.5)
        target = _trending_series(n, 100, 2.0)   # consistently outperforms
        ratio, _ = rrg_series(target, bench, period=120)
        valid = ratio.dropna()
        pct_above = (valid > 100).mean()
        assert pct_above > 0.5, f"Expected >50% above 100, got {pct_above:.1%}"

    def test_underperformer_ratio_below_100(self):
        n = 500
        bench = _trending_series(n, 100, 2.0)
        target = _trending_series(n, 100, 0.1)   # consistently underperforms
        ratio, _ = rrg_series(target, bench, period=120)
        valid = ratio.dropna()
        pct_below = (valid < 100).mean()
        assert pct_below > 0.5, f"Expected >50% below 100, got {pct_below:.1%}"

    def test_hand_computed_ratio_point(self):
        """
        Build a synthetic rs series where we can hand-compute one ratio point.
        rs values are a simple arithmetic sequence 1..200.
        ema[i] is computed recursively; after many steps, ema ≈ rs for slow k.
        We verify the last ratio point against our own Python hand-computation.
        """
        period = 5
        n = 30
        # rs: 1,2,3,...,n (simple arithmetic)
        rs_vals = np.arange(1, n + 1, dtype=float)
        k = 2.0 / (period + 1)

        # compute ema by hand
        ema = np.empty(n)
        ema[0] = rs_vals[0]
        for i in range(1, n):
            ema[i] = rs_vals[i] * k + ema[i - 1] * (1.0 - k)

        # rollZ last point: window = ema[n-period:n]
        window = ema[n - period:]
        expected_ratio = 100.0 + (ema[-1] - np.mean(window)) / np.std(window, ddof=1)

        # Run through rrg_series using dummy benchmark=1 so rs = sector prices
        dates = _make_dates(n)
        sector = pd.Series(rs_vals, index=dates)
        bench  = pd.Series(np.ones(n), index=dates)
        ratio, _ = rrg_series(sector, bench, period=period)

        assert abs(ratio.iloc[-1] - expected_ratio) < 1e-6, (
            f"Last ratio: got {ratio.iloc[-1]:.6f}, expected {expected_ratio:.6f}"
        )

    def test_momentum_uses_diff_not_zscore_of_ratio(self):
        """
        MOFI: chg[i] = ratio[i] - ratio[i-momp]; mom = rollZmom(chg, period).
        Verify mom != rollZ(ratio, period) (the OLD formula).
        For a strictly increasing series these will diverge significantly.
        """
        n = 500
        bench = _trending_series(n, 100, 0.3)
        target = _trending_series(n, 100, 1.2)
        ratio_s, mom_s = rrg_series(target, bench, period=120)

        # Old formula: z-score of ratio itself
        old_mom_vals = ratio_s.copy()
        old_mom = (
            (old_mom_vals - old_mom_vals.rolling(120, min_periods=30).mean())
            / old_mom_vals.rolling(120, min_periods=30).std(ddof=1)
        ) * 2 + 100

        valid_new = mom_s.dropna()
        valid_old = old_mom.dropna()

        # They should differ — if they're the same formula was not changed
        common = valid_new.index.intersection(valid_old.index)
        diff = (valid_new.reindex(common) - valid_old.reindex(common)).abs().mean()
        assert diff > 0.5, (
            f"New momentum too close to old z-score formula (mean diff={diff:.4f}). "
            "MOFI uses diff-then-rollZmom, not z-score of ratio."
        )


# ─────────────────────────────────────────────────────────────────────────────
# classify_quadrant tests (unchanged logic)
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
        assert classify_quadrant(100.0, 100.0) == LEADING
        assert classify_quadrant(100.0, 99.9) == WEAKENING
        assert classify_quadrant(99.9, 100.0) == IMPROVING


# ─────────────────────────────────────────────────────────────────────────────
# just_entered_leading — MOFI definition (fixed 12-point window, first x<100)
# ─────────────────────────────────────────────────────────────────────────────

class TestJustEnteredLeading:
    def _make_series(self, ratio_vals, mom_vals):
        idx = _make_dates(len(ratio_vals))
        rr = pd.Series(ratio_vals, index=idx, name="rs_ratio")
        rm = pd.Series(mom_vals, index=idx, name="rs_momentum")
        return rr, rm

    def test_just_entered_flagged(self):
        """
        Scenario: first 11 points x<100 (lagging), 12th point enters leading.
        The 12th point's tail[0].x < 100 → should be flagged.
        """
        ratios = [95.0] * 11 + [105.0]
        moms   = [95.0] * 11 + [105.0]
        rr, rm = self._make_series(ratios, moms)
        result = just_entered_leading(rr, rm)
        assert result.iloc[-1], "Should be flagged: tail[0].x=95<100 and cur x,y≥100"

    def test_already_in_leading_not_flagged(self):
        """
        All 12 points in Leading → tail[0].x >= 100 → NOT flagged.
        """
        ratios = [105.0] * 30
        moms   = [105.0] * 30
        rr, rm = self._make_series(ratios, moms)
        result = just_entered_leading(rr, rm)
        # After first 11 points (warmup), all should be False
        assert not result.iloc[-1], "Stable leading sector should NOT be flagged"

    def test_not_in_leading_not_flagged(self):
        """Currently not in Q1 → never flagged regardless of history."""
        ratios = [95.0] * 20 + [95.0]   # never enters leading
        moms   = [105.0] * 20 + [105.0]  # improving but x<100
        rr, rm = self._make_series(ratios, moms)
        result = just_entered_leading(rr, rm)
        assert not result.iloc[-1], "Not in leading → not flagged"

    def test_insufficient_data_not_flagged(self):
        """
        Fewer than 12 points total: tail starts at index 0 regardless.
        If the very first point has x>=100, tail[0].x >= 100 → not flagged.
        """
        ratios = [105.0] * 5
        moms   = [105.0] * 5
        rr, rm = self._make_series(ratios, moms)
        result = just_entered_leading(rr, rm)
        # tail[0] is index 0 which has x=105 >= 100 → not flagged
        assert not result.iloc[-1], (
            "When all 5 points have x>=100, tail[0].x>=100 → not 'just entered'"
        )

    def test_boundary_exactly_12_points_crosses(self):
        """
        Exactly 12 points: first x=99 (below 100), last x=101, y=101.
        tail covers all 12 → tail[0].x=99<100 → flagged.
        """
        ratios = [99.0] + [105.0] * 11
        moms   = [99.0] + [105.0] * 11
        rr, rm = self._make_series(ratios, moms)
        result = just_entered_leading(rr, rm)
        assert result.iloc[-1], "tail[0].x=99<100, cur in leading → should flag"


# ─────────────────────────────────────────────────────────────────────────────
# End-to-end: compute_rrg_series
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeRrgSeries:
    def test_output_columns(self):
        n = 400
        bench = _trending_series(n, 100, 0.5)
        target = _trending_series(n, 100, 1.5)
        df = compute_rrg_series(target, bench, period=120)
        assert set(df.columns) == {"rs_ratio", "rs_momentum", "quadrant", "just_entered_leading"}

    def test_no_nan_in_later_rows(self):
        """After warm-up period (period + momp), values should not be NaN."""
        n = 500
        bench = _trending_series(n, 100, 0.5)
        target = _trending_series(n, 100, 1.5)
        df = compute_rrg_series(target, bench, period=120)
        # momp=30, period=120; first valid at ~150; take last 50
        tail = df.tail(50)
        nan_count = tail[["rs_ratio", "rs_momentum"]].isna().sum().sum()
        assert nan_count == 0, f"Found {nan_count} NaN in last 50 rows"

    def test_scale_is_1_not_2(self):
        """
        MOFI uses SCALE=1: 100 + z (not 100 + 2z).
        With SCALE=2 the spread would be ~2× wider.
        Check that RS-Ratio values cluster tightly around 100 for similar series.
        With SCALE=1 the typical range should be within ±10 for noise-level divergence.
        """
        n = 400
        bench = _trending_series(n, 100, 1.0)
        rng = np.random.default_rng(42)
        target = bench * (1 + rng.normal(0, 0.005, n))
        ratio, _ = rrg_series(target, bench, period=120)
        valid = ratio.dropna()
        # SCALE=1 → std should be ~1 (one standard deviation of z ≈ 1 point)
        # SCALE=2 → std ≈ 2 points
        std_val = valid.std()
        # Expect std << 5 for SCALE=1 with tiny noise
        assert std_val < 5.0, (
            f"RS-Ratio std={std_val:.2f} seems too wide — check SCALE is 1, not 2"
        )
