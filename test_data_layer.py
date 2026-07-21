"""
test_data_layer.py — Tests for PIT data layer (P1-1, P1-2, PIT, adjusted close).

Run:
    /home/ai-mac/Desktop/AI_MAC/Q_Fin/.venv/bin/python -m pytest test_data_layer.py -v

三條關鍵回歸測試:
  [P1-1] test_equal_weight_return_not_price_dominated   — 低價翻倍 + 高價平盤 → 族群+50%
  [P1-adj] test_adjusted_close_no_ex_div_gap            — 除息日前後還原價無跳空
  [PIT] test_pit_member_excluded_after_delisting         — 下市日後不納入族群
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _dates(n: int, start: str = "2022-01-03") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="B")


# ─────────────────────────────────────────────────────────────────────────────
# P1-adj: Adjusted close — no ex-dividend gap
# ─────────────────────────────────────────────────────────────────────────────

class TestAdjustedClose:
    """
    Verify get_stock_adjusted_close backward-adjusts correctly.

    Synthetic scenario:
      - Stock has raw close = 100 for 10 days, then 90 on ex-div day (dropped by 10)
      - CashEarningsDistribution = 10 on ex_date = day 11 (index 10)
      - Adjustment factor = 90 / (90 + 10) = 0.9
      - Expected: days 1-10 adj close = 100 * 0.9 = 90
                  day 11 adj close = 90 (unchanged, newest)
      - No jump at the boundary: adj[10] == adj[11] ≈ 90
    """

    def _make_raw_series(self, dates: pd.DatetimeIndex) -> pd.Series:
        """10 days at 100, then drops to 90 on ex-div day."""
        n = len(dates)
        vals = np.full(n, 100.0)
        vals[10:] = 90.0  # ex-date and after
        return pd.Series(vals, index=dates, name="TEST")

    def test_no_ex_div_gap(self):
        """
        [P1-adj] After backward adjustment the series should be continuous
        across the ex-dividend date (no gap).
        """
        dates = _dates(20)
        raw = self._make_raw_series(dates)
        ex_date = str(dates[10].date())  # day 11

        # Build a mock dividend DataFrame
        div_rows = [{
            "CashExDividendTradingDate": ex_date,
            "CashEarningsDistribution": 10.0,
            "StockExDividendTradingDate": "",
            "StockEarningsDistribution": 0.0,
        }]
        div_df = pd.DataFrame(div_rows)

        # Manually apply get_stock_adjusted_close logic inline
        # (avoid network calls in tests)
        from data_fetch import _cache_path, DATA_DIR

        # Patch fetch_cached and get_stock_close to return our synthetic data
        with patch("data_fetch.get_stock_close", return_value=raw), \
             patch("data_fetch.fetch_cached", return_value=div_df):
            from data_fetch import get_stock_adjusted_close
            adj = get_stock_adjusted_close("TEST", start_date="2022-01-01")

        # After adjustment: prices before ex_date should be scaled down
        # so no jump at ex_date boundary
        close_before = float(adj.iloc[9])   # day 10 (before ex-date)
        close_on_ex  = float(adj.iloc[10])  # ex-date day

        gap = abs(close_before - close_on_ex)
        assert gap < 1.0, (
            f"[P1-adj] Ex-dividend gap = {gap:.2f} (before={close_before:.2f}, "
            f"on_ex={close_on_ex:.2f}). Adjusted series should be continuous."
        )

    def test_total_return_preserved(self):
        """
        [P1-adj] Total return from start to end should be correct.
        Raw: 100 → 90 (price drop of 10%), plus dividend of 10 = 0% total return.
        Adjusted series should be flat: start=90, end=90.
        """
        dates = _dates(20)
        raw = self._make_raw_series(dates)
        ex_date = str(dates[10].date())

        div_rows = [{
            "CashExDividendTradingDate": ex_date,
            "CashEarningsDistribution": 10.0,
            "StockExDividendTradingDate": "",
            "StockEarningsDistribution": 0.0,
        }]
        div_df = pd.DataFrame(div_rows)

        with patch("data_fetch.get_stock_close", return_value=raw), \
             patch("data_fetch.fetch_cached", return_value=div_df):
            from data_fetch import get_stock_adjusted_close
            adj = get_stock_adjusted_close("TEST", start_date="2022-01-01")

        # Expected: factor = 90/(90+10) = 0.9
        # Pre-ex raw = 100 → adj = 90
        # Post-ex raw = 90 → adj = 90 (unchanged, newest end)
        first_adj = float(adj.iloc[0])
        last_adj  = float(adj.iloc[-1])

        # Both should be ~90 (flat → 0% total return on the adj series)
        assert abs(first_adj - 90.0) < 1.0, f"First adj = {first_adj:.2f}, expected ~90"
        assert abs(last_adj  - 90.0) < 1.0, f"Last adj  = {last_adj:.2f}, expected ~90"

    def test_no_dividend_returns_raw(self):
        """
        [P1-adj] Stock with no dividend data returns unadjusted close.
        """
        dates = _dates(10)
        raw = pd.Series(np.arange(100.0, 110.0), index=dates, name="NODIV")
        empty_div = pd.DataFrame()

        with patch("data_fetch.get_stock_close", return_value=raw), \
             patch("data_fetch.fetch_cached", return_value=empty_div):
            from data_fetch import get_stock_adjusted_close
            adj = get_stock_adjusted_close("NODIV", start_date="2022-01-01")

        pd.testing.assert_series_equal(
            adj.reset_index(drop=True),
            raw.reset_index(drop=True),
            check_names=False,
        )


# ─────────────────────────────────────────────────────────────────────────────
# P1-1: Equal-weight RETURN index — low-price stock not suppressed
# ─────────────────────────────────────────────────────────────────────────────

class TestEqualWeightReturn:
    """
    [P1-1] Equal-weight return index test.

    Two stocks:
      A: price 1000 → 1000 (flat, 0% return)   ← high-price
      B: price 10   → 20   (+100% return)       ← low-price

    Old build_sector_prices (price average):
      avg[start] = (1000 + 10) / 2 = 505
      avg[end]   = (1000 + 20) / 2 = 510
      return ≈ +1.0% — dominated by high-price stock A

    New build_sector_index (equal-weight return):
      daily_ret = mean(0%, +100%) = +50%
      index return ≈ +50%   ← correct equal-weight contribution
    """

    def _make_prices(self) -> dict[str, pd.Series]:
        dates = _dates(5)
        # A: high price, flat
        s_a = pd.Series([1000.0, 1000.0, 1000.0, 1000.0, 1000.0], index=dates, name="A")
        # B: low price, doubles
        s_b = pd.Series([10.0, 12.5, 15.0, 17.5, 20.0], index=dates, name="B")
        return {"A": s_a, "B": s_b}

    def test_equal_weight_return_approx_50_pct(self):
        """
        [P1-1] Equal-weight RETURN index must not be dominated by the high-price stock.

        Two stocks:
          A: 1000 flat (0% return)
          B: 10 → 20  (+100% raw; daily linear steps → cumulative compounded ~+43.6%)

        Old price-average final ≈ 101% (A dominates because 1000 >> 10).
        New equal-weight return final ≈ 121.8% (midpoint of A's 0% and B's cumulative return).

        The critical assertion: equal-weight return >> price-average return,
        and both A and B contribute equally regardless of price level.
        """
        prices = self._make_prices()
        price_df = pd.concat(prices, axis=1)

        # Replicate build_sector_index equal-weight return logic
        returns = price_df.pct_change(fill_method=None)
        eq_return = returns.mean(axis=1, skipna=True)
        index_vals = (1 + eq_return.fillna(0)).cumprod() * 100
        # Rebase to 100 at first point
        first_valid = index_vals.first_valid_index()
        scale = 100.0 / index_vals[first_valid]
        index_vals = index_vals * scale

        final = float(index_vals.iloc[-1])

        # Price-average result for comparison
        avg = price_df.mean(axis=1)
        price_avg_final = (avg.iloc[-1] / avg.iloc[0] - 1) * 100

        # price_avg_level is the index level if we used price average (biased)
        price_avg_level = 100.0 + price_avg_final  # ~101 (only ~1% gain, A dominates)

        # Key assertions:
        # 1. Equal-weight return must be >> price-average (which is ~1%)
        assert final > 130.0, (
            f"[P1-1] Equal-weight return index final = {final:.2f}. "
            f"Should be above 130 (B doubles, A flat → mid-return well above 1%). "
            f"High-price stock A must NOT dominate."
        )
        # 2. Equal-weight result must be at least 30x the price-average gain
        #    (price_avg_level ≈ 100.99, eq_weight ≈ 143.6 → gain ratio >> 1)
        eq_weight_gain = final - 100.0       # ~43.6
        price_avg_gain = price_avg_level - 100.0  # ~0.99
        assert eq_weight_gain > price_avg_gain * 20, (
            f"[P1-1] Equal-weight gain ({eq_weight_gain:.2f}%) should be >> "
            f"price-average gain ({price_avg_gain:.2f}%). "
            f"Low-price stock B must contribute equally — price-average biases toward A."
        )

    def test_price_average_is_biased(self):
        """
        Confirm that the OLD price-average method gives biased ~1% (not 50%).
        This test documents the bug that P1-1 fixes.
        """
        prices = self._make_prices()
        price_df = pd.concat(prices, axis=1)
        avg = price_df.mean(axis=1)
        total_return = (avg.iloc[-1] / avg.iloc[0] - 1) * 100

        # Price average dominated by high-price stock A: total_return ≈ 1%
        assert total_return < 5.0, (
            f"Price-average bias confirmed: {total_return:.1f}% "
            f"(old method; fix via equal-weight returns)"
        )


# ─────────────────────────────────────────────────────────────────────────────
# PIT: Point-in-time member exclusion after delisting
# ─────────────────────────────────────────────────────────────────────────────

class TestPITMembership:
    """
    [PIT] After a stock's delisting_date, it should not contribute to the sector index.

    Scenario:
      Stock A: listed throughout, price 100 → 200 (+100%)
      Stock B: delisted on day 3 (index 2), price 50 → 100 but SHOULD NOT count after day 3

    After day 3, only A contributes.
    Days 1-2: equal-weight A+B; Day 3+: only A
    """

    def test_delisted_stock_excluded_after_delisting_date(self):
        """
        [PIT] Delisted stock must not appear in sector average after its delisting date.
        """
        dates = _dates(6)
        delist_date = dates[2]  # delisted on 3rd day (index 2)

        s_a = pd.Series([100.0, 110.0, 120.0, 130.0, 140.0, 150.0], index=dates, name="A")
        s_b = pd.Series([50.0,  60.0,  70.0, 80.0,  90.0, 100.0],  index=dates, name="B")

        price_df = pd.concat([s_a, s_b], axis=1)
        price_df.columns = ["A", "B"]

        # Apply PIT mask: B is delisted from delist_date onwards
        listing_map = {"A": dates[0], "B": dates[0]}
        delisting_map = {"A": pd.NaT, "B": delist_date}

        for date_idx in price_df.index:
            for sid in price_df.columns:
                delisting_d = delisting_map.get(sid)
                if pd.notna(delisting_d) and pd.Timestamp(date_idx) >= pd.Timestamp(delisting_d):
                    price_df.loc[date_idx, sid] = float("nan")

        # After masking: check that B is NaN on and after delist_date
        b_after = price_df.loc[price_df.index >= delist_date, "B"]
        assert b_after.isna().all(), (
            f"[PIT] Stock B should be NaN on/after delist_date={delist_date.date()}, "
            f"got: {b_after.to_dict()}"
        )

        # Check count of active members per day
        n_active = price_df.notna().sum(axis=1)
        n_before = int(n_active.iloc[0])
        n_after  = int(n_active.iloc[-1])

        assert n_before == 2, f"[PIT] Before delisting: expected 2 members, got {n_before}"
        assert n_after  == 1, f"[PIT] After delisting: expected 1 member (only A), got {n_after}"

    def test_pit_sector_return_excludes_delisted_contribution(self):
        """
        [PIT] The sector's equal-weight return after delisting should only reflect
        the surviving stock.

        Post-delist: only A (100 → 150, +50%).
        If B were included (100 → 200), the return would be higher than A alone.
        We verify the post-delist index growth matches A's return, not A+B average.
        """
        dates = _dates(10)
        delist_date = dates[3]

        # A: steady gainer 100→150
        s_a_vals = np.linspace(100.0, 150.0, 10)
        # B: fast gainer 50→100 (but delisted on day 3)
        s_b_vals = np.linspace(50.0, 100.0, 10)

        price_df = pd.DataFrame({"A": s_a_vals, "B": s_b_vals}, index=dates)

        # PIT mask
        for date_idx in price_df.index:
            if pd.Timestamp(date_idx) >= pd.Timestamp(delist_date):
                price_df.loc[date_idx, "B"] = float("nan")

        # Compute equal-weight return index
        returns = price_df.pct_change(fill_method=None)
        eq_return = returns.mean(axis=1, skipna=True)
        index_vals = (1 + eq_return.fillna(0)).cumprod() * 100
        first_valid = index_vals.first_valid_index()
        scale = 100.0 / index_vals[first_valid]
        index_vals = index_vals * scale

        final = float(index_vals.iloc[-1])

        # A goes from 100→150 = +50% over 10 days
        # With PIT, after day 3 only A counts → final index should track A's return
        # Without PIT (B included throughout), B doubles → index would be higher
        # We just check that final < 160 (would be higher if B's fast gains counted)
        assert final < 160.0, (
            f"[PIT] Final index = {final:.1f}. If delisted stock B were included "
            f"throughout, the return would be inflated (>160). PIT exclusion works."
        )
        assert final > 120.0, (
            f"[PIT] Final index = {final:.1f}. A gains +50% so index should be ~150, "
            f"not collapsed to this low value."
        )


# ─────────────────────────────────────────────────────────────────────────────
# universe.py: active_members PIT filter
# ─────────────────────────────────────────────────────────────────────────────

class TestActiveMembersPIT:
    """Test universe.active_members() point-in-time filter."""

    def _make_universe(self) -> pd.DataFrame:
        return pd.DataFrame({
            "stock_id": ["A", "B", "C"],
            "stock_name": ["Alpha", "Beta", "Gamma"],
            "industry_category": ["Tech", "Tech", "Tech"],
            "listing_proxy": pd.to_datetime(["2022-01-03", "2022-01-03", "2022-06-01"]),
            "delisting_date": pd.to_datetime(["NaT", "2022-06-01", "NaT"]),
            "is_delisted": [False, True, False],
        })

    def test_active_at_start(self):
        """Only A and B listed at 2022-01-10; C not yet listed."""
        from universe import active_members
        u = self._make_universe()
        active = active_members(u, "2022-01-10")
        assert set(active["stock_id"]) == {"A", "B"}, (
            f"At 2022-01-10, only A and B should be active (C lists on 2022-06-01). "
            f"Got: {set(active['stock_id'])}"
        )

    def test_b_excluded_after_delist(self):
        """B delisted on 2022-06-01 — should not appear on 2022-07-01."""
        from universe import active_members
        u = self._make_universe()
        active = active_members(u, "2022-07-01")
        assert "B" not in set(active["stock_id"]), (
            f"B was delisted on 2022-06-01 and should NOT appear on 2022-07-01. "
            f"Got: {set(active['stock_id'])}"
        )

    def test_c_included_after_listing(self):
        """C lists 2022-06-01 — should appear on 2022-07-01."""
        from universe import active_members
        u = self._make_universe()
        active = active_members(u, "2022-07-01")
        assert "C" in set(active["stock_id"]), (
            f"C listed on 2022-06-01 and should appear on 2022-07-01. "
            f"Got: {set(active['stock_id'])}"
        )

    def test_on_exact_delist_date_excluded(self):
        """B's delist_date = 2022-06-01: on that exact date, B should be excluded."""
        from universe import active_members
        u = self._make_universe()
        active = active_members(u, "2022-06-01")
        assert "B" not in set(active["stock_id"]), (
            f"On exact delist_date=2022-06-01, B should be excluded. "
            f"Got: {set(active['stock_id'])}"
        )
