# rrg-taiwan — Taiwan Sector RRG (Relative Rotation Graph)

Self-built equivalent of the MOFI_XQ "RRG - 剛進入第一象限" stock selection logic,
using public FinMind data and the standard JdK RS-Ratio methodology.

---

## Confirmed FinMind Datasets (tested 2026-07-21, free tier / no token)

| Dataset | data_id | Use | Key columns |
|---|---|---|---|
| `TaiwanStockTotalReturnIndex` | `TAIEX` | Benchmark (加權指數含息) | `date`, `price` |
| `TaiwanStockInfo` | *(empty)* | Industry membership | `stock_id`, `industry_category`, `type` |
| `TaiwanStockPrice` | e.g. `2330` | Individual stock close | `date`, `close` |

**What is NOT available on free tier:**
- Adj-close per stock (`TaiwanStockPriceAdj` → 400 Bad Request)
- Pre-built sector/industry index prices (`TaiwanStockMarketCategory` → 422)
- Market-cap weights (`TaiwanMarketValueWeight` → 422)

**Workaround used:** TWSE stocks from `TaiwanStockInfo` are grouped by `industry_category`.
Each sector's daily price is the **equal-weighted average close** of up to N constituent stocks.
This is a proxy index — not market-cap weighted, and excludes stocks with sparse data.

---

## RS Formula Adopted (JdK mainstream variant)

XQ's exact formula is private/encrypted, so we implement the most widely published
open-source JdK RS-Ratio definition:

```
RS        = close_target / close_benchmark          # raw relative strength
RS_SMA    = rolling_mean(RS, window=period)
RS_STD    = rolling_std(RS,  window=period, ddof=1)
z         = (RS - RS_SMA) / RS_STD                 # z-score, zero-centred
RS_Ratio  = z × SCALE + 100                        # SCALE = 2.0

RS_Momentum = same procedure applied to RS_Ratio series
```

**Why SCALE=2?**  
The JdK RS-Ratio is defined so that ±1 standard deviation maps to approximately ±2 points
around the 100 centre-line. This is the most common convention in open-source implementations
(referenced by Investopedia's RRG explainer, StockCharts community, and Julius de Kempenaer's
original webinars). XQ's internal scale constant is unknown.

**Weekly resampling:** Following XQ's weekly time-frame, daily prices are resampled to
weekly (last trading day of each week) before computing RS.

---

## Parameter Mapping to XQ

| XQ Parameter | Value | Our Equivalent |
|---|---|---|
| 週期 (period) | 120 日 | `--period 120` (weeks after resample) |
| 剛進入回看 | 10 天 | `--lookback 10` (weeks) |
| 基準 | 加權指數 | `TaiwanStockTotalReturnIndex / TAIEX` |
| 時間框架 | 週線 | Weekly resample (`W-FRI`) |
| 用還原值 | 是 | Partial: benchmark uses total-return; individual stocks use unadjusted close (adj-close unavailable free tier) |

---

## How to Run

```bash
# Activate venv
source /home/ai-mac/Desktop/AI_MAC/Q_Fin/.venv/bin/activate

# Full run with defaults (XQ-equivalent params)
python run_rrg.py

# Custom params
python run_rrg.py --period 120 --lookback 10 --start 2021-01-01 --max-stocks 15

# Force re-fetch (ignore parquet cache)
python run_rrg.py --force-refresh

# Run smoke tests
python -m pytest test_rrg.py -v
```

**Outputs** written to `output/`:
- `rrg_snapshot_<date>.csv` — sector RS-Ratio, RS-Momentum, quadrant, just_entered flag
- `rrg_<date>.png` — RRG scatter plot with trailing paths (★ = 剛進入第一象限)

**Cache** written to `data/*.parquet` — re-used on subsequent runs.

---

## Known and Suspected Differences from XQ / MOFI_XQ

### Certain differences
1. **Sector constituents unknown**: XQ's "精選族群" uses a curated list (reportedly ~152 symbols/groups).
   We use `TaiwanStockInfo.industry_category` TWSE groupings — different count and membership.
2. **Price adjustment**: XQ uses 還原值 (dividend-adjusted) for individual stocks. We cannot get
   adj-close on the free FinMind tier. Benchmark uses total-return index (includes dividends), which
   is partially correct. Individual stock RS will drift from XQ's for high-dividend names.
3. **Equal-weight vs. unknown weighting**: XQ's group index construction method is private.
   We use equal-weight averaging. Market-cap weight would differ significantly (TSMC dominance in semi).
4. **Scale constant**: XQ's SCALE value in the z-score → RS-Ratio mapping is unknown. We use 2.0.
   If XQ uses a different scale (e.g. 3.0 or 1.0), the ±100 spread will differ but the relative ranking
   and quadrant assignments remain the same.

### Probably similar
- Quadrant definition (>100 / <100 on both axes) — this is the universal RRG convention.
- "Just entered" logic (was outside Q1, now inside Q1 within lookback window).
- Weekly time-frame and use of TAIEX as benchmark.

### Cannot verify without XQ source
- Whether XQ uses a moving-window z-score or ratio-to-SMA normalization.
- Exact period interpretation (120 = trading days? calendar days? weeks?).

---

## File Structure

```
rrg-taiwan/
├── rrg.py            # Core math: rs_ratio, rs_momentum, classify_quadrant, just_entered_leading
├── data_fetch.py     # FinMind API client + parquet cache layer
├── run_rrg.py        # Main runner: CLI args → data → CSV + PNG
├── test_rrg.py       # 16 smoke tests (all pass)
├── data/             # Parquet cache (never committed)
├── output/           # CSV + PNG outputs
└── README.md         # This file
```
