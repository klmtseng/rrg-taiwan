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

## RS Formula Adopted — MOFI 還原版（2026-07-21）

從 mofiinvestment.com/tools/project_rx/ 行內 JS 完整還原（作者自注「與 rrg_export.xs 完全相同」）。

```
# 輸入: rs = close_target / close_benchmark (TAIEX 全報酬基準)
# 資料頻率: 日線 (MOFI 使用日頻，period=120 = 120 個交易日)

MOMP = {20:5, 60:15, 120:30, 240:60}  # 動能回看日數表

# ① EMA 預平滑
k = 2 / (period + 1)
ema[0] = rs[0]; ema[i] = rs[i]*k + ema[i-1]*(1-k)

# ② RS-Ratio (rollZ)
RS_Ratio[i] = 100 + (ema[i] - mean(ema[i-n+1..i])) / std_sample(ema[i-n+1..i])

# ③ 動能差分 (momp = MOMP[period] 日)
chg[i] = RS_Ratio[i] - RS_Ratio[i - momp]

# ④ RS-Momentum (rollZmom，分子不減均值)
RS_Momentum[i] = 100 + chg[i] / std_sample(chg[i-n+1..i])

# ⑤ 剛進入領先：最後 12 點、起點 x<100、現在 x>=100 且 y>=100
```

**關鍵：SCALE=1**（直接 100+z，MOFI 原始行為）；**資料是日線**，period=120 是 120 個交易日窗。

---

## Parameter Mapping to MOFI

| 參數 | 值 | 說明 |
|---|---|---|
| period | 120 日 | `--period 120`（MOFI 預設） |
| momp | 30 日 | 由 MOMP 表查詢，120→30 |
| 基準 | 加權指數含息 | `TaiwanStockTotalReturnIndex / TAIEX` |
| 時間框架 | 日線 | 無 resample（MOFI 使用日頻） |
| 剛進入回看 | 固定 12 點 | MOFI JS 硬編碼 tailLen=12 |
| 用還原值 | 是（部分） | 基準用全報酬指數；個股用未除權息（免費層無 adj-close） |

---

## How to Run

```bash
# Activate venv
source /home/ai-mac/Desktop/AI_MAC/Q_Fin/.venv/bin/activate

# Full run with MOFI defaults (period=120 days, daily data)
python run_rrg.py

# Custom period (e.g. 60-day short-term)
python run_rrg.py --period 60 --start 2021-01-01 --max-stocks 15

# Force re-fetch (ignore parquet cache)
python run_rrg.py --force-refresh

# Run tests (28 cases including MOFI formula verification)
python -m pytest test_rrg.py -v
```

**Outputs** written to `output/`:
- `rrg_snapshot_<date>.csv` — sector RS-Ratio, RS-Momentum, quadrant, just_entered flag
- `rrg_<date>.png` — RRG scatter plot with trailing paths (★ = 剛進入第一象限)

**Cache** written to `data/*.parquet` — re-used on subsequent runs.

---

## 與 XQ / MOFI_XQ 的差異（誠實揭露）

### 已解決（MOFI 公式已還原）
- RS-Ratio/RS-Momentum 計算邏輯：與 MOFI 行內 JS 完全一致（EMA 預平滑、差分動能、rollZmom 不減均值、SCALE=1、日頻資料、固定 12 點剛進入）。
- 詳見 `docs/mofi-xq-rrg-validation.md` 與 `output/before_after_diff.md`。

### 仍不可知
1. **XQ 精選族群成分與權重**：XQ 的 152 個族群指數是平台私有資料，成分股與加權方式不對外公開。
   本版本使用 FinMind `industry_category` 等權平均，族群總數（36 vs 152）與組成均不同。
2. **個股還原值（adj-close）**：FinMind 免費層的 adj-close endpoint 回 400；個股使用未除權息收盤，
   高股息個股的 RS 相對 MOFI 會低估。基準使用全報酬指數（TaiwanStockTotalReturnIndex）。
3. **即時數值比對**：MOFI 工具的即時輸出在登入牆後（需 YouTube 會員解鎖碼），
   演算法邏輯一致，但無法做最終逐點數值驗收。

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
