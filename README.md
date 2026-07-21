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

## PIT 資料層設計（2026-07-21）

### 宇宙建構（存活者偏誤最小化）

```
宇宙 = TaiwanStockInfo (當前上市 TWSE) + TaiwanStockDelisting (2022起下市)
上市代理日 = TaiwanStockPrice 最早有資料日（非真正 IPO 日；代理誤差 ≤ 幾個交易日）
下市日 = TaiwanStockDelisting.date（2001 起，免費層）
PIT 成分過濾: 某日只納入 listing_proxy <= date 且 delisting_date > date 的股
宇宙總數 (2026-07-21): 1293 支（現存 1232 + 下市 61）
```

### 族群指數設計（P1-1、P1-2 修正）

**P1-1 — 等權報酬（不是價格水平）**
```python
# build_sector_index() 核心邏輯
returns = price_df.pct_change()           # 各股日報酬
eq_return = returns.mean(axis=1)          # 等權平均日報酬
index = (1 + eq_return).cumprod() * 100  # 累乘 rebase-100
```
- 高價股（如 1000 元）與低價股（如 10 元）等權貢獻，修掉舊版 `build_sector_prices` 的高價主導偏誤。

**P1-2 — 含息一致**
- 個股：`get_stock_adjusted_close()`（TaiwanStockDividend 自建除息還原，backward-adjusted chain）
- 基準：TAIEX `TaiwanStockTotalReturnIndex`（全報酬，已含息）
- 兩邊一致，修掉個股未還原 vs 基準含息的不對稱偏誤。

**P2-1 — 覆蓋誠實**
- `build_sector_index()` 同時回傳 `n_members` dict（族群每日實際成分數）。
- 使用者應回報每日實際成分數，不是靜態全行業股數。

### 個股還原口徑（Backward Adjustment）

調整口徑：往前回推法（Backward chain-linked factor）
- 現金股利 f = close_ex / (close_ex + cash_div)，歷史 close × f
- 股票股利 f = 1 / (1 + stock_div/1000)，歷史 close × f
- 多次除息：從最新往最舊累乘，使還原序列在除息日無跳空
- 無股利資料：回傳原始 close，印出警告（已知偏誤，不拋例外）

### 斷點續取器 fetch_universe.py

```bash
# 第一次執行（抓前 120 支，撞 402 自動停）
python fetch_universe.py --batch-limit 120

# 每日續抓（跳過已快取，從剩餘接著）
python fetch_universe.py --batch-limit 120

# 查進度
python fetch_universe.py --status
```
- 進度存於 `data/fetch_progress.json`
- HTTP 402 → 優雅停止，印「今天抓了X支，剩Y支，估計N天」
- 2026-07-21 第一批：抓了 120/1293 支，剩 1173 支，估計還需 ~9.8 天（120支/天）

---

## 與 XQ / MOFI_XQ 的差異（誠實揭露）

### 已解決
- RS-Ratio/RS-Momentum 計算邏輯：與 MOFI 行內 JS 完全一致（EMA 預平滑、差分動能、rollZmom 不減均值、SCALE=1、日頻資料、固定 12 點剛進入）。
- P1-1（高價主導）：改用等權報酬指數。
- P1-2（含息不一致）：個股用 TaiwanStockDividend 自建還原，基準用 TAIEX TotalReturn。
- 存活者偏誤：納入 TaiwanStockDelisting 下市股，PIT 成分過濾。

### 仍不可知
1. **前視分類偏誤（2022+ 限制）**：FinMind `industry_category` 只有當前快照，無歷史版本。
   2021 年 TWSE 分類改制（新增數位雲端、綠能環保等）前後的分類定義不一致。
   **回測期建議從 2022-01-01 起**，偏誤相對可控但仍存在，研究報告需誠實揭露。
   免費替代源不存在；付費選項：TEJ 台灣經濟新報（年費數萬起）。
2. **上市代理日誤差**：以 TaiwanStockPrice 最早日代理 IPO 日，可能晚幾個交易日。
   對月度 RRG 輪動影響可接受。
3. **XQ 精選族群成分與權重**：XQ 的 152 個族群指數成分股不對外公開，
   本版本使用 FinMind `industry_category` 分類（36 個產業），族群定義不同。
4. **即時數值比對**：MOFI 工具輸出在登入牆後，演算法邏輯一致但無法做逐點數值驗收。

---

## Backtest Engine (`backtest.py`)

RRG sector rotation backtest — lookahead-safe, PIT-correct, with honest short-sample disclosure.

```bash
# Smoke test (partial universe — NOT for publication)
python backtest.py --smoke --rebalance M --hold leading --cost-bps 44

# Full run (after fetch_universe.py completes full 1293-stock universe)
python backtest.py --rebalance M --hold leading --cost-bps 44
python backtest.py --rebalance W --hold topN --n 3 --cost-bps 44
python backtest.py --rebalance M --hold just_entered --no-cash-when-empty

# Run backtest tests (lookahead + cost + return + empty portfolio)
python -m pytest test_backtest.py -v
```

### Key design decisions

| Concern | Decision | Rationale |
|---|---|---|
| Execution timing | T+1 close (signal at T) | No lookahead; symmetric entry/exit |
| Return compounding | Simple returns, prod(1+r) chain | Additive across equal-weight legs; no log/simple mixing bias |
| Cost model | cost_bps per leg (buy + sell) | Taiwan: 0.1425% brokerage + 0.3% STT on sell ≈ 44bps default |
| Empty portfolio | --cash-when-empty (default) or benchmark | Explicit control; no silent cash drag |
| Lookahead test | Mutate post-pivot data, verify pre-pivot NAV unchanged | Embedded `run_lookahead_test()` callable from tests |
| Short sample | 2022-01-01+ only (forward-looking classification bias) | Disclosed in summary + metrics JSON |

### Outputs (per run)

```
output/backtest_<params>.csv          — equity curve vs TAIEX benchmark
output/backtest_<params>.png          — chart (watermarked SMOKE TEST if partial universe)
output/backtest_<params>_metrics.json — CAGR, vol, Sharpe, MaxDD, Calmar, IR, etc.
```

**Official results pending: run `python fetch_universe.py` until 1293/1293 stocks complete,
then re-run `python backtest.py` without `--smoke`.**

---

## File Structure

```
rrg-taiwan/
├── rrg.py              # Core math: rs_ratio, rs_momentum, classify_quadrant, just_entered_leading
├── data_fetch.py       # FinMind API client + parquet cache + get_stock_adjusted_close + build_sector_index
├── universe.py         # Universe builder (TaiwanStockInfo + TaiwanStockDelisting)
├── fetch_universe.py   # Resumable batch fetcher with HTTP 402 graceful stop
├── run_rrg.py          # Main runner: CLI args → data → CSV + PNG
├── backtest.py         # Backtest engine — lookahead-safe, PIT, cost model, metrics
├── test_rrg.py         # 28 formula tests (all pass)
├── test_data_layer.py  # 11 data layer tests: P1-1 equal-weight, P1-adj no-gap, PIT exclusion
├── test_backtest.py    # 16 backtest tests: lookahead × 3, cost × 3, return × 3, empty × 4, calendar × 3
├── data/               # Parquet cache + universe.parquet + fetch_progress.json
├── output/             # CSV + PNG + metrics JSON outputs
└── README.md           # This file
```
