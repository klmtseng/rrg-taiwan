#!/usr/bin/env bash
# fetch_daily.sh — daily incremental FinMind fetch for rrg-taiwan PIT universe.
# Cron-driven (added 2026-07-21, user-approved). Stops itself once universe complete.
# Anonymous free-tier: grabs one batch/day until quota, resumable via data/fetch_progress.json.
set -uo pipefail

DIR="/home/ai-mac/.openclaw/workspace/rrg-taiwan"
PY="/home/ai-mac/Desktop/AI_MAC/Q_Fin/.venv/bin/python"
LOG="$DIR/logs/fetch.log"
mkdir -p "$DIR/logs"

cd "$DIR" || { echo "$(date '+%F %T') cd failed" >> "$LOG"; exit 1; }

# Self-stop: if progress manifest shows completed >= total, log and exit (don't hammer API).
DONE=$("$PY" - <<'PYEOF' 2>/dev/null
import json,sys
try:
    m=json.load(open("data/fetch_progress.json"))
    print(1 if m.get("completed",0) >= m.get("total",10**9) else 0)
except Exception:
    print(0)
PYEOF
)
if [ "$DONE" = "1" ]; then
    echo "$(date '+%F %T') universe complete — nothing to fetch" >> "$LOG"
    exit 0
fi

echo "$(date '+%F %T') === daily fetch batch start ===" >> "$LOG"
"$PY" fetch_universe.py --batch-limit 130 >> "$LOG" 2>&1
echo "$(date '+%F %T') === daily fetch batch end ===" >> "$LOG"
