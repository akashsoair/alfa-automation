#!/usr/bin/env bash
# Launch all camera stages for one experiment in parallel, then write
# EXP_summary_report.md + EXP_summary_report.pdf.
#
# Usage:
#   bash scripts/launch_exp.sh EXP
#   bash scripts/launch_exp.sh exp_1
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: bash scripts/launch_exp.sh <source_exp>

Reads media from data/raw/<source_exp>/ and writes this run to a new
outputs/results/<source_exp>_YYYYMMDD_HHMMSS/ folder. Stages run in parallel,
then the summary markdown + PDF are generated in that folder.

Stages with no media are skipped. Failed stages are reported; the summary
is still generated from whatever outputs exist.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

EXP="${1:-}"
if [[ -z "$EXP" ]]; then
  usage
  exit 1
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON="$ROOT/.venv/bin/python"
else
  PYTHON="${PYTHON:-python3}"
fi

export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"

RAW="$ROOT/data/raw/$EXP"
if [[ ! -d "$RAW" ]]; then
  echo "error: experiment folder not found: $RAW" >&2
  exit 1
fi

# Each launch writes a new folder: <source_exp>_YYYYMMDD_HHMMSS
unset ALFA_RESULT_ID
export ALFA_SOURCE_EXP="$EXP"
export PYTHONUNBUFFERED=1
RESULT_ID="$("$PYTHON" -c "import sys; from alfa_automation.utils.results import allocate_result_id; print(allocate_result_id(sys.argv[1]))" "$EXP")"
export ALFA_RESULT_ID="$RESULT_ID"
OUT="$ROOT/outputs/results/$RESULT_ID"
LOG_DIR="$OUT/launch_logs"
mkdir -p "$LOG_DIR"
"$PYTHON" -c "import sys; from alfa_automation.utils.results import write_run_manifest; write_run_manifest(sys.argv[1], sys.argv[2])" "$EXP" "$RESULT_ID"

has_media() {
  local dir="$1"
  [[ -d "$dir" ]] || return 1
  find "$dir" -type f ! -name '.gitkeep' -print -quit | grep -q .
}

declare -a PIDS=()
declare -a NAMES=()
declare -a LOGS=()
declare -a STARTS=()
EXP_START="$(date +%s.%N)"

launch_stage() {
  local name="$1"
  shift
  local log="$LOG_DIR/${name}.log"
  echo "launch  $name  ->  $log"
  STARTS+=("$(date +%s.%N)")
  (
    export ALFA_STAGE_NAME="$name"
    export ALFA_PROGRESS_FILE="$LOG_DIR/${name}.progress"
    t0="$(date +%s.%N)"
    echo "[$(date -Is)] start $name"
    set +e
    "$@"
    status=$?
    set -e
    t1="$(date +%s.%N)"
    elapsed="$("$PYTHON" -c "print(round(float('$t1') - float('$t0'), 3))")"
    echo "[$(date -Is)] done  $name  elapsed_s=${elapsed}"
    printf '%s\n' "$elapsed" >"$LOG_DIR/${name}.elapsed"
    exit "$status"
  ) >"$log" 2>&1 &
  PIDS+=("$!")
  NAMES+=("$name")
  LOGS+=("$log")
}

echo "=== launch_exp: $EXP ==="
echo "python: $PYTHON"
echo "raw:    $RAW"
echo "result: $RESULT_ID"
echo "out:    $OUT"
echo

# Stage 1 — BodyCam backside
if has_media "$RAW/bodycam_backside"; then
  launch_stage bodycam_backside \
    "$PYTHON" "$ROOT/scripts/run_bodycam_backside.py" --exp "$EXP" --result "$RESULT_ID"
else
  echo "skip    bodycam_backside  (no media)"
fi

# Stage 2 — DocCam
if has_media "$RAW/doccam"; then
  launch_stage doccam \
    "$PYTHON" "$ROOT/scripts/run_doc_cam.py" --exp "$EXP" --result "$RESULT_ID"
else
  echo "skip    doccam  (no media)"
fi

# Stage 3 — BodyCam interior
if has_media "$RAW/bodycam_interior"; then
  launch_stage bodycam_interior \
    "$PYTHON" "$ROOT/scripts/run_bodycam_interior.py" --exp "$EXP" --result "$RESULT_ID"
else
  echo "skip    bodycam_interior  (no media)"
fi

# Stage 4a — EventCam
if has_media "$RAW/eventcam"; then
  launch_stage eventcam \
    "$PYTHON" "$ROOT/scripts/run_eventcam.py" --exp "$EXP" --result "$RESULT_ID"
else
  echo "skip    eventcam  (no media)"
fi

# Stage 4b — HandCam
if has_media "$RAW/handcam"; then
  launch_stage handcam \
    "$PYTHON" "$ROOT/scripts/run_handcam.py" --exp "$EXP" --result "$RESULT_ID"
else
  echo "skip    handcam  (no media)"
fi

if [[ ${#PIDS[@]} -eq 0 ]]; then
  echo "error: no stages launched (no media under $RAW)" >&2
  exit 1
fi

echo
echo "progress:"
"$PYTHON" "$ROOT/scripts/watch_stage_progress.py" "$LOG_DIR" "${NAMES[@]}" &
WATCH_PID=$!

echo
echo "waiting for ${#PIDS[@]} stage(s)..."
FAIL=0
TIMING_JSON="$LOG_DIR/timing.json"
STAGE_JSON=""
declare -a STATUSES=()
declare -a ELAPSEDS=()
for i in "${!PIDS[@]}"; do
  pid="${PIDS[$i]}"
  name="${NAMES[$i]}"
  start="${STARTS[$i]}"
  status="ok"
  if wait "$pid"; then
    status="ok"
  else
    FAIL=1
    status="failed"
    if [[ -f "$LOG_DIR/${name}.progress" ]]; then
      "$PYTHON" - "$LOG_DIR/${name}.progress" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
try:
    data = json.loads(path.read_text(encoding="utf-8"))
except Exception:
    data = {}
if not isinstance(data, dict):
    data = {}
data["status"] = "failed"
path.write_text(json.dumps(data) + "\n", encoding="utf-8")
PY
    fi
  fi
  if [[ -f "$LOG_DIR/${name}.elapsed" ]]; then
    elapsed="$(cat "$LOG_DIR/${name}.elapsed")"
  else
    end="$(date +%s.%N)"
    elapsed="$("$PYTHON" -c "print(round(float('$end') - float('$start'), 3))")"
  fi
  STATUSES+=("$status")
  ELAPSEDS+=("$elapsed")
  if [[ -n "$STAGE_JSON" ]]; then
    STAGE_JSON+=","
  fi
  STAGE_JSON+="\"$name\": {\"status\": \"$status\", \"elapsed_s\": $elapsed}"
done
WALL="$("$PYTHON" -c "import time; print(round(float('$(date +%s.%N)') - float('$EXP_START'), 3))")"
"$PYTHON" - <<PY
import json
from pathlib import Path
payload = {
    "exp": "$EXP",
    "result_id": "$RESULT_ID",
    "parallel": True,
    "wall_elapsed_s": float("$WALL"),
    "stages": {${STAGE_JSON}},
}
Path("$TIMING_JSON").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print("wrote $TIMING_JSON")
PY

if [[ -n "${WATCH_PID:-}" ]]; then
  wait "$WATCH_PID" || true
fi

echo
for i in "${!PIDS[@]}"; do
  name="${NAMES[$i]}"
  status="${STATUSES[$i]}"
  elapsed="${ELAPSEDS[$i]}"
  if [[ "$status" == "ok" ]]; then
    echo "ok      $name"
  else
    echo "FAILED  $name  (see ${LOGS[$i]})" >&2
  fi
  echo "time    $name  ${elapsed}s"
done

echo
echo "=== summary report ==="
"$PYTHON" "$ROOT/scripts/regen_summary_report.py" "$RESULT_ID"

MD="$OUT/${RESULT_ID}_summary_report.md"
PDF="$OUT/${RESULT_ID}_summary_report.pdf"
echo
echo "report: $MD"
echo "pdf:    $PDF"

if [[ "$FAIL" -ne 0 ]]; then
  echo "warning: one or more stages failed; summary still written." >&2
  exit 1
fi
