#!/bin/bash
# Smoke ONLY the two freshly-downloaded models. Run AFTER `omlx restart` makes them
# visible (they are symlinks into /Users/anya/models, the single scanned dir).
# ⚠️ Ministral is a *Reasoning* variant — watch for finish_reason='length', which is how
#    a thinking model fails here: it burns the budget before emitting the tool call.
#    That is the qwen3.5-4B failure mode from wave 1.5, not a tool-parsing problem.
set -u
cd /Users/anya/Projects/duologue
URL=http://127.0.0.1:8080/v1
unload () { curl -s -m 20 -X POST "$URL/models/$1/unload" >/dev/null 2>&1; sleep 2; }

smoke () {
  local tag="$1" model="$2"; shift 2
  echo "--- $(date '+%H:%M:%S')  $tag  ($model)"
  python3 run_or_arm.py "$model" "smoke-$tag" 6000 - 4 2500 32768 \
      --mlx "$URL" "$@" > "/tmp/smoke-$tag.stdout" 2>&1 &
  local pid=$! w=0
  while kill -0 "$pid" 2>/dev/null && [ "$w" -lt 900 ]; do sleep 5; w=$((w+5)); done
  kill -0 "$pid" 2>/dev/null && { echo "    ⏱ TIMEOUT ${w}s"; kill "$pid" 2>/dev/null; }
  wait "$pid" 2>/dev/null; local rc=$?
  local log; log=$(ls -t /tmp/duologue-or-smoke-$tag-*.read.log 2>/dev/null | head -1)
  if [ -z "$log" ]; then echo "    ✖ NO LOG (rc=$rc)"; unload "$model"; return; fi
  local live fail; live=$(grep -c '^OUT: → ' "$log"); fail=$(grep -c '^OUT: ✖' "$log")
  echo "    rc=$rc  live=$live  failed=$fail  $( [ "$live" -ge 3 ] && echo 'PASS (>=3/4)' || echo '✖ FAIL — drop from wave' )"
  # ⚠️ FIXED 2026-08-04. This grepped `finish_reason.*length`, but the harness prints
  #    `finish='length'` — zero matches, so it reported "0 length-truncated calls" on a
  #    smoke that contained a 485s / 6000-token runaway, and that false negative was handed
  #    to Anya as reassurance. Match what the harness ACTUALLY prints, not the API field.
  echo "    length-truncated calls: $(grep -ho "finish='length'" \
      "/tmp/duologue-or-smoke-$tag-"*.log 2>/dev/null | wc -l | tr -d ' ')"
  unload "$model"
  vm_stat | awk '/Pages wired/{gsub(/\./,"");printf "    wired after unload: %.2f GB\n",$4*16384/1073741824}'
}

smoke gemma12b   Gemma-4-12B-it-oQ4                  --scenario 18
smoke ministral  Ministral-3-14B-Reasoning-2512-4bit --scenario 18
echo "=== NEW-MODEL SMOKE COMPLETE $(date '+%H:%M:%S') ==="
