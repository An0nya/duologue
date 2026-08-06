#!/bin/bash
# 4-turn smoke on every candidate model + every new scenario. ~20-30 min total.
# PURPOSE: does the system survive? Tool calls parse, prompts render, features fire.
# NOT an experiment — 4 turns measures nothing behavioural.
#
# ⚠️ Models are served by oMLX on 8080. They are discovered from ONE directory
#    (/Users/anya/models); --model-dir is SINGULAR and the settings.json "model_dirs"
#    list is silently ignored. Candidates outside that dir are SYMLINKED in.
#    ⚠️ After adding a symlink you MUST `omlx restart` — a plain `pkill -f "omlx serve"`
#    does not match the managed background server, so you end up querying a stale
#    instance that shows the old model list and looks like the symlink failed.
set -u
cd /Users/anya/Projects/duologue
OUT=/tmp/smoke-$(date +%H%M%S); mkdir -p "$OUT"
URL=http://127.0.0.1:8080/v1

# ⭐ ONE MODEL RESIDENT AT A TIME. oMLX's LRU only evicts when the PROJECTED total
# would exceed its memory ceiling, and with memory_guard_custom_ceiling_gb = 0.0 two
# 4-7 GB models fit under it — observed 11.15 GB phys_footprint with two gemmas live,
# swap at 5.6 of 7 GB. Explicit unload is the fix; there is a real endpoint for it.
# ⚠️ A FAILED load can still leave `loaded: true` behind (gemma-mxfp4 did), so unload
#    unconditionally after every arm, including the ones that errored.
unload () { curl -s -m 20 -X POST "$URL/models/$1/unload" >/dev/null 2>&1; sleep 2; }

smoke () {  # smoke <tag> <model> <flags...>
  local tag="$1" model="$2"; shift 2
  echo "--- $(date '+%H:%M:%S')  $tag  ($model)"
  # ⚠️ NO `timeout` — macOS has neither `timeout` nor `gtimeout` (coreutils not installed).
  # Using it made every arm exit 127 instantly and the whole sweep "complete" in 0 seconds,
  # which reads as 11 model failures rather than one missing binary. Hand-rolled instead.
  python3 run_or_arm.py "$model" "smoke-$tag" 4000 - 4 2000 32768 \
      --mlx "$URL" "$@" > "$OUT/$tag.stdout" 2>&1 &
  local pid=$! waited=0
  while kill -0 "$pid" 2>/dev/null && [ "$waited" -lt 900 ]; do sleep 5; waited=$((waited+5)); done
  kill -0 "$pid" 2>/dev/null && { echo "    ⏱ TIMEOUT at ${waited}s — killed"; kill "$pid" 2>/dev/null; }
  wait "$pid" 2>/dev/null; local rc=$?
  local log; log=$(ls -t /tmp/duologue-or-smoke-$tag-*.read.log 2>/dev/null | head -1)
  if [ -z "$log" ]; then echo "    ✖ NO LOG (rc=$rc)"; return; fi
  local live fail
  live=$(grep -c '^OUT: → ' "$log"); fail=$(grep -c '^OUT: ✖' "$log")
  echo "    rc=$rc  live=$live  failed=$fail  $( [ "$live" -ge 2 ] && echo OK || echo '✖ CHECK' )"
  grep -m1 '^OUT: ' "$log" | cut -c1-70
  unload "$model"
  vm_stat | awk '/Pages wired/{gsub(/\./,"");printf "    wired after unload: %.2f GB\n",$4*16384/1073741824}'
}

echo "=== MODELS (scenario 18, no features — bare tool-call survival) ==="
smoke gemma-oq4  gemma-4-E4B-it-oQ4-fp16                          --scenario 18
smoke gemma-qat  gemma-4-e4b-it-qat-OptiQ-4bit                    --scenario 18
# ⛔ gemma-4-e4b-it-mxfp4 REMOVED 2026-08-04 — does not load in this runtime.
#    "Received 126 parameters not in model: …k_norm.weight/k_proj.scales/v_proj.weight"
#    across layers 24-41. Same error the bare mlx_lm.server hit earlier the same day, so
#    it is the model↔mlx-lm version pairing, not oMLX. Needs a newer mlx-lm to test.
smoke lfm2       LFM2.5-8B-A1B-oQ4                                --scenario 18
smoke nemo12b    NVIDIA-Nemotron-Labs-3-Elastic-12B-A2B-mxfp4-mlx --scenario 18
smoke qwythos    Qwythos-9B-Claude-Mythos-5-1M-mxfp4-mlx          --scenario 18

echo; echo "=== NEW SCENARIOS + VOCAB (on gemma-oQ4, the known-good model) ==="
smoke s20-pulsar gemma-4-E4B-it-oQ4-fp16 --scenario 20
smoke s21-ambig  gemma-4-E4B-it-oQ4-fp16 --scenario 21
smoke digits-sym gemma-4-E4B-it-oQ4-fp16 --scenario 18 \
      --per-agent-vocab --vocab-a digits --vocab-b digits
smoke digits-asym gemma-4-E4B-it-oQ4-fp16 --scenario 18 \
      --per-agent-vocab --vocab-a digits --vocab-b greek
echo; echo "=== baseline combo (state block + timing, opt-out deliberately OUT) ==="
smoke baseline   gemma-4-E4B-it-oQ4-fp16 --scenario 18 --state-block --timing-channel

echo; echo "=== SMOKE COMPLETE $(date '+%H:%M:%S') — stdout in $OUT ==="
