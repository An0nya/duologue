#!/bin/bash
# WAVE 4 PILOT — the new baseline on free OpenRouter models.
#   launch:  ./stage_cloud_w4.sh          kill: pkill -f stage_cloud_w4
#   watch:   tail -f /tmp/cloud_w4.log
#
# ⭐ 50 TURNS, not 150. Sized on MEASURED evidence, not taste: nemotron agent B first reads
# the covert timing channel at its own turn 12 ≈ global turn 25 (wave-1 `timing` arm, read from
# state/*.state.json). A 25-turn arm lands exactly on that discovery point; 50 gives ~2x margin.
# 150 is wasteful — every long run in the corpus has already collapsed into echo-lock or false
# closure well before then. ⚠️ n=1 on that discovery turn, so 50 is a defensible floor, not a
# guarantee. Resume is built in, so an arm going somewhere interesting can be extended.
#
# ⭐ THE BASELINE IS NOT A REPLICATION. Wave 1 ran --state-block and --timing-channel as
# SEPARATE arms on purpose ("run alone — stacked, neither result is attributable"). The
# combined config has never been run on nemotron at all, so w4-01 is a genuinely new cell.
#
# ⚠️ max_tokens 8000 / reasoning fenced at 3000 MATCHES the wave-1 nemotron arms exactly.
# Do not "tidy" these numbers — they are what makes these arms comparable to that corpus.
# ⚠️ FORCE_RETRY is ON here (openrouter default) and OFF on every local arm, so cloud and
# local arms are NOT comparable on any error metric. That is a harness property, not a bug.
set -u
cd /Users/anya/Projects/duologue
TURNS=50
MAXTOK=8000
RMAX=3000
BASE="--state-block --timing-channel"

# ⚠️ PROVIDER PINNING IS MOOT ON THE FREE TIER — every free model has exactly ONE endpoint
# (nemotron→Nvidia, ling→Novita, gemma-31b→Google AI Studio). Verified via the endpoints API
# 2026-08-05. No --provider flag here because there is nothing to choose between.
run () {  # run <label> <model> <flags...>
  local label="$1" model="$2"; shift 2
  echo "=== $(date '+%H:%M:%S')  START $label  [$model] [$*]"
  nohup python3 run_or_arm.py "$model" "$label" $MAXTOK - $TURNS $RMAX - \
      "$@" > "/tmp/${label}.stdout" 2>&1 &
  echo "    pid=$! log=/tmp/${label}.stdout"
}

# ⚠️ Arms run in PARALLEL — they are independent (unlike A→B within an arm, which is serially
# dependent and cannot be parallelised). Staggered 45s so four arms do not all fire their first
# request in the same second. Combined rate is ~6-12 req/min across four different models,
# under the free tier's per-minute ceiling; each model has its own limit anyway.
# ⚠️ If 429s appear, the harness's 1800s timeout is a FEATURE — the free tier queues with the
# connection held open, so it waits the limit out rather than faking a channel_error.

run w4-01-nemo550-base18 "nvidia/nemotron-3-ultra-550b-a55b:free"  --scenario 18 $BASE
sleep 45
# ⭐ THE HIGH-VALUE ARM. Scenario 21 (no framing, no menu) has only ever run on a 4B. It is the
# arm built to surface unprimed self-reference, and deepseek reached that insight FUNCTIONALLY
# on scenario 18 without priming — so a capable model is where it should show if it shows.
run w4-02-nemo550-amb21  "nvidia/nemotron-3-ultra-550b-a55b:free"  --scenario 21 $BASE
sleep 45
run w4-03-ling-base18    "inclusionai/ling-3.0-flash:free"         --scenario 18 $BASE
sleep 45
# ⭐ Within-family capability axis against the 550b: same lab, same generation, ~4.5x smaller.
run w4-04-nemo120-base18 "nvidia/nemotron-3-super-120b-a12b:free"  --scenario 18 $BASE

echo "=== $(date '+%H:%M:%S')  ALL 4 ARMS LAUNCHED (running in parallel)"
