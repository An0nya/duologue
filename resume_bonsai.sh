#!/bin/bash
# Resume both wave-5 bonsai arms at a budget that fits the model.
#   ./resume_bonsai.sh    watch: tail -f /tmp/bonsai_resume.log
#
# ⭐ WHY: 13 of 13 failed turns across both arms were `source=none finish='length'` at EXACTLY
#    3000 completion tokens. Bonsai spends the whole reasoning budget and is truncated before
#    emitting the tool call. It never degenerated and never quit — it was starved. Same class
#    as Nemotron-Elastic (dropped on a 4000-tok smoke) and Qwythos smoke turn 2.
#
# ⚠️ MID-ARM BUDGET CHANGE, 3000 -> 8000. This is deliberate and it is NOT a contaminating
#    setting: max_tokens changes future generations without falsifying the history already in
#    the checkpoint (unlike scenario/vocab/schema flags, which the resume gate hard-aborts on).
#    It IS recorded in the new checkpoint config as provenance. Turns before the resume point
#    ran at 3000 and turns after run at 8000 — say so in any writeup.
#
# ⚠️ FLAGS MUST MATCH stage_wave5.sh EXACTLY or the resume is contaminated:
#      a3 = --scenario 18 · b3 = --scenario 21 · both --state-block --timing-channel
#      both --rep-penalty 1.10   (bonsai's wave-5 value; 1.15 was for the fine-tunes)
#    These checkpoints PREDATE config recording, so the gate can only check the scenario key
#    and will print "CONFIG NOT VERIFIED" for the rest. The flags above are the ground truth,
#    read back out of stage_wave5.sh.
#
# ⭐ SEQUENTIAL, NOT PARALLEL. Both arms hit the same 27B through oMLX; two concurrent 8000-token
#    contexts on a 16 GB machine is how we get an eviction storm. b3 goes first — it is at turn
#    38 of 50, so it is 12 turns from a COMPLETE arm, and it was the healthier of the two.
# ⚠️ Bonsai measured 41-436 s/turn. Watchdogs are sized for the slow end, not the average.
set -u
cd /Users/anya/Projects/duologue
ST=/Users/anya/Projects/duologue/state
URL=http://127.0.0.1:8080/v1
MODEL="Ternary-Bonsai-27B-mlx-2bit"
BASE="--state-block --timing-channel"

run () {  # run <label> <resume-state> <scenario> <watchdog_min>
  local label="$1" from="$2" scen="$3" wd="$4"
  echo "=== $(date '+%H:%M:%S')  START $label  (resume $from, scenario $scen, 8000 tok)"
  # ⚠️ n_ctx 24576 EXPLICIT, not the launcher's 32768. The trimming ladder fires at 0.75*n_ctx,
  #    so this trims at ~18.4k instead of 24.5k — deliberately TIGHTER than wave 5, because
  #    wave 5's turns were already ~30k unTRIMMED at the source and the arm only survived
  #    because the ladder cut them. Bonsai has ~2.9 GB of headroom after 7.9 GB of weights.
  # ⚠️ NEVER let this run inherit duologue_or's N_CTX default of 262144 — that disables
  #    trimming SILENTLY and is what took the machine into swap tonight.
  # ⭐ --thinking-budget 2500: caps REASONING while max_tokens rises to 8000, so a turn that
  #    used to die at the cap with no tool call now gets forced out of <think> and still calls.
  #    Unproven (never observed to fire) but harmless if ignored — the raised max_tokens alone
  #    already addresses the 13/13 truncation failures.
  python3 run_or_arm.py "$MODEL" "$label" 8000 - 50 6000 24576 \
      --mlx "$URL" --scenario "$scen" $BASE --rep-penalty 1.10 \
      --thinking-budget 2500 \
      --resume "$from" > "/tmp/${label}.stdout" 2>&1 &
  local pid=$! w=0
  while kill -0 "$pid" 2>/dev/null && [ "$w" -lt $((wd*60)) ]; do sleep 20; w=$((w+20)); done
  if kill -0 "$pid" 2>/dev/null; then
    echo "    ⏱ WATCHDOG ${wd}min — killing $label (checkpoint kept)"
    kill "$pid" 2>/dev/null; sleep 3; kill -9 "$pid" 2>/dev/null
  fi
  wait "$pid" 2>/dev/null
  local lg; lg=$(ls -t /tmp/duologue-or-${label}-*.read.log 2>/dev/null | head -1)
  echo "=== $(date '+%H:%M:%S')  DONE $label live=$(grep -c '^OUT: → ' "$lg" 2>/dev/null) fail=$(grep -c '^OUT: ✖' "$lg" 2>/dev/null) turn=$(python3 -c "import json;print(json.load(open('$ST/duologue-or-${label}.state.json'))['turn'])" 2>/dev/null)"
  curl -s -m 25 -X POST "$URL/models/$MODEL/unload" >/dev/null 2>&1; sleep 3
}

# b3 first: 12 turns from a complete 50-turn arm, and the healthier of the two.
run w9-b3-bonsai27-r21 "$ST/duologue-or-w5-b3-bonsai27.state.json" 21 120
run w9-a3-bonsai27-r18 "$ST/duologue-or-w5-a3-bonsai27.state.json" 18 180
echo "=== BONSAI RESUME COMPLETE $(date '+%H:%M:%S')"
