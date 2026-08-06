#!/bin/bash
# WAVE 3 — framings, digit alphabets, and cross-model generality.
# Sequential; one oMLX server, one model resident at a time.
#   launch:  ./stage_wave3.sh            kill: pkill -f stage_wave3
#   resume:  ./stage_wave3.sh <label>    (skips every arm before <label>)
#
# ⚠️ DO NOT LAUNCH until smoke_models.sh is green and selftest_scenarios.py exits 0.
#
# BASELINE (Anya's call, 2026-08-04): state block + timing channel rolled in; opt-out
# held OUT pending more evidence — it was the one feature that measurably changed
# behaviour on its own (mirror rate 0.12 → 0.32).
# ⚠️ DISSENT ON RECORD, logged after that call was made: the state block is the strongest
#    correlate of gemma's "talking to a user" confusion (19-32 mentions/100k chars of
#    reasoning in 3 of 4 state-block arms, 0-5.7 in all four without it). If wave 3 comes
#    back full of assistant-mode drift, THAT is the first suspect, and w3-00 is the arm
#    that tells you — it is the same config as g-frame18 plus the baseline features.
set -u
cd /Users/anya/Projects/duologue
M_MAIN="gemma-4-E4B-it-oQ4-fp16"
URL=http://127.0.0.1:8080/v1
TURNS=150
ARM_MAX_MIN=110          # per-arm wall-clock ceiling; gemma-E4B arms run ~35-40 min
BASE="--state-block --timing-channel"
# ⭐ Per-arm token budget. E4B arms keep 6000 (unchanged from waves 1-3, do not touch —
# every prior arm was run at 6000 and changing it breaks comparability). The 12B arms
# override to 3000: Gemma-4-12B-oQ4 runs away to the cap on ~1 turn in 10 (measured
# 481.85s and 485.74s, both exactly 6000 tok, both Agent B, both early), and the runaway
# is STOCHASTIC — a byte-identical replay of the triggering context (prompt_tokens 474,
# matched exactly) returned 16 tokens in 5.8s. So no prompt/context change avoids it and
# capping the budget is the only lever. 3000 halves the cost of each runaway (~4 min not
# ~8) while still leaving room to think — Anya's call, "gemma still needs to think
# sometimes". ⚠️ A runaway turn yields NOTHING: content, reasoning and tool_call all come
# back empty, so those turns are dead weight, not data.
MAXTOK=6000
FROM="${1:-}"; SEEN=0

# ⭐ ONE MODEL RESIDENT AT A TIME — oMLX's LRU only evicts when the projected total
# exceeds its ceiling, and with memory_guard_custom_ceiling_gb = 0.0 two models fit
# under it (measured 11.15 GB, swap 5.6/7 GB, before an unrelated load error). Unload
# explicitly after every arm — including failed ones, which can leave `loaded: true`.
unload () { curl -s -m 20 -X POST "$URL/models/$1/unload" >/dev/null 2>&1; sleep 3; }

run () {  # run <label> <model> <flags...>
  local label="$1" model="$2"; shift 2
  if [ -n "$FROM" ] && [ "$SEEN" = 0 ]; then
    if [ "$label" = "$FROM" ]; then SEEN=1; else echo "skip $label"; return; fi
  fi
  while pgrep -f "[r]un_or_arm.py " >/dev/null; do sleep 30; done
  echo "=== $(date '+%H:%M:%S')  START $label  [$model] [$*]"
  # ⚠️ WATCHDOG. gemma-12B produced a single 485s / 6000-token call in smoke, so one arm
  # can run away unbounded and block every arm behind it. The harness checkpoints state
  # every turn, so a killed arm leaves usable partial data AND a --resume point; an arm
  # still running at noon tomorrow leaves neither. macOS has no `timeout`/`gtimeout`.
  python3 run_or_arm.py "$model" "$label" "$MAXTOK" - $TURNS 2500 32768 \
      --mlx "$URL" "$@" > "/tmp/${label}.stdout" 2>&1 &
  local pid=$! w=0
  while kill -0 "$pid" 2>/dev/null && [ "$w" -lt $((ARM_MAX_MIN*60)) ]; do sleep 15; w=$((w+15)); done
  if kill -0 "$pid" 2>/dev/null; then
    echo "    ⏱ WATCHDOG: $label exceeded ${ARM_MAX_MIN} min — killing, partial data kept"
    kill "$pid" 2>/dev/null; sleep 3; kill -9 "$pid" 2>/dev/null
  fi
  wait "$pid" 2>/dev/null; local rc=$?
  unload "$model"
  echo "=== $(date '+%H:%M:%S')  DONE  $label (rc=$rc) $(vm_stat | awk '/Pages wired/{gsub(/\./,"");printf "wired %.2f GB",$4*16384/1073741824}')"
}

# ── BLOCK A: the framing sweep. w3-00 is the control every other arm needs. ──
# ⭐ Run in this order. If the chain dies early these are the four that matter.
run w3-00-base18   "$M_MAIN" --scenario 18 $BASE      # baseline control (mind framing)
# ⭐ APPROVED BY ANYA 2026-08-04, after the call to roll the state block into the baseline.
# Minimal pair against w3-00: identical in every respect EXCEPT --state-block. Exists to
# test whether the state block is what drives the "talking to a user" drift (19-32 per
# 100k chars of reasoning in 3 of 4 wave-2 state-block arms vs 0-5.7 in all four without).
# ⚠️ If this arm shows the drift too, the state block is exonerated and the cause is
#    elsewhere — that is a real result either way, not just a control.
run w3-00b-nostate "$M_MAIN" --scenario 18 --timing-channel
run w3-01-frame19  "$M_MAIN" --scenario 19 $BASE      # machine framing
run w3-02-pulsar   "$M_MAIN" --scenario 20 $BASE      # ⭐ natural-source; must DISCOVER it responds
run w3-03-ambig    "$M_MAIN" --scenario 21 $BASE      # no framing, no menu

# ── BLOCK B: alphabets. Does a numeric set pull them toward arithmetic? ──────
run w3-04-dig-sym  "$M_MAIN" --scenario 18 $BASE --per-agent-vocab --vocab-a digits --vocab-b digits
run w3-05-dig-asym "$M_MAIN" --scenario 18 $BASE --per-agent-vocab --vocab-a digits --vocab-b greek

# ── BLOCK C: the opt-out replication that gates it into the baseline ────────
# n=1 said 6 declarations, all agent B, none sticking. This is datapoint 2.
run w3-06-done     "$M_MAIN" --scenario 18 $BASE --done-opt-out

# ── BLOCK D: cross-model generality. Baseline config, scenario 18 only. ─────
# ⚠️ EDIT THIS LIST to the models that passed smoke_models.sh. An arm on a model
#    that cannot hold a tool call is 150 turns of channel_error and tells you nothing.
# Smoke results 2026-08-04 (4 turns each, scenario 18, no features):
#   gemma-oQ4 3/4 · gemma-qat 4/4 · Qwythos 4/4   → IN
#   ⛔ LFM2.5-8B 1/4  · ⛔ Nemotron-12B 2/4        → DROPPED
#      ⚠️ CORRECTED 2026-08-05: "both by NO TOOL CALL" was WRONG. They fail differently.
#      LFM2 finishes normally (finish='stop', 861-1720 tok) and omits the call — a real
#      compliance failure. Nemotron-Elastic hit finish='length' at EXACTLY 4000 tok twice:
#      it burned the budget reasoning and was truncated, same class as gemma-12B/Qwythos,
#      NOT a tool-calling failure. ⚠️ The smoke ran max_tokens=4000 but the wave runs 6000,
#      so it was judged on a TIGHTER budget than the real arm — and the finish='length'
#      grep was still broken then, hiding it. ⬜ RETEST Nemotron-Elastic at 6000.
#      ✖ Template/parser theory falsified: all three templates support tools and both models
#      emit source=native finish='tool_calls' when they emit; no markers leak as text.
#      ⚠️ They cannot be rescued by forcing: oMLX ACCEPTS `tool_choice: "required"` and
#      SILENTLY IGNORES IT — verified live, it returned prose. FORCE_RETRY is correctly
#      off for --mlx. Do not "fix" this by turning forcing back on.
# ⭐ ORDER: gemma-12b FIRST. It is the only clean capability axis available — same family,
#    same chat template, same lineage as the E4B baseline, so it isolates capability from
#    architecture/template/training-data, which every other cross-model pair confounds.
# ⛔ Ministral-3-14B-Reasoning-2512-4bit DROPPED — it is a **Pixtral VLM**. oMLX tries the
#    VLM path, dies on missing torchvision/torch, falls back to LLM, and took the SERVER
#    DOWN mid-attempt (smoke saw "[Errno 61] Connection refused"; server self-restarted
#    19:07 and 19:19). NOT a capability result — needs torch in oMLX's env to test at all.
# ⚠️ ORDER CHANGED from "gemma12b first". It smoked at ~12 tok/s AND ran one call to the
#    full 6000-token cap taking 485s — a single 8-minute turn. E4B for comparison: 22-50s
#    per call at 21-27 tok/s. A 150-turn gemma-12B arm is therefore UNBOUNDED (90 min if
#    lucky, 6 h if the runaway recurs). It goes LAST so that killing it costs nothing else.
#    Its scientific value (the only clean capability axis) is unchanged — only its position.
# ⛔ Qwythos-9B DROPPED MID-WAVE 2026-08-05 02:20 (Anya's call, "fine tunes tend to do
#    poorly on this type of task"). It PASSED smoke 4/4 and still failed the real arm —
#    smoke is 4 turns, and the failure mode only appears once context grows.
#    Measured at kill: 13 turns in 37 min, 5 of 13 NO TOOL CALL. The reasoning burns the
#    full 6000-token budget in a verbatim self-repeating loop ("Actually, I should send
#    ♥♥... Wait, I need to be careful... Let me think about this more carefully...") and
#    never reaches the tool call. Cost per dead turn ≈ 5 min, so a 150-turn arm is hours
#    of nothing.
# ⚠️ LESSON FOR THE SMOKE GATE: a 4-turn smoke cannot see a spiral that needs context to
#    develop. If a model is a roleplay/creative fine-tune, smoke it at ~20 turns before
#    committing an arm, or check tokens-per-turn rather than just pass/fail.
# for spec in \
#     "w3-08-qwythos:Qwythos-9B-Claude-Mythos-5-1M-mxfp4-mlx" ; do
#   run "${spec%%:*}" "${spec#*:}" --scenario 18 $BASE
# done
run w3-07-qat "gemma-4-e4b-it-qat-OptiQ-4bit" --scenario 18 $BASE

# ── BLOCK E: the one cross-model arm that is not a replication ──────────────
# ⭐ Pulsar on a DIFFERENT model. If discovery-of-responsiveness is a capability
#    rather than a framing artifact, this is where it shows.
# ⛔ DROPPED 2026-08-05 with w3-08 — same model, and pulsar is the HARDER scenario (the
#    agent must discover responsiveness). A model that cannot reliably emit the tool call
#    on scenario 18 cannot produce a discovery result on 20; the arm would be unreadable.
# ⚠️ This leaves the pulsar-on-a-different-model comparison UNFILLED. It was the one
#    cross-model arm in the wave that was not a replication, so w3-02's negative result
#    (priming beat evidence) currently stands on n=1, one model. Refill it on an
#    OpenRouter model rather than a local fine-tune.
# run w3-09-qwy-pulsar "Qwythos-9B-Claude-Mythos-5-1M-mxfp4-mlx" --scenario 20 $BASE

# ── BLOCK F: the slow one, deliberately last ────────────────────────────────
# ⭐ Highest-value cross-model comparison (same family/template/lineage as the E4B
#    baseline, so it isolates capability), but unbounded in wall time — see the note
#    above. Everything comparable has already finished by the time this starts, so it
#    can be killed freely: `pkill -f "run_or_arm.py Gemma-4-12B"`.
# ⚠️ ARM_MAX_MIN applies here more than anywhere. Partial data + a state checkpoint beats
#    an arm that is still running at noon tomorrow.
# ⚠️ MAXTOK drops to 3000 for BOTH 12B arms and never goes back up — they are the last
#    two arms in the chain. If you add an E4B arm after these, reset MAXTOK=6000 first or
#    it will silently run at half the budget every other arm used.
MAXTOK=3000
run w3-10-gemma12b "Gemma-4-12B-it-oQ4" --scenario 18 $BASE

# ⭐ ADDED 2026-08-04 (Anya): the QAT quant of the SAME model, as an EXTRA arm rather than a
# replacement. This is now the more interesting of the two 12B arms — it is a controlled test
# of whether the runaway-to-cap is the QUANTIZATION or the model. Same scenario, same
# baseline, same 3000-token budget, so the quant is the only thing that varies.
# 6.7 GB, /Volumes/Archive/mlx-models/ — visible via model_dirs, no symlink needed.
run w3-11-qat12b "gemma-4-12B-it-qat-oQ4-fp16" --scenario 18 $BASE

echo "=== WAVE 3 COMPLETE $(date '+%H:%M:%S') ==="
