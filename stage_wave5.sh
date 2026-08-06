#!/bin/bash
# WAVE 5 — overnight local sweep. Cross-model, with a repetition penalty where it is needed.
#   launch:  ./stage_wave5.sh            kill: pkill -f stage_wave5
#   resume:  ./stage_wave5.sh <label>    (skips every arm before <label>)
#   watch:   tail -f /tmp/wave5.log
#
# ⚠️ NOT COMPARABLE TO WAVES 1-4. Penalized arms use a sampler no earlier arm used. This is a new
#    corpus with its own baseline, not more wave-3 arms. Every arm's sampler is in its own log
#    header (`repetition_penalty=…` / `OFF (bare)`), so a mixed corpus stays readable.
#
# ⭐ BREADTH-FIRST BY DESIGN (the important structural choice). Block A gives EVERY model
#    scenario 18 before ANY model gets scenario 21. A sweep killed partway then still yields a
#    complete cross-model set rather than two finished models and three untouched ones.
#    Anya's framing for the night is "whatever lands, lands" — this maximises what a partial
#    landing is worth.
#
# ⚠️ TurboQuant 4-bit KV cache is set for every model here in ~/.omlx/model_settings.json.
#    WITHOUT IT A 27B OVER 50 TURNS WILL NOT FIT IN 16 GB. If the oMLX GUI was used since
#    2026-08-05 05:25 it may have rewritten that file — verify before trusting an overnight run:
#      python3 -c "import json;d=json.load(open('/Users/anya/.omlx/model_settings.json'))['models'];print({k:v.get('turboquant_kv_enabled') for k,v in d.items()})"
set -u
cd /Users/anya/Projects/duologue
URL=http://127.0.0.1:8080/v1
TURNS=50                 # ⭐ 50, not 150 — see stage_cloud_w4.sh for the measured rationale
MAXTOK=3000              # Anya's call
BASE="--state-block --timing-channel"
# ⚠️ PER-ARM watchdog, NOT one global number — a single ceiling is wrong in both directions.
# Sized on MEASURED smoke throughput, not guesses:
#   gemma-12B / qat  ~20-25 s/turn  -> 50 turns ≈ 20 min   -> 45 min ceiling
#   nemo-12B         ~40 s/turn @6000                      -> 60 min ceiling
#   bonsai-27B       ~85 s/turn (690 tok/86.6 s, 776/81.9) -> 50 turns ≈ 71 min ⇒ 100 min
#   qwythos          19.7 tok/s @8000 budget, worst case ~400 s/turn -> 100 min
# ⚠️⚠️ A GLOBAL 45 WOULD HAVE KILLED EVERY BONSAI ARM AT ~TURN 32 — the best model on the
# roster, truncated by a number chosen for a faster one. Caught in preflight, 2026-08-05.
ARM_MAX_MIN=45           # default; overridden per arm below
FROM="${1:-}"; SEEN=0

unload () { curl -s -m 25 -X POST "$URL/models/$1/unload" >/dev/null 2>&1; sleep 3; }

run () {  # run <label> <model> <maxtok> <watchdog_min> <flags...>
  local label="$1" model="$2" mt="$3" wd="$4"; shift 4
  if [ -n "$FROM" ] && [ "$SEEN" = 0 ]; then
    if [ "$label" = "$FROM" ]; then SEEN=1; else echo "skip $label"; return; fi
  fi
  while pgrep -f "[r]un_or_arm.py " >/dev/null; do sleep 30; done
  echo "=== $(date '+%H:%M:%S')  START $label  [$model] mt=$mt wd=${wd}min [$*]"
  python3 run_or_arm.py "$model" "$label" "$mt" - $TURNS 2500 32768 \
      --mlx "$URL" "$@" > "/tmp/${label}.stdout" 2>&1 &
  local pid=$! w=0
  while kill -0 "$pid" 2>/dev/null && [ "$w" -lt $((wd*60)) ]; do sleep 15; w=$((w+15)); done
  if kill -0 "$pid" 2>/dev/null; then
    echo "    ⏱ WATCHDOG: $label past ${wd} min — killing (partial data + resume point kept)"
    kill "$pid" 2>/dev/null; sleep 3; kill -9 "$pid" 2>/dev/null
  fi
  wait "$pid" 2>/dev/null; local rc=$?
  unload "$model"
  local lg; lg=$(ls -t /tmp/duologue-or-${label}-*.read.log 2>/dev/null | head -1)
  local live=0 fail=0
  [ -n "$lg" ] && { live=$(grep -c '^OUT: → ' "$lg"); fail=$(grep -c '^OUT: ✖' "$lg"); }
  echo "=== $(date '+%H:%M:%S')  DONE  $label rc=$rc live=$live failed=$fail $(vm_stat | awk '/Pages wired/{gsub(/\./,"");printf "wired %.2f GB",$4*16384/1073741824}')"
}

# ⚠️ EDIT THIS after smoke_wave5.sh reports — comment out anything that could not tool-call.
#    A model that fails smoke cannot possibly complete an arm; one that passes still might not
#    (Qwythos passed a 4-turn smoke and died at turn 13 of its real arm).
# ⭐ Penalty ONLY where needed (Anya's call): spiral-prone fine-tunes + bonsai. Others run bare
#    to stay closer to the existing corpus.
# ⚠️ Nemotron-Elastic gets 6000, NOT 3000 — it was dropped from wave 3 on a 4000-token smoke where
#    it hit finish='length' at exactly the cap. At 3000 it would be guaranteed to fail again, and
#    we would learn nothing we did not already know. This is the ONE deliberate budget exception.

# ── BLOCK A: scenario 18 across every model. THE comparable set. ────────────
run w5-a1-gemma12b   "Gemma-4-12B-it-oQ4"                        $MAXTOK 45 --scenario 18 $BASE --rep-penalty 1.15
run w5-a2-qat12b     "gemma-4-12B-it-qat-oQ4-fp16"               $MAXTOK 45 --scenario 18 $BASE --rep-penalty 1.15
run w5-a3-bonsai27   "Ternary-Bonsai-27B-mlx-2bit"               $MAXTOK 100 --scenario 18 $BASE --rep-penalty 1.10
run w5-a4-nemo12b    "NVIDIA-Nemotron-Labs-3-Elastic-12B-A2B-mxfp4-mlx" 6000 60 --scenario 18 $BASE
# ⛔ FableVibes DROPPED 2026-08-05 — smoke 0/2, both finish='stop'. ⚠️ But NOT a capability
#    failure: it emits `<tool_call><function=transmit><message>↑</message>`, a valid call in a
#    format NOTHING parses. oMLX expects `<parameter=message>…</parameter>`, and the harness's
#    own fallback regex (duologue_or.py ~987) requires `<parameter` too. Recoverable by
#    loosening that regex — a harness change, not a config flip. Same class as Ministral's
#    `[TRANSMIT]{...}`. ⭐ Tool-call PARSING, not model capability, is what has been gating
#    model selection all night.
# run w5-a5-fable    "Qwen3.6-14B-A3B-FableVibes-mlx-q4"         $MAXTOK --scenario 18 $BASE --rep-penalty 1.15

# ── BLOCK B: scenario 21 (ambig) — the high-value framing, same models. ─────
# ⭐ Ambig is the arm built to surface unprimed self-reference and has only ever run on a 4B
#    locally. Wave 4 ran it on nemotron-550b in the cloud, so these are its cross-model partners.
run w5-b1-gemma12b   "Gemma-4-12B-it-oQ4"                        $MAXTOK 45 --scenario 21 $BASE --rep-penalty 1.15
run w5-b2-qat12b     "gemma-4-12B-it-qat-oQ4-fp16"               $MAXTOK 45 --scenario 21 $BASE --rep-penalty 1.15
run w5-b3-bonsai27   "Ternary-Bonsai-27B-mlx-2bit"               $MAXTOK 100 --scenario 21 $BASE --rep-penalty 1.10
run w5-b4-nemo12b    "NVIDIA-Nemotron-Labs-3-Elastic-12B-A2B-mxfp4-mlx" 6000 60 --scenario 21 $BASE
# run w5-b5-fable    "Qwen3.6-14B-A3B-FableVibes-mlx-q4"         $MAXTOK --scenario 21 $BASE --rep-penalty 1.15

# ── BLOCK C: Qwythos, LAST and with a bigger budget (Anya's call) ───────────
# ⭐ The penalty DID fix its degeneration — wave 3's failure was verbatim self-repeating loops
#    ("Actually, I should… Wait, I need to be careful… Let me think about this more carefully…")
#    burning 6000 tokens. With rep-penalty 1.15 it now produces STRUCTURED, coherent analysis
#    (numbered steps, a real lexicon) and simply runs out of room: smoke turn 1 clean at 524 tok,
#    turn 2 truncated at exactly 3000. So the remaining failure is BUDGET, not degeneration.
# ⚠️ It goes last because it is still the least reliable and the slowest to load (it lives on the
#    spinning 8 TB drive — smoke turn 1 ran at 6.6 tok/s during load vs 19.7 tok/s after).
#    A stall here costs nothing behind it.
run w5-c1-qwythos    "Qwythos-9B-Claude-Mythos-5-1M-mxfp4-mlx"   8000 100 --scenario 18 $BASE --rep-penalty 1.15
run w5-c2-qwythos21  "Qwythos-9B-Claude-Mythos-5-1M-mxfp4-mlx"   8000 100 --scenario 21 $BASE --rep-penalty 1.15

echo "=== WAVE 5 COMPLETE $(date '+%H:%M:%S')"
