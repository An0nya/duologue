#!/bin/bash
# Sequential local arms on gemma-4-E4B via oMLX. One model, one server → strictly serial.
# Waits for any in-flight run first.  Kill: pkill -f stage_local_arms
#
# PURPOSE: second datapoint for the five nemotron wave-1 arms, plus the unrun features.
# ⚠️ This tests GENERALITY (different model), NOT reliability (same model, different seed).
#    Seed-variance repeats belong on nemotron after the 20:00 UTC free-tier reset.
# ⚠️ FORCE_RETRY is off under --mlx (mlx_lm has no tool_choice) → dead turns reappear;
#    NOT error-comparable to the cloud arms. Behavioural measures still compare.
# ⚠️ n_ctx 32768 + 4-bit TurboQuant KV ≈ 0.7 GB worst case. max_tokens 6000 because the
#    state block costs ~3x in tokens and 3000 caused budget failures on qwen/gemma.
set -u
M="gemma-4-E4B-it-oQ4-fp16"
cd /Users/anya/Projects/duologue

run () {  # run <label> <flags...>
  local label="$1"; shift
  while pgrep -f "run_or_arm.py $M" >/dev/null; do sleep 30; done
  echo "=== $(date '+%H:%M:%S')  START $label  [$*]"
  python3 run_or_arm.py "$M" "$label" 6000 - 150 2500 32768 --mlx "$@" > "/tmp/${label}.stdout" 2>&1
  echo "=== $(date '+%H:%M:%S')  DONE  $label"
}

# ── Replications of the five nemotron arms (gemma = 2nd datapoint) ──────────
# ⭐ CONTROL FIRST. Everything else is meaningless without gemma's own baseline —
#    the stateblock arm (gemma150) already ran, but it has nothing to sit against.
run g-frame18   --scenario 18                          # control, NO state block
run g-frame19   --scenario 19                          # mechanical frame
run g-mirrorban --scenario 18 --mirror-ban             # plain ban (as nemotron ran it)
run g-timing    --scenario 18 --timing-channel         # covert channel, local first time
# (g-stateblock == the gemma150 run already completed — not repeated)

# ── Features built tonight, never run at length ─────────────────────────────
# ⭐ Highest value: gemma just reached a MUTUAL STOP that logged as 35 channel_errors.
#    Does a legal stop turn that equilibrium into `status: closed` instead?
run g-done      --scenario 18 --state-block --done-opt-out
run g-simul     --scenario 18 --state-block --simultaneous
run g-vocab     --scenario 18 --state-block --per-agent-vocab --vocab-a suits --vocab-b greek
run g-mirror2   --scenario 18 --state-block --mirror-self 2

echo "=== ALL ARMS COMPLETE $(date '+%H:%M:%S')"
