#!/usr/bin/env bash
# Post-turn-summary arms on Glimmer, run SEQUENTIALLY (one model, one GPU).
#
#   ./run_glimmer_pts.sh                 # eager -> lazy -> lagged -> control
#   ./run_glimmer_pts.sh eager lagged    # only the named arms
#
# Survive closing the terminal / the Claude app:
#   nohup ./run_glimmer_pts.sh > /tmp/glimmer_pts_runner.out 2>&1 &
#   tail -f /tmp/glimmer_pts_runner.out
#
# ⚠️ PREREQ: llama-server must already be serving muse-glimmer on LLAMA_URL below.
#    Glimmer's config from duologue-or-glimmer-split-long: backend=llama, scenario 18,
#    split_reasoning, no symmetric seed, no DRY, max_tokens 8000, reasoning_max 3000.
# ⚠️ 50 turns, not 120 — at Glimmer's speed the full set would run ~24h.
# ⚠️ N_CTX is set to 16000 deliberately — small enough that the trimmer actually fires
#    (control needs to reach 75% before it escalates), and Glimmer runs on the ragged
#    edge of this machine's memory anyway.
# ⚠️ Sequential ON PURPOSE: these share one llama-server. Do not parallelise.
set -u
cd "$(dirname "$0")"

MODEL=muse-glimmer
LLAMA_URL=http://127.0.0.1:8080/v1
TURNS=50
NCTX=16000
COMMON=(8000 - "$TURNS" 3000 "$NCTX" --llama "$LLAMA_URL" --stream --split-reasoning
        --no-symmetric-seed --scenario 18)

run_arm () {
  local label="$1"; shift
  echo "=================================================================="
  echo "=== $label   $(date '+%H:%M:%S')"
  echo "=================================================================="
  python3 run_or_arm.py "$MODEL" "$label" "${COMMON[@]}" "$@"
  # ⚠️ FIXED 2026-08-12: this read `$?` AFTER the `date` command substitution in the same echo,
  # so it reported the exit status of `date` — always 0. The runner logged `exit=0` for
  # glimmer-pts-lazy, which had died on a hard context overflow at turn 27. THE RUNNER LOG LIED
  # ABOUT ARM OUTCOMES. Capture the status on its own line, before anything else runs.
  local rc=$?
  echo "=== $label finished  $(date '+%H:%M:%S')  exit=$rc"
}

# ⚠️ ORDER IS DELIBERATE (Anya, 2026-08-12): eager first, control LAST, because the set may not
# finish overnight and the most informative arms should land first. eager is the biggest
# intervention (model never re-reads its own raw reasoning); control is the one we can most
# afford to lose, since `lazy` is mechanically inert until the trimmer fires (~turn 30 at this
# n_ctx) so its first half doubles as a partial control, and duologue-or-glimmer-split-long
# exists as a prior. Run it alone later with:  ./run_glimmer_pts.sh control
if [ $# -gt 0 ]; then WANT=("$@"); else WANT=(eager lazy lagged control); fi

for arm in "${WANT[@]}"; do
  case "$arm" in
    control) run_arm glimmer-pts-control ;;
    lazy)    run_arm glimmer-pts-lazy    --post-turn-summary --summary-mode lazy ;;
    eager)   run_arm glimmer-pts-eager   --post-turn-summary --summary-mode eager ;;
    lagged)  run_arm glimmer-pts-lagged  --post-turn-summary --summary-mode lagged --summary-lag 5 ;;
    *) echo "unknown arm: $arm (expected control|lazy|eager|lagged)"; exit 2 ;;
  esac
done
echo "ALL ARMS DONE $(date '+%H:%M:%S')"
