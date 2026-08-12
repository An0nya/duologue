#!/usr/bin/env bash
# Post-turn-summary arms on Glimmer, run SEQUENTIALLY (one model, one GPU).
#
#   ./run_glimmer_pts.sh                 # all four arms in order
#   ./run_glimmer_pts.sh eager lagged    # only the named arms
#
# Survive closing the terminal / the Claude app:
#   nohup ./run_glimmer_pts.sh > /tmp/glimmer_pts_runner.out 2>&1 &
#   tail -f /tmp/glimmer_pts_runner.out
#
# ⚠️ PREREQ: llama-server must already be serving muse-glimmer on LLAMA_URL below.
#    Glimmer's config from duologue-or-glimmer-split-long: backend=llama, scenario 18,
#    split_reasoning, no symmetric seed, no DRY, max_tokens 8000, reasoning_max 3000.
# ⚠️ N_CTX is set to 16000 deliberately — small enough that the trimmer actually fires
#    (control needs to reach 75% before it escalates), and Glimmer runs on the ragged
#    edge of this machine's memory anyway.
# ⚠️ Sequential ON PURPOSE: these share one llama-server. Do not parallelise.
set -u
cd "$(dirname "$0")"

MODEL=muse-glimmer
LLAMA_URL=http://127.0.0.1:8080/v1
TURNS=120
NCTX=16000
COMMON=(8000 - "$TURNS" 3000 "$NCTX" --llama "$LLAMA_URL" --stream --split-reasoning
        --no-symmetric-seed --scenario 18)

run_arm () {
  local label="$1"; shift
  echo "=================================================================="
  echo "=== $label   $(date '+%H:%M:%S')"
  echo "=================================================================="
  python3 run_or_arm.py "$MODEL" "$label" "${COMMON[@]}" "$@"
  echo "=== $label finished  $(date '+%H:%M:%S')  exit=$?"
}

# control FIRST — without it the other three measure nothing.
if [ $# -gt 0 ]; then WANT=("$@"); else WANT=(control lazy eager lagged); fi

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
