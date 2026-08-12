#!/usr/bin/env bash
# Post-turn-summary arms on free Nemotron Ultra, run IN PARALLEL (cloud — no local contention).
#   nohup ./run_nemo_pts.sh > /tmp/nemo4_runner.out 2>&1 &
# ⚠️ Each arm is nohup'd individually so closing the terminal/app cannot SIGHUP the children.
# ⚠️ 100 turns at n_ctx 12000: the 30-turn set peaked at ~31% full and NEVER trimmed, so it tested
#    substitution only. 100 turns should cross the 75% threshold and actually exercise compression.
cd "$(dirname "$0")"
M="nvidia/nemotron-3-ultra-550b-a55b:free"
COMMON="8000 - 100 2000 12000 --stream --no-symmetric-seed --scenario 18"
nohup python3 run_or_arm.py "$M" nemo4-control $COMMON                                              > /tmp/nemo4-control.out 2>&1 &
nohup python3 run_or_arm.py "$M" nemo4-lazy    $COMMON --post-turn-summary --summary-mode lazy      > /tmp/nemo4-lazy.out    2>&1 &
nohup python3 run_or_arm.py "$M" nemo4-eager   $COMMON --post-turn-summary --summary-mode eager     > /tmp/nemo4-eager.out   2>&1 &
nohup python3 run_or_arm.py "$M" nemo4-lagged  $COMMON --post-turn-summary --summary-mode lagged --summary-lag 5 > /tmp/nemo4-lagged.out 2>&1 &
wait
