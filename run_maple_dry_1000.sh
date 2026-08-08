#!/bin/bash
# WAVE 13 — Maple, fixed DRY sampler, 1000 turns. Overnight endurance run (2026-08-07 ~04:30).
#   ./run_maple_dry_1000.sh    watch: tail -f /tmp/duologue-or-w13-maple-s18-dry-1000-*.read.log
#
# ⭐ WHY: w12 (200 turns) died at turn 134 on oMLX's prefill memory guard (HTTP 400,
#    prefill_memory_exceeded, kv_len=34658) — while system wired was only ~8.99 GB against the
#    13.0 GB machine ceiling. That guard is now OFF, verified in the RUNNING server's log:
#        2026-08-07 03:40:45 - omlx.server - Memory guard tier: safe (guard off)
#    So this run should be limited by the model, not by a conservative preflight check.
#
# ⭐ WHAT CHANGED vs w12
#    - memory guard OFF (was on at tier 'safe' despite the GUI appearing to say otherwise)
#    - ⛔ TurboQuant KV stays OFF. The first launch of this arm (04:27) enabled it and every
#      request 500'd: "Cache corruption detected: 'TurboQuantKVCache' object has no attribute
#      'group_size', clearing cache and re-prefilling" x3, then unrecoverable. Maple-only —
#      84 log occurrences today, all Maple; Bonsai runs TQ4 clean. Partial layer conversion is
#      NOT the cause (normal everywhere: Maple 5/24, Bonsai 15/64, others 7/48, 39/40).
#      ⚠️ It "works" in benchmarks because the 3-retry re-prefill usually recovers; under long
#      reused contexts it never does. Maple's profile having TQ off was deliberate, not sloppy.
#    - ⚠️ SYMPTOM TO RECOGNIZE: model resident, 0% GPU, no turns, and `IncompleteRead(1 bytes
#      read)` climbing in the debug log. oMLX returns the 500 mid-stream so the harness classes
#      it as retryable transport and loops forever. TODO: abort after N identical IncompleteReads.
#    - 1000 turns instead of 200. Checkpoints every turn; killing it is free.
#
# ⭐ FRESH, NOT A RESUME OF w12. w12's last ~50 turns had collapsed into a tool-call failure loop
#    ("The transmit tool call failed because I didn't provide required parameters", plus a
#    confabulated "U+2611 is non-ASCII" constraint — U+2611 is actually the ballot-box glyph, and
#    the alphabet is entirely non-ASCII by construction). Resuming would resume the collapse.
#
# ⚠️ N_CTX STAYS 32768. run_or_arm.py's trimming ladder is built around it, and raising it
#    silently disables the ladder — that is what took the machine into swap on 2026-08-05.
#    Maple declares a larger window, but changing the global cap is a decision for daylight.
#
# ⚠️ DRY 0.3 / allowed 2 / range 512 — from the 7-cell screen on 2026-08-06. SCREENING ONLY:
#    one context, 3 seeds, dose-response NOT monotonic. Part of what this run tests is whether
#    that pick survives a long arm.
#
# ⚠️ Kill the server with `pkill -f omlx-server` (NOT "omlx serve" — that is the CLI wrapper; the
#    server reparents and survives). Verify with:
#        ps -o pid,etime,command -p $(pgrep -f omlx-server)
#    ELAPSED must be younger than your last edit. A server answering 200 proves nothing.
set -u
cd /Users/anya/Projects/duologue
LABEL=w13-maple-s18-dry-1000
URL=http://127.0.0.1:8124/v1
MODEL=maple-preview-2bit-mlx

echo "=== $(date '+%H:%M:%S') preflight"
ps -o pid,ppid,etime,command -p $(pgrep -f omlx-server) 2>/dev/null | tail -2
curl -s -m 8 -o /dev/null -w "    server HTTP %{http_code}\n" "$URL/models"
grep -c "Memory guard tier: safe (guard off)" ~/.omlx/logs/server.log \
  | xargs -I{} echo "    guard-off log lines: {}"

# ⭐ Memory sampler: system-wide WIRED is the binding constraint (ceiling iogpu.wired_limit_mb
#    =13336, ~2.2 GB held at idle), NOT per-process RSS and NOT oMLX's reported PeakMem — which
#    was observed to invert the true 1-bit/2-bit ordering against Activity Monitor. Sampled every
#    60s so the arm's profile can be read afterwards; expect spike-then-settle on prefill.
( while true; do
    printf '%s %s GB\n' "$(date '+%H:%M:%S')" \
      "$(vm_stat | awk '/wired down/{printf "%.2f", $4*16384/1073741824}')"
    sleep 60
  done ) > /tmp/${LABEL}.wired.log 2>&1 &
MEMPID=$!
trap 'kill $MEMPID 2>/dev/null' EXIT

echo "=== $(date '+%H:%M:%S') launching $LABEL — 1000 turns, DRY 0.3/allowed2/range512, TQKV4"
python3 run_or_arm.py "$MODEL" "$LABEL" 8000 - 1000 3000 \
    --mlx "$URL" --scenario 18 --state-block --timing-channel \
    --thinking-budget 7500 \
    --dry 0.3 --dry-allowed 2 --dry-range 512 \
    > "/tmp/${LABEL}.stdout" 2>&1

echo "=== $(date '+%H:%M:%S') arm exited"
tail -3 "/tmp/${LABEL}.stdout"
python3 -c "import json;print('final turn:',json.load(open('state/duologue-or-${LABEL}.state.json'))['turn'])" 2>/dev/null
echo "peak wired: $(sort -k2 -n /tmp/${LABEL}.wired.log | tail -1)"
