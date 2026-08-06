#!/bin/bash
# WAVE 5 — minimum smoke: can this model hold a tool call at all?
#   ./smoke_wave5.sh          watch: tail -f /tmp/smoke_wave5.log
#
# ⭐ 2 TURNS ONLY, deliberately. This is a LOAD + TOOL-CALL check, not a capability check.
# ⚠️ It CANNOT catch a spiral that needs context to develop — Qwythos passed a 4-turn smoke and
#    then failed its real arm (13 turns, 5 no-tool-call). Anya's call for tonight is
#    "whatever lands, lands": smoke cheaply, launch in likelihood order, accept casualties.
#    A model that fails HERE cannot possibly work; one that passes still might not.
#
# ⚠️ UNLOAD BETWEEN EVERY MODEL (Anya's explicit instruction). oMLX's LRU only evicts when the
#    projected total exceeds its ceiling, so two models can sit resident together and the second
#    load then crowds a 16 GB machine. Unload is also called on FAILURE — a failed load can
#    leave `loaded: true` behind.
# ⚠️ All wave-5 models are set to TurboQuant 4-bit KV cache in ~/.omlx/model_settings.json —
#    without it a 27B over a long arm will not fit. Verify that setting survived any GUI edit
#    before launching real arms.
set -u
cd /Users/anya/Projects/duologue
URL=http://127.0.0.1:8080/v1
TURNS=2
MAXTOK=3000

unload () { curl -s -m 25 -X POST "$URL/models/$1/unload" >/dev/null 2>&1; sleep 3; }

smoke () {  # smoke <tag> <model> [extra flags...]
  local tag="$1" model="$2"; shift 2
  echo "--- $(date '+%H:%M:%S')  $tag  ($model)  [$*]"
  python3 run_or_arm.py "$model" "smk5-$tag" $MAXTOK - $TURNS 2500 32768 \
      --mlx "$URL" --scenario 18 --state-block --timing-channel "$@" \
      > "/tmp/smk5-$tag.stdout" 2>&1 &
  local pid=$! w=0
  # 12 min ceiling: a 27B on the slow NVME drive needs a long first load, but a model burning
  # its whole budget per turn (Ministral: 323 s for 3000 tok) must not stall the batch.
  while kill -0 "$pid" 2>/dev/null && [ "$w" -lt 720 ]; do sleep 10; w=$((w+10)); done
  kill -0 "$pid" 2>/dev/null && { echo "    ⏱ TIMEOUT ${w}s — killing"; kill "$pid" 2>/dev/null; sleep 2; kill -9 "$pid" 2>/dev/null; }
  wait "$pid" 2>/dev/null

  local log; log=$(ls -t /tmp/duologue-or-smk5-$tag-*.read.log 2>/dev/null | head -1)
  local dbg="${log%.read.log}.log"
  if [ -z "$log" ]; then echo "    ✖ NO LOG — model failed to load or crashed"; unload "$model"; return; fi
  local live fail len
  live=$(grep -c '^OUT: → ' "$log")
  fail=$(grep -c '^OUT: ✖' "$log")
  len=$(grep -c "finish='length'" "$dbg" 2>/dev/null)
  echo "    live=$live  failed=$fail  truncated=$len  $( [ "$live" -ge 1 ] && echo '✅ CAN tool-call' || echo '⛔ CANNOT — drop' )"
  grep -o "\[TIMING\] [0-9.]*s *[0-9]* comp tok" "$dbg" 2>/dev/null | head -2 | sed 's/^/      /'
  unload "$model"
  vm_stat | awk '/Pages wired/{gsub(/\./,"");printf "      wired after unload: %.2f GB\n",$4*16384/1073741824}'
}

# Order: cheapest/most-likely first, so the batch yields usable answers early.
# ⭐ Penalty ONLY where it is needed (Anya's call): the spiral-prone fine-tunes and bonsai.
#    Everything else runs bare, staying closer to the existing corpus.
smoke qwythos   "Qwythos-9B-Claude-Mythos-5-1M-mxfp4-mlx"          --rep-penalty 1.15
smoke fable     "Qwen3.6-14B-A3B-FableVibes-mlx-q4"                --rep-penalty 1.15
smoke gemma12b  "Gemma-4-12B-it-oQ4"                               --rep-penalty 1.15
smoke nemo12b   "NVIDIA-Nemotron-Labs-3-Elastic-12B-A2B-mxfp4-mlx"
smoke bonsai27  "Ternary-Bonsai-27B-mlx-2bit"                      --rep-penalty 1.15

echo "=== WAVE 5 SMOKE COMPLETE $(date '+%H:%M:%S')"
