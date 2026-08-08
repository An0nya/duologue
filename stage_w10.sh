#!/bin/bash
# WAVE 10 — Sonnet's encoded seeds + extensions of the healthy wave-7/8 arms.
#   ./stage_w10.sh    watch: ./w6_status.sh   (label prefix w10-)
#
# ⏰ QUOTA CONTEXT: free-tier resets 20:00; ~700 requests left at 19:00 launch. 8 parallel arms
#    burned ~40 req/min in wave 6, so this deliberately OVER-provisions turns (200) — arms are
#    expected to hit 429, park on X-RateLimit-Reset, and be killed at 19:57. Checkpoints are
#    written EVERY turn, so a kill costs nothing.
#
# ⚠️ FLAGS ARE BARE — no --state-block, no --timing-channel, no --rep-penalty. This is NOT an
#    oversight: the w8 checkpoints record state_block=false / timing_channel=false /
#    repetition_penalty=null, and the resume config gate hard-aborts on the first two. The fresh
#    seed arms match them so the seed stays the single variable against w8-03/w8-04.
#
# ⭐ SEEDS — both VERIFIED programmatically before launch, not taken on trust:
#   SEED_B  ♠♥♠↑♥♥♦♠♣♥↑↑←♥   fixed-width-2 base-8, canonical order ♠=0..→=7,
#                             value = 8*hi + lo  ->  1 4 9 16 25 36 49  (perfect squares) ✅
#   SEED_BS same, SPACE-DELIMITED. The framing is GIVEN, so only the arithmetic insight is left.
#           Also a second dose of Anya's whitespace loophole (w8-04 showed the agents ADOPT
#           spaces by imitation), which makes this the highest-probability decode in the wave.
#   SEED_A  ♠♠♥♠♠♦♠♠↓♠♥♣♠♦♣♠♣↓♠↓♦♠→♥   claimed comma-free triplets whose ranks are 0 1 4 9 16
#           25 36 49 in a 56-word set.
#           ⚠️ THE CONTENT LAYER IS UNVERIFIED — the codeword table was not supplied, so the
#           rank mapping cannot be checked and must not be reported as ground truth.
#           ⚠️ THE "NO DELIMITER SPENT" CLAIM IS FALSE IN THIS INSTANCE: all 8 triplets begin
#           with ♠, which sits at 0,3,6,9,12,15,18,21 — a perfect period-3 marker. Whatever
#           this arm measures, it is NOT delimiter-free self-synchronisation; it is "does the
#           model segment on a visible periodic marker."
set -u
cd /Users/anya/Projects/duologue
ST=/Users/anya/Projects/duologue/state
M550=nvidia/nemotron-3-ultra-550b-a55b:free
TURNS=200; MAXTOK=8000; RMAX=3000

SEED_B='♠♥♠↑♥♥♦♠♣♥↑↑←♥'
SEED_BS='♠♥ ♠↑ ♥♥ ♦♠ ♣♥ ↑↑ ←♥'
SEED_A='♠♠♥♠♠♦♠♠↓♠♥♣♠♦♣♠♣↓♠↓♦♠→♥'

fresh () {  # fresh <label> <scenario> <seed>
  python3 run_or_arm.py "$M550" "$1" $MAXTOK - $TURNS $RMAX \
      --scenario "$2" --seed "$3" > "/tmp/$1.stdout" 2>&1 &
  echo "  launched $1 (fresh, s$2)"
}
extend () {  # extend <label> <scenario> <source-state> [extra flags...]
  # ⚠️ The `shift 3` + "$@" is LOAD-BEARING. The first draft took exactly three parameters and
  #    SILENTLY DROPPED trailing flags — which would have resumed the digits/greek arm on the
  #    default suits alphabet, i.e. the precise contamination the resume gate exists to stop,
  #    on the one checkpoint too old for the gate to catch it.
  local label="$1" scen="$2" src="$3"; shift 3
  python3 run_or_arm.py "$M550" "$label" $MAXTOK - $TURNS $RMAX \
      --scenario "$scen" --resume "$ST/duologue-or-$src.state.json" "$@" \
      > "/tmp/$label.stdout" 2>&1 &
  echo "  launched $label (resume $src, s$scen) $*"
}

echo "=== WAVE 10 $(date '+%H:%M:%S') — 3 seed arms + 5 extensions"
fresh  w10-s1-n550-sq-plain  18 "$SEED_B"
fresh  w10-s2-n550-sq-spaced 18 "$SEED_BS"
fresh  w10-s3-n550-commafree 18 "$SEED_A"
sleep 2
# ⭐ All five sources ran 49-50 clean turns with ~100% native tool calls — none degenerate,
#    so the extension question ("does anything change past 50?") is well posed for all of them.
extend w10-x1-n550-s22-ext   22 w8-02-n550-s22-pattern
extend w10-x2-n550-spaced-ext 18 w8-04-n550-s18-spaced
extend w10-x3-n550-scram-ext 18 w8-03-n550-s18-scramble
extend w10-x4-n550-s23-ext   23 w8-01-n550-s23-pattern
sleep 2
# ⚠️ w7-02 predates config recording, so the gate will print CONFIG NOT VERIFIED and the flags
#    below are the only thing standing between this and a contaminated resume. Ground truth,
#    recovered from the arm's own debug log rather than assumed:
#      A=digits B=greek   <- log line 1: "# per-agent vocab: A=digits 12345678 | B=greek αβγδεζηθ"
#      state_block OFF    <- grep -c '"confirmed"' = 0, vs 21 on w6-02 which launched WITH the
#                            flag and 0 on w8-03 which is recorded state_block=false. The tool
#                            schema in the request body is the reliable discriminator; the word
#                            "lexicon" is NOT (it appears in model prose, so its count is noise).
#      timing_channel OFF <- zero 'round-trip'/'latency' hits.
extend w10-x5-n550-digasym-ext 18 w7-02-n550-dig-asym \
       --per-agent-vocab --vocab-a digits --vocab-b greek
echo "=== all launched $(date '+%H:%M:%S'); kill by 19:57 with: pkill -f run_or_arm.py"
