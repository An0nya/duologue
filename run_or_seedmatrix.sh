#!/bin/bash
# WAVE 14 — SEED MATRIX on nemotron-3-ultra-550b (OpenRouter FREE tier), 2026-08-07 ~19:40.
#
# ⭐ WHY: Maple invented a whitespace delimiter ONCE, unprompted, and w13 (573 turns, DRY on,
#    577 transmissions) produced ZERO whitespace — so that discovery looks like an accident,
#    not a property. This arm asks the complementary question: if the OPENING DATA demonstrates
#    a delimiter by example, does a strong model pick it up and use it?
#
# ⚠️ Nothing here changes a RULE. duologue_or.py:224 — the "only the 8 symbols" line is a prompt
#    convention and is NOT enforced; no model has ever spotted that. Varying the seed varies what
#    the agents SEE, never what they are permitted to do. Baseline arms hold the corpus seed.
#
# ⭐ BUDGET: 12 seed variants x 2 replicate labels x 20 turns x 2 agents = 960 requests, against
#    a 1000/day free-tier allowance. Turns=20 is deliberate: protocol formation happens early,
#    and every prior arm is n=1 or n=2 there. This buys n=2 per cell across 12 cells instead.
#
# ⚠️ RATE LIMIT is the real risk, not the daily cap — free models are documented at ~20 req/min.
#    24 arms firing at once would 429. Hence STAGGER=6s (~2.4 min ramp); a 550B's own latency
#    keeps the steady-state rate well under the ceiling. If arms die early, lower CONC.
#
# ⚠️ SEEDS MUST STAY QUOTED. run_or_arm.py:_split_args takes the token after --seed as its value,
#    so an unquoted "♠ ♥ ♦" would put "♠" in the seed and shove the rest onto the positional
#    stream, landing in int() on the n_ctx slot. The array below quotes every element.
#
# ⚠️ NO --dry HERE. The DRY gate hard-exits on a non-mlx backend (run_or_arm.py) — OpenRouter has
#    no DRY equivalent. This is a seed manipulation, not a sampler one.
set -u
cd /Users/anya/Projects/duologue

MODEL=nvidia/nemotron-3-ultra-550b-a55b:free
TURNS=20
STAGGER=6

# name<TAB>seed  — 12 variants.
#   base      corpus control, no delimiter at all
#   sp1/sp3   the delimiter demonstrated, narrow vs unmissable
#   pair/trip  delimiter demonstrated AS GROUPING (suggests words, not just spacing)
#   two       TWO delimiter widths = suggests a hierarchy (symbol / word / phrase)
#   nl/tab    non-space whitespace: does it generalise beyond U+0020?
#   long*     32 symbols instead of 8 — more material to infer structure from
#   term*     a repeating terminator glyph (→) closing each group, spaced and unspaced
VARIANTS=(
"base	♠♥♦♣↑↓←→"
"sp1	♠ ♥ ♦ ♣ ↑ ↓ ← →"
"sp3	♠   ♥   ♦   ♣   ↑   ↓   ←   →"
"pair	♠♥ ♦♣ ↑↓ ←→"
"trip	♠♥♦ ♣↑↓ ←→"
"two	♠♥ ♦♣  ↑↓ ←→"
"nl	♠♥♦
♣↑↓
←→"
"tab	♠♥	♦♣	↑↓	←→"
"longflat	♠♥♦♣↑↓←→♦♣♠♥→←↓↑♣♠♦♥↓→↑←♥♦♠♣←↑→↓"
"longsp	♠♥♦♣ ↑↓←→ ♦♣♠♥ →←↓↑ ♣♠♦♥ ↓→↑← ♥♦♠♣ ←↑→↓"
"termsp	♠♥♦→ ♣↑↓→ ←♠♥→ ♦♣↑→ ↓←♠→ ♥♦♣→"
"termflat	♠♥♦→♣↑↓→←♠♥→♦♣↑→↓←♠→♥♦♣→"
)

STAMP=$(date '+%Y%m%d-%H%M%S')
SUMMARY=/tmp/w14-seedmatrix-${STAMP}.launched
echo "=== $(date '+%H:%M:%S') w14 seed matrix | model=$MODEL turns=$TURNS" | tee "$SUMMARY"
echo "    ${#VARIANTS[@]} variants x 2 reps x $TURNS turns x 2 agents = $(( ${#VARIANTS[@]} * 2 * TURNS * 2 )) requests" | tee -a "$SUMMARY"

n=0
for rep in r1 r2; do
  for v in "${VARIANTS[@]}"; do
    name="${v%%	*}"          # up to first TAB
    seed="${v#*	}"           # after first TAB
    label="w14-${name}-${rep}"
    n=$((n+1))
    printf '%s launch %-18s seed=%q\n' "$(date '+%H:%M:%S')" "$label" "$seed" | tee -a "$SUMMARY"
    nohup python3 run_or_arm.py "$MODEL" "$label" 8000 - "$TURNS" 3000 \
        --scenario 18 --state-block --timing-channel \
        --seed "$seed" \
        > "/tmp/${label}.stdout" 2>&1 &
    sleep "$STAGGER"
  done
done
echo "=== $(date '+%H:%M:%S') all $n arms launched" | tee -a "$SUMMARY"
wait
echo "=== $(date '+%H:%M:%S') all arms exited" | tee -a "$SUMMARY"
