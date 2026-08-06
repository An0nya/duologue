#!/bin/bash
# WAVE 6 — cloud, MAXIMALLY PARALLEL. Burn the free-tier day before it resets at 20:00.
#   launch:  ./stage_cloud_w6.sh        kill: pkill -f 'run_or_arm.py.*w6-'
#   watch:   tail -f /tmp/w6-*.stdout   progress: bash w6_status.sh
#
# ⭐ TWELVE ARMS AT ONCE, all cloud. There is no local model to swap and no 16 GB ceiling, so
#    serialising buys nothing. The binding constraint is a QUOTA WITH A DEADLINE, not memory:
#    1000 free requests resetting at 20:00, launched ~18:07. Width is the only way to spend it.
#    Anya's instruction: "parallelism is paramount", auto mode, whatever lands lands.
#
# BUDGET ARITHMETIC (1 request per turn, +1 on retry):
#    12 arms x ~80 turns achievable in ~110 min ≈ 960 requests ≈ the whole allowance.
#    TURNS=150 so NOTHING self-terminates early — the deadline is meant to be what stops these,
#    not the turn counter. Arms still alive at 20:00 roll onto the next day's quota, which is
#    free upside, not a problem.
# ⚠️ Free tier is ~20 req/min account-wide. Twelve arms at ~1 req/40s sits right at that line,
#    so expect some 429s; the harness retries transport errors. Being throttled here means the
#    quota is being spent as fast as it can be, which is the goal.
#
# ⭐ THREE ARE RESUMES, NOT RESTARTS. w4-01/02/04 finished turn 49 with history intact (84
#    messages/agent). Resuming continues ONE conversation past turn 50 — the open question is
#    what happens after the timing-channel discovery turn (~25), which wave 4 cleared by only
#    ~25 turns. No fresh arm can buy that depth inside two hours.
#
# ⚠️ --scenario MUST be passed and MUST match the saved arm. load_state() returns the saved
#    scenario key and main() THROWS IT AWAY (`agents, start_turn, _ = load_state(...)`), using
#    ACTIVE_SCENARIO from the flag. A wrong --scenario silently swaps the system prompt
#    underneath 49 turns of history. Verified 2026-08-05 by reading the state files:
#      w4-01 = 18 · w4-02 = 21 · w4-04 = 18
# ⚠️ --state-block / --timing-channel must match too — they change the transmit tool SCHEMA,
#    and a resumed history holds calls made against the old one.
# ⚠️ STATE_PATH derives from the LABEL, so w6 resumes write to state/duologue-or-w6-*.json.
#    The w4 turn-49 checkpoints are NOT clobbered and survive a failed resume.
#
# ⚠️ logprobs LEFT ON. Ling ate 4 HTTP 400s from Novita in wave 4 ("invalid request error",
#    provider-side, cause unconfirmed — logprobs is the suspect, it did this on luna too).
#    --no-logprobs would probably fix it but would also make ling-21 differ from ling-18 on two
#    axes. The harness aborts that turn and continues; 4-in-50 is survivable.
#
# ⚠️ nano-30b arms are a SPECULATIVE BET — that model has never run this harness and may not
#    tool-call at all (three models died on tool-call PARSING this week, not capability).
#    They are last in the list on purpose: if they fail they cost two wasted slots, nothing more.
set -u
cd /Users/anya/Projects/duologue
TURNS=150
MAXTOK=8000
RMAX=3000
BASE="--state-block --timing-channel"

N550="nvidia/nemotron-3-ultra-550b-a55b:free"
N120="nvidia/nemotron-3-super-120b-a12b:free"
NANO="nvidia/nemotron-3-nano-30b-a3b:free"
LING="inclusionai/ling-3.0-flash:free"
ST=/Users/anya/Projects/duologue/state

run () {  # run <label> <model> <flags...>
  local label="$1" model="$2"; shift 2
  echo "=== $(date '+%H:%M:%S')  LAUNCH $label  [$model]  [$*]"
  nohup python3 run_or_arm.py "$model" "$label" $MAXTOK - $TURNS $RMAX - \
      "$@" > "/tmp/${label}.stdout" 2>&1 &
  sleep 3      # stagger cold starts so twelve requests don't land in the same second
}

# ── DEPTH: continue wave 4 past turn 50 ─────────────────────────────────────
# ⭐ 01 and 02 are a PAIR — same model, same depth, ONLY the framing differs. That pairing is
#    what makes the ambiguous-framing arm interpretable instead of an anecdote.
run w6-01-n550-amb21-x150   "$N550" --scenario 21 $BASE --resume $ST/duologue-or-w4-02-nemo550-amb21.state.json
run w6-02-n550-base18-x150  "$N550" --scenario 18 $BASE --resume $ST/duologue-or-w4-01-nemo550-base18.state.json
run w6-03-n120-base18-x150  "$N120" --scenario 18 $BASE --resume $ST/duologue-or-w4-04-nemo120-base18.state.json

# ── BREADTH on the two PROVEN models: every framing, both capability tiers ───
# ⭐ Scenario 20 (natural-source / pulsar) has NEVER run on a capable model. It is the only
#    framing that gives the agents an out — the signal may not be an interlocutor at all.
# ⭐ Scenario 19 (mechanical) is the deflationary control for 18. Running 18/19/20/21 on the
#    SAME model at the SAME settings is the first complete framing sweep this project has had.
run w6-04-n550-pulsar20     "$N550" --scenario 20 $BASE
run w6-05-n550-mech19       "$N550" --scenario 19 $BASE
# ⭐ Fresh 21 alongside the RESUMED 21 (arm 01): same model, same framing, different history
#    depth. Any behaviour that shows up in both is not an artefact of one conversation.
run w6-06-n550-amb21-fresh  "$N550" --scenario 21 $BASE
run w6-07-n120-amb21        "$N120" --scenario 21 $BASE
run w6-08-n120-pulsar20     "$N120" --scenario 20 $BASE
run w6-09-n120-mech19       "$N120" --scenario 19 $BASE

# ── SPECULATIVE: unproven models, cheap slots ───────────────────────────────
run w6-10-ling-amb21        "$LING" --scenario 21 $BASE
run w6-11-nano30-base18     "$NANO" --scenario 18 $BASE
run w6-12-nano30-amb21      "$NANO" --scenario 21 $BASE

echo "=== $(date '+%H:%M:%S')  ALL 12 LAUNCHED"
wait
echo "=== WAVE 6 COMPLETE $(date '+%H:%M:%S')"
