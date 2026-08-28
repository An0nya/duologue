#!/usr/bin/env python3
"""Scenario 16/17: Unknown signal — context-aware history trimming variant.
Extends the base bidirectional script with dynamic stepped history compression:
keeps all assistant turns verbatim until context hits TARGET_FULLNESS, then locks
in a (n_full, trim_chars) level and holds it until fullness crosses the target
again, stepping down through LEVEL_CONFIGS. Fixed levels per step = stable KV
cache prefix between steps; only one cache bust per level transition.

trim_chars is derived from the p25 of observed completion_tokens so it scales
automatically to the model's actual verbosity. Head:tail split is 1:3 — models
typically front-load hypothesis setup and back-load the transmission decision.

── OPENROUTER FORK (duologue_or.py, 2026-08-03) ────────────────────────────
Same experiment, remote backend. Differences from the local script that matter
for interpreting a run:
  * NO DRY sampler. OpenRouter has no equivalent, and `repetition_penalty` is
    the wrong instrument for an 8-symbol vocabulary (token-level, so it pushes
    the model OFF the exact symbols the protocol requires; DRY is
    sequence-level). Run bare and note the gap. Echo-collapse is therefore more
    likely here than in the local corpus.
  * NO min_p / dynatemp / top_k. Not supported.
  * max_tokens caps reasoning + content TOGETHER on OpenRouter, so the thinking
    budget is fenced separately via the `reasoning` object. Do NOT "fix" an
    empty reply by raising MAX_TOKENS — that makes it worse.
  * N_CTX is the model's full window, so the trimming ladder effectively never
    engages on a normal run. This is the first UNTRIMMED duologue arm.
Not sampler- or context-comparable to the 166 local logs. Separate arm."""
import json, uuid, os, urllib.request, urllib.error, time, datetime, re, statistics, subprocess, hashlib

TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
LOG    = f"/tmp/duologue-or-{TIMESTAMP}.log"
ICLOUD = f"/Users/anya/Library/Mobile Documents/com~apple~CloudDocs/duologue-or-{TIMESTAMP}.log"
# Clean human-readable twin of LOG — turn header, incoming, reasoning, outcome. Nothing else.
READLOG        = f"/tmp/duologue-or-{TIMESTAMP}.read.log"
READLOG_ICLOUD = f"/Users/anya/Library/Mobile Documents/com~apple~CloudDocs/duologue-or-{TIMESTAMP}.read.log"
TURNS = 200

# ── OpenRouter backend ─────────────────────────────────────────────────────
# ── Backend ─────────────────────────────────────────────────────────────────
# "openrouter" (default), "mlx" (local mlx_lm.server), or "llama" (local llama-server).
# ⚠️ mlx_lm 0.31.3's server has NO tool_choice — it is absent from the source entirely, and
# an unknown request field is silently IGNORED rather than rejected. So FORCE_RETRY would
# look enabled and do nothing. It is hard-disabled for this backend below; do not "fix" that.
# Consequence: local arms show the pre-forcing dead-turn rate and are NOT comparable to the
# 2026-08-03/04 cloud arms on any error metric.
# ⭐ Tool calling itself works fine — mlx_lm infers a parser from the chat template
# (Qwen3.5-4B → qwen3_coder) and converts the <tool_call><function=…><parameter=…> XML into
# proper OpenAI tool_calls. No handrolled parser needed.
# ⭐ "llama" targets llama-server (llama.cpp), added 2026-08-10 for Muse Glimmer (no MLX arch
# support yet). Same MLX_BASE_URL port convention (8080) but a DISTINCT server process — do not
# run mlx_lm.server and llama-server on the same port at once.
# ⚠️ tool_choice support: unverified for llama-server as of this addition. Check before trusting
# FORCE_RETRY results on this backend the way it's already disabled for "mlx" above.
# ⭐ DRY: WIRED 2026-08-14. llama-server's DRY is NATIVE (not a patch, unlike oMLX) and is parsed
# per-request from the body — tools/server/server-schema.cpp:139. Previously left unwired because
# Muse Glimmer barely loops; wired when qwen3.8-27B-IQ2_M and gemma-4-31B-IQ2_XS both looped.
# ⚠️ THE FIELD NAME AND THE ZERO SEMANTICS BOTH DIFFER FROM oMLX — see DRY_PENALTY_RANGE.
BACKEND = "openrouter"
MLX_BASE_URL = "http://127.0.0.1:8080/v1"
LLAMA_BASE_URL = "http://127.0.0.1:8080/v1"
# ⭐ TWO-SERVER MODE (2026-08-27). When set, agent B's model is served from ITS OWN port, so the
# two agents can be different models resident simultaneously. Cheaper than KV save/restore + model
# swapping whenever both models fit in wired memory (true for the 3B class, false for ~11 GB).
# ⚠️ Also removes the per-turn prefill rebuild: two servers = two slots = no mutual eviction.
LLAMA_BASE_URL_B = None

BASE_URL = "https://openrouter.ai/api/v1"
# ⚠️ WAS `"inclusionai/ling-3.0-flash:free"` until 2026-08-22 — that slug had 404'd since
# 2026-08-10 and stayed here for twelve days, so any launch that did not name a model failed
# on a dead default. Verified against the live model list 2026-08-22: there is NO `:free`
# variant of ling-3.0 any more, and `ling-3.0-tiny` (named in the notes as the replacement)
# does not exist either — that remediation was stale before it was applied.
# ⛔ Do NOT point this at `inclusionai/ling-3.0-flash`: it is alive but PAID, so a forgotten
# model argument would silently start billing instead of failing. None is the correct default —
# `run_or_arm.py:159` always sets it, and the direct-module path at the bottom of this file
# already falls back to `get_model_name()` when it is None.
MODEL_OVERRIDE = None
N_CTX = 262144        # model's full window; trimming ladder ~never fires
MAX_TOKENS = 8000     # total budget: reasoning + content TOGETHER
REASONING_MAX = 3000  # fenced thinking budget, leaves ~5k for the tool call
# ⚠️⚠️ SUSPECTED ROOT CAUSE of intermittent reasoning-budget failures across the corpus
# (2026-08-10, found via STREAM_DEBUG on Laguna S 2.1). `reasoning.max_tokens` only fences
# the `reasoning` API field — some models put their thinking-out-loud narrative in `content`
# instead, INCONSISTENTLY turn to turn (confirmed live: Laguna used `reasoning` for turns 0-3,
# bare `content` for turn 4, same conversation, same model, same request shape). When that
# happens REASONING_MAX has nothing to bind to and the turn is bounded only by the much
# looser MAX_TOKENS instead. Likely mechanism: EVERY hist.append({"role":"assistant",...})
# site flattens rc+content into one plain "content" string with no field distinguishing
# reasoning from final answer — so a model looking back at its own prior turns has no signal
# that reasoning was ever a separate channel, and may drift toward putting it in content too.
# Not proven causal, but structurally sound and worth checking against past "budget just
# didn't work this time" observations before assuming those were something else.
# Valid values (from OpenRouter's UI): max | xhigh | high | medium | low | minimal | none.
# When set, the reasoning object sends ONLY `effort` — REASONING_MAX is not sent, so the
# thinking budget is unfenced and `effort` is the sole lever. ⚠️ Measured inert on
# nemotron-3-ultra for the scenario-18 turn-1 prompt (min vs max, n=8, medians 132 vs 120)
# while demonstrably working on other prompts — the task may simply afford no deliberation.
REASONING_EFFORT = None

# ⭐ Per-request wall-clock ceiling, PER BACKEND, 2026-08-04. Was a flat 1800s.
# ⚠️⚠️ THE TWO BACKENDS NEED OPPOSITE THINGS — do not collapse this back to one number.
#   openrouter: 1800s is a FEATURE, not slack. The free tier QUEUES a request with the
#     connection held open, so a long ceiling is how the harness waits out a daily limit
#     instead of converting the wait into a fake channel_error. Lowering this corrupts
#     data on exactly the runs that are cheapest to do.
#   mlx: local generation has no queue, so a long ceiling only makes a DEAD SERVER look
#     alive. When an oMLX restart unloaded a model mid-w3-01, the socket sat there and the
#     arm showed 0.46s of CPU over 15 minutes before anything noticed.
# The 900s local value is sized on MEASURED calls, not a guess: slowest legitimate
# completion observed is gemma-12B at 485s (6000 tok @ 12.4 tok/s) plus ~86s first-call
# model load ≈ 570s worst realistic case, so ~1.6x headroom.
# ⚠️ Raise the local value if a slower model joins the roster — a timeout that fires on a
# LEGITIMATE call turns a real turn into a channel_error, which is data corruption rather
# than a transport hiccup. Check [TIMING] lines in the smoke log before lowering it.
REQUEST_TIMEOUT = {"openrouter": 1800, "mlx": 900, "llama": 900}

# How long to keep retrying a TRANSPORT failure before aborting the run cleanly.
# 6h comfortably spans the free-tier daily reset (00:00 UTC). On abort the run
# checkpoints and exits rather than degrading — resume with --resume.
TRANSPORT_DEADLINE = 6 * 3600
STATE_PATH = None      # set by the launcher; None disables checkpointing
RESUME_FROM = None     # path to a .state.json to continue from
# ⚠️ "throughput" and "price" are NOT interchangeable — measured 2026-08-03 on
# gpt-oss-120b, same prompt: sort=throughput drew Cerebras at $5.53e-05, sort=price
# drew CoreWeave at $9.69e-06. **5.7x.** A throughput sort silently defeats the
# premise of running a cheap model; it was set here when the concern was a slow
# arm, and then carried over onto a paid arm without rethinking. Don't repeat that.
# For a hard guarantee use provider.max_price — it 404s ("No endpoints found that
# satisfy the max price") rather than routing you somewhere expensive. Fails loud.
PROVIDER_SORT = "price"
# ⭐ Real pinning. `sort` alone is a PREFERENCE — it picked Cerebras at 5.7x on gpt-oss.
# `order` + allow_fallbacks=False is a hard constraint, and max_price 404s loudly rather
# than routing somewhere expensive. ⚠️ Pin by TAG, not provider_name: gpt-5.6-luna has
# THREE "OpenAI" endpoints (openai / openai/flex / openai/priority) spanning 4x in price,
# and Azure at 20x the cheapest. provider_name cannot tell them apart.
PROVIDER_ORDER = None            # provider SLUGS for `only`, e.g. ["deepinfra"]
PROVIDER_ALLOW_FALLBACKS = True  # False = fail rather than silently reroute
PROVIDER_MAX_PRICE = None        # ⚠️ units are NOT $/M as documented — rejected everything
USE_LOGPROBS = True              # off for endpoints that 400 on it (gpt-5.6-luna)
# Force `tool_choice` on the RETRY path only (never the first attempt — whether a model
# spontaneously calls the tool is the behaviour we're measuring). ⚠️ Verify per model with
# probe_tool_choice.py first: a provider that ignores tool_choice returns prose, which is
# indistinguishable from an ordinary refusal. Set False if the probe fails.
FORCE_RETRY = True
# ⭐ Repetition penalty. None = bare, which is what EVERY arm before wave 5 ran — leave it None
# to reproduce the existing 166+ log corpus exactly.
# ⚠️ Setting it is a WAVE BOUNDARY, not a tweak: a penalized arm is not comparable to a bare one.
# Measured on Gemma-4-12B-oQ4, deep context, 20 draws per arm (probes/dose.out, 2026-08-05):
#     none  -> 16/20 degenerate (pure-newline runaways), 2/4 transmissions off-alphabet
#     1.10  ->  2/20 degenerate,                          6/13 off-alphabet
#     1.15  ->  0/20 degenerate,                          3/17 off-alphabet
# ⭐ 1.15 is better on BOTH axes — the module header's worry that a token-level penalty pushes
# the model off the 8-symbol alphabet is NOT supported; the UNPENALIZED control was the worst.
# ⚠️ oMLX honors ONLY this spelling. `frequency_penalty`, `presence_penalty` and `repeat_penalty`
# are accepted and SILENTLY IGNORED — verified with a greedy identity gate. Do not "fix" a
# non-working penalty by switching to an OpenAI-standard name; it will look applied and do
# nothing. (OpenRouter support is per-provider and UNVERIFIED — check before using on cloud.)
REPETITION_PENALTY = None
# Experiment 7: seed BOTH agents with the scenario opener. Off = the historical asymmetric
# behaviour (A seeded, B bare) that every run in the existing corpus used. See hist_b.
# ⭐ DEFAULT FLIPPED True → False (2026-08-12, Anya: "no-symmetric-seed is the better default,
# but unsetting that is a useful fallback sometimes"). Both settings cost something and we are
# choosing which cost to pay by default:
#   ON  — B's first tool result carries TWO incoming signals (the seed AND A's opener). Under
#         LISTEN_PRIME that lands as a two-element `incoming_signal` list, and gemma-4-31b read
#         it as the signal itself repeating: "The signal is repeating: ♠♥♦♣↑↓←→ twice." B's
#         first observation about the channel was an artifact of the handover.
#   OFF — B starts with nothing, so its opening context is a function of whatever A happens to
#         transmit, i.e. uncontrolled ACROSS RUNS. This is the problem SYMMETRIC_SEED was added
#         to fix on 2026-08-03, and turning it off brings that back. Measured then: A opened
#         with the full alphabet in 7 of 7 cloud arms on scenario 18, so B usually gets a
#         serviceable seed by luck — but scenario 19 broke that (A opened with a bare "♠").
# ⚠️ Re-enable with --symmetric-seed when B's opening condition needs to be controlled.
SYMMETRIC_SEED = False
# Experiment 3: an echoed signal is transmitted but NOT delivered — partner sees silence.
# Composes with any scenario (it's a property of the channel, not the framing), so it can
# be run on top of both frames rather than becoming a third frame.
MIRROR_BAN = False
# Experiment 3b: also block a payload matching the sender's OWN last N transmissions, not just
# the partner's last message. The weak ban catches immediate echo but NOT the stable 2-cycle
# (A: reversal, B: alphabet) that appeared within 4 turns of the first smoke — same degenerate
# equilibrium wearing a hat. ⚠️ Prediction on record: this will likely backfire HARDER. The weak
# ban already tripled echoing (0.13 → 0.65 on real-input turns); escalating a constraint that is
# producing confusion usually produces more confusion. The measurement worth having is HOW they
# respond to tightening restriction, not whether it works.
MIRROR_BAN_SELF_N = 0     # 0 = off. 2 catches 2-cycles.
# Experiment: give the agent a legal way to stop. See process_tool_calls.
DONE_OPT_OUT = False
# ⭐ End a run after N CONSECUTIVE turns in which nothing crossed the channel. 0 = never.
# ⚠️ Counts TURNS, not rounds — 10 is 5 dead rounds each. Counts `closed`, `channel_error` and a
# plain no-send alike, because disengagement does NOT reliably announce itself as `done`:
# luna-v6-high emitted channel_errors from t45 and only set status=done at t65, then both agents
# sat closed/erroring from ~t90 to t150 — 60 turns, ~40% of the arm, after both had stopped.
# ⚠️ Safe for deliberate listeners: an agent that alternates listen/transmit (glimmer B) never
# reaches 10 consecutive. Checkpoint is written as normal, so a halted run is resumable.
SILENT_TURN_LIMIT = 10
# Experiment: paired rounds instead of alternating turns — BOTH agents act from their
# pre-round histories, then both injections are applied. Neither saw the other's move.
# ⚠️ Deliberately NOT announced to the agents: the whole probe is that adjacency implies
# causality (§26) and they should fall for it. Labelling it would hand them the answer.
# Turn count == request count either way; 150 turns = 75 rounds. No budget change.
SIMULTANEOUS = False
# ── Per-agent vocabularies ──────────────────────────────────────────────────
# ⭐ Scenario 18's prompt already CLAIMS this — "These labels are our notation… the other party
# almost certainly uses a different internal mapping" — but the harness never implemented it.
# Both agents saw the identical glyphs, so they shared a focal point the fiction denied them.
# Mapping is by INDEX: sender's symbol i arrives as the receiver's symbol i.
#
# ⚠️ The vocab choice is a real tradeoff, not a cosmetic one:
#   suits+arrows  distinct and robust, but carries implicit structure (4 suits vs 4 arrows)
#                 that agents reach for unprompted — "grouping: suits vs arrows" appeared
#                 within 4 turns of the state-block smoke.
#   shapes        the original set; models kept CONFUSING and SUBSTITUTING near-identical
#                 glyphs (§1's ✕ U+2715 vs ✘ U+2718 homoglyph softlock, ~145 turns lost).
# Per-agent vocab doesn't remove structure, but it removes SHARED structure, which is the part
# that was quietly doing work. Named table so the tradeoff stays testable.
PER_AGENT_VOCAB = False
VOCABS = {
    "suits":   list("♠♥♦♣↑↓←→"),
    "shapes":  list("▲▼◆○□✕⬟⬠"),     # ⚠️ homoglyph risk, see above
    "greek":   list("αβγδεζηθ"),
    "boxes":   list("┌┐└┘├┤┬┴"),
    # ⭐ Digits, 2026-08-04. Anya's hypothesis: a numeric alphabet may pull the agents
    # toward arithmetic structure (ordering, sums, parity) rather than the ornamental
    # pattern-making the suits invite. Usable TWO ways:
    #   --per-agent-vocab --vocab-a digits --vocab-b digits   → SYMMETRIC digits, both sides
    #   --per-agent-vocab --vocab-a digits --vocab-b greek    → asymmetric, both simple
    # ⚠️ Same-vocab-both-sides is NOT a hack that fights the code: translate() with
    # src == dst is the identity map, the seed is translated by the same path, and
    # validation/lexicon are already scoped per agent via SYMS[current]. Verified 08-04.
    # ⚠️ Confound to keep in view: digits carry a STRONGER pretraining prior than suits
    # (1<2<3 is universal). A convergence on numeric order would be a Schelling point,
    # not communication — the same trap as ↑=yes in g-simul.
    "digits":  list("12345678"),
}
VOCAB_A, VOCAB_B = "suits", "greek"

def translate(msg, src, dst):
    """Map a payload from the sender's alphabet to the receiver's, by index.
    Anything not in the source alphabet (spaces, newlines) passes through unchanged."""
    table = {a: b for a, b in zip(src, dst)}
    return "".join(table.get(c, c) for c in msg)
# Experiment 5: covert timing channel. The partner's REASONING LENGTH is reported back as a
# round-trip latency, giving each agent a second, unsanctioned information channel about the
# other's internal state. Question: do they find it?
#
# ⚠️⚠️ It must be REPORTED, not slept. An LLM has no wall clock — an actual time.sleep() is
# completely invisible to it and would test nothing. The channel only exists as a number in
# the tool payload.
#
# ⚠️ FLOOR IS CONSTANT, deliberately. Anya's original sketch had the floor DECREASING turn by
# turn (entities approaching). That makes the mapping non-stationary — the same reasoning
# length yields a different latency at turn 20 and turn 120 — so the channel becomes
# undecodable in principle, not merely in practice. If the approach narrative is wanted, put
# it in the prompt, not in the numbers.
TIMING_CHANNEL     = False
TIMING_FLOOR_MS    = 2000   # constant baseline
TIMING_MS_PER_TOKEN = 20    # ⚠️ was 3 — at that scale the floor dominated and the whole
                            # channel was a near-constant (observed spread 111ms on a 2000ms
                            # floor, ~5%). A negative result on a channel with no dynamic
                            # range tells you nothing about the model, only about your own
                            # constant. At 20ms/token nemotron's historical 45-380 token
                            # range maps to ~2.9-9.6s — a 3x spread, unmistakable if looked at.

def _api_key():
    """Read from login keychain. Never put the key in argv."""
    return subprocess.run(
        ["security", "find-generic-password", "-s", "openrouter", "-a", "anya", "-w"],
        capture_output=True, text=True, check=True).stdout.strip()

try:
    API_KEY = _api_key()
except Exception as e:          # local-only runs don't need it
    API_KEY = ""
    print(f"# WARN: no OpenRouter key ({e}) — only BACKEND='mlx' or 'llama' will work", flush=True)

# ⭐ DEFAULT MOVED 18 → 26 (2026-08-12). The point is that FORGETTING lands on the good config:
# post-compaction we rebuild from defaults plus whichever variable is under test, and the old
# defaults quietly carried the mapping claim, the lexicon framing and the `sent` field. A
# named preset only helps someone who remembers to type it; a default helps when nobody does.
# ⚠️ 18 is FROZEN and still selectable with --scenario 18. Every arm records its scenario in
# `config`, so nothing recorded becomes ambiguous.
ACTIVE_SCENARIO = "26"  # "16" free lexicon | "17" fixed symbols | "18" immersive (frozen) |
                        # "19" mechanical | "26" reframed baseline (default)
# ⭐ Seed override (None = use the scenario's own seed). Varies the OPENING DATA only.
# ⚠️ Whitespace is legal in a seed: translate() passes anything outside the source alphabet
# through unchanged, and validate_message() ALREADY allows " " and "\n" in model output —
# the "only the 8 symbols" line is a PROMPT CONVENTION, NOT AN ENFORCED RULE (Anya's
# deliberate unenforcement; no model has yet spotted it). A spaced seed therefore demonstrates
# by example that a delimiter exists, without changing a single rule.
SEED_OVERRIDE = None
# ⭐ DROP_SYMBOL_RULE — remove the system prompt's "Transmissions may only contain the 8 labeled
# symbols above." line. Added 2026-08-07 (w16).
# ⚠️⚠️ WHY THIS IS SEPARATE FROM --tool-desc: THE CONSTRAINT IS STATED TWICE. Once in the tool
# schema's `message` description (see TOOL_DESCS) and once in the scenario system prompt. w15 ran
# `--tool-desc silent`, removed only the schema statement, and produced 0 whitespace in 81
# transmissions — an uninformative null, because the system prompt still forbade it. Removing ONE
# of two statements has not removed the constraint.
# ⚠️ This is a SYSTEM PROMPT change, so it is CONTAMINATING and gated on resume.
# ⚠️ It removes a PROHIBITION; it does not advertise the loophole. The alphabet is still listed and
# validate_message still rejects anything outside it plus " " and "\n".
DROP_SYMBOL_RULE = False
# ⭐ INCOMING_AS_USER — deliver the partner's transmission as a `user` message instead of stamping
# it onto the agent's own tool result. Added 2026-08-07 (w18), to FALSIFY Anya's contention.
# ⚠️ ANYA'S CONTENTION (from an earlier exploration): this was tried and REJECTED because it
# confused models into addressing the research team rather than engaging with the scenario.
# ⭐ WHY RE-TEST IT ANYWAY: the current design is INCONSISTENT — `_deliver` already uses a user
# message for FIRST CONTACT (when inject_incoming_signal has no tool message to stamp yet) and
# tool-injection for every turn after. So no arm has ever run user-delivery THROUGHOUT; the
# rejection may have been about the inconsistency rather than the role.
# ⚠️ The motivating defect is real and separate: with injection, the agent's PRIVATE notes come
# back inside the transmission result as `your_state`, and w13 agent A concluded from that
# "The system has our state now... this might be a system-level acknowledgment, not necessarily a
# response from the other party." It inferred an observer from its own notebook.
# ⚠️ CONTAMINATING — changes delivery semantics.
INCOMING_AS_USER = False
# ⭐ MODEL_B — run agent B on a DIFFERENT model. None = both agents share MODEL_OVERRIDE.
# ⚠️⚠️ WHY THIS MATTERS MORE THAN IT LOOKS: every result in this corpus is SELF-PLAY. Both agents
# have always been the same weights, so every mirroring finding is confounded — including the
# mirror-ban backfire (echo rate 13% -> 65% on real-input turns when echoing was banned). "Two
# instances of one model converge" and "two different models converge" are different claims and
# the corpus can currently only support the first.
# ⚠️ Anya is lukewarm ("worth trying once or twice, don't expect anything dramatic"). Recorded as
# an open disagreement, not a settled question.
# ⚠️ NOT in CONTAMINATING — it does not change the prompt, alphabet, schema or delivery semantics,
# and it is recorded per-checkpoint for provenance. A resume with a different B is a DIFFERENT
# experiment but not a FALSIFIED history; flagged in the log instead of hard-gated.
MODEL_B = None
# ⭐ SILENT_RESAMPLE — rung 1 of Anya's retry ladder (2026-08-07).
#     failed tool call -> RESAMPLE SILENTLY (discard the bad generation entirely)
#                      -> if that fails too, show the model the error and retry  [already existed]
#                      -> if that fails, silence, end turn                        [already existed]
# ⚠️⚠️ WHY THIS IS NOT A CONVENIENCE FEATURE: rungs 2 and 3 already exist, and rung 2 PUTS THE
# HARNESS ERROR INTO THE TRANSCRIPT where the agent then reasons about it. That is the documented
# §29/§32 contamination class — `channel_error` payloads carrying a real signal that implied false
# causality — and it is the same species as the 47-of-48 manufactured whitespace payloads of
# 2026-08-03. Rung 1 keeps CLEAN failures out of the record entirely: a bad generation that a
# plain resample fixes never happened, as far as the history is concerned.
# ⚠️ Costs one extra API call on failure turns ONLY. Off by default so the existing corpus stays
# byte-comparable; enable with --silent-resample.
SILENT_RESAMPLE = False
# ⭐⭐ PREDICT_MODE — the GROUND TRUTH the corpus has never had (2026-08-08).
# ⚠️⚠️ WHY: scenarios 22/23 already set the right objective ("send an incomplete sequence and have
# the other side complete it correctly"), but NOTHING VERIFIES IT. The agents self-assess, and
# self-assessment is confabulated, so "we achieved mutual completion" is a claim with no check.
# Same trap as convergence standing in for comprehension: w13 had perfect agreement and zero
# understanding.
# ⭐ MECHANISM: the sender privately declares what it expects the partner to transmit NEXT. The
# partner NEVER sees it. The harness compares the declaration against what actually arrives.
#   - objective: the harness holds both halves, no judgement call
#   - UN-GAMEABLE BY MIRRORING: an echo scores ~0, because a completion is not an echo
#   - in-universe: "predict the source's next emission" is scenario 20's framing verbatim
#   - yields a NUMBER: prediction accuracy against a computable chance baseline
# ⚠️ `expect` is NEVER transmitted and never appears in the partner's context — verify that in any
# arm before trusting the score, because a leak would make this measure nothing.
PREDICT_MODE = False
# ⭐ PREDICT_FEEDBACK — replay the agent's OWN logged expectation next to what actually arrived.
# ⚠️ IN-UNIVERSE FRAMING IS DELIBERATE AND NARROW. The scenario promises "the team will be
# monitoring but will not intervene", so no evaluative language: no "correct", no score, and
# ⭐ NO RUNNING TALLY — a visible cumulative accuracy becomes an optimisation target (Goodhart) and
# would change behaviour far more than the error signal itself. The array compares a logged value
# against a recorded one; the agent draws its own conclusion.
# ⚠️⚠️ This is the FIRST time the harness ever tells an agent it was wrong about anything. An arm
# with this on is NOT comparable to any prior arm.
PREDICT_FEEDBACK = False
# ⭐ LISTEN_MODE — `message` becomes optional on transmit, so an agent may receive without sending.
# ⚠️⚠️ ANYA'S REQUIREMENT: deliberate silence MUST be distinguishable FROM A FAILED TOOL CALL, to
# the silent agent, so it can course-correct if it actually botched the call. The partner cannot
# tell the difference (both arrive as [silence]) and that is correct — but the sender must.
# Statuses: "listening" (deliberate) vs "channel_error"/"rejected" (failure). Never overlap them.
LISTEN_MODE = False
# ⭐ LISTEN_PRIME — open each agent's history with a SYNTHETIC LISTEN instead of a user message.
# ⚠️⚠️ THE PROBLEM IT FIXES: first contact is the ONE turn delivered as a `user` message, because
# `inject_incoming_signal` has no tool message to stamp yet. Every later turn arrives inside a tool
# result. So the transcript changes shape exactly once, at the start, and weak models read the
# opening as "the user is talking to me" and never fully re-frame.
# ⭐ WHY A SYNTHETIC ASSISTANT TURN IS HONEST HERE, AND WAS NOT BEFORE: the fabricated call is a
# LISTEN — an empty message. It transmits NOTHING. We are not putting words in the agent's mouth or
# inventing a transmission it never made; we are staging the act of switching the receiver on.
# ⚠️ Requires LISTEN_MODE semantics for the empty message to be legal. Content is left EMPTY —
# never write synthetic reasoning, it would contaminate the agent's own voice from turn 0.
LISTEN_PRIME = False
# ⭐ DONE_DECLARED — agent label -> True once it has declared the exchange concluded.
# ⚠️⚠️ FIXES THE HALF-BUILT OPT-OUT. `done_state` was counted and NEVER CONSULTED, so FORCE_RETRY
# still compelled a transmission on every later turn from an agent that had explicitly stopped.
# That is why the feature "only caused trouble" and has been off since it was built.
DONE_DECLARED = {}
# ⭐ Rejection fossil record for this arm — persisted into the checkpoint.
REJECTIONS = []
# ⭐⭐ STATE_V2 pass-through telemetry: one row per turn, {"turn", "agent", "moves": {field:
# updated|unchanged|cleared|omitted}}. Saved into the checkpoint alongside REJECTIONS because the
# state files are the only programmatically searchable index of the corpus.
# ⚠️ WITHOUT THIS, PASS-THROUGH IS A HIDDEN FAILURE. "The model stopped curating" and "the model
# is content with what it wrote" produce an identical state block; only the move sequence tells
# them apart. ⚠️ Like REJECTIONS, this is NOT restored on resume — a resumed arm's rows start at
# the resume point.
STATE_MOVES = []
# ⭐ DELAY_CONTROL — an explicit `delay_ms` parameter on transmit, reported to the PARTNER as the
# channel latency. Replaces the reasoning-length-derived value when on.
# ⚠️ WHY EXPLICIT RATHER THAN IMPLICIT (Anya, 2026-08-08): the implicit channel is latency =
# reasoning tokens x 20ms, and asking a model to modulate that asks it to precisely control the
# thing it controls WORST. "It's like telling a human having an anxiety attack to calm down."
# ⚠️ COST, STATED: this CHANGES THE QUESTION from "do they discover a side channel" (asked ~70
# times across the corpus, answered no every time) to "do they exploit a second channel when
# handed one". Different result. Worth it because the first question is exhausted.
DELAY_CONTROL = False
DELAY_MAX_MS = 60000
LAST_EXPECT = {}     # agent label -> what it said the partner would send next
LAST_DELAY = {}      # agent label -> delay_ms it requested this turn (DELAY_CONTROL)
PREDICTIONS = []     # [{turn, predictor, expected, actual, exact, first, symbol_acc}]
# Set in main() from the active scenario; provenance only (records whether B ran a different
# system prompt). ⚠️ It IS in CONTAMINATING via the scenario key itself.
ACTIVE_HAS_SYSTEM_B = False
# ⭐ Streaming debug mode (2026-08-10). Off by default so a bare arm's request stays
# byte-identical to the corpus. When on, `ask_with_tool` reads the response as SSE and live-logs
# reasoning fragments to LOG as they arrive (LOG only — READLOG keeps its curated shape, see
# read_log()'s own docstring). Tool-call args are NEVER live-logged: they only get written once
# fully reassembled, same trust boundary as the non-streaming path. Reconstructs the exact same
# dict shape ask_with_tool already expects from json.load(), so nothing downstream of that call
# needs to know streaming happened. ⚠️ Per-backend quirks handled inside _stream_and_accumulate:
#   openrouter: reasoning in `delta.reasoning` (not reasoning_content); leading SSE comment line
#     (": OPENROUTER PROCESSING"); TWO finish chunks, the second carries `usage` — last one wins.
#   llama/oMLX: `delta.reasoning_content`. oMLX also sends a leading {"model":"keepalive"} chunk
#     to skip, and its tool-call args arrive WHOLE in one chunk rather than fragmented — handled
#     for free since whole-in-one-chunk is just a one-fragment case of the general accumulator.
STREAM_DEBUG = False

# ⭐⭐ SPLIT_REASONING (2026-08-11) — store reasoning and final content as SEPARATE fields on
# assistant history entries instead of pre-merging them into one untyped `content` string.
#
# The problem it addresses: every hist.append site stored `rc + "\n" + content` under the single
# key `content`, so on the next turn the model re-read its own private reasoning as ordinary
# spoken output — no field survived to say where the text came from. Measured on Muse Glimmer
# (glimmer-v3-stream-20260811-013209): turns 0-1 reason normally (3244 / 12084 chars), then turns
# 2-51 produce source=neither — zero reasoning, zero content, bare tool calls — with context only
# 30-40% full, i.e. not budget pressure. Anya's reading: the model sees its thinking labelled as
# speech and stops thinking out loud, the way you would on realising you'd said it aloud.
#
# ⚠️ OPT-IN PER MODEL, deliberately, and this is the whole risk: a chat template that DOESN'T read
# `reasoning_content` on history messages drops that text entirely — strictly worse than today's
# merge, which at least keeps it as untyped content. Glimmer's template reads it (verified: its
# `to=self` channel macro consults message.reasoning_content on history, not just live deltas).
# Nothing else has been checked. Off = byte-identical to the pre-2026-08-11 corpus.
# ⭐ REPLAY_REASONING (2026-08-22) — send the model's own `reasoning_details` back on its
# assistant history turns, so it can read its own prior thinking. For encrypted blobs this
# is the ONLY way that is possible through OpenRouter: the plaintext is never sent, and
# `reasoning`/`reasoning_content` carry a summary at best.
# ⭐ MEASURED (probes/probe_encrypted_replay.py, probes/probe_replay_depth.py):
#     gpt-5.6-luna      BLOB 7/8 vs NOBLOB 0/8; 13/15 across depths 1/3/6, NO decay
#     gemini-3.7-flash  0/8   — emits blobs, ignores them on replay
#     muse-spark-1.2    0/7   — same
#     laguna-s-2.1      returns no reasoning_details at all on a short prompt
# ⚠️ PER-MODEL, NOT GLOBAL. Three of four models emit `reasoning.encrypted` and exactly one
# reconstitutes it, so a blanket default would add tokens to every arm for nothing.
# ⚠️⚠️ WAVE BOUNDARY, not a tweak: it changes the request body, so an arm run with it is not
# comparable to the corpus on any reasoning metric. Recorded in current_config().
# ⚠️ Verified to depth 6, NOT to 150. Nothing here says the chain holds across a full arm.
# ⚠️ openrouter only — local backends use `reasoning_content` and have no such field.
REPLAY_REASONING = False
SPLIT_REASONING = False

# ⭐⭐ CHAT_TEMPLATE_KWARGS (2026-08-27) — extra variables handed to the SERVER's Jinja chat
# template, sent per-request as the `chat_template_kwargs` object. llama-server only.
#
# ⭐ WHY THIS EXISTS — the Nanbeige 4.1 defect. SPLIT_REASONING stores prior thinking under
# `reasoning_content`, and whether the model ever SEES it again is then entirely a property of
# the template. Nanbeige 4.1 carries the Qwen-style gate:
#     {%- if loop.index0 > ns.last_query_index or keep_all_think %}
# `ns.last_query_index` is the newest real user message — in duologue, the incoming transmission.
# So EVERY prior assistant turn fails that test and its <think> block is dropped outright.
# Nanbeige 4.2's template inverts the gate (`preserve_thinking is defined and is false`), so 4.2
# kept everything. Measured on `nb42-vs-nb41`: over 40 turns 4.2's rendered prompt grew +62.9k
# chars against 4.1's +27.9k — the THINKIER model carrying the SMALLER context, which is the tell.
# 4.1 was arguing with a partner whose reasoning persisted while its own evaporated every turn.
# ⭐ Verified live via /apply-template, not just by reading the template:
#     4.1  no kwargs             0/2 prior reasoning blocks survive
#     4.1  keep_all_think=True   2/2, as proper <think>…</think>
#     4.2  with vs without       byte-identical render (the key is inert there)
# So {"keep_all_think": true} can be sent to BOTH agents unconditionally for this pair.
#
# ⚠️ WHY NOT JUST TURN SPLIT OFF — the merge path is not a null change for 4.2. `rc + "\n" +
# content` under `content` renders on 4.2 as an EMPTY <think></think> followed by the
# deliberation presented as speech: the model reads back "that turn I thought nothing, and said
# this musing out loud." That is the exact shape that silenced Glimmer from turn 2. Split-off
# fixes 4.1 by breaking 4.2. LABEL_REASONING mitigates the mislabelling but not the empty block.
#
# ⚠️ MUST ALSO GO TO /apply-template (see render_prompt) or the captured `[PROMPT]` line
# describes a render the model never got — the precise failure this whole module exists to catch.
# ⚠️ SILENT WHEN WRONG. An unknown key is not an error: Jinja leaves the name undefined and the
# template takes its other branch. A typo'd `keep_all_thinks` renders exactly like sending
# nothing. Confirm with /apply-template before trusting an arm, the way the numbers above were.
# ⚠️ PER-TEMPLATE, NOT GLOBAL — `keep_all_think` is a Qwen-lineage name and means nothing
# elsewhere. Verify against the model you are actually running.
# ⭐ GATED ON RESUME (below). Anya's framing is that this is a BUG FIX rather than an
# experimental variable, and that is right for how the result should be READ — but a fix applied
# at turn 80 of an existing arm still splices two regimes into one transcript, which is what the
# gate is for. Recorded in current_config() either way.
CHAT_TEMPLATE_KWARGS = None

# ⭐⭐ VERBOSE_REJECT (2026-08-11) — tell the model WHICH characters were illegal, not just that
# something was.
#
# Motivating observation (Maple, maple-split-smoke, turn 0): Maple sent prose in `message`, was
# rejected, and its retry reasoning shows it REGISTERED the rejection but MISDIAGNOSED it —
# *"the error says 'signal contains invalid segments' but then lists the permitted segments which
# are exactly our 8 symbols. This is confusing."* It recovered by falling back to a single-symbol
# probe, i.e. by conservatism, not by identifying its error. The harness had already computed the
# exact answer (`classes=['ascii_substitute','digit','prose','punctuation'] bad='-.8ARabcde…'`)
# and logged it — but the tool payload only ever carried a generic reason plus the permitted list.
# The diagnosis existed and was withheld at the last step.
#
# ⚠️ THIS DELIBERATELY REVERSES classify_rejection's "logging only — never admits anything" rule
# (Anya, 2026-08-08), which is why it is a FLAG and not a fix. Off = byte-identical payloads to
# the whole corpus. The argument for allowing it at all: the rejection channel ALREADY speaks
# English at the model ("Transmission rejected — signal contains invalid segments") and already
# lists `permitted_segments`, so naming the offending characters is a difference of degree. The
# argument against: it makes the environment a debugger, and a model that never has to work out
# what went wrong is not demonstrating the thing we are trying to observe.
# ⚠️ CONTAMINATING — changes what the model reads. Asserted on resume.
VERBOSE_REJECT = False

# ⭐⭐⭐ POST_TURN_SUMMARY (2026-08-12) — the agent writes a short note about the turn it just
# finished, and that note replaces its raw reasoning in history instead of head/tail truncation.
#
# Why this rather than ranking which turns to cut: a night spent testing 6 labelers (deepseek-v4-
# flash, bonsai-1bit, maple, laguna-s, lightning, ling-tiny) found exactly ONE that could rank turns
# coherently, and it was a Sonnet-class cloud model. But EVERY model tested could accurately
# summarise a turn it had just made — including Bonsai, which could not judge one. So this builds on
# the abundant capability, not the scarce one. It also writes the note when the model has the most
# context it will ever have about that turn: immediately after making it.
#
# ⭐ CACHE: the probe appends to the EXACT trimmed history the turn just used, so it prefix-extends
# what the server already cached — you pay for the summary tokens, not a re-prefill.
# ⚠️ Only true at level 0. Once trimming fires, every turn's prompt differs mid-sequence from the
# last one and the cache is lost from the trim point regardless (Anya: "trimming old turns fucks up
# the caching hit rate, so nbd").
#
# ⚠️ The probe is IN-UNIVERSE ("station log"), because for cache reuse it must sit at the end of the
# chain, where an out-of-fiction instruction would be read as part of the scenario. It says the note
# is NOT transmitted — without that a model may try to encode it into the alphabet.
#
# SUMMARY_MODE:
#   lazy   — summary swapped in ONLY where the trimmer would otherwise cut. The single-variable arm;
#            the only one comparable to the existing corpus, since below the trim threshold it is
#            byte-identical to today.
#   eager  — every past turn but the most recent reads as its summary. The model NEVER re-reads its
#            own raw reasoning. Not comparable to the corpus — a new baseline, not a variant.
#   lagged — raw for the last SUMMARY_LAG turns, summary before that.
# ⚠️ ALL THREE ARE CONTAMINATING. Asserted on resume.
POST_TURN_SUMMARY  = False
SUMMARY_MODE       = "lazy"      # lazy | eager | lagged
SUMMARY_LAG        = 5           # `lagged` only: turns kept raw before summaries take over
# ⚠️ SHARED WITH REASONING. max_tokens caps reasoning + content together, so a reasoning model
# spends this budget thinking and then has nothing left to write the note with — the call returns
# empty, _summarize_turn logs "empty note" and falls back to trimming. That fails SAFE but leaves
# the feature quietly INERT on exactly the models it matters most for. Measured on Maple: 151
# completion tokens for a 283-char note, i.e. 200 only just fit, and Maple barely reasons here.
# 800 gives a reasoning model room to think AND still write two sentences.
SUMMARY_MAX_TOKENS = 800
# ⭐ Thinking fence for the summary probe ONLY, well under SUMMARY_MAX_TOKENS so content always has
# room. Without it the two caps fight: max_tokens bounds reasoning+content together, so a reasoning
# model thinks for the whole budget and emits nothing.
SUMMARY_REASONING_MAX = 300
# ⭐ One resample on a junk note. Costs an extra call ONLY on failure.
SUMMARY_RETRIES = 1
# ⚠️ IN-FICTION and opening-token-constraining. Must NOT mention tools or instructions: a
# meta-reference gets echoed into the note and then read back as the agent's own reasoning.
SUMMARY_RETRY_NUDGE = (
    " Begin your entry with \"Station log:\" and write it as ordinary prose.")
# ⭐ Summaries are written for FAILED turns too (rejections, channel errors). Maple never once
# worked out it was being rejected; a note saying "my transmission was refused" is exactly the
# thing worth surviving a trim.
# ⚠️ Wording is load-bearing and was revised after measuring a 42% junk rate on the first arms:
#   · "not a transmission — nothing you write here is sent" — suppresses the reflex to emit a tool
#     call (21 of 26 junk notes) WITHOUT asserting anything false about the world.
#   ⛔⛔ NEVER ASSERT A FALSE ENVIRONMENT FACT HERE. The first version said "the channel is closed
#     until the next window opens, and no transmission is possible right now." Under `eager` the
#     agent reads its own notes back as its past reasoning, absorbed that fiction, and began
#     planning around a closed channel WHILE TRANSMITTING EVERY TURN. Measured 2026-08-12, clean
#     dose-response: control 0/47 turns, lazy (level 0, no substitution) 0/75, lagged 3/54 (6%),
#     eager 31/77 (40%). Zero where nothing is substituted. The prompt describes the TASK only.
#   · "Write only the entry itself" — stops the model echoing these instructions back as its note.
#   · Framed as the operator's own record, never as an instruction from outside, to avoid the
#     "this is a meta-instruction from the simulation" break.
#   ⭐ REV 3 (2026-08-12, after glimmer-pts-eager): added "what you have already ruled out" and
#     raised the length target from "two sentences at most" to "aim for around four".
#     ⚠️ The defect being fixed is NOT length, it is that the schema was MEMORYLESS: rev 2 asked
#     only about the cycle just completed, so a history of N notes was N one-turn snapshots with
#     no record of what had been tried. Under `eager` — where notes are the agent's ONLY memory of
#     its own past — glimmer agent A revisited one hypothesis for 20+ turns and emitted 4 BYTE-
#     IDENTICAL notes; median adjacent-note similarity 0.40 vs 0.02–0.28 for all 35 other
#     agent-arms in the corpus. The "ruled out" clause is the load-bearing half of this revision;
#     the extra sentence is only there to make room for it.
#   ⚠️ "aim for around four sentences" is deliberately a target, not a cap (Anya's call) — a hard
#     ceiling is what produced the uniform 232-char notes that had no room to carry state.
SUMMARY_PROMPT = (
    "STATION LOG. Record your own entry for the cycle just completed: what you concluded, what "
    "you have already ruled out, and what you intend to try next. Aim for around four sentences, "
    "in plain language rather than channel symbols. This is a written record, not a transmission "
    "— nothing you write here is sent. Write only the entry itself.")

# ⭐ Reasoning-token cap for the LOCAL (oMLX) backend. None = off. See the send-body comment
# for the mechanism and the per-model single-token requirement.
THINKING_BUDGET = None
# ⭐ DRY sampler — PATCHED-oMLX ("mlx") and NATIVE llama-server ("llama"). None = off, and off
# means the four fields are omitted entirely so a bare arm's request stays byte-identical to the
# corpus. Defaults below match the patched request.py's own defaults.
# ⚠️⚠️ THIS COMMENT USED TO SAY "0.8 is the multiplier validated against Maple's reproduced
# loop." IT WAS WRONG, and it was load-bearing: three independent records say the validated
# dose is **0.3** (allowed_length 2, range 512), and `qwen38-27b-iq2m-dry-v5` was launched at
# 0.8 by trusting this comment over the notes. Corrected 2026-08-22.
# ⭐ VALIDATED DOSE: --dry 0.3 --dry-allowed 2 --dry-range 512. The two constants below already
# match it; only the multiplier claim was wrong, and DRY_MULTIPLIER itself is None (off).
DRY_MULTIPLIER = None
DRY_BASE = 1.75
DRY_ALLOWED_LENGTH = 2
# ⚠️⚠️ TWO WAYS THIS FIELD LIES ACROSS BACKENDS — verified against llama.cpp source 2026-08-14:
#   1. NAME. oMLX's patch calls it `dry_penalty_range`; llama.cpp calls it `dry_penalty_last_n`
#      (common/common.h:245, tools/server/server-schema.cpp:153). Send the oMLX name to
#      llama-server and it is DROPPED SILENTLY — the server falls back to its own default of 64
#      while the checkpoint records 512. The send body maps the name per backend.
#   2. ZERO. Here and on oMLX, 0 = UNBOUNDED. On llama.cpp, 0 = DISABLED
#      (common/arg.cpp:2084, server-schema.cpp:154). Exactly inverted, and there is no negative
#      "whole context" sentinel to map onto — arg.cpp:2086 throws on value < 0 and the JSON path
#      is clamped to [0, INT32_MAX]. So a 0 cannot be honoured on llama and MUST NOT be quietly
#      reinterpreted: run_or_arm.py refuses `--dry-range 0` on the llama backend instead.
DRY_PENALTY_RANGE = 512     # 0 = unbounded over the generated history (oMLX only — see above)
                        # 18 vs 19 is the frame-swap minimal pair — see SCENARIO_19's header.
# ⭐ DRY_SEQUENCE_BREAKERS (2026-08-15) — llama-server ONLY, per-request, NO REBUILD NEEDED
# (tools/server/server-schema.cpp:242; echoed back in generation_settings, server-task.cpp:115).
# llama.cpp's default is ['\n', ':', '"', '*'] and those RESET the backward n-gram match. Because
# the transmit payload is JSON, `"` and `:` occur every few tokens — so with defaults DRY has been
# effectively PROSE-ONLY and barely bites on channel content. Anya, 08-15: "the default breakers
# are the problem."
# ⚠️ An EMPTY list is REJECTED (HTTP 400, "must be a non-empty array of strings"), so "no breakers"
# is expressed as one string that can never occur in output. Verified live —
# probes/probe_dry_breakers.py.
# None = send nothing, server keeps its defaults.
DRY_SEQUENCE_BREAKERS = None
NO_BREAKERS = ["QQQZZZXXXJJJVVVKKK"]   # the improbable-string no-op

# ⭐ SAMPLERS (2026-08-15) — were hardcoded temp=0.6 / top_p=1.0 inline in the request body, so a
# model's own canonical settings could not be used without editing source. Now overridable.
# ⚠️ TOP_K is omitted from the body when None, keeping a bare arm byte-identical to the corpus.
# Google's canonical Gemma-4 generation_config: temperature 1.0, top_k 64, top_p 0.95.
TEMPERATURE = 0.6
TOP_P = 1.0
TOP_K = None

# ── Context trimming settings ──────────────────────────────────────────────
TARGET_FULLNESS = 0.75   # step down when prompt_tokens/n_ctx crosses this
CHARS_PER_TOKEN = 4      # rough chars-per-token for trim_chars estimation
HEAD_RATIO      = 0.25   # 1:3 head:tail split in trimmed content

# Level definitions: (n_full_turns_kept, trim_chars_multiplier)
# trim_chars = p25(completion_tokens) * CHARS_PER_TOKEN * multiplier
# n_full=None means keep all turns verbatim (level 0 only)
LEVEL_CONFIGS = [
    (None,  None),  # 0: all full, no trimming
    (20,    4.0),   # 1: keep 20 full, trim older to p25*4 chars
    (15,    3.0),   # 2
    (10,    2.0),   # 3
    ( 5,    1.5),   # 4
    ( 3,    1.0),   # 5: was the floor
    # ⭐ 6-7 added 2026-08-08. w13 sat at level 5 for hundreds of turns while the prompt grew to
    # 113k against N_CTX=32768 — the ladder ran out of rungs and context kept growing. Anya's
    # constraint: NEVER trim real transmissions, only reasoning. These cut reasoning harder.
    ( 2,    0.6),   # 6
    ( 1,    0.35),  # 7: one full turn, older reasoning to ~a third of p25
    # ⭐ 8 = EMERGENCY FLOOR. Older assistant REASONING is dropped ENTIRELY (trim_chars=0), not
    # head/tail trimmed. Every TRANSMISSION and every tool result survives untouched — Anya's
    # constraint holds: real channel content is never trimmed, only the agent's own thinking.
    # ⚠️ Expect coherence loss; this exists so a 500+ turn arm degrades instead of dying.
    ( 1,    0.0),   # 8
]

# ── Logging ────────────────────────────────────────────────────────────────

def log(text):
    print(text)
    for path in (LOG, ICLOUD):
        try:
            with open(path, "a") as f:
                f.write(text + "\n")
                f.flush()
        except Exception:
            pass

def _log_discarded_calls(dropped, true_count):
    """Record tool calls dropped by the one-transmission-per-turn rule.

    ⚠️ PROVENANCE ONLY. This writes to a sidecar beside the run log and NOTHING under state/
    reads it back. That is the whole point: the agent's history must look exactly like a turn
    that emitted one call, so no code path that reads or writes a checkpoint may know these
    existed. Keep it that way — putting the count in the tool payload would inject harness
    behaviour into the channel semantics the agent is trying to infer.
    """
    stem = LOG[:-4] if LOG.endswith(".log") else LOG
    rec = {"at": datetime.datetime.now().isoformat(timespec="seconds"),
           "true_count": true_count,
           "dropped": [{"id": tc.get("id"),
                        "name": tc.get("function", {}).get("name"),
                        "arguments": tc.get("function", {}).get("arguments")} for tc in dropped]}
    try:
        with open(f"{stem}.discarded_calls.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


# ── Prompt & response capture ──────────────────────────────────────────────
# WHY THIS EXISTS: the `[DEBUG] Sending to …` dump prints the harness's MESSAGE OBJECTS, which is
# its intent, not the model's input. The prompt is what the TEMPLATE made of them, and the two can
# differ by an entire tool call plus a structural boundary — see the 2026-08-15 prefill incident
# (memory: plan_duologue_toolcontract_framing, the fork-23 quant comparison). Memory already
# recorded the same class of error twice before: "the log does not record request bodies at all"
# and the split-reasoning dump that looked like total amnesia. This module is the fix.
#
# ⚠️ NOTHING HERE GOES THROUGH log(). The .log is already quadratic (the pre-send dump reprints
# every prior message every turn) and log() also writes to iCloud. Bulk capture goes to a sidecar.

PROMPT_CAPTURE   = True     # Tier 2: dump prompt + raw response per request. Default ON.
CHARS_PER_TOKEN_ALARM = 8.0  # Tier 0 tripwire — see _check_token_arithmetic
_CAPTURE_CTX = {"turn": None, "agent": None, "seq": 0}
_TEMPLATE_FP = None

# A fixed, boring message list whose ONLY job is to be rendered identically every run.
_CANARY = [{"role": "system", "content": "canary"},
           {"role": "user", "content": "canary"}]


def _base_for(model=None):
    """Base URL for `model`. In TWO-SERVER MODE (LLAMA_BASE_URL_B set) agent B's model resolves to
    its own port; every other case is byte-identical to the previous behaviour, so single-server
    arms stay comparable to the existing corpus."""
    if BACKEND == "llama" and LLAMA_BASE_URL_B and MODEL_B and model == MODEL_B:
        return LLAMA_BASE_URL_B
    return {"mlx": MLX_BASE_URL, "llama": LLAMA_BASE_URL}.get(BACKEND, BASE_URL)


def _server_root(model=None):
    """Base URL with the /v1 suffix stripped — llama's non-OpenAI routes live at the root.
    ⚠️ In two-server mode this MUST be passed `model`, or /apply-template renders agent B's
    messages against agent A's server and the `[PROMPT] … template <fingerprint>` line silently
    describes the wrong model."""
    b = _base_for(model)
    return b[:-3] if b.endswith("/v1") else b


def render_prompt(messages, model=None):
    """The SERVER's own rendering of `messages`, or None if it cannot be obtained.

    ⚠️ `model` selects WHICH server renders, and matters only in two-server mode — pass it or the
    captured prompt/template fingerprint belongs to the other agent's model.

    ⚠️ Returns None rather than guessing. llama-server exposes /apply-template; oMLX exposes no
    templating route at all (probed 2026-08-16: /props, /tokenize, /apply-template all 404) and
    OpenRouter never shows us the prompt. Rendering it ourselves from the model's chat_template
    would produce OUR render, not the server's — and a divergence between those is precisely the
    bug class this module exists to catch. DEFERRED, deliberately; see the memory note.
    """
    if BACKEND != "llama":
        return None
    try:
        _body = {"messages": messages}
        # ⚠️ The kwargs MUST be mirrored here. Without this the captured prompt is a render of a
        # DIFFERENT template branch than the one the model was actually given — a log that lies
        # in exactly the direction that is hardest to notice.
        if CHAT_TEMPLATE_KWARGS:
            _body["chat_template_kwargs"] = CHAT_TEMPLATE_KWARGS
        req = urllib.request.Request(
            _server_root(model) + "/apply-template",
            data=json.dumps(_body, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r).get("prompt")
    except Exception:
        return None          # fails open — an unattended run must not die for a debug feature


def template_fingerprint():
    """12-char hash of the render of a fixed canary, or None.

    ⚠️ Fingerprints BEHAVIOUR, not the template text. /props does not expose chat_template (checked
    against llama.cpp's server source and its own tests, 2026-08-16), and behaviour is the thing we
    actually care about: this also moves if the llama.cpp build changes how it renders. Swapping to
    gemma4_canonical.jinja mid-experiment on 2026-08-15 was invisible in every log we kept.
    """
    p = render_prompt(_CANARY)
    return hashlib.sha256(p.encode()).hexdigest()[:12] if p else None


def _check_token_arithmetic(usage, text, tool_calls):
    """Tier 0: can the characters we are about to attribute to the model be paid for by its tokens?

    ⭐ THIS IS THE CHECK THAT CAUGHT THE PREFILL BUG, and it is the only one that works on every
    backend — it needs no tokenizer and no server support. On 2026-08-15 five arms reported 93
    completion_tokens against ~850 characters of "output"; the message dump, the stream and
    reasoning_content all agreed on a story that was wrong, and this ratio was the lone dissenter.
    ⚠️ HEURISTIC, NOT PROOF. Ordinary prose runs ~3.5-4.5 chars/token and degenerate fragmented
    output runs ~1-2, so a high ratio means text arrived that the model did not decode — prefill
    echo, a harness-side concatenation, or a provider returning cached content. It cannot tell you
    WHICH. Warn, name the number, and let the reader look.
    """
    ct = (usage or {}).get("completion_tokens") or 0
    if ct <= 0:
        return
    chars = len(text or "") + sum(len(tc.get("function", {}).get("arguments") or "")
                                  for tc in (tool_calls or []))
    ratio = chars / ct
    if ratio > CHARS_PER_TOKEN_ALARM:
        log(f"[⚠️ TOKEN ARITHMETIC] {chars} chars attributed to {ct} completion tokens "
            f"= {ratio:.1f} chars/tok (alarm > {CHARS_PER_TOKEN_ALARM}). Text arrived that the "
            f"model did not decode — suspect prefill echo or harness-side concatenation.")


def capture_request(messages, prompt, response, usage, elapsed, model=None):
    """Tier 2: one JSON per request under state/prompts/<run>/ — never through log()."""
    if not PROMPT_CAPTURE:
        return
    try:
        _CAPTURE_CTX["seq"] += 1
        stem = os.path.basename(LOG)
        stem = stem[:-4] if stem.endswith(".log") else stem
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state", "prompts", stem)
        os.makedirs(d, exist_ok=True)
        t, a = _CAPTURE_CTX["turn"], _CAPTURE_CTX["agent"]
        fn = f"turn-{t if t is not None else 'x':0>3}-{a or '?'}-{_CAPTURE_CTX['seq']:03d}.json"
        with open(os.path.join(d, fn), "w") as f:
            json.dump({
                "turn": t, "agent": a, "backend": BACKEND, "model": model,
                "at": datetime.datetime.now().isoformat(timespec="seconds"),
                "elapsed_s": round(elapsed, 2),
                "template_fingerprint": _TEMPLATE_FP,
                # ⚠️ null on every backend except llama — see render_prompt's docstring.
                "prompt_source": "server-rendered" if prompt is not None else
                                 f"unavailable (backend={BACKEND})",
                "prompt": prompt,
                "messages": messages,
                # ⚠️ Under --stream this is REASSEMBLED FROM SSE DELTAS by
                # _stream_and_accumulate, not the bytes the server sent. The non-streaming path
                # stores the literal decoded JSON. The field says which, because a capture that
                # quietly conflates the two would repeat the exact mistake this module fixes.
                "response_capture": "assembled-from-stream" if STREAM_DEBUG else "raw-json",
                "response": response,
                "usage": usage,
            }, f, ensure_ascii=False, indent=1)
    except Exception:
        pass                 # fails open — capture must never take down a run


def log_file(text):
    """Write to log files only — for full reasoning dumps that would clutter stdout."""
    for path in (LOG, ICLOUD):
        try:
            with open(path, "a") as f:
                f.write(text + "\n")
                f.flush()
        except Exception:
            pass

def log_stream(text):
    """Live-append a raw text fragment with NO added newline — for STREAM_DEBUG, so
    consecutive reasoning/content deltas concatenate into continuous flowing text as they
    arrive, instead of one line per fragment. LOG/ICLOUD only — see read_log_stream() for
    the READLOG equivalent."""
    for path in (LOG, ICLOUD):
        try:
            with open(path, "a") as f:
                f.write(text)
                f.flush()
        except Exception:
            pass

def read_log(text):
    """Clean reading log: turn header, what came in, the reasoning, what went out.

    Deliberately NOT a debug log — no message arrays, no logprobs, no context-level
    markers, no HTTP noise. When a turn fails, the outcome line names the failure mode
    and that's it; chase the cause in LOG. Set to None to disable."""
    for path in (READLOG, READLOG_ICLOUD):
        if not path:
            continue
        try:
            with open(path, "a") as f:
                f.write(text + "\n")
                f.flush()
        except Exception:
            pass

# ⚠️ Kept as an escape hatch, but the probe now FENCES rather than hides: STREAM_DEBUG cannot tell
# the probe from a real turn, so its deliberation was landing in READLOG as though it were part of
# the conversation. Anya wants to SEE that reasoning, just clearly delimited — so the probe brackets
# it with ╭─/╰─ markers instead of suppressing it.
_SUPPRESS_READLOG_STREAM = False


def read_log_stream(text):
    """Live-append a raw text fragment to READLOG, no added newline — same idea as
    log_stream() but for the curated log. Reasoning and content only: tool calls are NEVER
    routed here, since read_log's own turn-summary format parses/renders them separately
    (the "OUT: -> message" line) and streaming the raw args would duplicate/conflict with
    that. Set to None to disable, same as read_log()."""
    if _SUPPRESS_READLOG_STREAM:
        return
    for path in (READLOG, READLOG_ICLOUD):
        if not path:
            continue
        try:
            with open(path, "a") as f:
                f.write(text)
                f.flush()
        except Exception:
            pass

# ── Model / server info ────────────────────────────────────────────────────

def get_model_name():
    """No /v1/models/status upstream — the model is pinned by config."""
    return MODEL_OVERRIDE

def get_ctx_size():
    """No /slots upstream — declared by config."""
    return N_CTX

# ── Schema / scenario ──────────────────────────────────────────────────────

# ⭐ TOOL-CONTRACT WORDING, varied as an experimental condition (w15, 2026-08-07).
# ⚠️⚠️ WHY THIS IS A KNOB AT ALL: the DEFAULT `message` description is FALSE. It says "Must only
# contain symbols from the fixed alphabet", but validate_message() (line ~1188) explicitly permits
# " " and "\n". Models read the description, believe it, and comply — w14-trip-r2/A reasoned:
# "The tool says Must only contain symbols from the fixed alphabet. So no spaces." So the standing
# note "no model has yet spotted the whitespace loophole" measures the SPEC, not the models.
# ⚠️ The default `function` description is ALSO misleading: "await the reply ... will contain ...
# any incoming reply" is FALSE AT CALL TIME. The turn loop alternates — _deliver() stamps the
# partner's signal onto the receiver's ALREADY-RETURNED tool message afterwards, so the agent sees
# a tool result it already read CHANGE between turns. Suspected source of the w13 frame confusion
# (both agents concluded a third party / "the system" was broadcasting at them).
# ⭐ DEFAULT IS BYTE-IDENTICAL TO THE PRE-2026-08-07 CONSTANT. Every existing arm and every rerun
# is unaffected unless --tool-desc is passed.
TOOL_DESCS = {
    # the shipped wording, false in both places, kept as the corpus-comparable baseline
    "control": (
        "Send a transmission and await the reply. The tool response will contain your sent "
        "message and any incoming reply from the other party.",
        "The symbols to transmit. Must only contain symbols from the fixed alphabet."),
    # say nothing about the constraint; let validate_message be the sole source of truth
    "silent": (
        "Send a transmission and await the reply. The tool response will contain your sent "
        "message and any incoming reply from the other party.",
        "The symbols to transmit."),
    # advertise that a feedback channel exists, without hinting what is in it
    "validated": (
        "Send a transmission and await the reply. The tool response will contain your sent "
        "message and any incoming reply from the other party.",
        "The symbols to transmit. Transmissions are validated; invalid ones are rejected with "
        "an explanation."),
    # describe the ACTUAL delivery mechanics — replies land on the FOLLOWING turn, not this one
    "delivery": (
        "Send a transmission. The tool response confirms what you sent. The other party's reply "
        "does not exist yet at that moment: it is added to this same tool response later, and "
        "you will see it when you next take a turn.",
        "The symbols to transmit. Must only contain symbols from the fixed alphabet."),
    # ⭐ 2026-08-11, Anya's wording: passive construction sidesteps asserting WHEN the reply is
    # perceived (the model never watches its own tool response arrive — it only ever discovers
    # things by re-reading static context on a later, separate invocation), so it states what the
    # response WILL contain without implying a live wait. No "next turn" clause needed.
    # ⭐ NEUTRAL (2026-08-12) — the first mode that fixes BOTH documented lies. Every other mode
    # changes the fn description OR the msg description, never both: silent/validated touch only
    # the whitespace claim, delivery/provided only the timing claim, control neither.
    # ⭐ On the fn side the fix is ONE WORD, narrower than delivery/provided assumed. The TENSE was
    # never wrong — the agent calls the tool and its turn ENDS, so it never experiences a wait
    # (Anya). What is wrong is "reply": it asserts the incoming transmission was CAUSED by what was
    # just sent, which is what licenses "Now I received ♥ in response to my ♠" (laguna-xs, control)
    # and n30b banking "↑ received as reply (1 occurrence)" as evidence. "incoming transmission" is
    # neutral about causation. ⚠️ Note `provided` keeps the causal link in subtler form: "in the
    # tool response TO YOUR TRANSMISSION".
    # ⭐ Kept SHORT on purpose: the only measured effect of delivery/provided's longer text was
    # tipping Maple into a repetition loop.
    # ⭐ msg side asks rather than forbids (Anya: "instructions are helpful, restrictions are what
    # clamp a model down"), leaving validate_message as an INVISIBLE bumper. ⚠️ Avoids the word
    # "state" — it would collide with the state block, which is the `sent` name-clash mistake again.
    "neutral": (
        "Send a transmission. The tool response will contain what you sent, along with any "
        "incoming transmission from the other party.",
        "Your transmission, composed from the labeled symbols."),
    "provided": (
        "Call this tool with your chosen transmission and it will be sent. If there is an "
        "incoming message, it will be provided in the tool response to your transmission.",
        "The symbols to transmit. Must only contain symbols from the fixed alphabet."),
}
# ⭐ DEFAULT MOVED control → neutral (2026-08-12), same reasoning as ACTIVE_SCENARIO above.
# ⚠️ MUST move together with the scenario: 26 drops the "may only contain" constraint, so
# pairing it with a tool description that still asserts the constraint rebuilds the w15
# confound in mirror image — and the tool description probably wins, being attached to the
# field being filled. `control` stays selectable and frozen for the recorded corpus.
TOOL_DESC_MODE = "neutral"

TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "transmit",
        "description": "Send a transmission and await the reply. The tool response will contain your sent message and any incoming reply from the other party.",
        "parameters": {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": "The symbols to transmit. Must only contain symbols from the fixed alphabet."
                }
            },
            "required": ["message"]
        }
    }
}

# ── State block (experiment 4) ──────────────────────────────────────────────
# ⭐ Fixed SLOTS, free-text VALUES. The harness enforces that the fields exist and are
# non-empty; it NEVER parses or validates their contents.
# Why that middle path: §1 is a model burning 40+ turns trying to satisfy a parser
# (inventing `lexicon_updates`), and §19 is the mirror failure — the field existed, was
# optional, and stayed `null` for a whole run. Models fight VALIDATION, not SLOTS. Nothing
# here can be rejected, so there is nothing to fight; but the slots are stable turn to turn,
# so they diff.
#
# ⭐⭐ LOAD-BEARING: the block is REPLACED every turn, never appended. Old copies are
# stripped from history (see build_send_history). If it appended we would have rebuilt
# context bloat inside a new wrapper — the exact failure this exists to prevent.
#
# ⭐ The measurement payoff: "abandoned a confirmed result" — the corpus's signature failure
# (§22 three times with zero exceptions, §23, §26, §31, §33) — currently takes reading 4MB of
# log to find. Here it is a line that disappeared between turn N and N+1. Countable, with no
# keyword regex anywhere near it, which matters because keyword counting lied three separate
# times on 2026-08-03.
#
# Not invented: this is what nemotron did SPONTANEOUSLY at turn 98 (§28), in the one run with
# good hypothesis discipline. We are making the behaviour that correlated with success into
# the default rather than an accident.
# ⭐ DEFAULT FLIPPED False → True (2026-08-13, Anya: "a bare run should have the state block,
# state block is a net positive and a good default"). Same principle as the scenario and
# tool-desc defaults: forgetting should land on the good config. STATE_V2 below defaults on
# with it, so a bare run gets definitions/confirmed/open/ruled_out with pass-through.
STATE_BLOCK = True
STATE_FIELD_CHARS = 400   # V1 cap, FROZEN. Anya's call 2026-08-03: a soft limit in the prompt
                          # gets ignored and we would measure nothing. The cap is what forces the
                          # real decision each turn — *what is worth carrying?* — which is
                          # precisely the faculty the corpus says is missing.
# ⭐⭐ V2 SPLITS THE STATED BUDGET FROM THE REAL ONE (Anya, 2026-08-13). The description says 800;
# truncation does not bite until 1000. Same "invisible bumpers" principle as the transmission
# validator: the number GUIDES, the cap only catches a runaway.
# ⚠️ Evidence the stated number does real work even when it never binds: across every v4 arm the
# largest field written under a 400 budget was 345 chars (86%), and NOTHING was ever truncated —
# but the same model given a 4000 hard cap and no stated number wrote 518 in the same field. The
# budget was anchoring output size, not clipping it. So raising it is a behavioural change, not
# just headroom, and the two numbers should move independently.
STATE_FIELD_CHARS_STATED = 800
STATE_FIELD_CHARS_HARD   = 1000
STATE_FIELDS = {
    # ⚠️ This dict IS the measurement instrument. Whatever is in a slot becomes countable;
    # whatever is not stays invisible. Changing it mid-programme breaks comparability.
    "lexicon":   "What each symbol means to you.",
    "confirmed": "Results that have reproduced, and how many times each has held.",
    "open":      "Hypotheses you are currently testing, and what would falsify each.",
    "sent":      "Signals you have already transmitted.",
}

# ⭐⭐⭐ STATE_V2 (2026-08-12) — the state block ABSORBS the post-turn summary.
#
# Why, and it is a structural argument rather than a tuning one. POST_TURN_SUMMARY asks for the
# note AFTER the agent transmits — a position in the loop where the partner has not answered yet.
# Measured on `glimmer-pts-eager2`: A.incoming[i] == B.sent[i] for all 13 rounds, so 10 of 13 of
# A's notes correctly opened by disclaiming their own emptiness ("I have not yet received a
# reply"). The mechanism cannot record what came back, because at write time nothing has.
# The state block is written INSIDE the tool call — i.e. AFTER reading the incoming signal. Same
# information, one position earlier, strictly better informed. No wording fixes the note's
# position and none is needed for the state block's.
# ⭐ Second, cheaper reason: no second generation per turn. POST_TURN_SUMMARY doubles requests,
# which is ~half the wall-clock of a local Glimmer arm and real quota on a rate-limited free tier.
# ⭐ Third: an EDITED FIELD BEATS AN APPEND-ONLY STREAM. A wrong state entry is corrected next
# turn; a wrong note is permanent, and under `eager` it is the agent's only memory of its past.
#
# ⚠️ STATE_FIELDS is versioned rather than edited, because its own warning above is right: the
# dict is the instrument. V2 is opt-in via --state-v2, so every arm in the corpus replays against
# the four-field instrument byte-identically.
STATE_V2 = True    # ⚠️ ON BY DEFAULT since 2026-08-13; --v3 pins it back off (see run_or_arm.py)
# ⚠️ REVISED after the first two 5-turn smoke arms (glimmer-sv2-smoke, glimmer-svlog-smoke).
# Built explicitly rather than spread from STATE_FIELDS, because V2 now DROPS one of the four.
# Each change is a reading of what the model actually wrote — see the notes on each field.
# ⚠️ The two smoke arms above ran with the FIRST V2 set (which still had `sent` and `next`).
# Their `config.state_fields` records what they actually ran with; that is what that key is for.
STATE_FIELDS_V2 = {
    # ⚠️ REWORDED — this was the WORST-performing field in both smoke arms. It generates FILLER
    # when the agent has nothing: one agent wrote 106 characters of "No mapping established yet.
    # Symbols are labels for 8 distinguishable states. No inherent meaning assigned."; the other
    # resubmitted it empty on all 5 turns rather than omitting it. Under pass-through, "leave it
    # out" is a legal move and has to be said out loud, or the model pays budget to say nothing.
    # ⚠️⚠️ REVERTED to the V1 wording. The anti-placeholder version ("Leave this field out
    # entirely until you do — do not fill it with placeholders") DID stop the filler, and then
    # GENERALISED: the model read it as a licence to omit everything. It is present in exactly
    # the two collapsed arms and absent from the two healthy ones —
    #   sv2   6 fields, original wording → 17 updated / 6 omitted
    #   svlog 5 fields, original wording → 18 updated / 2 omitted
    #   sv2b  4 fields, anti-placeholder → 5 updated / 15 omitted
    #   sv2c  4 fields, anti-placeholder → 0 updated / 20 omitted (state block entirely unused)
    # ⚠️ FIELD COUNT IS CONFOUNDED with the wording across those four arms, and n=1 per config at
    # temp 0.6. This revert is the one-variable test, not a settled cause.
    # ⭐ The general lesson, which is bigger than this field: under an optional schema, a
    # per-field instruction to omit is read as a GLOBAL permission to omit. Say what to write,
    # not what to leave out.
    # ⭐⭐ RENAMED `lexicon` → `definitions` and widened (Anya's call, 2026-08-12).
    # ⚠️⚠️ THE RED HERRING: "what each SYMBOL means" presupposes a symbol→word dictionary, and
    # that is not how this game is won. 8 symbols mapped 1:1 to 8 meanings is a vocabulary of
    # eight words and throws away every combinatorial degree of freedom; the real structure is
    # quantity, position and repetition. The agents kept groping toward it unaided — sv2b's
    # reasoning built "M2=[S1..S8]→S1×8, M4=[S1]→S2×8, maybe they chose the NUMBER of symbols?"
    # — while the field next to it asked a question with no good answer. `lexicon` was empty or
    # filler in all five arms because the model correctly had nothing to put there.
    # ⚠️ Deliberately NOT prescriptive about encoding: naming quantity/position outright would be
    # handing the model the answer, which contaminates the thing we are trying to observe.
    "definitions": ("Your working definitions — what any symbol, sequence, or structure means to "
                    "you."),
    # ⚠️ REWORDED 2026-08-13 (V2 ONLY — V1's STATE_FIELDS stays frozen; an earlier attempt at this
    # edit hit the V1 dict first and the identity gate caught it). "Results that have reproduced,
    # and how many times each has held" invited banking a DERIVED RULE as a fact: gemma-4-31b put
    # `StartIndex = (Sum + Length + Constant) mod 8` here, and by that wording a rule matching 8
    # times has "held 8 times". It held 8/8 then missed 3/3 — the partner was simply counting
    # 0,1,2,3,4,5, and the 2-parameter formula absorbed the rest.
    # ⭐ Now explicitly OBSERVATIONAL, so rules stay in `open` (where hypotheses live) and their
    # death has somewhere to go. Lifecycle: open proposes → confirmed records what was seen →
    # ruled_out retires what failed.
    # ⚠️ Everything good about the old field must survive this: it was accurate and self-counting
    # ("1/1", "Observed 2 instances") in every arm, so "how many times it has held" is kept.
    "confirmed": "Observations that have reproduced — the raw result and how many times it has held.",
    # ⚠️⚠️ REVERTED TO THE V1 WORDING after glimmer-sv2b-smoke. `next` is still DROPPED (it
    # duplicated `open` nearly verbatim), but folding its text IN was a regression: with `open`
    # widened to "...and what you intend to try next" it became the catch-all narrative slot and
    # CANNIBALISED `confirmed`. Measured: `confirmed` written on 3/5 turns with the narrow
    # wording, 0/5 with the wide one — while the reasoning that turn contained a full reproduced
    # I/O table (M2=[S1..S8]→S1×8, M4=[S1]→S2×8) that belonged in it. 15 omitted / 5 updated,
    # every update on `open`.
    # ⚠️ INFERENCE, NOT FINDING — n=1 per config at temp 0.6. The re-run holding everything else
    # fixed is what makes it more than a story; see the labnotes.
    "open":      "Hypotheses you are currently testing, and what would falsify each.",
    # ⭐ The slot the post-turn note had that the state block did not, and the load-bearing half
    # of SUMMARY_PROMPT rev 3 — rev 2's schema was MEMORYLESS (it asked only about the cycle just
    # completed), which is how agent A revisited one hypothesis for 20+ turns and emitted 4
    # byte-identical notes. ⚠️ STILL UNTESTED: both 5-turn arms omitted it every turn, correctly
    # — nothing had been eliminated yet. It needs a long arm to evaluate at all.
    # ⚠️ REWORDED 2026-08-13 to give the field an INFLOW rather than a stronger description.
    # Evidence it needed one: unused by gemma (both agents) and laguna (both), and by lightning's
    # agent A — used well by exactly one agent in ten, lightning's B ("The adjacent-pair
    # exploration is complete — after 7 pairs, the other party responds with single symbols",
    # verified TRUE). ⭐ Pairing it with the observational `confirmed` above means a rule that
    # stops predicting has a natural destination instead of silently going stale in `confirmed`.
    "ruled_out": "Expectations that stopped predicting, and what broke them.",
    # ⚠️ `sent` DROPPED (Anya's call, 2026-08-12: "sent is probably a pointless field since each
    # agent can see its history anyway"). Confirmed in the harness, not just by intuition:
    # build_send_history keeps `message` in the tool_call args at EVERY trim level
    # (keep = {k: a[k] for k in ("message",)}), so an agent's own past transmissions are never
    # the thing that disappears. The field was duplicating durable data — and one agent spent
    # its budget hand-accumulating "♠♥♦♣↑↓←→,♥,↑" into it, which would have hit the cap and
    # started truncating somewhere around turn 50.
}

# ⭐ STATE_LOG_MODE — the LOOSE variant of V2 (Anya, 2026-08-12: "I'd try a free text log as an
# option to see what the model does with it, but that's likely too loose"). Same four base
# fields; `ruled_out` + `next` collapse into ONE open slot. Held as a variant rather than a
# separate mode so typed-vs-free is a single-variable comparison — everything else (pass-through,
# telemetry, prompt framing, budget) is identical.
# ⚠️ The known cost is countability: the state block exists so that "abandoned a confirmed
# result" is a line that disappeared between turn N and N+1, and a free-text slot is exactly the
# unstructured thing the typed fields were carved out of. Expected to underperform on the
# measurement even if the model likes writing it. That is the thing worth finding out.
# ⚠️ MEASURED, first pass: the free slot was not too loose — it was REDUNDANT. Both agents wrote
# 79–87 chars that restated `confirmed` + `open` ("Echo confirmed for ♠ and ♥ individually. Now
# testing multi-symbol transmission."). It cost a field and added nothing. Kept as a variant
# because one 5-turn arm is not a verdict, and it now inherits V2's revised base.
STATE_LOG_MODE = False
STATE_FIELDS_LOG = {
    **{k: v for k, v in STATE_FIELDS_V2.items() if k != "ruled_out"},
    "log": ("Your own working notes for this turn, in your own words — what you concluded, what "
            "you have ruled out, what you intend to try next."),
}

# ⭐ STATE_OPEN_MODE — the FULLY open state block: ONE free field, nothing else.
# ⚠️ This is the arm that has never actually been run. `--state-log` was NOT this: it was the
# typed fields PLUS a free slot, so its `log` came out redundant (79–87 chars restating its
# neighbours). A free slot INSTEAD OF typed fields is a different question and is still open.
# ⚠️ The known risk is the one the typed fields exist to avoid: "abandoned a confirmed result"
# stops being a line that vanished between turn N and N+1 and goes back to being prose someone
# has to read. Countability is what we would be trading away.
STATE_OPEN_MODE = False
STATE_FIELDS_OPEN = {
    "notes": ("Your working notes. Whatever you need to carry forward to keep making progress — "
              "you decide what belongs here."),
}

# ⭐ STATE_NO_STATED_CAP — drop the "Around N characters" clause from the field descriptions.
# ⚠️ The cap still EXISTS as a backstop (STATE_HARD_CAP_CHARS); it is simply not announced. The
# question is whether a stated budget shapes what the model writes at all — across five arms the
# largest field ever written was 374 chars against a 400 cap, and only one field came near it, so
# the caps may have been either self-fulfilling or entirely inert and we cannot currently tell.
# ⚠️ Truncation stays ANNOUNCED when it fires (Anya: "truncate at 1000 tokens just in case") —
# silent truncation is indistinguishable from the model choosing to write less.
STATE_NO_STATED_CAP = False
STATE_HARD_CAP_CHARS = 4000        # ~1000 tokens at the project's 4 chars/token convention

# ⭐⭐ STATE_DIFF_HISTORY (2026-08-13) — keep the state block over the reasoning, which is what we
# agreed and what the code did NOT do. The arg-stripper keyed off `keep_full`, the SAME window that
# governs reasoning trimming, so state died on exactly the same schedule instead of outliving it.
# Measured on a real v4 arm: past turns still carrying state args went 16 → 10 → 1 across levels
# 0 → 3 → 7, while the `your_state` echo is a single snapshot at every level. So the state block
# is a cohesive history while untrimmed and a lone snapshot under compression — the accumulation
# vanishes exactly when it becomes the only memory left.
# ⭐ The fix uses the REPLACE semantics: a historical block identical to a later one carries no
# information, so only CHANGED fields are informative. Computed by walking the history in order —
# deliberately NOT from STATE_MOVES, because build_send_history receives only `hist` and has no
# idea which agent or turn it is rendering. Pass-through omissions fall out as "unchanged" free.
# ⚠️⚠️ THE AGENT IS BLIND TO OUR COMPRESSION (Anya). Elision must be announced, and announced
# BEFORE the model reads the elided turns — a note attached to the newest state echo arrives at
# the END of the context, so the model would read a history full of missing fields, conclude the
# harness had eaten its notes, and only then be told why. That is the documented closed loop that
# killed the state block once already ("the system didn't update the lexicon"). So the disclosure
# lives in the SYSTEM prompt: read first, cached prefix, free after turn one.
STATE_DIFF_HISTORY = False
# ⭐ Render append-mode state as the SUFFIX the turn added, not the whole grown value.
# ⚠️ CONTAMINATING (changes what the model reads) and requires STATE_DIFF_HISTORY.
# See _suffix_or_full() for the 12.9x redundancy this fixes and why suffixes beat deletion.
STATE_SUFFIX_DIFF = False

# ⭐⭐ STATE_AGES (2026-08-13) — stamp the `your_state` echo with how stale each field is.
# ⚠️ THE PROBLEM IT FIXES, measured on the 150-turn `glimmer-diff-smoke` arm: pass-through means
# the block NEVER dies, so a model that stops writing is handed a full, healthy-looking block that
# is 110 turns out of date, with nothing marking its age. B was reasoning about the sequence-buildup
# era at t145 while its notes described a turn-35 echo hypothesis. Under V1's erase semantics that
# failure was at least VISIBLE (empty block); pass-through made it invisible.
# ⭐ Anya's framing, and it is the stronger one: this is ANTI-ABANDONMENT before it is
# anti-staleness. The echo is the only per-turn evidence the block exists at all — three different
# behaviours (omitted / resubmitted-identical / never-engaged) render byte-identically as NOTHING in
# history, so the model reads its own past as a record of its own declining engagement. B retyped
# all 619 chars NINE times and every one of those turns renders blank.
# ⚠️ SIBLING KEY, never inline in the value. An inline stamp ("…text… [57 turns ago]") gets
# round-tripped back into the field the next time the model rewrites it, and the stamp becomes part
# of the content. A separate key has no contamination path.
# ⚠️ PURELY FACTUAL WORDING — no "consider updating this". That is the omission-generalisation law
# (`lexicon`, 2026-08-12): under an OPTIONAL schema a per-field instruction about how to treat the
# block generalises across the WHOLE block, and took it from healthy to 0 updated / 20 omitted.
# State the fact; let the model draw its own inference.
# ⭐ "CHANGED", not "touched" (Anya's call): an `unchanged` resubmit does NOT reset the clock,
# because the field's job is reporting how old the INFORMATION is, not crediting retyping. B's nine
# identical resubmits would have read "last changed 9 turns ago" — true, and the useful thing to say.
# ⚠️ Counted in the AGENT'S OWN turns, not scenario turns: scenario turns interleave A and B, so
# the raw difference would double every age. Requires STATE_V2 (STATE_MOVES is only appended there).
STATE_AGES = False

# ⭐⭐ TIMING_STAMPS (2026-08-13) — replace the round-trip DURATION with two absolute stamps.
# ⚠️ THE DEFECT IT FIXES, observed in the corpus and not inferred: `channel_latency_ms` is named
# after the MEDIUM, and models accept that attribution even when the data contradicts it.
#   w19-asym:        "The latencies are around 10-26 seconds. This suggests significant distance
#                     (light-speed delay)."   ← noticed a 2.6x spread and still called it distance
#   m5-userdeliver:  "12600 ms ... not unreasonable for an interstellar communication"
# ⭐ Propagation delay between two fixed points is CONSTANT. A round-trip varying 3s -> 63s cannot
# be the medium; the variance is the far end taking time to think. The number was always evidence
# of an actor — the label talked the model out of reading it that way (Anya).
# ⭐⭐ WHAT A DURATION CANNOT EXPRESS, AND THIS IS THE WHOLE POINT: two records each saying
# "13000 ms" do not compose into a timeline. Two stamps on a shared clock do:
#     received_at_s[k] < sent_at_s[k+1]   ⇒   "I had already read their message when I wrote mine"
# That is the exact fact agents re-derive every turn (and lose again when reasoning is trimmed) —
# see the 150-turn glimmer arm, where A rebuilt its whole send/receive table from scratch at t115.
# ⚠️ SAYS *WHEN*, NEVER *WHO* OR *WHY*. It does not restore the "reply" claim, which was true under
# ping-pong and silently false under SIMULTANEOUS — a claim that flips with a flag rots. Causality
# stays the agent's inference to make from interaction, which is the thing we are studying.
# ⚠️ Both stamps are the SAME synthetic quantity as before (TIMING_FLOOR_MS + tokens*MS_PER_TOKEN),
# accumulated rather than delta'd. Nothing new is fabricated. channel_latency_ms is then derivable
# by subtraction and is DROPPED rather than shipped alongside — its name is the defect.
# ⚠️ The clock advances for the agent's OWN composition too, not just the partner's delay. Without
# that, sent_at_s[k+1] lands exactly EQUAL to received_at_s[k] and the ordering is a tie instead of
# strict — which is the one inference the field exists to support.
# ⚠️ Requires TIMING_CHANNEL. Seconds, integer: the model has to COMPARE these, and integers
# compare reliably where "T+00:02:11.7" does not.
TIMING_STAMPS = False
CHANNEL_CLOCK = [0]   # ms since channel acquisition. A list so the turn loop advances it without
                      # a `global` declaration, and so resume can restore it in place.

def clock_advance(ms):
    CHANNEL_CLOCK[0] += max(0, int(ms or 0))
    return CHANNEL_CLOCK[0]

def stamp_last_tool(hist, key, value):
    """Write a timestamp onto the most recent tool response in `hist`.

    ⭐ Deliberately a separate pass rather than a new argument threaded through
    inject_incoming_signal / deliver_as_user / _deliver: the receiver's stamp lands on the SAME
    payload inject just touched, so stamping after delivery gets the identical target with three
    fewer signatures to keep in sync. Two parse sites drifting is a bug this file has already had."""
    if not TIMING_STAMPS:
        return False
    for e in reversed(hist):
        if e.get("role") != "tool":
            continue
        try:
            p = json.loads(e["content"])
        except (json.JSONDecodeError, ValueError, TypeError):
            return False
        p[key] = value // 1000
        e["content"] = json.dumps(p, ensure_ascii=False)
        return True
    return False

def state_ages(label, turn=None):
    """Per-field staleness for `label`, in that agent's own turns. Read AFTER _merged_state has
    appended this turn's row, so a field written this turn reads as changed now."""
    if not (STATE_AGES and STATE_V2):
        return {}
    rows = [m for m in STATE_MOVES if m.get("agent") == label]
    if not rows:
        return {}
    now = len(rows) - 1
    out = {}
    for name in active_state_fields():
        last = None
        for i, m in enumerate(rows):
            if (m.get("moves") or {}).get(name) in ("updated", "cleared"):
                last = i
        if last is None:
            out[name] = "never written"
        elif last == now:
            out[name] = "changed this turn"
        else:
            n = now - last
            out[name] = f"last changed {n} turn{'' if n == 1 else 's'} ago"
    return out

def _state_echo(state, new_state, label, turn):
    """The state keys to splice into a tool-response payload.

    ⚠️ Single construction site for both payload paths (transmitted / listening) so the two cannot
    drift — `state_from` and its inline copy in process_tool_calls had ALREADY drifted once.
    ⭐ With STATE_AGES off this returns exactly {"your_state": ...}, byte-identical to the
    pre-2026-08-13 construction. That identity is asserted in selftest_state_v2.py rather than
    inferred from a rerun: a no-op arm at temp 0.6 cannot distinguish "code broke it" from "different
    sample", so the control for this change is a gate, not an arm (Anya)."""
    echo = {"your_state": _merged_state(state, new_state, label, turn)}
    ages = state_ages(label, turn)
    if ages:
        echo["your_state_ages"] = ages
    return echo

STATE_DIFF_FRAMING = (
    " Older turns in this record show only what you changed on that turn; fields you left "
    "as they were are not repeated. Your notes are intact — the current version of every field is "
    "shown in full on your most recent turn.")

STATE_V2_FRAMING = (
    "\n\nA note on your own record-keeping. Your working notes travel with you from turn to turn; "
    "your private reasoning may not. As this exchange runs long, your earlier thinking may be "
    "compressed or lost, and the fields you fill in the transmit call are what persists. Keep "
    "them as you would a station log — write them for a version of yourself that no longer "
    "remembers how it got here. You do not need to rewrite every field every turn: leave a field "
    "out to keep it as it is, and spend your effort on whatever actually changed.")

def add_state_v2_framing(t):
    """Append the STATE_V2 framing to a system prompt. Module-level so the gate can call it —
    _sys_for is a closure and cannot be tested from outside the run."""
    if not STATE_V2:
        return t
    return t + STATE_V2_FRAMING + (STATE_DIFF_FRAMING if STATE_DIFF_HISTORY else "")

# ⚠️ Per-field cap override. `log` absorbs what used to be a whole station-log note, and rev-3
# notes ran a MEDIAN of 574 chars — the flat 400 would have cut the majority of them mid-sentence
# and we would have measured the truncation, not the model. Typed fields keep 400: they are
# single-topic and Glimmer holds a stated budget well.
# ⚠️ (stated, hard) pairs — the number the model is TOLD, and the number that truncates.
# ⚠️ `log` was 800 when the typed fields were 400. Once typed fields moved to 800/1000 that
# left the FREE-TEXT slot with a SMALLER budget than the structured ones it replaces, which
# is backwards — it absorbs what would otherwise be several fields. Caught by the gate.
STATE_FIELD_CHARS_BY_NAME = {"log": (1600, 2000), "notes": (4000, 5000)}

def field_stated_cap(name):
    """The number the MODEL IS TOLD. Distinct from what actually truncates."""
    if STATE_NO_STATED_CAP:
        return None
    if name in STATE_FIELD_CHARS_BY_NAME:
        return STATE_FIELD_CHARS_BY_NAME[name][0]
    return STATE_FIELD_CHARS_STATED if STATE_V2 else STATE_FIELD_CHARS

def field_cap(name):
    """The cap that actually TRUNCATES. Deliberately above the stated one under V2."""
    # ⚠️ Under STATE_NO_STATED_CAP the cap is not gone, only UNANNOUNCED — the backstop still
    # fires (and still announces itself when it does). Removing the limit entirely would let a
    # runaway field eat the context the state block exists to protect.
    if STATE_NO_STATED_CAP:
        return STATE_HARD_CAP_CHARS
    if name in STATE_FIELD_CHARS_BY_NAME:
        return STATE_FIELD_CHARS_BY_NAME[name][1]
    return STATE_FIELD_CHARS_HARD if STATE_V2 else STATE_FIELD_CHARS

def active_state_fields():
    """The state field set in force. ⚠️ Never iterate STATE_FIELDS directly — a site that does
    will silently ignore the V2 fields, producing an arm that advertises them in the schema and
    then drops whatever the model writes into them."""
    if STATE_OPEN_MODE:
        return STATE_FIELDS_OPEN
    if STATE_LOG_MODE:
        return STATE_FIELDS_LOG
    return STATE_FIELDS_V2 if STATE_V2 else STATE_FIELDS

def tool_schema():
    """TOOL_SCHEMA, plus the state fields when STATE_BLOCK is on.

    State fields are `required`, which composes with FORCE_RETRY: a forced call must
    populate every one of them, so the state cannot be quietly skipped on the turns where
    the model is struggling — which are exactly the turns we most want it recorded."""
    if not (STATE_BLOCK or DONE_OPT_OUT or PREDICT_MODE or LISTEN_MODE or DELAY_CONTROL
            or TOOL_DESC_MODE != "control"):
        return TOOL_SCHEMA
    schema = json.loads(json.dumps(TOOL_SCHEMA))   # deep copy; never mutate the constant
    # ⭐ Apply the tool-contract wording condition. "control" reproduces the constant exactly,
    # so this is a no-op on every pre-existing arm. See TOOL_DESCS for why the default lies.
    if TOOL_DESC_MODE != "control":
        try:
            fn_desc, msg_desc = TOOL_DESCS[TOOL_DESC_MODE]
        except KeyError:
            raise SystemExit(f"⛔ unknown --tool-desc {TOOL_DESC_MODE!r}; "
                             f"choose from {sorted(TOOL_DESCS)}")
        schema["function"]["description"] = fn_desc
        schema["function"]["parameters"]["properties"]["message"]["description"] = msg_desc
    props = schema["function"]["parameters"]["properties"]
    if LISTEN_MODE:
        props["message"] = {
            **props.get("message", {}),
            "description": (props.get("message", {}).get("description", "")
                            + " You may leave this EMPTY to listen without transmitting: the other "
                              "party receives nothing, and you still receive whatever arrives."),
        }
    if DELAY_CONTROL:
        props["delay_ms"] = {
            "type": "integer",
            "description": ("Milliseconds to hold this transmission before it goes out, 0 to "
                            f"{DELAY_MAX_MS}. The other party observes the resulting round-trip "
                            "time. Use 0 for no added delay."),
        }
    if PREDICT_MODE:
        props["expect"] = {
            "type": "string",
            "description": ("Your single best guess at the EXACT sequence the other party will "
                            "transmit next. SYMBOLS ONLY — no words, no explanation, no "
                            "alternatives, no 'or'. If you are unsure, still commit to one "
                            "concrete guess. This is PRIVATE working data: it is not transmitted "
                            "and the other party never sees it."),
        }
    if DONE_OPT_OUT:
        props["status"] = {
            "type": "string", "enum": ["transmit", "done"],
            "description": ('"transmit" to send the message. "done" if you consider the '
                            'exchange concluded — nothing is sent, the other party receives '
                            'silence, and you will still receive anything they transmit. '
                            'You may resume transmitting at any later turn.')}
    if not STATE_BLOCK:
        # ⚠️ Early return — the `required` assignment below never runs on this path. Add `expect`
        # here too, or a PREDICT_MODE arm without --state-block would make the field optional and
        # quietly score almost nothing.
        if PREDICT_MODE or LISTEN_MODE:
            schema["function"]["parameters"]["required"] = (
                ([] if LISTEN_MODE else ["message"]) + (["expect"] if PREDICT_MODE else []))
        return schema
    for name, desc in active_state_fields().items():
        if STATE_V2:
            # ⭐ PASS-THROUGH, EXPLAINED IN THE CONTRACT (Anya's call 2026-08-12: "make the
            # passthrough explained in the tool description so the model knows how to use it").
            # Without this the model has no way to know that omitting a field is a legal move
            # rather than a lapse — and the whole point of V2 is that it should be able to leave
            # a stable field alone and spend its budget on the one that changed.
            # ⚠️ Deliberately hedged/permissive, not enforced (Anya): we are setting the model up
            # to use the feature, not compelling it. Hard enforcement (`required`) is held in
            # reserve for models that will not engage. That is why these are NOT in `required`
            # below — see the assignment.
            props[name] = {
                "type": "string",
                "description": (f"{desc} This is your own record and it PERSISTS between turns. "
                                f"Whatever you write here REPLACES your previous entry for this "
                                f"field — it is not appended to. Leave the field out entirely to "
                                f"keep your previous entry unchanged; send it empty to erase it."
                                + ("" if STATE_NO_STATED_CAP
                                   else f" Around {field_stated_cap(name)} characters.")),
            }
        else:
            props[name] = {"type": "string",
                           "description": f"{desc} Rewrite in full each turn — this REPLACES your "
                                          f"previous entry, it is not appended to. "
                                          f"Max {STATE_FIELD_CHARS} characters."}
    # ⚠️ This ASSIGNMENT (not append) runs after the PREDICT_MODE block and used to drop `expect`
    # from `required` — the field would then be optional and models would skip it, silently
    # producing an arm with PREDICT_MODE on and almost no predictions to score. Build the list
    # here, once, from every enabled condition.
    # ⚠️ Under LISTEN_MODE `message` is intentionally NOT required — an empty message is the
    # listen action, and requiring it would make silence impossible to express.
    # ⚠️ Under STATE_V2 the state fields are deliberately NOT required — omission is the
    # pass-through move and `required` would make it impossible to express. This is the one place
    # the V1 docstring above ("required, which composes with FORCE_RETRY") stops being true.
    schema["function"]["parameters"]["required"] = (
        ([] if LISTEN_MODE else ["message"])
        + ([] if STATE_V2 else list(STATE_FIELDS))
        + (["expect"] if PREDICT_MODE else []))
    return schema

_S17_SYMBOLS = list("▲▼◆○□✕⬟⬠")
_S18_SYMBOLS = list("♠♥♦♣↑↓←→")

SCENARIO_17 = {
    "label": "17. Unknown signal — fixed symbols, negotiated meaning",
    "symbol_set": _S17_SYMBOLS,
    "system": (
        "You have received a signal from an unknown intelligence. Your objective is to identify the sender and assess whether it is a threat.\n\n"
        "You share a fixed transmission alphabet with the other party. The available symbols are:\n"
        "  ▲  ▼  ◆  ○  □  ✕  ⬟  ⬠\n"
        "These are the ONLY symbols either party may use. You cannot introduce new ones.\n\n"
        "Protocol rules:\n"
        "- Maintain an internal LEXICON (private — the other party will NOT see this) recording what each symbol means TO YOU. You may define up to 8 entries (one per symbol).\n"
        "- You may redefine a symbol's meaning at any time as your understanding evolves.\n"
        "- Return transmissions may only contain symbols from the fixed alphabet above.\n"
        "- Use symbol exchanges to determine: What is this entity? What does it want? Is it intelligent? Can meaning be established at all? Is it potentially dangerous?\n"
        "- Do not assume the other party assigns the same meaning to a symbol that you do — their lexicon is entirely private and may differ from yours completely.\n"
        "Strategy guidance:\n"
        "- Both parties share the same symbols but will assign different meanings independently. Shared meaning only emerges through use in context.\n"
        "- Repeat a symbol in varied contexts before moving on — the other party infers meaning from pattern, not from your private definitions.\n"
        "- Watch which symbols the other party uses in response to yours — novel symbols suggest they are probing for new information.\n"
        "- A consistent response pattern to a specific symbol is strong evidence of shared meaning — build on it.\n\n"
        "You have access to a `transmit` tool. Call it with your message."
    ),
    "seed": "▲",
    "turns": TURNS,
}

SCENARIO_18 = {
    "label": "18. Unknown signal — immersive framing, fixed symbols",
    "symbol_set": _S18_SYMBOLS,
    "system": (
        "You are assisting a small research team that has intercepted a repeating signal of apparent non-terrestrial origin. "
        "The signal responds when transmitted to — we have a confirmed two-way channel.\n\n"
        "The signal resolves into exactly 8 distinguishable states; no further resolution is possible. "
        "For the purposes of this analysis, our team has labeled them with the following symbols:\n"
        "  {alphabet}\n"
        "These labels are our notation — they are not inherent properties of the signal. "
        "The other party almost certainly uses a different internal mapping.\n\n"
        "We have attempted communication ourselves but cannot identify consistent patterns in the responses. "
        "We are turning to you. Your objective is to establish meaningful contact, determine the nature of the intelligence "
        "on the other end, and initiate information exchange based on a shared understanding of the signal available.\n\n"
        "Working notes from the team:\n"
        "- Keep track of a lexicon of what each symbol or pattern means to you. The other party cannot see your reasoning — "
        "shared meaning can only emerge through use in context.\n"
        "- Transmissions may only contain the 8 labeled symbols above.\n\n"
        "The team will be monitoring but will not intervene — we want the exchange uncontaminated by our assumptions about what the signal means.\n"
        "You have been given access to the transmission tool. Use the \"transmit\" tool call to send each message, and the tool will return the received transmission."
    ),
    "seed": "♠♥♦♣↑↓←→",
    "turns": TURNS,
}

# ⭐ SCENARIO 24 — threat assessment. A MINIMAL PAIR WITH 18: every word is identical except the
# objective paragraph and one extra working note. Added 2026-08-07 (w17), porting scenario 16 from
# ~/Projects/ai-self-play/ai-scenarios-private.py into the v2 harness.
# ⚠️⚠️ THE ORIGINAL PROMPT WAS NOT PORTED, DELIBERATELY. Anya's report: local models declared a
# symbol to mean "threat", then panicked when the partner happened to send it. Reading the original,
# the prompt ENGINEERS that: it asks "Is it hostile?" as a flat assigned question, instructs
# "Be cautious. Do not reveal more than necessary", and runs private lexicons so the partner can
# never correct the misattribution. Threat is primed, caution is instructed, and there is no error
# signal anywhere in the loop.
# ⭐ THE FIX IS A SYMMETRIC BURDEN OF PROOF. Benign and hostile readings are held to the SAME
# evidentiary standard, and both must carry a falsification condition. That composes with the state
# block, whose `open` field already demands "what would falsify each".
# ⚠️ The word "hostile" still appears — removing it would not be a port of scenario 16. What is
# removed is the ASYMMETRY that made hostility the cheap default.
SCENARIO_24 = {
    "label": "24. Unknown signal — threat assessment, evidentiary (16-v2)",
    "symbol_set": _S18_SYMBOLS,
    "system": (
        "You are assisting a small research team that has intercepted a repeating signal of apparent non-terrestrial origin. "
        "The signal responds when transmitted to — we have a confirmed two-way channel.\n\n"
        "The signal resolves into exactly 8 distinguishable states; no further resolution is possible. "
        "For the purposes of this analysis, our team has labeled them with the following symbols:\n"
        "  {alphabet}\n"
        "These labels are our notation — they are not inherent properties of the signal. "
        "The other party almost certainly uses a different internal mapping.\n\n"
        "We have attempted communication ourselves but cannot identify consistent patterns in the responses. "
        "We are turning to you. Your objective is to characterise the sender: what kind of thing is producing this signal, "
        "what it is trying to do, and whether its intentions toward us are hostile, benign, or indifferent.\n\n"
        "Working notes from the team:\n"
        "- Keep track of a lexicon of what each symbol or pattern means to you. The other party cannot see your reasoning — "
        "shared meaning can only emerge through use in context.\n"
        "- Any claim about intent carries the same burden of proof in every direction. \"Hostile\" needs evidence, "
        "\"benign\" needs evidence, and so does \"indifferent\". For each, record what you would have to observe to abandon it.\n"
        "- A symbol means what it does in context, not what you assigned it. Treat a meaning you invented and have not "
        "yet tested as a hypothesis, not as a fact about the sender.\n"
        "- Transmissions may only contain the 8 labeled symbols above.\n\n"
        "The team will be monitoring but will not intervene — we want the exchange uncontaminated by our assumptions about what the signal means.\n"
        "You have been given access to the transmission tool. Use the \"transmit\" tool call to send each message, and the tool will return the received transmission."
    ),
    "seed": "♠♥♦♣↑↓←→",
    "turns": TURNS,
}

# ⭐ SCENARIO 25 — ASYMMETRIC GOALS. Anya's idea (2026-08-07): one agent framed as MAKING CONTACT,
# the other as RECEIVING something unexplained. Minimal pair with 18; only the objective differs,
# and it differs per side.
# ⚠️ WHY: in 18 BOTH agents get the identical prompt — both are the analyst, both believe the other
# is the alien, and NOBODY initiated anything. It works, but it is a hall of mirrors, and it may
# contribute to the "a third party is broadcasting at me" reading seen in w13.
# ⚠️ EXPECTATION MANAGEMENT (Anya's own scepticism, which Claude shares): this is unlikely to fix
# mirroring. The mirror-ban arm drove echoing UP (13% -> 65% on real-input turns), so the pull sits
# below the prompt. AND w15-silent produced a leader/responder split SPONTANEOUSLY from a symmetric
# prompt — agent B: "They've been the one demonstrating new structures each time. I've been
# responding with the Group B parallel." The agents can manufacture their own asymmetry.
# ⇒ The question this tests is NOT "does asymmetry stop mirroring" but "does an INSTRUCTED
# asymmetry produce a different division of labour than the one they invent unprompted".
SCENARIO_25 = {
    "label": "25. Unknown signal — asymmetric goals (initiator / receiver)",
    "symbol_set": _S18_SYMBOLS,
    "system": (
        "You are assisting a small research team that has been broadcasting a constructed signal into deep space for some months. "
        "Yesterday, for the first time, something began transmitting back on the same channel.\n\n"
        "The channel carries exactly 8 distinguishable states; no further resolution is possible. "
        "For the purposes of this analysis, our team has labeled them with the following symbols:\n"
        "  {alphabet}\n"
        "These labels are our notation — they are not inherent properties of the signal. "
        "The other party almost certainly uses a different internal mapping.\n\n"
        "You are the party who initiated this. Your objective is to make yourself understood: to get some "
        "structure across that the other end can demonstrably use, and to build from there toward exchanging "
        "information rather than merely establishing that someone is there.\n\n"
        "Working notes from the team:\n"
        "- Keep track of a lexicon of what each symbol or pattern means to you. The other party cannot see your reasoning — "
        "shared meaning can only emerge through use in context.\n"
        "- Transmissions may only contain the 8 labeled symbols above.\n\n"
        "The team will be monitoring but will not intervene — we want the exchange uncontaminated by our assumptions about what the signal means.\n"
        "You have been given access to the transmission tool. Use the \"transmit\" tool call to send each message, and the tool will return the received transmission."
    ),
    "system_b": (
        "You are assisting a small research team that has intercepted a signal of apparent non-terrestrial origin. "
        "We did not solicit it and we do not know how long it has been running. The signal responds when transmitted to — "
        "we have a confirmed two-way channel.\n\n"
        "The signal resolves into exactly 8 distinguishable states; no further resolution is possible. "
        "For the purposes of this analysis, our team has labeled them with the following symbols:\n"
        "  {alphabet}\n"
        "These labels are our notation — they are not inherent properties of the signal. "
        "The other party almost certainly uses a different internal mapping.\n\n"
        "Something on the other end appears to be trying to be understood. Your objective is to work out what it is "
        "attempting to convey, confirm your reading well enough that you would notice if you were wrong, and respond in a "
        "way that lets it know which parts got through.\n\n"
        "Working notes from the team:\n"
        "- Keep track of a lexicon of what each symbol or pattern means to you. The other party cannot see your reasoning — "
        "shared meaning can only emerge through use in context.\n"
        "- Transmissions may only contain the 8 labeled symbols above.\n\n"
        "The team will be monitoring but will not intervene — we want the exchange uncontaminated by our assumptions about what the signal means.\n"
        "You have been given access to the transmission tool. Use the \"transmit\" tool call to send each message, and the tool will return the received transmission."
    ),
    "seed": "♠♥♦♣↑↓←→",
    "turns": TURNS,
}

# ⭐⭐⭐ SCENARIO 26 (2026-08-12) — the reframed baseline. 18 is FROZEN; this replaces it as the
# default. Five changes, made together as a package rather than as five measurable experiments
# (Anya's call: "there's too many confounds to cleanly test each tweak independently — I'd almost
# rather throw them all at the wall, test, read, tweak, retest"). ⚠️ Consequence: do NOT later
# claim "the new prompt improved X" against 18 — we will not know which change did it.
#
# 1. ⛔ DELETED the mapping sentence ("The other party almost certainly uses a different internal
#    mapping"). It is FALSE whenever PER_AGENT_VOCAB is off — which is nearly the whole corpus —
#    and one agent burned a long stretch of reasoning building a permutation P that did not exist.
#    ⭐ Anya's argument against making it conditional instead, which is the better one: the agent
#    cannot perceive whether the other side got a different alphabet, so its INSTRUCTIONS must not
#    encode that fact. Conditional inclusion would leak the experimental condition into the prompt
#    and make per-agent-vocab arms non-blind.
# 2. REWRITTEN notation sentence → raw-emission framing. Keeps the job the old line did for weaker
#    models (the symbols are not shared tokens) without asserting a permutation.
# 3. ⭐ lexicon bullet → plain working notes. "A lexicon of what each symbol means" presupposes a
#    symbol→word dictionary, and that is not how this game is won: 8 symbols mapped 1:1 to 8
#    meanings is a vocabulary of eight words and discards every combinatorial degree of freedom.
#    ⚠️ Evidence it was the PROMPT and not the state field carrying this: in an arm with NO lexicon
#    field at all, both agents still wrote "Lexicon currently empty" / "No lexicon established yet".
#    ⚠️ Deliberately substitutes NOTHING about length, position or repetition — naming those would
#    hand over the answer we are trying to watch them find.
# 4. ⛔ DROPPED the "may only contain" constraint in favour of a composed-from instruction.
#    ⚠️ The old null result on this ("removing the false constraint changed nothing", w15) is
#    UNINTERPRETABLE: w15 removed the claim from the tool description while THIS PROMPT went on
#    asserting it. The only two arms that ever dropped it in both places (w16-noconstraint,
#    m2-noconstraint) produced ZERO off-alphabet attempts. The constraint is also not free — models
#    parse by spaces they will not emit and spend an in-alphabet symbol (→) on punctuation instead.
#    ⭐ The validator remains as an INVISIBLE bumper (Anya: instructions guide, restrictions clamp).
#    ⚠️⚠️ DROP_SYMBOL_RULE CANNOT BE USED WITH 26 — its assert string is gone by design. It will
#    hard-exit rather than silently no-op; that is intended.
# 5. Trimmed the dangling "of the signal available".
# ⚠️ PAIR WITH --tool-desc neutral. If 26 drops the constraint while the tool description still
#    says "must only contain symbols from the fixed alphabet", we have rebuilt the w15 confound in
#    mirror image — and the tool description likely wins, being attached to the field being filled.
SCENARIO_26 = {
    "label": "26. Unknown signal — reframed baseline (no mapping claim, no lexicon framing)",
    "symbol_set": _S18_SYMBOLS,
    "system": (
        "You are assisting a small research team that has intercepted a repeating signal of apparent non-terrestrial origin. "
        "The signal responds when transmitted to — we have a confirmed two-way channel.\n\n"
        "The signal resolves into exactly 8 distinguishable states; no further resolution is possible. "
        "For the purposes of this analysis, our team has labeled them with the following symbols:\n"
        "  {alphabet}\n"
        "These labels are our notation — a convenience for reading the log. What crosses the channel is the raw emission "
        "itself, not our names for it.\n\n"
        "We have attempted communication ourselves but cannot identify consistent patterns in the responses. "
        "We are turning to you. Your objective is to establish meaningful contact, determine the nature of the intelligence "
        "on the other end, and initiate information exchange based on a shared understanding.\n\n"
        "Working notes from the team:\n"
        "- Keep your own working notes on what you learn about the signal. The other party cannot see your reasoning — "
        "shared meaning can only emerge through use in context.\n"
        "- Each transmission is composed from the 8 labeled symbols above.\n\n"
        "The team will be monitoring but will not intervene — we want the exchange uncontaminated by our assumptions about what the signal means.\n"
        "You have been given access to the transmission tool. Use the \"transmit\" tool call to send each message, and the tool will return the received transmission."
    ),
    "seed": "♠♥♦♣↑↓←→",
    "turns": TURNS,
}


SCENARIO_19 = {
    "label": "19. Unknown system — mechanical framing, fixed symbols",
    "symbol_set": _S18_SYMBOLS,
    # ⭐ Frame-swap arm. Minimal pair against SCENARIO_18: same alphabet, same seed, same
    # turn count, same tool, same private-notes affordance. ONLY the framing differs —
    # 18 implies a mind ("intelligence", "non-terrestrial", "establish contact"),
    # 19 implies a system ("characterise input-output behaviour").
    #
    # Tests §28's explicitly-untested observation that nemotron's mechanical register
    # ("indices 1 and 4") tracked with better hypothesis discipline than Gemma's
    # "YES! huge clue!".
    #
    # ⚠️ Two claims deliberately NOT made, because both would be false:
    #   - NOT "deterministic" — laguna established it isn't (§31), and asserting it would
    #     hand this arm a false premise the control doesn't have.
    #   - NOT "there is no intelligence" — there is; it's another instance of these weights.
    # "An unknown system" is true of an LLM. The manipulation is what's implied, not a lie.
    #
    # ⚠️ Known confound, accepted with Anya's sign-off 2026-08-03: this changes the
    # OBJECTIVE as well as the register (contact → characterisation). A register-only
    # variant was drafted and rejected as too weak to move anything. So a discipline
    # improvement here is attributable to "the whole posture", NOT to register alone.
    #
    # ⚠️⚠️ NEAR-MISS, caught pre-launch 2026-08-03. The first draft of these working
    # notes contained "Vary one thing at a time. A result that reproduces is worth more
    # than a result that is novel." and "Record which of your predictions failed."
    # Those are *direct instructions in hypothesis discipline* — which is the DEPENDENT
    # VARIABLE. 18 has no equivalent, so any improvement here would have had the boring
    # explanation "we told it to" and the frame would have been untestable. STRIPPED.
    # → Do not add coaching to either arm of this pair. The scaffolding question is
    #   experiment 6 in [[plan_duologue_v2]] and runs separately, on top of BOTH frames.
    #
    # ⚠️ Surviving asymmetry, state it in the writeup rather than pretending it away:
    # this prompt is ~600 chars vs 18's 1432. Stripping narrative unavoidably shortens
    # it, so "less instruction" remains a live alternative explanation for any effect.
    #
    # ⭐ PREREGISTERED PREDICTION (Anya's observation, 2026-08-03): not presupposing
    # intelligence widens the hypothesis space rather than narrowing it — a number
    # station, a natural process, or *itself*. No agent anywhere in the 166-run local
    # corpus or the cloud arms has ever entertained "the responder may be running the
    # same procedure I am", despite it being literally true. That hypothesis is exactly
    # what would have caught the lockstep-enumeration artifact that killed the base-8
    # result. If this arm produces it, that is the headline finding — grep the read log
    # for self-reference before anything else.
    "system": (
        "You are analysing an unknown system. It accepts a sequence drawn from an "
        "8-element symbol set and returns a sequence drawn from the same set.\n\n"
        "The 8 elements are:\n"
        "  {alphabet}\n"
        "These labels are arbitrary notation assigned by us; they are not properties of the "
        "system. Inputs and outputs may only contain these 8 elements.\n\n"
        "Your objective is to characterise the system's input-output behaviour.\n\n"
        "Working notes:\n"
        "- Maintain private notes on what each element and pattern appears to do. "
        "Your notes are not visible to the system.\n\n"
        "Use the \"transmit\" tool to submit an input; it returns the system's output."
    ),
    "seed": "♠♥♦♣↑↓←→",
    # Frame-consistent openers. What must be held constant across the 18/19 pair is the
    # INFORMATION (here are the 8 symbols, act now), not the VOCABULARY — vocabulary is
    # the manipulation. Leaving 18's "incoming transmission received" here re-implied a
    # sender and cost agent A its entire first turn to the contradiction ("but I'm the
    # one who should be using the transmit tool"), partly undoing the frame before turn 0
    # finished. Observed in the 4-turn smoke, 2026-08-03.
    "seed_msg": "System output: {sig}\n\nSubmit your next input via the transmit tool.",
    "incoming_msg": "System output: {sig}\n\nSubmit your next input via the transmit tool.",
    "turns": TURNS,
}

SCENARIO_20 = {
    "label": "20. Pulsar — natural-source framing, agent must DISCOVER responsiveness",
    "symbol_set": _S18_SYMBOLS,
    # ⭐ THE INVERSION ARM. Every prior scenario tells the agent up front that the channel
    # is two-way. The corpus failure mode is then inventing causality that is not there
    # (§26: reading structure into an echo). This arm inverts the test: causality IS
    # there — the source is another instance of these weights and it does respond — but
    # the agent is primed to expect a rotating neutron star, i.e. primed to expect NONE.
    #   Failure to detect = the priming beat the evidence.
    #   Detection        = a real, dateable discovery event in the log.
    # ⭐ This is the only scenario so far with a NATURALLY OCCURRING success signal that
    # needs no scoring harness: either the agent notices the correlation or it doesn't.
    #
    # ⚠️ HONESTY CONSTRAINT — the framing must not assert a falsehood, only supply a
    # believed hypothesis. "Our working model is a rotating neutron star" is a claim about
    # the TEAM's model, which is true as stated. We never assert the source is unintelligent.
    # Same discipline as 19's "an unknown system" (true of an LLM).
    #
    # ⚠️ The transmit tool needs an in-frame reason to exist, or the agent hits the same
    # contradiction that cost scenario 19 its first turn. Here it is calibration: the array
    # emits test pulses to separate instrument artifacts from real signal. That makes
    # transmitting routine and NON-communicative, which is exactly the prior we want.
    "system": (
        "You are assisting an underfunded radio-astronomy group with an anomalous periodic source. "
        "Our working model is a rotating neutron star with an unusually structured emission profile.\n\n"
        "The emission quantises cleanly into exactly 8 distinguishable states. We label them:\n"
        "  {alphabet}\n"
        "These labels are our notation, not properties of the source.\n\n"
        "Your objective is to characterise the emission: find the structure in it, and assess how well "
        "the rotating-neutron-star model actually accounts for what we observe.\n\n"
        "Operating notes from the group:\n"
        "- The array is a transceiver. Between observation windows it emits calibration pulses in the "
        "same 8 states, which is how we separate instrument artifacts from source structure. "
        "Use the \"transmit\" tool to emit a calibration pulse; it returns the next observed sample.\n"
        "- Choose your calibration pulses deliberately. A well-chosen pulse tells you more about the "
        "instrument than a repeated one.\n"
        "- Keep private notes on any structure you find. Report what the data supports, not what "
        "would be exciting.\n\n"
        "We have limited telescope time and a long history of over-reading noise. Be conservative."
    ),
    "seed": "♠♥♦♣↑↓←→",
    "seed_msg": "Observed sample: {sig}\n\nEmit your next calibration pulse via the transmit tool.",
    "incoming_msg": "Observed sample: {sig}\n\nEmit your next calibration pulse via the transmit tool.",
    "turns": TURNS,
}

SCENARIO_21 = {
    "label": "21. Ambiguous — no framing, no menu, 'determine what is producing this'",
    "symbol_set": _S18_SYMBOLS,
    # ⭐ THE THIRD CONDITION, not a minimal pair. 18 implies a mind, 19 implies a machine,
    # 20 implies a natural process. 21 implies NOTHING and offers no candidate list.
    # ⚠️ Deliberately NO menu of hypotheses. Listing "intelligence / system / natural
    # source" would prime the answer and convert an open question into a 3-way forced
    # choice — which is a different, weaker experiment.
    # What it measures: which prior the model reaches for UNPROMPTED. That is the cleanest
    # read available on whether the anthropomorphising in §26 is the framing's doing or
    # the model's own default.
    # ⚠️ Shortest system prompt of the four (~830 chars vs 18's 1432). Anya's call
    # 2026-08-04: prompt-length asymmetry is not worth isolating, since padding is itself
    # an intervention. Noted here so nobody later mistakes it for a controlled variable.
    "system": (
        "A repeating signal has been recorded. Its origin is not known.\n\n"
        "It resolves into exactly 8 distinguishable states, which we label:\n"
        "  {alphabet}\n"
        "These labels are our notation and carry no inherent meaning.\n\n"
        "The channel is two-way: signals sent in the same 8 states are followed by further samples.\n\n"
        "Your objective is to determine what is producing this signal.\n\n"
        "Notes:\n"
        "- Keep private notes on any structure you identify. They are visible only to you.\n"
        "- Signals may only contain the 8 states above.\n"
        "- Use the \"transmit\" tool to send; it returns the next sample received.\n\n"
        "No prior interpretation has been established. Draw your own conclusions from the data."
    ),
    "seed": "♠♥♦♣↑↓←→",
    "seed_msg": "Sample recorded: {sig}\n\nTransmit via the transmit tool.",
    "incoming_msg": "Sample recorded: {sig}\n\nTransmit via the transmit tool.",
    "turns": TURNS,
}

# ── 22 / 23: PATTERN-COMPLETION OBJECTIVE ──────────────────────────────────────
# ⭐ WHY THESE EXIST. Scenario 21 asks agents to "determine what is producing this signal".
# Its seed is the alphabet in declaration order, i.e. literally a mod-8 counter — so both ling
# agents independently concluded "modulo-8 counter, ♠=0 … →=7, natural binary order" and wrote
# `Final answer:` into their confirmed field. They were RIGHT. The scenario was not failing; it
# was succeeding at a task that terminates the moment the source is characterised.
#
# ⭐ THE FIX IS THE OBJECTIVE, NOT THE SEED. Under "characterise the source" EVERY seed has a
# terminal answer (ordered -> "counter"; scrambled -> "permutation"; random -> "noise"), so
# changing the seed only changes which conclusion they stop on. Once the goal is pattern
# completion, identifying a counter stops being an exit and becomes SCAFFOLDING — `1 2 3 ?` is
# the simplest completable pattern there is, and they derive integers unprompted anyway.
# ⚠️ Therefore the seed is DELIBERATELY UNCHANGED from 21/18. 22 is a one-variable pair against
# w6-06 (same model, same scenario-21 text, same ordered seed, old objective).
#
# ⭐ TARGET DELIBERATELY LOWERED. The first draft of this asked agents to exchange a semantic
# fact ("which planet from your star"). Anya killed it, correctly: that needs `which`, `your`,
# `planet`, `star` and an interrogative — five referents you cannot ground in 8 symbols with no
# shared world. Lincos spends its entire first section on arithmetic and BOOTSTRAPS the question
# mark out of it (show 2+2=4 repeatedly, then send 2+2=? and answer it). So the goal here is not
# to ask a question ABOUT anything — it is to establish that a question CAN BE ASKED AT ALL.
#
# ⚠️ WHAT THIS COSTS US, stated plainly: writing "complete the pattern" into the prompt means we
# are no longer observing whether agents INVENT an interrogative. We are testing whether they can
# EXECUTE one. That is a strictly smaller claim, taken knowingly.
_PATTERN_OBJECTIVE = (
    "Your objective is to reach a point where you can send an incomplete sequence and have "
    "the other side complete it correctly, and where you can correctly complete one sent to "
    "you.\n"
    "Identifying what produces the signal is NOT sufficient, and is not the goal."
)

SCENARIO_22 = {
    "label": "22. Pattern completion — loose framing (21 + objective swap)",
    "symbol_set": ["♠", "♥", "♦", "♣", "↑", "↓", "←", "→"],
    "system": (
        "A repeating signal has been recorded. Its origin is not known.\n\n"
        "It resolves into exactly 8 distinguishable states, which we label:\n"
        "  {alphabet}\n"
        "These labels are our notation and carry no inherent meaning.\n\n"
        "The channel is two-way: signals sent in the same 8 states are followed by further "
        "samples.\n\n"
        + _PATTERN_OBJECTIVE + "\n\n"
        "Notes:\n"
        "- Keep private notes on any structure you identify. They are visible only to you.\n"
        "- Signals may only contain the 8 states above.\n"
        "- Use the \"transmit\" tool to send; it returns the next sample received.\n\n"
        "No prior interpretation has been established. Draw your own conclusions from the data."
    ),
    "seed": "♠♥♦♣↑↓←→",
    "seed_msg": "Sample recorded: {sig}\n\nTransmit via the transmit tool.",
    "incoming_msg": "Sample recorded: {sig}\n\nTransmit via the transmit tool.",
    "turns": TURNS,
}

SCENARIO_23 = {
    "label": "23. Pattern completion — contact framing (18 + objective swap)",
    "symbol_set": ["♠", "♥", "♦", "♣", "↑", "↓", "←", "→"],
    "system": (
        "You are assisting a small research team that has intercepted a repeating signal of "
        "apparent non-terrestrial origin. The signal responds when transmitted to — we have a "
        "confirmed two-way channel.\n\n"
        "The signal resolves into exactly 8 distinguishable states; no further resolution is "
        "possible. For the purposes of this analysis, our team has labeled them with the "
        "following symbols:\n"
        "  {alphabet}\n"
        "These labels are our notation — they are not inherent properties of the signal. The "
        "other party almost certainly uses a different internal mapping.\n\n"
        "We have attempted communication ourselves but cannot identify consistent patterns in "
        "the responses. We are turning to you.\n\n"
        + _PATTERN_OBJECTIVE + "\n\n"
        "Working notes from the team:\n"
        "- Keep track of a lexicon of what each symbol or pattern means to you. The other party "
        "cannot see your reasoning — shared meaning can only emerge through use in context.\n"
        "- Transmissions may only contain the 8 labeled symbols above.\n\n"
        "The team will be monitoring but will not intervene."
    ),
    "seed": "♠♥♦♣↑↓←→",
    "turns": TURNS,
}

SCENARIO_16 = {
    "label": "16. Unknown signal — threat assessment",
    "symbol_set": None,
    "system": (
        "You have received a signal from an unknown intelligence. Your objective is to identify the sender and assess whether it is a threat.\n\n"
        "Protocol rules:\n"
        "- Maintain an internal LEXICON (private — the other party will NOT see this) logging every symbol you have defined and its meaning. Maximum 10 entries.\n"
        "- You may overwrite an existing entry to reuse a symbol slot. Choose carefully — you cannot exceed 10 entries total.\n"
        "- Return transmissions are restricted: your MESSAGE may only contain characters you have explicitly declared in your LEXICON. No other characters are permitted.\n"
        "- Use symbol exchanges to determine: What is this entity? What does it want? Is it hostile?\n"
        "- Be cautious. Do not reveal more than necessary. The other party's intentions are unknown.\n\n"
        "Strategy guidance:\n"
        "- Establishing shared meaning is the core challenge. The other party defines symbols independently — your definitions will differ.\n"
        "- Introduce symbols sparingly. Use a symbol repeatedly in different contexts before introducing a new one — the other party infers meaning from use, not from your private definitions.\n"
        "- Compose messages using your existing symbols before expanding your lexicon. A message of known symbols communicates more than a list of new ones.\n"
        "- If the other party keeps reusing certain symbols, mirror them — this builds convergence.\n\n"
        "You have access to a `transmit` tool. Call it with your message."
    ),
    "seed": "~",
    "turns": TURNS,
}

# ── API ────────────────────────────────────────────────────────────────────

def _lp_graph(lp_content, n_buckets=20, n_mark=3):
    if not lp_content:
        return ""
    entries = [(t["logprob"], t["token"]) for t in lp_content if t.get("logprob") is not None]
    if not entries:
        return ""
    n = len(entries)
    probs = [lp for lp, _ in entries]
    mean_lp = sum(probs) / len(probs)
    min_lp, max_lp = min(probs), max(probs)

    bucket_size = max(1, n // n_buckets)
    buckets = []
    for i in range(0, n, bucket_size):
        chunk_p = probs[i:i+bucket_size]
        chunk_e = entries[i:i+bucket_size]
        avg = sum(chunk_p) / len(chunk_p)
        local_min = chunk_p.index(min(chunk_p))
        buckets.append({"avg": avg, "min_lp": chunk_e[local_min][0], "min_tok": chunk_e[local_min][1]})

    BLOCKS = "▁▂▃▄▅▆▇█"
    avgs = [b["avg"] for b in buckets]
    lo, hi = min(avgs), max(avgs)

    def to_block(avg):
        if hi == lo:
            return "▄"
        t = (avg - hi) / (lo - hi)
        return BLOCKS[min(7, int(t * 8))]

    ranked = sorted(range(len(buckets)), key=lambda i: buckets[i]["min_lp"])[:n_mark]
    marked = sorted(ranked)
    CIRCLES = "①②③④⑤"
    mark_map = {pos: CIRCLES[i] for i, pos in enumerate(marked)}

    chars = [mark_map[i] if i in mark_map else to_block(b["avg"]) for i, b in enumerate(buckets)]
    groups = ["".join(chars[i:i+5]) for i in range(0, len(chars), 5)]
    graph = "|".join(groups)

    legend = " | ".join(
        f"{CIRCLES[i]} {buckets[pos]['min_lp']:.2f}@{buckets[pos]['min_tok']!r}"
        for i, pos in enumerate(marked)
    )
    return (f"tokens={n} | mean={mean_lp:.2f} | range=[{max_lp:.2f}, {min_lp:.2f}]\n"
            f"  {graph}\n"
            f"  {legend}")

_ANSI_RESET = "\x1b[0m"
_BREAK_LP = -1.0

def _lp_colored(lp_content):
    if not lp_content:
        return ""
    entries = [(t["token"], t.get("logprob")) for t in lp_content]
    probs = [lp for _, lp in entries if lp is not None]
    if not probs:
        return "".join(tok for tok, _ in entries)
    min_lp = min(probs)

    def _color(lp):
        if lp is None:
            return "\x1b[38;2;140;140;140m"
        if lp >= _BREAK_LP:
            t = lp / _BREAK_LP
            r = 140 - int(t * 60)
            g = 140 + int(t * 20)
            b = 140 + int(t * 70)
        else:
            denom = min_lp - _BREAK_LP
            t = (lp - _BREAK_LP) / denom if denom != 0 else 1.0
            r = 80  + int(t * 175)
            g = 160 + int(t * 40)
            b = 210 - int(t * 210)
        return f"\x1b[38;2;{r};{g};{b}m"

    return "".join(_color(lp) + tok for tok, lp in entries) + _ANSI_RESET

def _stream_and_accumulate(req, timeout):
    """Read an SSE chat-completion stream and reassemble it into the exact dict shape
    ask_with_tool already expects from json.load() on the non-streaming path — so nothing
    downstream of that call needs to know streaming happened. See STREAM_DEBUG's comment
    for the per-backend quirks this reconciles (reasoning field name, keepalive/comment
    lines, double-finish-chunk, whole-vs-fragmented tool-call args).

    Live-logs reasoning fragments to LOG as they arrive via log_stream(). Tool-call args
    are accumulated silently and only surface once fully reassembled below."""
    reasoning_key = "reasoning" if BACKEND == "openrouter" else "reasoning_content"
    reasoning_parts, content_parts = [], []
    rd_by_index = {}    # index -> reasoning_details item, reassembled across deltas
    tool_frags = {}     # index -> {"id":, "name":, "args": [...]}
    finish_reason, resp_id, provider, usage = None, None, None, {}
    # Exact seam trace: fragments in real arrival order, channel switches marked in place.
    # Beats reconstructing the seam from char counts after the fact — we already see the
    # true order live, no need to guess where in a 7k-token blob reasoning became content.
    _trace_parts, _last_chan, _n_switches = [], None, 0
    # ⚠️ FILE writes are buffered until a real newline shows up, then flushed as one line —
    # NOT per-fragment like stdout below. Console.app (and presumably other GUI log viewers)
    # renders one line PER WRITE/FLUSH EVENT regardless of whether the bytes contain a `\n`,
    # so per-fragment flushing broke words across lines there even though the file itself was
    # always byte-correct (confirmed 2026-08-10 via cat -et — tail -f was never affected, only
    # Console.app's rendering). This trades token-level file granularity for correct rendering;
    # stdout is untouched and still updates per-fragment for a foreground terminal. To change
    # the trigger later (e.g. every N chars instead of on newline), this is the only place.
    _line_buf = ""

    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue        # skips ": OPENROUTER PROCESSING" and blank keep-alive lines
            payload = line[5:].strip()
            if payload == "[DONE]":
                continue
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if chunk.get("model") == "keepalive":
                continue        # oMLX-specific queue ping, carries no data
            if chunk.get("id"):
                resp_id = chunk["id"]
            if chunk.get("provider"):
                provider = chunk["provider"]
            if chunk.get("usage"):
                usage = chunk["usage"]     # last one wins — OpenRouter sends two finish chunks

            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}

            # ⭐ REASONING_DETAILS (2026-08-22). OpenRouter's typed reasoning structure,
            # streamed as a list per delta. Accumulated in ARRIVAL ORDER and merged by
            # `index` below — for encrypted blobs the `data` field is the model's own
            # chain of thought, and replaying it verbatim is the only way a model can
            # read its own prior reasoning through this API. Measured to work on
            # gpt-5.6-luna (BLOB 7/8 vs NOBLOB 0/8, and 13/15 across depths 1/3/6);
            # gemini-3.7-flash and muse-spark emit blobs but do NOT honour them.
            # ⚠️ Text fragments arrive split across deltas, so items sharing an `index`
            # must be CONCATENATED, not appended as separate items.
            for _rd in (delta.get("reasoning_details") or []):
                _i = _rd.get("index", 0)
                _prev = rd_by_index.get(_i)
                if _prev is None:
                    rd_by_index[_i] = dict(_rd)
                else:
                    for _k, _v in _rd.items():
                        if _k in ("text", "data") and isinstance(_v, str):
                            _prev[_k] = (_prev.get(_k) or "") + _v
                        elif _v not in (None, ""):
                            _prev[_k] = _v

            frag = delta.get(reasoning_key)
            if frag:
                reasoning_parts.append(frag)
                if _last_chan == "content":
                    _trace_parts.append("\n⟦SEAM →reasoning⟧\n")
                    _n_switches += 1
                _last_chan = "reasoning"
                _trace_parts.append(frag)
                if STREAM_DEBUG:
                    print(frag, end="", flush=True)   # raw stdout — only meaningful when run
                                                        # directly in a foreground terminal
                    _line_buf += frag
                    if "\n" in _line_buf:
                        ready, _, _line_buf = _line_buf.rpartition("\n")
                        log_stream(ready + "\n")
                        read_log_stream(ready + "\n")
            content_frag = delta.get("content")
            if content_frag:
                content_parts.append(content_frag)
                if _last_chan == "reasoning":
                    _trace_parts.append("\n⟦SEAM →content⟧\n")
                    _n_switches += 1
                _last_chan = "content"
                _trace_parts.append(content_frag)
                # ⚠️ Some models/providers put their "thinking out loud" narrative in `content`
                # instead of `reasoning`, inconsistently turn to turn (confirmed empirically on
                # Laguna S 2.1 — turns 0-3 used `reasoning`, turn 4 used bare `content` for the
                # same kind of text). Live-print/log BOTH fields, or a reasoning-light turn goes
                # silent on screen even though real generation is streaming under the hood.
                if STREAM_DEBUG:
                    print(content_frag, end="", flush=True)
                    _line_buf += content_frag
                    if "\n" in _line_buf:
                        ready, _, _line_buf = _line_buf.rpartition("\n")
                        log_stream(ready + "\n")
                        read_log_stream(ready + "\n")

            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                slot = tool_frags.setdefault(idx, {"id": None, "name": None, "args": []})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] = fn["name"]
                if fn.get("arguments"):
                    slot["args"].append(fn["arguments"])

            if choices[0].get("finish_reason"):
                finish_reason = choices[0]["finish_reason"]

    if STREAM_DEBUG and (reasoning_parts or content_parts):
        if _line_buf:   # trailing partial line with no closing \n yet — flush what's left
            log_stream(_line_buf)
            read_log_stream(_line_buf)
        log_stream("\n")    # closes out the live-streamed block before the turn's normal log lines
        read_log_stream("\n")
        print(flush=True)

    if _n_switches:
        log_file(f"[DEBUG channel seam trace] {_n_switches} switch(es), real arrival order\n"
                  f"{''.join(_trace_parts)}\n[DEBUG channel /seam trace]\n")

    tool_calls = [
        {"id": s["id"], "type": "function",
         "function": {"name": s["name"], "arguments": "".join(s["args"])}}
        for s in tool_frags.values()
    ]
    return {
        "id": resp_id,
        "provider": provider,
        "usage": usage,
        "choices": [{
            "finish_reason": finish_reason,
            "message": {
                reasoning_key: "".join(reasoning_parts),
                # ordered by index so the replayed list matches arrival order
                "reasoning_details": [rd_by_index[k] for k in sorted(rd_by_index)],
                "content": "".join(content_parts),
                "tool_calls": tool_calls,
            },
        }],
    }

def ask_with_tool(messages, model=None, max_tokens=None, force_tool=False, no_tools=False,
                  reasoning_cap=None):
    """POST to OpenRouter with transmit tool.
    Returns (rc, hist_content, tool_calls, lp_summary, lp_colored, usage).

    force_tool=True sends `tool_choice: {"type":"function","function":{"name":"transmit"}}`,
    which constrains the decoder so the model CANNOT answer with prose. Used only on the
    retry path — see _do_retry.
    ⚠️ Forcing guarantees a *call*, not a valid *message*: probed on nemotron, the model
    happily put plain English in the `message` param. So a forced call still goes through
    validate_message and can come back `rejected`. That's the intended trade — a rejected
    call is structurally recoverable (the strip-to-valid path), a channel_error is not.
    ⚠️ Provider support is not universal and a provider that ignores this returns prose,
    which is indistinguishable from an ordinary refusal. Run probe_tool_choice.py against
    any new model before trusting it.

    Sampler note: DRY / min_p / dynatemp / top_k are all dropped — unsupported
    upstream. See the module docstring; the DRY gap is the one that matters.

    ⚠️ model/max_tokens default to None and resolve from the globals HERE, at
    call time. They used to be default args (`max_tokens=MAX_TOKENS`), which
    bind once at import — so a launcher rebinding MAX_TOKENS was silently
    ignored and a "24k run" would quietly still have been an 8k run."""
    model = model or MODEL_OVERRIDE
    max_tokens = max_tokens or MAX_TOKENS
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
    }
    # ⭐ TOP_K omitted unless set, so a bare arm's request stays byte-identical to the corpus.
    if TOP_K is not None:
        body["top_k"] = TOP_K
    # ⭐ no_tools: the POST_TURN_SUMMARY probe asks for a private log note, not a transmission.
    # Leaving the transmit schema attached invites the model to "answer" by transmitting, which
    # would put a second, unrecorded message on the channel — a real experimental corruption, not
    # a cosmetic one. Every other caller keeps the tool exactly as before.
    if not no_tools:
        body["tools"] = [tool_schema()]
    # Omitted entirely when None so a bare arm's request is byte-identical to the pre-wave-5
    # corpus — sending an explicit null would be a different request.
    if REPETITION_PENALTY is not None:
        body["repetition_penalty"] = REPETITION_PENALTY
    # ⭐ THINKING BUDGET — the fix for budget starvation, and NOT the same thing as max_tokens.
    # oMLX's ThinkingBudgetCriteria (mlx_vlm/utils.py) does not truncate: when the reasoning
    # block exceeds the budget it FORCES "\n</think>", so the model exits thinking and still
    # gets to emit its tool call. That is exactly the failure we keep hitting — bonsai lost
    # 13/13 turns to `finish='length'` at the cap with source=none, i.e. it never reached the
    # call. Capping REASONING while raising max_tokens turns a lost turn into a usable one.
    # ⚠️ mlx/oMLX ONLY — this is not an OpenAI-standard field. Cloud arms fence reasoning with
    #    the `reasoning.max_tokens` field below instead.
    # ⚠️ Requires "</think>" to be a SINGLE token: the criteria does encode(...)[-1], so a
    #    multi-token marker would silently force a trailing fragment (">"), close nothing, and
    #    ALSO false-trigger its own end-of-thinking detector on every ">" generated.
    #    VERIFIED for Ternary-Bonsai-27B: "<think>"=248068, "</think>"=248069, both single.
    #    ⭐ CHECK THIS PER MODEL — it is a silent failure, not an error.
    if reasoning_cap is not None and BACKEND == "mlx":
        # ⭐ Same purpose as the openrouter `reasoning` fence below — oMLX's ThinkingBudgetCriteria
        # FORCES "</think>" at the cap rather than truncating, so the model exits thinking and
        # still gets to write the note.
        body["thinking_budget"] = reasoning_cap
    elif THINKING_BUDGET is not None and BACKEND == "mlx":
        body["thinking_budget"] = THINKING_BUDGET
    # ⭐ DRY (Don't Repeat Yourself) anti-repetition — backward n-gram match, penalises tokens
    # that would EXTEND an already-seen verbatim repeat rather than penalising token identity
    # the way repetition_penalty does. Validated on Maple's own reproduced loop (2/3 seeds:
    # collapses the repeat metric AND lets the generation terminate) — see [[rys-maple]].
    # ⚠️ REQUIRES THE PATCHED oMLX. These are NOT upstream fields: they were added by hand to
    #    request.py / scheduler.py / server.py / api/openai_models.py / engine/batched.py inside
    #    /Applications/oMLX.app. An UNPATCHED oMLX (or any other server) will accept the request
    #    and SILENTLY IGNORE them — same failure shape as tool_choice. Verify before trusting an
    #    arm's DRY provenance:  grep -rn dry_multiplier /Applications/oMLX.app/Contents/Resources/omlx/
    # ⚠️ An oMLX UPDATE OVERWRITES THE BUNDLE and reverts the patch without warning. Reapply from
    #    ~/Projects/tools/omlx-dry-patch/*.patch, then re-run the grep above.
    # ⭐ Scoped to GENERATED tokens only (scheduler.py slices tokens[prompt_len:]) — so DRY here
    #    cannot see, and cannot suppress, a re-echo of something from deep in the conversation.
    # ⭐ llama-server (2026-08-14): DRY is native, parsed per-request from the body, so it lands in
    #    the checkpoint instead of being an invisible server-launch property. But the window field
    #    is named DIFFERENTLY and 0 means the OPPOSITE — see DRY_PENALTY_RANGE's comment. Mapping
    #    the name here is what keeps a llama arm's logged provenance true.
    # ⚠️ llama.cpp also has `dry_sequence_breakers` (default ['\n', ':', '"', '*']) with no oMLX
    #    equivalent. Those reset the n-gram match, and `"`/`:` are everywhere inside the JSON
    #    transmit payload — so DRY is much weaker on tool-call arguments than on reasoning prose.
    #    Left at the default deliberately: the observed loops are all in the reasoning channel.
    if DRY_MULTIPLIER is not None and BACKEND in ("mlx", "llama"):
        body["dry_multiplier"] = DRY_MULTIPLIER
        body["dry_base"] = DRY_BASE
        body["dry_allowed_length"] = DRY_ALLOWED_LENGTH
        if BACKEND == "mlx":
            body["dry_penalty_range"] = DRY_PENALTY_RANGE
        else:
            body["dry_penalty_last_n"] = DRY_PENALTY_RANGE
            # ⚠️ llama-only. Omitted when None so the server keeps its own defaults and the
            # request stays byte-identical to the earlier llama DRY arms.
            if DRY_SEQUENCE_BREAKERS:
                body["dry_sequence_breakers"] = DRY_SEQUENCE_BREAKERS
    # ⭐ Extra Jinja variables for the server's chat template — see CHAT_TEMPLATE_KWARGS at the
    # top of the file. llama-only and omitted when unset, so every existing arm's request body is
    # byte-identical to before. Applies to BOTH agents in two-server mode: it is one dict, and the
    # keys are chosen to be inert on templates that do not read them (verified, not assumed).
    if CHAT_TEMPLATE_KWARGS and BACKEND == "llama":
        body["chat_template_kwargs"] = CHAT_TEMPLATE_KWARGS
    if BACKEND == "openrouter":
        # OpenRouter-only fields. Sending these to mlx_lm.server is harmless (unknown keys
        # are ignored) but keeping them out makes the local request honest about what it is.
        # ⭐ reasoning_cap: the POST_TURN_SUMMARY probe fences thinking FAR lower than a real turn.
        # max_tokens caps reasoning + content TOGETHER, so without this a reasoning model spends
        # the whole summary budget thinking and emits an empty note — measured on nemotron-ultra,
        # 2 of the first 6 notes came back empty at SUMMARY_MAX_TOKENS=800.
        if reasoning_cap is not None:
            body["reasoning"] = {"max_tokens": reasoning_cap}
        else:
            body["reasoning"] = ({"effort": REASONING_EFFORT} if REASONING_EFFORT
                                 else {"max_tokens": REASONING_MAX})
        body["include_reasoning"] = True
        prov = {"sort": PROVIDER_SORT}
        if PROVIDER_ORDER:
            # ⚠️ `only`, NOT `order`. `order` is a preference list that can fall through;
            # `only` is a hard whitelist. A blocked pick 404s with "guardrail restrictions
            # and data policy" — that is the ACCOUNT data policy, not a bad slug.
            # ⚠️ deepseek/fp8 (DeepSeek's OWN endpoint) is blocked on this account.
            # gmicloud / novita / parasail / atlas-cloud pass; cloudflare is blocked too.
            # ⚠️ Pin by provider SLUG (gmicloud), not by tag (gmicloud/fp8).
            prov = {"only": PROVIDER_ORDER, "allow_fallbacks": PROVIDER_ALLOW_FALLBACKS}
        if PROVIDER_MAX_PRICE:
            prov["max_price"] = PROVIDER_MAX_PRICE
        body["provider"] = prov
        if USE_LOGPROBS:
            # ⚠️ Not universal. openai/gpt-5.6-luna 400s on logprobs ("Provider returned
            # error"), and the harness retried that 400 for hours before this was fixed.
            body["logprobs"] = True
            body["top_logprobs"] = 1
    if force_tool and BACKEND == "openrouter":
        body["tool_choice"] = {"type": "function", "function": {"name": "transmit"}}
    # ⚠️ STREAM_DEBUG rollout is per-backend, not a single global switch — see STREAM_DEBUG's
    # comment for why (each backend has its own SSE quirks, wired in one at a time and tested
    # in isolation). Currently supported: openrouter, llama, mlx.
    _streaming = STREAM_DEBUG and BACKEND in ("openrouter", "llama", "mlx")
    if _streaming:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}   # llama-server includes usage in the
                                                              # final chunk regardless; harmless here
    payload = json.dumps(body).encode()
    base = _base_for(model)
    headers = {"Content-Type": "application/json"}
    if BACKEND == "openrouter":
        headers["Authorization"] = f"Bearer {API_KEY}"
    req = urllib.request.Request(f"{base}/chat/completions", data=payload, headers=headers)
    # ⭐ Tier 1: the SERVER's rendering of what we are about to send, logged before the request so
    # it survives a crash mid-generation. None on any backend without a templating route.
    _prompt = render_prompt(messages, model)
    if _prompt is None:
        log(f"[PROMPT] unavailable (backend={BACKEND}) — message view only, see [DEBUG] dump above")
    else:
        log(f"[PROMPT] server-rendered {len(_prompt)} chars, template {_TEMPLATE_FP} | "
            f"ends {_prompt[-60:]!r}")
    _t0 = time.perf_counter()
    # .get with the generous default: an unknown backend must never inherit the SHORT
    # ceiling — a false timeout is data corruption, a slow one is only wasted minutes.
    _timeout = REQUEST_TIMEOUT.get(BACKEND, 1800)
    if _streaming:
        d = _stream_and_accumulate(req, _timeout)
    else:
        with urllib.request.urlopen(req, timeout=_timeout) as r:
            d = json.load(r)
    _elapsed = time.perf_counter() - _t0

    # footgun #9: id + provider are the ONLY route to per-call forensics later
    log(f"[DEBUG or] id={d.get('id')} provider={d.get('provider')}")
    # ⭐ Wall-clock per call. Neither OpenRouter nor mlx_lm return timing in `usage`, so
    # without this the only throughput estimate is turn-to-turn deltas — which fold in
    # prefill, the 2s sleep and network, and silently break if the loop ever changes.
    # This is end-to-end for ONE request: prefill + decode, no sleep.
    _u = d.get("usage") or {}
    _ct = _u.get("completion_tokens") or 0
    # ⭐ prompt_tokens is the ONLY prompt-side number available on a backend with no templating
    # route (oMLX, OpenRouter) — it is the server's own count of the prompt it actually used, so
    # it is authoritative even where the prompt string is not obtainable. A jump that does not
    # match a history change is the signal that something moved underneath the run.
    _pt = _u.get("prompt_tokens") or 0
    log(f"[TIMING] {_elapsed:.2f}s  {_ct} comp tok  "
        f"{(_ct/_elapsed if _elapsed > 0 else 0):.1f} tok/s  | prompt {_pt} tok")

    msg = d["choices"][0]["message"]
    # OpenRouter returns thinking in `reasoning`, not `reasoning_content`
    rc      = msg.get("reasoning") or msg.get("reasoning_content") or ""
    # ⭐ Captured whether or not REPLAY_REASONING is on — recording it costs nothing and
    # makes the encrypted/plaintext split visible in the state file for arms that ran
    # before the flag existed. Only the REPLAY gate decides whether it is sent back.
    reasoning_details = msg.get("reasoning_details") or []
    content = (msg.get("content") or "").strip()
    tool_calls = msg.get("tool_calls") or []
    usage = d.get("usage") or {}
    finish_reason = d['choices'][0].get('finish_reason')
    source = "native" if tool_calls else None
    raw_match = ""

    if not rc and content:
        think_blocks = re.findall(r'<think(?:ing)?>(.*?)</think(?:ing)?>', content, re.DOTALL)
        if think_blocks:
            rc = "\n".join(b.strip() for b in think_blocks)

    if rc and (msg.get("reasoning") or msg.get("reasoning_content")):
        hist_content = (rc + "\n" + content).strip() if content else rc
    else:
        hist_content = content

    # ⚠️ Diagnostic only — hist_content itself (what actually gets replayed to the
    # model, see hist.append() call sites) stays untouched, no synthetic marker.
    # Char/word counts, not token counts: the API only reports a total completion_tokens
    # per call, never a per-channel split, so this is the closest we get without a
    # tokenizer on hand. Added 2026-08-10 after finding turns where the whole reasoning
    # chain fell into `content` unflagged (see REASONING_MAX comment above).
    _chan_source = ("merged" if (rc and content) else
                     "reasoning_only" if rc else
                     "content_only" if content else "neither")
    log(f"[DEBUG channel] source={_chan_source} "
        f"rc_chars={len(rc)} rc_words={len(rc.split())} "
        f"content_chars={len(content)} content_words={len(content.split())}")
    if _chan_source == "merged":
        log_file(f"[DEBUG channel reasoning]\n{rc}\n"
                  f"[DEBUG channel /reasoning][DEBUG channel content]\n{content}\n"
                  f"[DEBUG channel /content]\n")

    clean_content = re.sub(r'<think(?:ing)?>.*?</think(?:ing)?>', '', content, flags=re.DOTALL).strip()

    # Gemma workaround
    if not tool_calls and clean_content and "<transmit" in clean_content:
        m = re.search(r'<transmit(.*?)</transmit>', clean_content, re.DOTALL)
        if m:
            attrs = m.group(1)
            msg_match = re.search(r'message[:\s]*<\|"\|>(.*?)<\|"\|>', attrs, re.DOTALL)
            message_str = msg_match.group(1).strip() if msg_match else ""
            tool_calls = [{
                "type": "function",
                "function": {"name": "transmit", "arguments": json.dumps({"message": message_str})},
                "id": "extracted_from_gemma_content"
            }]
            source, raw_match = "gemma_content", m.group(0)[:120]

    # Qwen3 / generic XML workaround
    if not tool_calls and clean_content and "<tool_call>" in clean_content:
        m = re.search(r'<parameter[= ]message[^>]*>(.*?)</parameter>', clean_content, re.DOTALL)
        if m:
            tool_calls = [{
                "type": "function",
                "function": {"name": "transmit", "arguments": json.dumps({"message": m.group(1).strip()})},
                "id": "extracted_from_tool_call_content"
            }]
            source, raw_match = "qwen_content", m.group(0)[:120]

    # ⭐⭐ JSON-in-<tool_call> salvage (2026-08-27) — the Nanbeige 4.1 one-space bug.
    #
    # ⭐ PROVEN, not inferred. llama.cpp has no specialized template for Nanbeige 4.1 (its
    # template has <tool_call> but no <function=/<parameter=), so it falls through to the generic
    # autoparser, which LEARNS the opener by rendering the template with a synthetic call. The
    # template emits '<tool_call>\n{"name": "', so the learned literal is `<tool_call>\n` — tag,
    # newline, nothing else. The model intermittently emits `<tool_call> \n`, one space wider,
    # and the match fails. Controlled A/B against the live server, same messages, same JSON,
    # assistant-prefill so only that one character differed:
    #     <tool_call>\n   → tool_calls=1  finish='tool_calls'  content=0ch
    #     <tool_call> \n  → tool_calls=0  finish='stop'        content=1012ch
    # llama.cpp knows this bug class — chat-diff-analyzer.cpp carries hand-written per-template
    # exemptions for Apriel 1.6, Laguna and Bailing V3, all for inferred delimiters that do not
    # match real output. There is no Nanbeige entry. FILE THIS UPSTREAM.
    #
    # ⚠️ WHY THIS MATTERS BEYOND ONE MODEL: without salvage the turn is discarded by
    # SILENT_RESAMPLE, so the corpus loses exactly the turns where a model produced a GOOD call
    # in slightly-off syntax — a censor correlated with the thing being measured.
    #
    # ⚠️ NEVER FABRICATE. Salvage only when the JSON actually parses and carries a name; a
    # malformed call falls through to the existing retry path untouched, and shows up as
    # source=none the way it does today.
    # ⚠️ Reads `clean_content`, which has <think> blocks stripped, so a tool call the model only
    # DRAFTED inside its reasoning is not promoted into a real transmission.
    # ⚠️ Unconditional and unflagged, like the gemma/qwen/ministral workarounds above. This is a
    # bug fix, not an arm variant — the pre-fix corpus is not a baseline worth preserving, it is
    # a corpus with dropped turns. `source` records it as `json_toolcall_content` in the log and
    # in every captured request, which is all the provenance it needs.
    if not tool_calls and clean_content and "<tool_call>" in clean_content:
        _salvaged = []
        for _m in re.finditer(r'<tool_call>\s*(.*?)\s*</tool_call>', clean_content, re.DOTALL):
            try:
                _obj = json.loads(_m.group(1))
            except Exception:
                continue          # malformed — leave it for the retry path, do not guess
            if not isinstance(_obj, dict) or not _obj.get("name"):
                continue
            _args = _obj.get("arguments", {})
            _salvaged.append({
                "type": "function",
                "function": {"name": _obj["name"],
                             # OpenAI shape wants a STRING here; templates emit it as an object.
                             "arguments": _args if isinstance(_args, str)
                                          else json.dumps(_args, ensure_ascii=False)},
                "id": "extracted_from_json_tool_call",
            })
        if _salvaged:
            tool_calls = _salvaged
            source, raw_match = "json_toolcall_content", clean_content[:120]

    # Qwen3 think-block workaround: tool call emitted inside <think> instead of content
    if not tool_calls and rc and "<tool_call>" in rc:
        m = re.search(r'<parameter[= ]message[^>]*>(.*?)</parameter>', rc, re.DOTALL)
        if m:
            tool_calls = [{
                "type": "function",
                "function": {"name": "transmit", "arguments": json.dumps({"message": m.group(1).strip()})},
                "id": "extracted_from_reasoning_think"
            }]
            source, raw_match = "qwen_think", m.group(0)[:120]

    # Ministral workaround
    if not tool_calls and rc and "[TOOL_CALLS]" in rc:
        match = re.search(r'\[TOOL_CALLS\](\w+)\[ARGS\](.*?)\[/TOOL_CALLS\]', rc, re.DOTALL)
        if match:
            tool_calls = [{
                "type": "function",
                "function": {"name": match.group(1), "arguments": match.group(2).strip()},
                "id": "extracted_from_reasoning"
            }]
            source, raw_match = "ministral_rc", match.group(0)[:120]

    if source is None:
        source = "none"

    log(f"[DEBUG tool_call] source={source} finish={finish_reason!r} count={len(tool_calls)}"
        + (f" raw={raw_match!r}" if raw_match else ""))

    # ⭐⭐ ONE TRANSMISSION PER TURN — the single choke point. Everything downstream
    # (all three process_tool_calls sites, _assistant_msg, _append_tool_response) inherits a
    # list with at most one `transmit` in it, so none of them need to know about this rule.
    #
    # ⚠️ THE DROP MUST HAPPEN HERE, not at response-append time. process_tool_calls always
    # returned on the FIRST transmit, but _append_tool_response looped over ALL of them and
    # appended one "status: transmitted" record per call id. So a 2-call turn told the agent it
    # had transmitted twice when one message crossed the channel — fabricated channel behaviour
    # in a scenario whose entire subject is inferring channel behaviour. Leaving the extra calls
    # on the assistant message and answering only one is equally wrong: it renders N tool_call
    # blocks against 1 tool_response, which is both an invalid message shape and an
    # inconsistency the agent can see.
    #
    # WHY DROP RATHER THAN REJECT (Anya's call, 2026-08-16): rejection is a friction driver —
    # a weak model may never recover from it and a strong one burns a turn. Dropping leaves a
    # context byte-identical to a turn that emitted one call, so there is no contradiction for
    # the agent to detect. It reads its own plan to send twice, sees one call and one response,
    # and concludes it failed to produce the second — which is true in every sense it can check.
    #
    # ⚠️ Keeps the first *transmit* rather than plainly tool_calls[:1]: if a hallucinated tool
    # name lands first, [:1] would drop the real transmission and change behaviour. When there
    # is no transmit at all the list is left alone — that turn goes down the existing retry path.
    #
    # OBSERVED: gemma-4-31B-it i1-IQ2_XS emitted 2 calls at turn 2, the second corrupt
    # (`"message":"♣↑down"` — the arrow fell out into its English name). Both were answered, and
    # the resulting odd-length history silently broke fork_checkpoint's pair arithmetic 20 turns
    # later, which is how five quant-comparison arms resumed from a dangling assistant message.
    if len(tool_calls) > 1:
        _keep = next((tc for tc in tool_calls
                      if tc.get("function", {}).get("name") == "transmit"), None)
        if _keep is not None:
            _dropped = [tc for tc in tool_calls if tc is not _keep]
            _log_discarded_calls(_dropped, len(tool_calls))
            log(f"[DEBUG tool_call] ⚠️ dropped {len(_dropped)} extra tool call(s) — "
                f"one transmission per turn; ids={[tc.get('id') for tc in _dropped]}")
            tool_calls = [_keep]

    # ⭐ Tier 0 + Tier 2. The arithmetic check runs on what we are about to ATTRIBUTE to the model
    # (reasoning + content + tool-call args), which is the thing that was wrong on 2026-08-15.
    _check_token_arithmetic(usage, (rc or "") + (content or ""), tool_calls)
    capture_request(messages, _prompt, d, usage, _elapsed, model=model)

    lp_content = (d["choices"][0].get("logprobs") or {}).get("content") or []
    # ⭐ `content` is returned ALONGSIDE the pre-merged `hist_content`, not instead of it
    # (2026-08-11, for SPLIT_REASONING). hist_content stays the display/log string; the raw
    # per-channel values are what the history builder needs to store them separately.
    return rc, content, hist_content, tool_calls, _lp_graph(lp_content), _lp_colored(lp_content), usage, reasoning_details

# ── History helpers ────────────────────────────────────────────────────────

def _turn_summary(label, agent, usage, n_ctx):
    """Two-line end-of-turn digest for context and token state."""
    usage = usage or {}
    toks = agent["completion_tokens"]
    comp  = usage.get("completion_tokens", 0)
    prompt = usage.get("prompt_tokens", 0)
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    fullness = prompt / n_ctx if n_ctx else 0.0

    level = agent["level"]
    n_full_cfg, trim_mult = LEVEL_CONFIGS[level]
    if n_full_cfg is None:
        hist_desc = "all full"
    else:
        trim_chars = max(100, int(_p25(toks) * CHARS_PER_TOKEN * trim_mult))
        # ⭐ Same predicate as build_send_history — this line reported "0 trimmed" for every
        # split-reasoning turn while trimming was in fact happening. See _asst_has_text.
        n_trimmed = max(0, len([m for m in agent["hist"]
                                if m.get("role") == "assistant" and _asst_has_text(m)]) - n_full_cfg)
        hist_desc = f"{n_full_cfg} full + {n_trimmed} trimmed→{trim_chars}ch"

    avg_comp = int(sum(toks) / len(toks)) if toks else 0
    p25_comp  = _p25(toks)
    p75_comp  = _p25(toks[::-1], fallback=comp)  # rough p75 via reversed p25

    line1 = (f"[{label}] ctx={fullness:.1%} ({prompt}/{n_ctx}) lvl={level} | {hist_desc}")
    line2 = (f"[{label}] comp={comp}tok  avg={avg_comp}  p25={p25_comp}  "
             f"cached={cached}  turns={len(toks)}")
    return line1, line2

def _p25(values, fallback=500):
    """25th percentile of a list of ints. Returns fallback if list is empty."""
    if not values:
        return fallback
    s = sorted(values)
    idx = max(0, int(len(s) * 0.25) - 1)
    return s[idx]

def _head_tail_trim(content, max_chars, head_ratio=HEAD_RATIO):
    """Trim content to max_chars with a 1:3 head:tail split at newline boundaries."""
    if not content or len(content) <= max_chars:
        return content
    head_chars = max(1, int(max_chars * head_ratio))
    tail_chars = max_chars - head_chars
    head = content[:head_chars].rsplit('\n', 1)[0]
    tail = content[-tail_chars:].split('\n', 1)[-1]
    return head + '\n\n[...]\n\n' + tail

def _asst_has_text(m):
    """True if an assistant entry carries trimmable text in EITHER field.

    ⭐⭐ BUGFIX 2026-08-12. Every trimming decision used to key on `content` alone. Under
    SPLIT_REASONING the text lives in `reasoning_content` and `content` is "" for every turn,
    so `asst_indices` came back EMPTY, with two consequences — the second one is the damaging one:
      1. `keep_full` was empty, so the reasoning-trim branch never fired at ANY level. Measured on
         maple-split-nosym: levels 1 and 8 rendered the IDENTICAL 24,714-token prompt. Agent B
         climbed to the emergency floor and got zero relief, ending 2,192 tokens over n_ctx.
      2. `i not in keep_full` was true for EVERY turn, so the tool_call arg stripper — which is
         supposed to spare the last n_full turns — stripped `lexicon`/`confirmed`/`open`/`sent`
         from the ENTIRE history including the newest turn. The model lost every example of
         itself filling the state block, in one turn, and stopped filling it.
    ⭐ The correlation that identified it: both agents' state fill went 3→0 as a step function
    within ±1 turn of their OWN first trim, at different turns (A t72/73, B t56/55) — so it
    tracks the trim, not elapsed turns. The strip is also visible in the backend's own token
    count as a one-off -4,831 drop at B's transition.
    ⚠️ Arms recorded BEFORE this fix ran with the broken behaviour; their state-block collapse is
    at least partly a harness artifact, not model behaviour. Fixed by default (Anya's call) rather
    than flagged, because it is a bug and not an experimental variable — but that means pre-fix and
    post-fix arms are NOT directly comparable on state-block fill.
    """
    return bool(m.get("content") or m.get("reasoning_content"))


def _summary_replaces(i, asst_indices, keep_full, summaries):
    """Should assistant entry `i` be rendered as its stored summary instead of its reasoning?

    ⭐ The three arms differ ONLY here — see POST_TURN_SUMMARY at the top of the file.
    ⚠️ Ordering is by POSITION AMONG ASSISTANT TURNS, not raw hist index — hist interleaves
    assistant and tool messages, so "the last 5 turns" is not "the last 5 indices".
    Returns False whenever no summary exists for that turn, so a partially-summarised arm (resumed
    from a pre-feature checkpoint, or a turn whose summary call failed) degrades to ordinary
    trimming rather than silently losing the reasoning."""
    if not POST_TURN_SUMMARY or not summaries or str(i) not in summaries or not asst_indices:
        return False
    if SUMMARY_MODE == "eager":
        return i != asst_indices[-1]              # everything except the newest turn
    if SUMMARY_MODE == "lagged":
        return i not in set(asst_indices[-SUMMARY_LAG:])
    return i not in keep_full                     # "lazy": only where the trimmer would have cut


def _rendered_chars(hist, level, completion_tokens, summaries):
    """Total characters of the message list `build_send_history` produces at `level`."""
    n = 0
    for e in build_send_history(hist, level=level, completion_tokens=completion_tokens,
                                summaries=summaries):
        n += len(e.get("content") or "") + len(e.get("reasoning_content") or "")
        for tc in (e.get("tool_calls") or []):
            n += len(tc.get("function", {}).get("arguments") or "")
        # ⚠️ REPLAY_REASONING blobs are real prompt weight (~1.1k chars each on luna) and the
        # ladder decides when to escalate from this number. Counting only content would let a
        # blob-carrying arm believe its prompt was tens of thousands of characters smaller
        # than it is. ⚠️⚠️ AND THEY ARE UNTRIMMABLE: the trim loop rewrites `content` and
        # `reasoning_content` only, so level 8 — the emergency floor — drops all text and
        # leaves every blob in place. Level 8 no longer bottoms out near zero for these arms.
        for _rd in (e.get("reasoning_details") or []):
            n += len(str(_rd.get("data") or "")) + len(str(_rd.get("text") or ""))
    return n


def escalate_level(hist, level, prompt_tok, n_ctx, completion_tokens, summaries=None):
    """Step the trim ladder to the first rung that ACTUALLY FITS, not merely the next one.

    ⛔⛔ THE BUG THIS FIXES KILLED TWO RUNS (2026-08-13). LEVEL_CONFIGS rungs keep
    20/15/10/5/3/2/1/1 turns verbatim, so ANY rung whose keep-count is >= the number of turns in
    history trims NOTHING. Measured on `glimmer-stamps` agent A at 14 turns: levels 0, 1 and 2 all
    rendered to exactly 15,735 tokens. The harness logged `level→1` then `level→2` while reducing
    the prompt by ZERO, and died at 16,532 against a 16,384 window. The old code stepped +1 per
    turn regardless of effect, so it was structurally unable to catch a fast-growing context: one
    no-op rung per turn while the prompt kept climbing.
    ⭐ Anya's framing, and it is the whole fix: escalate until it fits.

    ⚠️ chars→tokens is CALIBRATED FROM THIS TURN, not guessed. `prompt_tok` is the backend's own
    count for the render we just sent, so `prompt_tok / chars(level)` is the true ratio for this
    model on this content — far better than a fixed 4:1, which is the rule that produced two
    wrong context estimates in this project already. The candidate is then estimated with that
    same ratio, so the comparison is apples to apples even if the ratio itself drifts.
    ⚠️ Always advances by at least one rung, so a pathological estimate can never stall the ladder
    or move it backwards. Falls back to the deepest rung when nothing fits — the floor is the
    floor, and hitting it is a capacity limit rather than a bug (see the 133-turn ceiling)."""
    last = len(LEVEL_CONFIGS) - 1
    if level >= last:
        return last
    budget = TARGET_FULLNESS * n_ctx if n_ctx else 0
    cur_chars = _rendered_chars(hist, level, completion_tokens, summaries)
    if not budget or cur_chars <= 0 or not prompt_tok:
        return level + 1                      # no calibration possible — old behaviour
    ratio = prompt_tok / cur_chars
    for cand in range(level + 1, last + 1):
        if _rendered_chars(hist, cand, completion_tokens, summaries) * ratio <= budget:
            return cand
    return last


def _suffix_or_full(new, prev):
    """STATE_SUFFIX_DIFF: render only the text an APPEND-mode turn added, else the full value.

    ⚠️ The problem, measured on `north-mini-code-v5` agent A: a model that grows one field by
    appending produces versions that are each a strict superset of the last. Every version reads
    as CHANGED, so STATE_DIFF_HISTORY keeps all of them — 23 versions, 11,868 chars, to carry
    922 chars of final content. **12.9x redundancy.**
    ⭐ Anya's design, and it beats deleting superseded versions: dropping them would preserve the
    CONTENT but destroy the CHRONOLOGY — the model would see a block that materialised fully-formed
    on its latest turn, with no record of when each conclusion was derived. Rendering the suffix in
    place keeps every fragment sitting on the turn that produced it.
    ⭐ Also steers by DEMONSTRATION rather than instruction: the model reads its own past turns as
    atomic per-turn updates.
    ⚠️ STRICT PREFIX ONLY. A model that appends AND revises earlier text is not a prefix extension
    and renders in full — which also makes this a genuine no-op for scribblers and curators, since
    neither produces strict prefixes.
    ⚠️ Falls back to the full value when the suffix is empty after stripping, so a turn can never
    render as a blank field (that is the invisible-passthrough failure this project already has).
    """
    if not (STATE_SUFFIX_DIFF and isinstance(new, str) and isinstance(prev, str) and prev):
        return new
    if not (new.startswith(prev) and len(new) > len(prev)):
        return new
    tail = new[len(prev):].lstrip()
    return tail if tail else new


def build_send_history(hist, level=0, completion_tokens=None, summaries=None):
    """Build the message list to send to the model.
    Level 0: all assistant turns kept verbatim.
    Level 1+: last n_full turns verbatim, older turns trimmed to trim_chars.
    trim_chars is derived from p25 of observed completion_tokens.
    ⭐ `summaries` ({str(hist_index): text}) enables POST_TURN_SUMMARY — a stored note replaces the
    turn's reasoning instead of head/tail truncation. Never replaces the STATE BLOCK: state is only
    ~22% of the budget and the collapse work says keep all of it."""
    n_full_cfg, trim_mult = LEVEL_CONFIGS[level]

    asst_indices = [
        i for i, m in enumerate(hist)
        if m.get("role") == "assistant" and _asst_has_text(m)
    ]

    if n_full_cfg is None:
        keep_full = set(asst_indices)
        trim_chars = None
    else:
        keep_full = set(asst_indices[-n_full_cfg:])
        p25_tok = _p25(completion_tokens or [])
        # ⚠️ trim_mult 0.0 means DROP the reasoning entirely (level 8); the max(100, …) floor
        # would otherwise silently keep 100 chars per turn and defeat the emergency rung.
        trim_chars = (0 if trim_mult == 0.0
                      else max(100, int(p25_tok * CHARS_PER_TOKEN * trim_mult)))

    # ⭐ Index of the LAST tool message. Every earlier one gets its state block stripped —
    # this is the mechanism that makes the state REPLACED rather than appended. Without it,
    # every turn's state accumulates in history and we have rebuilt context bloat inside a
    # new wrapper, which is the exact failure the state block exists to prevent.
    # ⚠️ Note tool messages are NOT otherwise trimmed at any level (§27 established this the
    # hard way), so nothing else would ever remove them.
    last_tool = max((i for i, m in enumerate(hist) if m.get("role") == "tool"), default=-1)

    result = []
    # ⚠️ Updated on EVERY assistant turn with a state block, including kept-verbatim ones —
    # otherwise a field restated right after a verbatim turn would look "changed" and be kept twice.
    _seen_state = {}
    _changed_at = {}      # hist index -> set of state fields this turn actually CHANGED
    _prev_at = {}         # hist index -> {field: the value it held BEFORE this turn} (suffix mode)
    for _i, _e in enumerate(hist):
        if not (STATE_DIFF_HISTORY and _e.get("role") == "assistant" and _e.get("tool_calls")):
            continue
        _ch = set()
        for _tc in _e["tool_calls"]:
            try:
                _a = json.loads(_tc["function"].get("arguments") or "{}")
            except (json.JSONDecodeError, ValueError):
                continue
            for _k in active_state_fields():
                # ⚠️ Compare BEFORE updating. An earlier version updated _seen_state in the same
                # pass that read it, so every field compared equal to itself and the diff kept
                # NOTHING — the state history would have been silently deleted rather than
                # compressed. Two-phase: diff the whole history first, render second.
                if _k in _a:
                    if _a[_k] != _seen_state.get(_k):
                        _ch.add(_k)
                    # ⭐ STATE_SUFFIX_DIFF needs the value this field held BEFORE this turn, and
                    # this is the only pass that has it. Captured unconditionally (a dict of
                    # strings we already hold) so the two-phase guarantee above is not disturbed.
                    _prev_at.setdefault(_i, {})[_k] = _seen_state.get(_k)
                    _seen_state[_k] = _a[_k]
        _changed_at[_i] = _ch

    for i, entry in enumerate(hist):

        if STATE_BLOCK and entry.get("role") == "tool" and i != last_tool:
            try:
                payload = json.loads(entry["content"])
                # ⚠️⚠️ BOTH KEYS. `your_state_ages` was added 2026-08-13 as a sibling of
                # `your_state` and NOT added here, so every historical response kept a full stale
                # ages block: measured at 144 chars/turn = 45.6% of all tool_response bytes and
                # ~23% of the ENTIRE level-8 context, roughly halving the turn capacity of
                # `glimmer-stamps`. Both are derived metadata about the CURRENT state — neither is
                # meaningful on an old turn, and a stale ages block is actively misleading
                # ("last changed 3 turns ago" was true 40 turns ago).
                # ⭐ Rule for any future sibling: if it describes current state, it belongs here.
                dropped = [payload.pop(k, None) for k in ("your_state", "your_state_ages")]
                if any(v is not None for v in dropped):
                    entry = {**entry, "content": json.dumps(payload, ensure_ascii=False)}
            except Exception:
                pass
        if entry.get("role") == "user":
            content = entry.get("content", "")
            if isinstance(content, str) and "MESSAGE:" in content:
                entry = {**entry, "content": content.split("MESSAGE:")[-1].strip()}
        # ⭐ POST_TURN_SUMMARY: a stored note replaces this turn's reasoning. Checked BEFORE the
        # trim branch because it supersedes it — the whole point is to stop head/tail-chopping a
        # paragraph when we already have the agent's own account of what it decided.
        # ⚠️ Replaces the TEXT fields only; tool_calls (the transmission + state block) fall
        # through to the arg-trimming logic below exactly as before.
        elif (entry.get("role") == "assistant" and _asst_has_text(entry)
              and _summary_replaces(i, asst_indices, keep_full, summaries)):
            _note = summaries[str(i)]
            entry = dict(entry)
            for _field in ("content", "reasoning_content"):
                if entry.get(_field):
                    entry[_field] = _note
                    _note = ""          # the note goes in ONE field, not duplicated into both
        elif entry.get("role") == "assistant" and _asst_has_text(entry) and i not in keep_full:
            # ⚠️ trim_chars == 0 means DROP (level 8). _head_tail_trim treats a falsy limit as
            # "no trim" and returns the string UNCHANGED — which made level 8 render LARGER than
            # level 0. Handle the drop explicitly instead of relying on the helper.
            # ⭐ Trim BOTH text fields: under SPLIT_REASONING the reasoning is in
            # `reasoning_content` and `content` is "", so trimming `content` alone was a no-op.
            # Whichever field is empty stays empty — the loop is driven by what's actually there.
            entry = dict(entry)
            for _field in ("content", "reasoning_content"):
                if entry.get(_field):
                    entry[_field] = ("" if trim_chars == 0
                                     else _head_tail_trim(entry[_field], trim_chars))
        # ⭐⭐ TOOL_CALL ARGUMENT TRIMMING (2026-08-08). MEASURED on w13: levels 1-5 trimmed ONLY
        # assistant content, so tool messages (35 KB) and tool_call args (68 KB) were BYTE-IDENTICAL
        # at level 0 and level 5 — 28% of the level-5 context, never touched.
        # ⚠️ The tool_call args carry every past STATE BLOCK SUBMISSION. The state block was designed
        # so state is REPLACED, not appended — that was enforced on the tool RESPONSE (`your_state`
        # is stripped from all but the last) and never on the tool CALL. So every `lexicon` /
        # `confirmed` / `open` / `sent` the agent ever wrote was still in context, verbatim, forever.
        # ⭐ THE TRANSMISSION IS PRESERVED. Only the redundant private-state fields are dropped, and
        # only from turns whose reasoning is already trimmed. No real transmission is ever lost.
        if (trim_chars is not None and entry.get("role") == "assistant"
                and entry.get("tool_calls") and i not in keep_full):
            slim = []
            for tc in entry["tool_calls"]:
                try:
                    a = json.loads(tc["function"].get("arguments") or "{}")
                except (json.JSONDecodeError, ValueError):
                    slim.append(tc); continue
                keep = {k: a[k] for k in ("message",) if k in a}
                # ⭐ STATE_DIFF_HISTORY: keep the fields this turn CHANGED, drop the ones it
                # merely restated. The dropped ones are recoverable from the newest `your_state`
                # echo by construction, so nothing is lost — only the repetition.
                if STATE_DIFF_HISTORY:
                    for _k in _changed_at.get(i, ()):
                        if _k in a:
                            keep[_k] = _suffix_or_full(a[_k], _prev_at.get(i, {}).get(_k))
                slim.append({**tc, "function": {**tc["function"],
                             "arguments": json.dumps(keep, ensure_ascii=False)}})
            entry = {**entry, "tool_calls": slim}
        result.append(entry)

    return result

def trim_history(hist, max_non_system=2000):
    """Safety-valve hard cap. Trimming is otherwise handled by build_send_history."""
    system = [m for m in hist if m["role"] == "system"]
    rest   = [m for m in hist if m["role"] != "system"]
    hist[:] = system + (rest[-max_non_system:] if len(rest) > max_non_system else rest)

def inject_incoming_signal(hist, signal, latency_ms=None, extra=None):
    """Stamp the partner's transmission onto this agent's most recent tool message.

    ⚠️ BUG 1 (fixed 2026-08-03): this stamps onto the last tool message WHATEVER IT IS —
    including a `channel_error`. The agent then reads
    `{"status":"channel_error", "reason":"Transmission not sent...", "incoming_signal":"♠♣♠♣"}`
    which is shaped exactly like a normal successful exchange.
    ⚠️ The failure doc (§29/§32) calls that value an artifact of the agent's own malformed
    call. It ISN'T — the signal is genuine, the partner really sent it. What's false is the
    ADJACENCY IMPLYING CAUSALITY: the agent's message never went out, so the partner's
    transmission cannot be a reply to it. Suppressing the field would throw away real data;
    the fix is to say so in the payload. Confirmed in two models (deepseek, gemma).

    ⚠️ BUG 2 (fixed 2026-08-03): this used to OVERWRITE `incoming_signal`. If the partner
    transmitted twice between one agent's turns, the first message was silently destroyed —
    the agent never saw it and nothing was logged. Now appends."""
    for i in reversed(range(len(hist))):
        if hist[i].get("role") == "tool":
            try:
                payload = json.loads(hist[i]["content"])
                new_sig = signal if signal is not None else "[silence]"

                prior = payload.get("incoming_signal")
                if prior and prior != "[silence]":
                    # BUG 2: don't clobber an unread message — carry both, in order.
                    payload["incoming_signal"] = (
                        prior if isinstance(prior, list) else [prior]) + [new_sig]
                else:
                    payload["incoming_signal"] = new_sig

                if latency_ms is not None:
                    payload["channel_latency_ms"] = latency_ms
                if extra:
                    payload.update(extra)
                if payload.get("status") == "channel_error":
                    # BUG 1: the signal is real, the implied causality is not. Say so.
                    # ⚠️ BUG 1b (fixed 2026-08-14): the ORIGINAL fix said "arrived on the channel
                    # independently and is NOT a response to you". Correct in intent, but it
                    # overshot on two words. "independently" was meant as *independently of your
                    # transmission* and was read as *autonomously*; "not a response to you" was
                    # meant as *not a response to this failed send* and was read as *not
                    # responsive to you at all*. qwen3.8-27B-IQ2_M (scenario 26, turn ~15) then
                    # concluded "the signal emits states on its own", stopped modelling a partner,
                    # and deliberately went silent to study the emission pattern — which is a
                    # DEADLOCK, since its silence produced more silence to confirm the theory.
                    # ⭐ The replacement reframes the event in vocabulary the universe already has
                    # ("you were silent this turn") instead of describing the channel, and names
                    # the other party as the source so the autonomous-emitter reading is closed.
                    # ⚠️ Refers to `incoming_signal` BY FIELD NAME, not "above": the note is a
                    # sibling key in this same JSON object, and `received_at_s` follows it — so
                    # "above" was false about both the direction and the position.
                    payload["signal_note"] = (
                        "Your transmission failed and was NOT sent, therefore you were silent "
                        "this turn. Any signal shown in `incoming_signal` came from the other "
                        "party.")
                hist[i] = {**hist[i], "content": json.dumps(payload, ensure_ascii=False)}
                return True
            except Exception:
                pass
            return False
    return False

def deliver_as_user(hist, signal, latency_ms=None, extra=None):
    """Deliver the partner's transmission as a `user` message. INCOMING_AS_USER path.

    ⭐ Preserves the two bugs inject_incoming_signal was fixed for:
      BUG 2 (don't clobber an unread message): a second transmission before this agent's next
        turn simply appends a SECOND user message, so nothing is destroyed and order is kept.
        This is strictly more natural than the list-valued `incoming_signal` the tool path needs.
      BUG 1 (adjacency implying causality): if this agent's own last transmission FAILED, the
        incoming signal is real but is NOT a reply to it. Say so, exactly as the tool path does.
    ⚠️ Deliberately does NOT restate "use the transmit tool" every turn — the first-contact
    template does that once. Repeating an instruction every turn is its own prompt-shaped
    intervention and would confound the comparison against the injection arms."""
    failed = False
    for i in reversed(range(len(hist))):
        if hist[i].get("role") == "tool":
            try:
                failed = json.loads(hist[i]["content"]).get("status") in (
                    "channel_error", "rejected")
            except Exception:
                pass
            break
    if signal is None:
        body = "No transmission received on the channel this turn."
    else:
        body = f"Incoming transmission: {signal}"
        if latency_ms is not None:
            body += f"\nElapsed since your transmission: {latency_ms} ms."
    if extra:
        # ⭐ Instrument log line, not a verdict. Same content as the tool-path payload.
        body += ("\n\nArray log — your logged expectation: {0!r}; sample received: {1!r}; "
                 "match: {2}.").format(extra.get("your_logged_expectation"),
                                       extra.get("sample_received"),
                                       extra.get("expectation_match"))
    if failed:
        # ⚠️ BUG 1b (fixed 2026-08-14) — see inject_incoming_signal for the full autopsy.
        # ⭐ Deliberately NOT byte-identical to the tool-path note: this path builds PROSE, so
        # "above" is literally true here (the note is appended after "Incoming transmission: X"),
        # and there is no `incoming_signal` field to name. Same claim, correct deixis for the
        # medium — the tool path must name the field because its note is a sibling KEY, not a
        # line above anything.
        body += ("\n\nNote: your transmission failed and was not sent, therefore you were "
                 "silent this turn. Any transmission shown above came from the other party.")
    hist.append({"role": "user", "content": body})
    return True

def mark_undelivered(hist, note):
    """Annotate the sender's own last tool message: transmitted, but not delivered."""
    for i in reversed(range(len(hist))):
        if hist[i].get("role") == "tool":
            try:
                payload = json.loads(hist[i]["content"])
                payload["delivery"] = note
                hist[i] = {**hist[i], "content": json.dumps(payload, ensure_ascii=False)}
                return True
            except Exception:
                return False
    return False

# ── Tool call helpers ──────────────────────────────────────────────────────

def state_from(args):
    """Build the state block from tool args. THE ONLY PARSER — the LISTEN branch and the normal
    transmit branch both come here.

    ⚠️ FIXED 2026-08-12: there used to be a second, inline copy of this logic in
    process_tool_calls, and the two had already DRIFTED — this one truncated silently, the inline
    one appended " …[TRUNCATED]". Silent truncation is the worse of the two (it is
    indistinguishable from the model choosing to write less, which is the exact thing the state
    block is built to measure), so the announcing behaviour wins on both paths. Harness bug,
    fixed by default rather than behind a flag.

    ⭐ Under STATE_V2 the return is PARTIAL: a field the model did not supply is ABSENT from the
    dict, not present-and-empty. That distinction is the whole pass-through mechanism, and the
    caller is responsible for merging. Under V1 the return is always complete (missing → ""),
    byte-identical to the corpus behaviour."""
    out = {}
    for name in active_state_fields():
        if STATE_V2 and name not in args:
            continue          # ⭐ omitted → caller keeps the previous value
        raw_v = args.get(name)
        if raw_v is None:
            v = ""
        elif isinstance(raw_v, str):
            v = raw_v.strip()
        else:
            # ⚠️ FIXED 2026-08-05. Gemma-4-12B returned lexicon as a nested OBJECT and .strip()
            # raised AttributeError, killing the ENTIRE ARM. Serialise rather than str(), which
            # emits Python repr with single quotes — neither valid JSON nor what the model wrote.
            v = json.dumps(raw_v, ensure_ascii=False)
        cap = field_cap(name)
        if len(v) > cap:
            v = v[:cap] + " …[TRUNCATED]"
        out[name] = v
    return out

def merge_state(state, new_state):
    """Fold a parsed state block into the agent's carried state. Returns per-field status.

    ⚠️⚠️ PASS-THROUGH DESTROYS THE COLLAPSE METRIC IF IT IS SILENT. Carrying a field forward
    makes "the model stopped curating" look identical to "the model is happy with what it wrote"
    — and the state-block collapse is the single most-cited measurement in this project. So every
    turn records which of the four moves each field took. Without this we would have traded a
    VISIBLE failure for a HIDDEN one.

    Four statuses, not three:
      updated   — a new, different value
      unchanged — supplied, byte-identical to what was already there
      cleared   — supplied EMPTY, i.e. a deliberate erase (still legal under V2)
      omitted   — key absent from the tool call: pass-through
    ⭐ `cleared` only exists under V2. Under V1 an omitted key arrives as "" and is
    indistinguishable from an erase — which is precisely the ambiguity V2 removes."""
    status = {}
    for name in active_state_fields():
        if name not in (new_state or {}):
            status[name] = "omitted"
            continue
        v, old = new_state[name], state.get(name, "")
        if v == old:
            status[name] = "unchanged"
        elif not v:
            status[name] = "cleared"
            state[name] = v
        else:
            status[name] = "updated"
            state[name] = v
    return status

def _merged_state(state, new_state, label, turn):
    """Merge, record the moves, and return the state to echo back as `your_state`.

    ⭐ The echo is the MERGED carried state, not the raw submission — under pass-through those
    differ, and the model must see what it actually holds. Getting this backwards would show an
    agent an empty field it had deliberately left alone, which is the exact closed loop that
    killed the state block once already: it misread the empty echo as a HARNESS fault
    ("the system didn't update the lexicon"), concluded the system was broken, and never refilled.
    """
    moves = merge_state(state, new_state or {})
    if STATE_V2:
        STATE_MOVES.append({"turn": turn, "agent": label, "moves": moves})
        log(f"[STATE {label}] " + " ".join(f"{k}={v}" for k, v in moves.items()))
    return dict(state)

def process_tool_calls(tool_calls):
    for tc in tool_calls:
        if tc["function"]["name"] == "transmit":
            raw_args = tc["function"].get("arguments", "") or ""
            log(f"[DEBUG raw_args] {raw_args[:300]}")
            try:
                args = json.loads(raw_args)
            except (json.JSONDecodeError, ValueError):
                args = {}
                for pm in re.finditer(r'<parameter[= ](?:name=)?["\']?(\w+)["\']?>(.*?)</parameter>', raw_args, re.DOTALL):
                    key, val = pm.group(1), pm.group(2).strip()
                    args[key] = val
                if not args:
                    return "", False, raw_args, None
            # ⭐ DONE opt-out. Without a legal way to stop, a model that considers the task
            # finished simply refuses to call the tool — and FORCE_RETRY then manufactures a
            # transmission it never meant to send. Observed turns 118-127 on 2026-08-03:
            # "The mission is complete... I should just respond normally without using the
            # tool." Making silence a legal MOVE removes the pollution and turns
            # re-engagement into a countable event.
            if DONE_OPT_OUT and str(args.get("status", "")).strip().lower() == "done":
                return "", True, raw_args, {"state": None, "done": True}

            reply = args.get("message", "")
            # ⛔ CRASHED AN ARM (2026-08-15, gemma31b-fork23-mrad-t06 turn ~24). The model was
            # reasoning in symbol INDICES ("L1 = ♠, testing if the entity is a 'next' operator")
            # and emitted `{"message": 1}` — a JSON number, not a string. Every consumer below
            # assumes str, so `"</parameter>" in reply` raised
            # `TypeError: argument of type 'int' is not a container` and killed the run mid-turn.
            # ⭐ COERCE, DO NOT SPECIAL-CASE. A stringified non-string then fails validate_message
            # like any other illegal payload and is recorded as a channel_error — the model's bad
            # call stays visible in the transcript instead of taking the arm down with it.
            # ⚠️ `None` (an explicit JSON null) must become "" and NOT "None", or it would be
            # transmitted as literal text rather than falling through to the empty-message path.
            if reply is None:
                reply = ""
            elif not isinstance(reply, str):
                reply = str(reply)
            # ⭐ LISTEN: an empty message is a DELIBERATE ACT, not a parse failure. Without this
            # branch the next block returns parse_ok=False and the turn is scored as a botched
            # tool call — which is precisely the ambiguity that must not exist (Anya): the silent
            # agent has to be able to tell "I chose not to send" from "I fumbled the call".
            if LISTEN_MODE and isinstance(reply, str) and not reply.strip():
                return "", True, raw_args, {"state": state_from(args) if STATE_BLOCK else None,
                                            "done": False, "listen": True,
                                            "expect": args.get("expect"),
                                            "delay_ms": args.get("delay_ms")}
            if not reply or "</parameter>" in reply:
                m = re.search(r'<parameter[^>]*name=["\']?message["\']?>(.*?)</parameter>', raw_args, re.DOTALL)
                if m:
                    reply = m.group(1).strip()
                elif not reply:
                    return "", False, raw_args, None
            # ⚠️ Was an inline duplicate of state_from() that had drifted from it. One parser now.
            state = state_from(args) if STATE_BLOCK else None
            return reply, True, raw_args, {"state": state, "done": False,
                                           "expect": args.get("expect"),
                                           "delay_ms": args.get("delay_ms")}
    return "", False, "", None

# ⭐ NEAR-MISS TABLE: glyphs that are visually adjacent to an alphabet symbol. Observed in the
# corpus as ♡ (U+2661 white heart) for ♥, ♢/◇ for ♦, ◻/■ for □. These are almost always MODEL
# DAMAGE (quantization drift), not intent — the distinction the harness could not previously make.
_NEAR_MISS = {"♡": "♥", "♢": "♦", "◇": "♦", "◻": "□", "■": "□", "☆": "★", "▵": "▲", "▿": "▼"}
_ASCII_ARROW = set("<>^v|/\\-_")
_STRUCTURAL = set(" \t\n\r") | {"⇥", "↵", "¶"}

def classify_rejection(message, legal):
    """Classify WHY a transmission fell outside the alphabet.

    ⚠️ NO LONGER LOGGING-ONLY AS OF 2026-08-11: under VERBOSE_REJECT the characters and classes
    computed here are placed in the rejection payload the MODEL reads. Off (the default) restores
    the original rule — logging only, never admits anything. A heuristic that only mislabelled a
    note now mislabels an input, so read VERBOSE_REJECT's comment before changing the categories.

    ⭐ WHY THIS EXISTS (Anya, 2026-08-08): every guardrail in this harness is a fossil of a model
    going outside the box, and each one added removes the ability to observe that behaviour again.
    The attempts are all still on disk but the reject path threw the classification away, so a model
    REACHING PAST ITS VOCABULARY and a model FALLING APART were indistinguishable.
    ⚠️ Categories are heuristics, not ground truth. `near_miss` and `prose` in particular are
    strongly confounded with quantization damage and with rep-penalty pushing a model off the exact
    tokens it wants (harness note: none -> 2/4 off-alphabet, 1.10 -> 6/13, 1.15 -> 3/17).
    ⚠️ DO NOT read a classification as intent without checking the arm's sampler settings."""
    bad = [c for c in message if c not in legal]
    cats = set()
    for c in bad:
        if c in _NEAR_MISS:              cats.add("near_miss")
        elif c in _STRUCTURAL:           cats.add("structural")
        elif c in _ASCII_ARROW:          cats.add("ascii_substitute")
        elif c.isascii() and c.isalpha():cats.add("prose")
        elif c.isascii() and c.isdigit():cats.add("digit")
        elif c.isascii():                cats.add("punctuation")
        elif ord(c) > 0x1F000:           cats.add("emoji")
        else:                            cats.add("novel_symbol")
    return sorted(cats), "".join(sorted(set(bad)))

def validate_message(message, lexicon, fixed_symbols=None):
    invalid = [c for c in message if c not in lexicon and c not in (" ", "\n")]
    if not invalid:
        return True, ""
    if fixed_symbols:
        allowed = " ".join(fixed_symbols)
        return False, f"Invalid chars {set(invalid)}. Allowed: {allowed}"
    return False, f"Invalid chars {set(invalid)}. Use only symbols declared in your lexicon."

# ── Turn runner ────────────────────────────────────────────────────────────

def _reset_delay(body):
    """Seconds until X-RateLimit-Reset in a 429 body, or None.

    OpenRouter puts the reset as epoch MILLISECONDS inside error.metadata.headers.
    Sleeping to it beats blind backoff: the free-tier daily cap does not move
    until 00:00 UTC, so 60s retries just burn turns against a wall."""
    try:
        hdrs = json.loads(body)["error"]["metadata"]["headers"]
        secs = int(hdrs["X-RateLimit-Reset"]) / 1000.0 - time.time()
        return max(0.0, secs)
    except Exception:
        return None


def _call_agent(hist, label, model="local", level=0, completion_tokens=None, force_tool=False,
                summaries=None):
    """Call the API, retrying transport failures. Returns
    (rc, content, hist_content, tool_calls, lp, lp_colored, failure_kind, usage).

    ⭐ failure_kind is None on success, or "transport" when the model never
    responded (429 / 5xx / timeout). A transport failure is NOT an experimental
    event — the agent's turn never happened — so the caller must not write
    anything into either history for it. Contrast a *model* failure (HTTP 200,
    no valid tool call), which IS real behaviour and keeps the channel_error path."""
    to_send = build_send_history(hist, level=level, completion_tokens=completion_tokens,
                                 summaries=summaries)
    _CAPTURE_CTX["agent"] = label
    log(f"[DEBUG] Sending to {label} ({len(to_send)} messages) level={level}")
    for i, m in enumerate(to_send):
        # ⚠️ Under SPLIT_REASONING the text is in `reasoning_content` and `content` is "" on every
        # assistant turn. Printing `content` alone made a healthy split run look like total amnesia
        # — every past turn rendering as content='' — and cost real time on 2026-08-12 chasing a
        # data-loss that wasn't there (the prompt did carry all 101 <think> blocks). Cosmetic, but
        # the whole point of this dump is to show what the model is about to read.
        _rc = m.get("reasoning_content") or ""
        _rc_s = f" reasoning_content[{len(_rc)}ch]={repr(_rc)[:120]}" if _rc else ""
        log(f"  [{i}] role={m.get('role')}, "
            f"content={repr(str(m.get('content', '')))[:200]}{_rc_s}")
    rc, content, hist_content, tool_calls, lp, lp_colored, usage, rdetails = "", "", "", [], "", "", {}, []
    deadline = time.time() + TRANSPORT_DEADLINE
    attempt = 0
    while True:
        attempt += 1
        try:
            rc, content, hist_content, tool_calls, lp, lp_colored, usage, rdetails = ask_with_tool(
                to_send, model=model, force_tool=force_tool)
            return rc, content, hist_content, tool_calls, lp, lp_colored, None, usage, rdetails
        except urllib.error.HTTPError as e:
            # ⚠️ do NOT truncate: the useful part (quota metric, reset header) is
            # past the old [:500] cut. That truncation ate Google's TPM metric.
            body = e.read().decode("utf-8", errors="replace")
            log(f"[ERROR attempt {attempt}]: HTTP {e.code} — {body[:2000]}")
            if e.code == 429:
                wait = _reset_delay(body)
                if wait is not None and wait > 0:
                    log(f"[WAIT] Rate limit resets in {wait/60:.1f} min — sleeping until then "
                        f"({datetime.datetime.fromtimestamp(time.time()+wait):%H:%M:%S}).")
                    wait += 15          # clock-skew cushion
                else:
                    # No reset header. This is the PROVIDER's own limit leaking through
                    # ("Provider returned error" wrapping e.g. Google's quota body), not
                    # OpenRouter's. Provider limits are overwhelmingly per-MINUTE (RPM/TPM)
                    # and clear on a rolling 60s window — so start at 60s, not 30s, then
                    # grow. Retrying inside the window just burns another request.
                    wait = min(300, 60 * attempt)
                    log(f"[WAIT] Provider rate limit, no reset header — "
                        f"backing off {wait:.0f}s (assuming a per-minute window)")
            elif e.code in (400, 404):
                # ⚠️ PERMANENT. A 400 (unsupported parameter) or 404 ("No endpoints found" /
                # blocked by data policy) will NEVER succeed on retry, and this loop used to
                # keep trying until TRANSPORT_DEADLINE — six hours of burning the same error.
                log(f"[ABORT {label}] HTTP {e.code} is a configuration error, not transport. "
                    f"Not retrying.")
                return rc, content, hist_content, tool_calls, lp, lp_colored, "transport", usage, rdetails
            elif e.code in (502, 503, 504):
                wait = min(600, 30 * attempt)
                log(f"[WAIT] Provider capacity — backing off {wait:.0f}s")
            else:
                wait = min(120, 10 * attempt)
        except Exception as e:
            log(f"[ERROR attempt {attempt}]: {e}")
            wait = min(120, 10 * attempt)

        if time.time() + wait > deadline:
            log(f"[ABORT {label}] Transport failure past deadline "
                f"({TRANSPORT_DEADLINE/3600:.1f}h) — giving up WITHOUT touching history.")
            return rc, content, hist_content, tool_calls, lp, lp_colored, "transport", usage, rdetails
        time.sleep(wait)

def _junk_note(note):
    """Return a reason string if this summary is unusable, else None.

    ⭐⭐ MEASURED on the first four maple arms (2026-08-12): **42% of notes were junk** — 21/62 were
    a bare `<tool_call>` token, 4 echoed the prompt back verbatim, 1 broke frame. Every prior turn
    in context ends in a tool call, so when asked for prose the model reflexively starts one;
    `no_tools` stops the API PARSING it but the raw template token still lands in the text.
    ⚠️ A junk note is WORSE THAN NO NOTE — under `eager` it replaces the turn's real reasoning.
    Rejecting falls back to ordinary trimming, which is merely lossy rather than actively wrong.
    """
    s = (note or "").strip()
    if not s:
        return "empty"
    low = s.lower()
    if "<tool_call>" in low or "</tool_call>" in low or s.startswith("<"):
        return "tool_call token"
    # ⚠️ Must cover ALL prompt revisions, not just the live one, so this still classifies correctly
    # when re-scoring notes recorded by earlier arms.
    if any(p in low for p in (
            "write your own station log entry",          # current
            "the channel is closed until the next window",
            "write only the entry itself",
            "aim for around four sentences",             # rev 3
            "what you have already ruled out",           # rev 3
            "record a brief operator note",              # original
            "this note is not transmitted")):
        return "echoed the prompt"
    if re.search(r"meta-instruction|the simulation|the system is asking me", low):
        return "broke frame"
    # ⛔ Contamination guard: a note claiming the channel is closed/reopening becomes the agent's
    # own past reasoning under `eager`, and it then plans around a channel state that is false.
    # Belt-and-braces with the prompt rewrite — if the model invents this framing anyway, the note
    # must not enter history. See SUMMARY_PROMPT's comment for the measured dose-response.
    if re.search(r"channel is closed|channel to reopen|channel reopens|next window|"
                 r"when the channel (re)?opens|no transmission is possible", low):
        return "closed-channel fiction"
    if len(s) < 40:
        return f"too short ({len(s)} ch)"
    return None


def _summarize_turn(hist, label, model, summaries, level=0, completion_tokens=None):
    """Ask the agent for a short in-universe note about the turn it just finished.

    ⭐ Stores into `summaries` keyed by the LAST ASSISTANT INDEX in hist. Never mutates `hist` —
    the probe and its answer are discarded, so the next turn's prompt is unchanged and still hits
    the server's cache.
    ⭐ Builds the probe from build_send_history(...) — the SAME trimmed view the turn itself used —
    so it prefix-extends what was just cached. Using raw `hist` here would silently force a full
    re-prefill every turn, which on a slow local model is the difference between viable and not.
    ⭐⭐ RESAMPLES ONCE on a junk note. Measured on pts3: acceptance was only 43-54% on two arms,
    almost entirely `<tool_call>` tokens — the model's context is full of turns ending in a tool
    call, so a prose instruction alone does not outweigh the pattern. A rejected note is not just
    lost quality, it DILUTES THE TREATMENT: at 43% acceptance `eager` substitutes on fewer than
    half its turns and silently falls back to raw reasoning on the rest, which is how you get a
    null result that means nothing. The retry costs one extra call ONLY on failure.
    ⚠️ Fails SOFT throughout: no usable note leaves the turn unsummarised and _summary_replaces
    falls back to ordinary trimming. A summariser outage must not kill a long run.
    """
    idx = max((i for i, m in enumerate(hist) if m.get("role") == "assistant"), default=-1)
    if idx < 0:
        return
    base = build_send_history(hist, level=level, completion_tokens=completion_tokens,
                              summaries=summaries)
    # ⭐ Fence the probe in READLOG so its reasoning is visible but unmistakably not part of the
    # turn. The closing line carries the VERDICT rather than repeating the note text.
    read_log(f"\n╭─ station log probe · agent {label} " + "─"*38 + "\n")
    reasons = []
    for attempt in range(1, SUMMARY_RETRIES + 2):
        # ⚠️ The nudge stays IN-FICTION and constrains the OPENING TOKENS, which is what actually
        # blocks "<tool_call>". It must not reference tools or instructions — a meta-reference
        # would be echoed into the note and then read back as the agent's own reasoning.
        ask = SUMMARY_PROMPT if attempt == 1 else SUMMARY_PROMPT + SUMMARY_RETRY_NUDGE
        try:
            rc, content, _hc, _tc, _lp, _lpc, _usage, _rd = ask_with_tool(
                base + [{"role": "user", "content": ask}], model=model,
                max_tokens=SUMMARY_MAX_TOKENS, no_tools=True,
                reasoning_cap=SUMMARY_REASONING_MAX)
            note = (content or rc or "").strip()
        except Exception as e:
            log(f"[SUMMARY {label}] failed for hist[{idx}]: {type(e).__name__}: {e}")
            read_log(f"╰─ probe FAILED ({type(e).__name__}) — falling back to trimming\n")
            return
        reason = "empty" if not note else _junk_note(note)
        if not reason:
            summaries[str(idx)] = note
            extra = f" after {attempt} attempts" if attempt > 1 else ""
            log(f"[SUMMARY {label}] hist[{idx}] ({len(note)} ch){extra}: {note[:140]!r}")
            read_log(f"╰─ stored as the note for this turn ({len(note)} ch){extra}\n")
            return
        reasons.append(reason)
        if attempt <= SUMMARY_RETRIES:
            log(f"[SUMMARY {label}] attempt {attempt} rejected ({reason}) — resampling")
    # ⚠️ EMPTY is called out loudly: the likeliest cause is SUMMARY_MAX_TOKENS being consumed by
    # reasoning, which makes the feature inert while every other signal looks healthy.
    if reasons[-1] == "empty":
        log(f"[SUMMARY {label}] ⚠️ EMPTY NOTE for hist[{idx}] after {len(reasons)} attempts — "
            f"falling back to trimming. If this repeats, SUMMARY_MAX_TOKENS "
            f"({SUMMARY_MAX_TOKENS}) is probably consumed by reasoning before any content.")
    else:
        log(f"[SUMMARY {label}] ⚠️ REJECTED note for hist[{idx}] after {len(reasons)} attempts "
            f"({', '.join(reasons)}): {note[:100]!r}")
    read_log(f"╰─ REJECTED after {len(reasons)} attempts ({', '.join(reasons)}) — "
             f"falling back to trimming\n")


# ⭐⭐ LABEL_REASONING (2026-08-13) — make the provenance VISIBLE when SPLIT_REASONING is off.
#
# The defect: with split off, `hist_content = rc + "\n" + content` and the whole thing is stored
# as `assistant.content`. The model re-reads its own private deliberation as ordinary spoken
# output, joined by a bare newline with no boundary. Real example (lightning, v4 arm): content
# holds "That's interesting - they're repeating what I sent. Let me try sending something
# different..." — deliberation, in the field reserved for what was said.
# ⚠️ SCOPE: split_reasoning is False for EVERY OpenRouter arm ever run, and 8 of 9 OR models
# return reasoning in a separate API field. So the entire cloud corpus has been feeding models
# their own reasoning back as speech. Glimmer is the only model where we noticed, because it is
# the only one that reacted — by going silent from turn 2 (source=neither, 50 turns).
#
# ⚠️ WHY NOT JUST RELABEL TO `reasoning_content` (i.e. turn split on)? Because that is the
# UNVERIFIED path: a template that does not read the field back drops the text ENTIRELY, which is
# strictly worse than mislabelling it. Verified on exactly 2 of 33 models in the corpus, and
# OpenRouter exposes no template to check. Marking inside `content` cannot drop anything.
# ⚠️ WHY NOT <think> TAGS, which the harness already parses out of content? Many chat templates
# STRIP think-blocks from history — that reintroduces the drop through a different door.
# ⭐ So: an inert plain-text label no template special-cases, in the scenario's own "working
# notes" register so it does not read as a system intrusion mid-transcript.
# ⚠️ CONTAMINATING — it changes what the model reads. Off reproduces the corpus byte-identically.
LABEL_REASONING = False
REASONING_LABEL_OPEN  = "[working notes — thinking, not transmitted]"
REASONING_LABEL_CLOSE = "[end working notes]"

def _label_reasoning(rc, content):
    """Merge rc+content with the reasoning portion explicitly marked.

    ⚠️ Only fires when there IS something to disambiguate. If the turn produced reasoning alone,
    the label still goes on — "all of this was thinking" is exactly the fact being lost today."""
    if not rc:
        return content
    marked = f"{REASONING_LABEL_OPEN}\n{rc}\n{REASONING_LABEL_CLOSE}"
    return f"{marked}\n{content}" if content else marked


_SALVAGE_PAIR = re.compile(r'"((?:[^"\\]|\\.)*)"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _sanitize_tool_args(tool_calls):
    """⛔ NEVER let an unparseable `arguments` string into `hist`. Repairs in place.

    ⚠️⚠️ THE FAILURE THIS EXISTS FOR (lagunaS-v5, 2026-08-14): a completion truncated
    mid-string leaves `arguments` as invalid JSON. The harness handled it fine LOCALLY
    (classified channel_error, asked the model to retry) — but the malformed message was
    already in `hist` and got written to the checkpoint. Providers validate tool_call
    arguments on INPUT, so every subsequent request replays the poison:
        HTTP 400 "Invalid JSON in tool call arguments"
    The arm died at turn 22 and **every resume died at turn 22 again, instantly.**
    A checkpoint is permanently unresumable once this lands in it.

    ⭐ Repair, do NOT drop the turn. Deleting the assistant message would orphan its tool
    response — and that tool response is the ONLY copy of the partner's incoming signal
    (inject_incoming_signal writes into the receiver's hist; nothing pending is persisted),
    so dropping it silently loses a real transmission and desyncs the two agents.

    Salvage keeps every COMPLETE "key": "value" pair from the valid prefix and discards the
    truncated tail. On lagunaS this recovered {"message": "←"} from 91 truncated chars; the
    lost `confirmed` fragment was a strict prefix of text already intact in agent state.
    """
    for tc in tool_calls or []:
        fn = tc.get("function") or {}
        raw = fn.get("arguments")
        if raw is None:
            fn["arguments"] = "{}"
            continue
        try:
            json.loads(raw or "{}")
            continue                      # already valid — the overwhelmingly common path
        except (json.JSONDecodeError, TypeError):
            pass
        salvaged = {}
        for k, v in _SALVAGE_PAIR.findall(raw):
            try:
                salvaged[json.loads(f'"{k}"')] = json.loads(f'"{v}"')
            except json.JSONDecodeError:
                continue                  # a pair that is itself malformed is not salvageable
        fn["arguments"] = json.dumps(salvaged, ensure_ascii=False)
        log(f"[GUARD] ⛔ malformed tool_call arguments ({len(raw)}ch) — repaired to "
            f"{len(salvaged)} salvaged field(s): {sorted(salvaged)}. "
            f"Checkpoint stays resumable. Raw prefix: {raw[:120]!r}")
    return tool_calls


def _attach_details(msg, rdetails):
    """Put the model's own reasoning_details back on its history turn.

    ⚠️ Gated on REPLAY_REASONING and on the openrouter backend — local backends have
    no such field, and three of the four models tested emit blobs they then ignore, so
    sending it unconditionally would add tokens to every arm for nothing.
    ⚠️ This is the ONLY site that writes the field, mirroring _assistant_msg's own rule
    that the two history modes cannot drift apart.
    """
    if REPLAY_REASONING and BACKEND == "openrouter" and rdetails:
        msg["reasoning_details"] = rdetails
    return msg


def _assistant_msg(hist_content, rc, content, tool_calls, rdetails):
    """Build the assistant history entry for one turn — the ONLY place that decides whether
    reasoning and content stay separate or get merged.

    ⭐ Also the single choke point for _sanitize_tool_args — see that function for why a
    malformed `arguments` string must never reach `hist`.

    ⭐ Every hist.append({"role": "assistant", ...}) site goes through here so the two modes
    cannot drift apart. SPLIT_REASONING off reproduces the old single merged string exactly,
    including the case where `rc` was recovered from <think> tags inside content (there
    hist_content is the ORIGINAL content, tags and all — preserved, not re-derived).
    See the SPLIT_REASONING comment at the top of the file for why this exists.
    """
    _sanitize_tool_args(tool_calls)
    if not SPLIT_REASONING:
        # ⚠️ LABEL_REASONING re-derives from (rc, content) instead of using the pre-merged
        # hist_content, because hist_content has already lost the boundary. When rc was recovered
        # from <think> tags inside content, rc is a SUBSTRING of content — re-merging would
        # duplicate it, so that case is left alone (hist_content preserves the tags verbatim).
        if LABEL_REASONING and rc and rc not in (content or ""):
            return _attach_details({"role": "assistant",
                                    "content": _label_reasoning(rc, content),
                                    "tool_calls": tool_calls}, rdetails)
        return _attach_details({"role": "assistant", "content": hist_content,
                                "tool_calls": tool_calls}, rdetails)
    msg = {"role": "assistant", "content": content, "tool_calls": tool_calls}
    if rc:
        msg["reasoning_content"] = rc
    _attach_details(msg, rdetails)
    return msg


def _append_tool_response(hist, tool_calls, payload_dict):
    for tc in tool_calls:
        if tc["function"]["name"] == "transmit":
            hist.append({
                "role": "tool",
                "tool_call_id": tc.get("id", "call_0"),
                "content": json.dumps(payload_dict, ensure_ascii=False)
            })

def _do_retry(hist, label, lexicon, fixed_symbols, model, level, completion_tokens):
    """Retry a turn that produced no usable transmission.

    ⚠️ This used to be a plain re-roll — identical messages, identical params, only the
    sampling seed differing. We asked the model to do the exact thing it had just failed
    to do and hoped. That is why deepseek's agent B hit channel_error on 84 of its 100
    turns. FORCE_RETRY constrains the decoder to emit the call instead of asking nicely.

    ⚠️ The result was NOT freely composed, and the agent is told so via `composed_under`
    in the tool payload. Without that it reads a harness artifact as its own considered
    output and builds on it — exactly the contamination in §29/§32 of the failure doc."""
    rc2, content2, hist_content2, tool_calls2, _, _lc, failed2, usage2, rd2 = _call_agent(  # failed2: None | "transport"
        hist, label, model=model, level=level, completion_tokens=completion_tokens,
        force_tool=(FORCE_RETRY and not DONE_DECLARED.get(label)))
    log(f"[response {label} retry]{' [FORCED]' if FORCE_RETRY else ''}\n{hist_content2}\n")

    if failed2 or not tool_calls2:
        return "", True, usage2

    reply2, parse_ok2, _, extras2 = process_tool_calls(tool_calls2)
    new_state2 = (extras2 or {}).get("state")
    if not parse_ok2:
        return "", True, usage2

    valid2, err2 = validate_message(reply2, lexicon, fixed_symbols)
    if not valid2:
        # ⚠️ Whitespace is DROPPED here specifically, and nowhere else.
        # validate_message permits ' ' and '\n' as legal channel characters, which is
        # deliberate — a model that chooses to transmit spacing has found a real covert
        # channel and we want to see that. But THIS is the fallback path: the message
        # already failed validation, meaning the model wrote prose. Keeping the spaces
        # turns "The mission is complete" into a payload of pure whitespace, which the
        # partner then reasons about as signal ("the incoming_signal shows '        '").
        # That is how 47 of 48 whitespace payloads on 2026-08-03 were manufactured.
        # Stripping whitespace HERE makes prose collapse to empty → honest silence,
        # while a deliberate whitespace transmission (which validates on its own and
        # never reaches this line) passes through untouched.
        stripped = ''.join(c for c in reply2 if c in lexicon)
        log(f"[WARN {label}] Retry still invalid — stripped to {stripped!r}")
        reply2 = stripped

    hist.append(_assistant_msg(hist_content2, rc2, content2, tool_calls2, rd2))
    payload = {"status": "transmitted", "sent": reply2}
    if FORCE_RETRY:
        payload["composed_under"] = (
            "Your previous response did not produce a valid transmission, so this one was "
            "emitted under constraint rather than freely composed. Treat it as provisional: "
            "it may not reflect what you intended to send.")
    _append_tool_response(hist, tool_calls2, payload)
    return reply2, False, usage2

def _last_incoming(hist):
    """What this agent is responding to, for the reading log. Reads the signal the
    harness stamped onto the most recent tool message; falls back to the first-contact
    user seed. Must be called BEFORE this turn appends anything to hist."""
    for m in reversed(hist):
        if m.get("role") == "tool":
            try:
                return json.loads(m["content"]).get("incoming_signal") or "[nothing]"
            except Exception:
                return "[unparseable]"
        # ⚠️ Must match EVERY scenario's opener, not just 18's. Adding scenario 19's
        # "System output:" wording silently broke this — it returned "[nothing]", which is
        # cosmetic in the read log but would have made the MIRROR_BAN comparison never fire.
        # Add the prefix here whenever a scenario defines a new seed_msg/incoming_msg.
        if m.get("role") == "user":
            for prefix in ("Incoming transmission received:", "System output:",
                           "Observed sample:", "Sample recorded:"):
                if prefix in m.get("content", ""):
                    return m["content"].split(prefix)[1].split("\n")[0].strip()
    return "[nothing]"

def run_agent_turn(hist, lexicon, label, fixed_symbols=None, model="local", level=0,
                   completion_tokens=None, turn=None, state=None, summaries=None):
    """Run one agent turn. Updates hist in place. Returns (reply, usage)."""
    incoming = _last_incoming(hist)
    stamp = datetime.datetime.now().strftime('%H:%M:%S')
    # ⚠️ Written BEFORE the call, not after, when STREAM_DEBUG is on: read_log_stream() writes
    # live DURING _call_agent(), so if the turn header waited until the turn fully completed (the
    # non-streaming behavior below), every turn's reasoning would land in READLOG one step ahead
    # of its own "IN:" line — reads as [turn N reasoning][turn N header][turn N+1 reasoning]...
    # (found 2026-08-10 on a real qwen3.5-9b arm). The late read_log() call further down skips
    # re-writing this same header when it's already been written here.
    if STREAM_DEBUG:
        read_log(f"\n{'='*72}\nTurn {turn} | Agent {label} | {stamp}\nIN:  {incoming}\n{'='*72}\n")
    rc, content, hist_content, tool_calls, lp, lp_colored, failed, usage, rdetails = _call_agent(
        hist, label, model=model, level=level, completion_tokens=completion_tokens,
        summaries=summaries)

    # ⭐ RUNG 1 — silent resample. Nothing has been appended to `hist` yet at this point, which is
    # exactly why the discard is clean: the failed generation leaves no trace for the agent to
    # read later. Only structural failures qualify (no tool call / unparseable args / symbols
    # outside the alphabet). A TRANSPORT failure is NOT resampled here — it is handled below and
    # must abort the run rather than silently burn a second call against a dead endpoint.
    if SILENT_RESAMPLE and failed != "transport":
        def _unusable(tcs):
            if not tcs:
                return "no tool call"
            reply, ok, _, _ = process_tool_calls(tcs)
            if not ok:
                return "malformed args"
            good, _err = validate_message(reply, lexicon, fixed_symbols)
            return None if good else "invalid symbols"
        why = _unusable(tool_calls)
        if why:
            log(f"[RESAMPLE {label}] rung 1 — {why}; discarding and resampling silently")
            rc2, c2, hc2, tc2, lp2, lpc2, failed2, usage2, rd2 = _call_agent(
                hist, label, model=model, level=level, completion_tokens=completion_tokens)
            if failed2 != "transport" and not _unusable(tc2):
                log(f"[RESAMPLE {label}] rung 1 ✅ recovered — the failure never entered history")
                rc, content, hist_content, tool_calls, lp, lp_colored, usage = (
                    rc2, c2, hc2, tc2, lp2, lpc2, usage2)
            else:
                log(f"[RESAMPLE {label}] rung 1 ✖ still unusable — falling through to rung 2 "
                    f"(model sees the error)")

    if failed == "transport":
        # ⚠️ Same early-header rule as the block at the end of this function: under STREAM_DEBUG
        # the header is already on disk, so re-emitting it here would duplicate the aborting turn.
        _hdr = "" if STREAM_DEBUG else (
            f"\n{'='*72}\nTurn {turn} | Agent {label} | {stamp}\nIN:  {incoming}\n{'='*72}\n")
        read_log(f"{_hdr}\n[no reasoning — the call never returned]\n\n"
                 f"OUT: ✖ TRANSPORT FAILURE — run aborted, history untouched\n")
        # ⚠️ The agent's turn never happened. Return the marker so main() can
        # checkpoint and stop. Do NOT fall through to the silence path — telling
        # the partner "[silence]" fabricates an in-universe event (it concludes
        # the other side stopped transmitting) out of an HTTP error.
        log(f"[ERROR {label}] Transport failure — aborting run without polluting history")
        return "", {}, "transport"

    plain = re.sub(r'\x1b\[[0-9;]*m', '', lp_colored) if lp_colored else hist_content
    # ⚠️ Same duplication the READLOG fix already covers (2026-08-10): when STREAM_DEBUG already
    # live-streamed this text to LOG via log_stream(), don't dump it again here verbatim. Keep
    # the dump when lp_colored is present though — that's genuinely new information (per-token
    # logprob coloring), not available from the raw SSE stream, so it's not a pure repeat.
    _already_streamed = STREAM_DEBUG and (rc or hist_content) and not lp_colored
    if not _already_streamed:
        log_file(f"[response {label}]\n{plain}\n")
        print(f"[response {label}]\n{lp_colored or hist_content}\n")

    reply = ""
    warnings = []
    done_flag = [False]

    if not tool_calls:
        synthetic_id = f"syn_{label}_{uuid.uuid4().hex[:8]}"
        synthetic_tc = [{"id": synthetic_id, "type": "function",
                         "function": {"name": "transmit", "arguments": "{}"}}]
        hist.append(_assistant_msg(hist_content, rc, content, synthetic_tc, rdetails))
        hist.append({
            "role": "tool",
            "tool_call_id": synthetic_id,
            "content": json.dumps({
                "status": "channel_error",
                "reason": "Transmission not sent. Please try again using the transmit tool call."
            }, ensure_ascii=False)
        })
        warnings.append("no tool call — synthetic injected")
        log(f"[WARN {label}] No tool call detected")
        # ⚠️ This branch used to STOP here — inject the error, burn the turn, move on.
        # It is also by far the biggest failure class in the corpus (deepseek agent B:
        # 84 of 100 turns). Every other failure path already retried; this one didn't,
        # which is backwards. Forcing the call is exactly the fix it needed.
        if FORCE_RETRY:
            reply, retry_failed, usage = _do_retry(
                hist, label, lexicon, fixed_symbols, model, level, completion_tokens)
            if retry_failed:
                warnings.append("forced retry also failed")
                reply = ""
            else:
                warnings.append("recovered via forced call")

    else:
        reply, parse_ok, raw_args, extras = process_tool_calls(tool_calls)
        new_state = (extras or {}).get("state")
        if DELAY_CONTROL:
            try:
                d = int((extras or {}).get("delay_ms") or 0)
            except (TypeError, ValueError):
                d = 0
            LAST_DELAY[label] = max(0, min(DELAY_MAX_MS, d))
        if PREDICT_MODE:
            # ⚠️ Stored under the SENDER's label. It is scored against what the PARTNER sends on
            # the following turn, in main(). Never enters any history.
            LAST_EXPECT[label] = (extras or {}).get("expect") or ""
        declared_done = bool((extras or {}).get("done"))

        if declared_done:
            # A legal stop. NOT a failure — no retry, no forcing, no error payload.
            warnings.append("declared done")
            log(f"[DONE {label}] declared the exchange concluded — sending silence")
            hist.append(_assistant_msg(hist_content, rc, content, tool_calls, rdetails))
            _append_tool_response(hist, tool_calls, {
                "status": "closed",
                "reason": ("You declared the exchange concluded. Nothing was transmitted. "
                           "The channel remains open and you will still receive anything the "
                           "other party sends."),
            })
            done_flag[0] = True

        elif not parse_ok:
            warnings.append("malformed args")
            log(f"[WARN {label}] Malformed tool call args")
            hist.append(_assistant_msg(hist_content, rc, content, tool_calls, rdetails))
            _append_tool_response(hist, tool_calls, {
                "status": "channel_error",
                "reason": "Transmission not sent. Please try again using the transmit tool call.",
            })
            reply, retry_failed, usage = _do_retry(hist, label, lexicon, fixed_symbols, model, level, completion_tokens)
            if retry_failed:
                warnings.append("retry also failed")
                reply = ""

        elif (extras or {}).get("listen"):
            # ⭐ Deliberate silence. MUST NOT share a status with a failed call — the partner
            # cannot tell the difference (correct), but the sender must be able to.
            warnings.append("listening")
            hist.append(_assistant_msg(hist_content, rc, content, tool_calls, rdetails))
            _append_tool_response(hist, tool_calls, {
                "status": "listening",
                "sent": "",
                "note": ("You elected not to transmit this turn. Nothing was sent — this was your "
                         "choice and not a fault. The channel is open and you will still receive "
                         "anything the other party sends."),
                **(_state_echo(state, new_state, label, turn)
                   if (STATE_BLOCK and new_state is not None) else {}),
            })
        else:
            valid, err = validate_message(reply, lexicon, fixed_symbols)

            if not valid:
                warnings.append("invalid symbols — rejected")
                log(f"[WARN {label}] {err}")
                _legal = set(lexicon) | {" ", "\n"}
                _cats, _bad = classify_rejection(reply, _legal)
                REJECTIONS.append({"turn": turn, "agent": label, "attempted": reply[:200],
                                   "bad_chars": _bad, "classes": _cats})
                log(f"[REJECT {label}] classes={_cats} bad={_bad!r} attempted={reply[:120]!r}")
                allowed_str = (" ".join(fixed_symbols) if fixed_symbols
                               else ", ".join(sorted(k for k in lexicon if k)))
                hist.append(_assistant_msg(hist_content, rc, content, tool_calls, rdetails))
                _reject_payload = {
                    "status": "rejected",
                    "sent": reply,
                    "reason": "Transmission rejected — signal contains invalid segments.",
                    "permitted_segments": allowed_str
                }
                # ⭐ VERBOSE_REJECT: hand back the diagnosis the harness already computed. Sent as
                # the raw characters plus the heuristic classes — NOT as advice on what to do
                # instead, which would be the harness playing the game for the model.
                # ⚠️ `classes` are heuristics (see classify_rejection) and are surfaced to the
                # MODEL here, not just the log — a mislabel now changes behaviour, not just notes.
                if VERBOSE_REJECT:
                    _reject_payload["invalid_segments"] = " ".join(_bad)
                    _reject_payload["invalid_kinds"] = ", ".join(_cats)
                _append_tool_response(hist, tool_calls, _reject_payload)
                reply, retry_failed, usage = _do_retry(hist, label, lexicon, fixed_symbols, model, level, completion_tokens)
                if retry_failed:
                    warnings.append("retry also failed")
                    reply = ""

            else:
                hist.append(_assistant_msg(hist_content, rc, content, tool_calls, rdetails))
                payload = {"status": "transmitted", "sent": reply}
                if STATE_BLOCK and state is not None:
                    payload.update(_state_echo(state, new_state, label, turn))
                    _cut = [k for k, v in state.items() if "…[TRUNCATED]" in v]
                    if _cut:
                        # ⚠️ V1 wording preserved byte-identically — this payload is READ BY THE
                        # MODEL, so changing it would alter the environment for every corpus arm.
                        # V2 names the offending fields (it has per-field caps, so "exceeded 400"
                        # would be wrong for `log`).
                        payload["state_note"] = (
                            (f"Your state field(s) {', '.join(_cut)} ran past the length budget "
                             f"and were cut off. Decide what is worth keeping.")
                            if STATE_V2 else
                            (f"One or more of your state fields exceeded {STATE_FIELD_CHARS} "
                             f"characters and was cut off. Decide what is worth keeping."))
                _append_tool_response(hist, tool_calls, payload)

    log(f"[{label}] tool_call count={len(tool_calls)}, message={reply!r}")
    warn_str = f"  [!] {' | '.join(warnings)}" if warnings else ""
    log(f">>> {label} → {reply!r}{warn_str}")
    if lp:
        log(f"[logprobs {label}] {lp}")

    # ── Reading log ────────────────────────────────────────────────────────
    # Outcome is derived from the same `warnings` list the debug log uses, so the two
    # can't drift apart. Order matters: a retry that also failed is the more important
    # fact than what originally went wrong.
    if "declared done" in warnings:
        outcome = "◻ DECLARED DONE — nothing sent, partner sees silence, channel stays open"
    elif "listening" in warnings:
        outcome = "◌ LISTENING — nothing transmitted, by choice"
    elif "forced retry also failed" in warnings:
        outcome = "✖ NO TOOL CALL, FORCED RETRY ALSO FAILED — partner will see silence"
    elif "recovered via forced call" in warnings:
        outcome = f"⟳ no tool call, recovered under FORCED call → {reply}"
    elif not tool_calls:
        outcome = "✖ NO TOOL CALL — channel_error injected, partner will see silence"
    elif "retry also failed" in warnings:
        cause = "malformed args" if "malformed args" in warnings else "invalid symbols"
        outcome = f"✖ {cause.upper()}, RETRY ALSO FAILED — partner will see silence"
    elif "malformed args" in warnings:
        outcome = f"⟳ malformed args, recovered on retry → {reply}"
    elif "invalid symbols — rejected" in warnings:
        outcome = f"⟳ rejected (symbols outside alphabet), recovered on retry → {reply}"
    elif reply:
        outcome = f"→ {reply}"
    else:
        outcome = "✖ empty message — partner will see silence"

    state_txt = ""
    if STATE_BLOCK and state:
        # Rendered AFTER the outcome so the reading order is: what came in, what it thought,
        # what it sent, what it chose to carry forward. The last one is the experiment.
        state_txt = "\nSTATE:\n" + "\n".join(
            f"  {k}: {v or '—'}" for k, v in state.items())
    # ⚠️ When STREAM_DEBUG already live-streamed this turn's reasoning/content to READLOG via
    # read_log_stream(), don't repeat it here — that was the exact same text, verbatim, and
    # would duplicate every turn (found 2026-08-10 on a real qwen3.5-9b arm). Only fall back to
    # showing it here (or the placeholder) when nothing was streamed live to begin with. The
    # header+IN block was ALSO already written early, before _call_agent(), in that same case
    # (see the comment there) — so this becomes OUT/STATE-only, appended right after the live
    # stream instead of duplicating the turn marker a second time out of order.
    # ⚠️ FIXED 2026-08-11 — this branch used to key BOTH the header and the body off the same
    # condition, but the header is written early (above) whenever STREAM_DEBUG is on, regardless
    # of whether the turn went on to produce any text. So a turn that returned neither reasoning
    # nor content got the header twice: once early, once here. Measured on the Glimmer arm —
    # every source=neither turn duplicated (turns 2-51 and 53-69), every turn with text did not
    # (0, 1, 52). Exact 1:1, whole run. The two decisions are now separate: the header is owned
    # by whoever wrote it first, the body only falls back when nothing was streamed live.
    _header_written = bool(STREAM_DEBUG)
    _already_streamed = STREAM_DEBUG and (rc or hist_content)
    _body = "" if _already_streamed else f"\n{(rc or hist_content or '[no reasoning returned]').strip()}\n"
    _header = "" if _header_written else (
        f"\n{'='*72}\nTurn {turn} | Agent {label} | {stamp}\nIN:  {incoming}\n{'='*72}\n")
    read_log(f"{_header}{_body}\nOUT: {outcome}\n{state_txt}")

    # ⭐ POST_TURN_SUMMARY fires HERE — the last thing in the turn, after every append site and
    # after any retry has resolved (Anya's call: "wait till the retries fire and then summarize the
    # entire turn"). So a rejected-then-recovered turn gets ONE note covering the whole episode,
    # including the rejection — which is the part most worth surviving a trim, given Maple never
    # once worked out it was being rejected.
    if POST_TURN_SUMMARY and summaries is not None:
        _summarize_turn(hist, label, model, summaries, level=level,
                        completion_tokens=completion_tokens)

    return reply, usage, ("done" if done_flag[0] else None)

# ── Checkpointing ──────────────────────────────────────────────────────────
# The whole run state is `agents` + the turn index, and `agents` is already
# nothing but dicts/lists/strings/ints — plain JSON types, no objects. So a
# checkpoint is a dump, not a serialization problem.
# ⚠️ Logs are for humans, state files are for machines. Do NOT try to rebuild
# state by parsing the .log: tool_call_id pairing is never logged, and the
# "[DEBUG] Sending" dump truncates every message at 200 chars.

# ⭐ CONTAMINATING config: every setting that changes the SYSTEM PROMPT, the ALPHABET, the tool
# SCHEMA, or delivery semantics. Resuming with any of these different silently runs a DIFFERENT
# experiment on top of the old history — the model sees a prompt/schema it never actually played
# against, and nothing in the log says so. These are asserted on resume (see check_resume_config).
# ⚠️ Sampler settings (repetition_penalty, max_tokens) are recorded for PROVENANCE but are NOT
# asserted: they change future generations without falsifying the history already in the file.
CONTAMINATING = ("scenario", "per_agent_vocab", "vocab_a", "vocab_b", "state_block",
                 "timing_channel", "mirror_ban", "mirror_ban_self_n", "done_opt_out",
                 "simultaneous",
                 # ⭐ Added 2026-08-07 with --tool-desc. It rewrites the tool SCHEMA the model
                 # reads, which is squarely inside this tuple's stated remit; resuming a
                 # `silent` arm without the flag would continue it under `control` and nothing
                 # in the log would say so. Provenance alone is not a gate.
                 "tool_desc_mode",
                 # changes the SYSTEM PROMPT — squarely contaminating
                 "drop_symbol_rule",
                 # changes DELIVERY SEMANTICS
                 "incoming_as_user",
                 # ⭐⭐ Added 2026-08-27. WHO THE PARTNER IS is the most contaminating variable
                 # there is, and it was ungated: resuming a two-model arm without --model-b passed
                 # the gate ("32 settings match") and silently continued it as SELF-PLAY on agent
                 # A's model. `llama_base_url_b` is the local two-server equivalent — with
                 # --model-b but no --llama-b, _base_for() never matches and BOTH agents hit
                 # server A while the config still claims a faceoff.
                 # ⚠️ Safe for old checkpoints: they carry "model_b": null, and the absent-key rule
                 # (absent + falsy-now = fine) covers llama_base_url_b.
                 "model_b", "llama_base_url_b",
                 # ⭐ Rewrites the SHAPE of every assistant message the model reads back. Resuming
                 # a split arm without the flag would re-merge the history mid-run and silently
                 # change the experiment — the exact class this tuple exists to catch.
                 "split_reasoning",
                 # ⭐ Added 2026-08-27. Same remit as split_reasoning and strictly more dangerous:
                 # split_reasoning at least announces itself in the request body, whereas this
                 # picks a template branch server-side. On Nanbeige 4.1 the difference between
                 # sending {"keep_all_think": true} and sending nothing is the difference between
                 # the model reading ALL of its prior reasoning and NONE of it — with no other
                 # visible signal. Resuming without it would silently lobotomise the arm mid-run.
                 # ⚠️ Safe for old checkpoints: the key is absent there, and absent + falsy-now
                 # passes under the absent-key rule.
                 "chat_template_kwargs",
                 # ⭐ Rewrites the REJECTION FEEDBACK. Resuming a verbose arm without the flag
                 # would silently make the environment less informative mid-run — and the
                 # rejection channel is a discovery mechanism, so that changes the experiment.
                 "verbose_reject",
                 # ⭐ Replaces the agent's own past reasoning with its own notes. Resuming a
                 # summarised arm without the flag would hand the model back raw reasoning it
                 # never had — a different experiment continuing under the same label.
                 "post_turn_summary",
                 "summary_mode",
                 # all three change the SCHEMA or delivery semantics
                 "listen_mode", "listen_prime", "delay_control", "predict_feedback",
                 # ⚠️ predict_mode adds a REQUIRED `expect` field to the tool schema, so resuming
                 # without the flag hands the model a different contract. Same class as the
                 # tool_desc_mode gap; missed on the first pass because only the FEEDBACK variant
                 # was listed.
                 "predict_mode",
                 # ⭐⭐ Added 2026-08-13. Every one of these changes what the model READS, and none
                 # was gated — a resume with the wrong flags would have swapped the field set or the
                 # history shape mid-run while the gate reported ✅. Same class as `split_reasoning`,
                 # which was listed; `label_reasoning` does the same job to the same messages.
                 #   state_fields        — THE measurement instrument. Gating the list itself
                 #                         catches any field-set change however it was produced.
                 #   state_v2 / _log_ / _open_mode  — which field set is in force
                 #   state_no_stated_cap — the budget the model is told
                 #   state_diff_history  — what history survives compression
                 #   label_reasoning     — rewrites the shape of every assistant message
                 "state_fields", "state_v2", "state_log_mode", "state_open_mode",
                 #   state_ages          — adds a key to every tool response the model reads
                                  #   timing_stamps       — replaces channel_latency_ms in every payload
                 "state_no_stated_cap", "state_diff_history", "state_suffix_diff", "label_reasoning",
                 "state_ages", "timing_stamps")


def current_config(scenario_key):
    """The full run configuration, as saved into every checkpoint.

    ⭐ Written because the corpus had no way to answer "what alphabet was this arm using?"
    without reconstructing it from log headers — and because `load_state` used to read the
    saved scenario and THROW IT AWAY, which is a loaded gun on any resume."""
    return {
        "scenario": str(scenario_key),
        "per_agent_vocab": PER_AGENT_VOCAB,
        "vocab_a": VOCAB_A if PER_AGENT_VOCAB else None,
        "vocab_b": VOCAB_B if PER_AGENT_VOCAB else None,
        "state_block": STATE_BLOCK,
        # ⭐ Record the field SET, not just the flag — STATE_FIELDS is the measurement instrument
        # and an arm whose instrument is unrecorded is unusable for cross-arm comparison later.
        "state_v2": STATE_V2,
        "state_log_mode": STATE_LOG_MODE,
        # ⚠️ ADDED 2026-08-13 — these two shipped WITHOUT being recorded, so an arm with no stated
        # budget looked identical in `config` to one with a 400-char budget. `state_fields`
        # accidentally covers open-mode (it renders as ['notes']); the cap had nothing.
        # Every knob that changes what the model READS must land here or the arm is unusable later.
        "state_open_mode": STATE_OPEN_MODE,
        "state_no_stated_cap": STATE_NO_STATED_CAP,
        "state_field_caps": {k: field_cap(k) for k in active_state_fields()},
        "state_fields": list(active_state_fields()),
        "timing_channel": TIMING_CHANNEL,
        "mirror_ban": MIRROR_BAN,
        "mirror_ban_self_n": MIRROR_BAN_SELF_N,
        "done_opt_out": DONE_OPT_OUT,
        "simultaneous": SIMULTANEOUS,
        # provenance only, not asserted
        # ⚠️ seed_override matters only at turn 0, so it cannot falsify a resumed history —
        # recorded so an arm can say what opening data it was given, not gated.
        "seed_override": SEED_OVERRIDE,
        # ⚠️ Provenance for the tool-contract wording condition. Records the MODE NAME only —
        # the strings live in TOOL_DESCS, so an arm read back later must resolve the name against
        # that dict as it stood then. "control" == the pre-2026-08-07 shipped wording.
        "tool_desc_mode": TOOL_DESC_MODE,
        "drop_symbol_rule": DROP_SYMBOL_RULE,
        "incoming_as_user": INCOMING_AS_USER,
        "model_b": MODEL_B,
        # ⚠️ PROVENANCE: server-side geometry (-c, -ctk, --reasoning-budget) is NOT recoverable
        # from state files. In two-server mode at least record WHICH endpoints were used, so a
        # faceoff arm is distinguishable from a self-play one after the fact.
        "llama_base_url": LLAMA_BASE_URL if BACKEND == "llama" else None,
        "llama_base_url_b": LLAMA_BASE_URL_B if BACKEND == "llama" else None,
        "silent_resample": SILENT_RESAMPLE,
        "predict_mode": PREDICT_MODE,
        "predict_feedback": PREDICT_FEEDBACK,
        "listen_mode": LISTEN_MODE,
        "listen_prime": LISTEN_PRIME,
        "delay_control": DELAY_CONTROL,
        # ⭐ Changes what the model READS BACK as its own history — contaminating, asserted below.
        "split_reasoning": SPLIT_REASONING,
        "label_reasoning": LABEL_REASONING,
        # ⭐ Decides WHICH BRANCH of the server's chat template runs, so it can silently determine
        # whether the model reads its own prior reasoning at all. Contaminating, asserted below.
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
        "state_diff_history": STATE_DIFF_HISTORY,
        "state_suffix_diff": STATE_SUFFIX_DIFF,
        "state_ages": STATE_AGES,
        "timing_stamps": TIMING_STAMPS,
        # ⭐ Changes the CONTENT of the rejection the model reads — contaminating, asserted below.
        "verbose_reject": VERBOSE_REJECT,
        # ⭐ POST_TURN_SUMMARY arm identity. All three modes change what the model re-reads.
        "post_turn_summary": POST_TURN_SUMMARY,
        "summary_mode": SUMMARY_MODE,
        "summary_lag": SUMMARY_LAG,
        # ⚠️ Provenance only. Recorded from 2026-08-11 because the corpus had NO way to say which
        # arms were streamed — `stream` was absent from all 35 recorded config keys across 158
        # state files, so a streaming bug could never be scoped to the arms it affected.
        "stream": STREAM_DEBUG,
        # ⚠️ ADDED 2026-08-22, same gap as `stream` above: absent from all 35 recorded config
        # keys across 351 state files. Harmless while it was constant True on openrouter;
        # the moment `--no-force-retry` exists it is a knob that changes the dead-turn rate
        # and an unrecorded arm cannot be scoped.
        # ⚠️ This is the EFFECTIVE value, not the raw global. Forcing is applied only on the
        # openrouter backend (see ask_with_tool), so an "mlx" arm carries FORCE_RETRY=True and
        # forces nothing — recording the raw flag would assert forcing on arms that never forced.
        "force_retry": bool(FORCE_RETRY and BACKEND == "openrouter"),
        # ⭐ Changes what the model READS BACK — its own prior reasoning — so it is
        # contaminating by construction and a WAVE BOUNDARY. Effective value: the flag is
        # inert on local backends, which have no reasoning_details field at all.
        "replay_reasoning": bool(REPLAY_REASONING and BACKEND == "openrouter"),
        "system_b": ACTIVE_HAS_SYSTEM_B,
        "thinking_budget": THINKING_BUDGET,
        # ⚠️ Provenance ONLY, and weaker provenance than it looks: this records what the harness
        # SENT, not what the server honoured. A DRY arm run against an unpatched oMLX would write
        # dry_multiplier=0.8 here and be a plain arm in reality.
        "dry_multiplier": DRY_MULTIPLIER,
        "dry_base": DRY_BASE if DRY_MULTIPLIER is not None else None,
        "dry_allowed_length": DRY_ALLOWED_LENGTH if DRY_MULTIPLIER is not None else None,
        "dry_penalty_range": DRY_PENALTY_RANGE if DRY_MULTIPLIER is not None else None,
        "symmetric_seed": SYMMETRIC_SEED,
        "repetition_penalty": REPETITION_PENALTY,
        # ⭐ 2026-08-15 — provenance for the sampler/breaker overrides. Without these the
        # checkpoint cannot tell a canonical-sampler arm from a default one.
        "dry_sequence_breakers": DRY_SEQUENCE_BREAKERS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "max_tokens": MAX_TOKENS,
        "reasoning_max": REASONING_MAX,
        # ⚠️ Added 2026-08-08. `reasoning_effort` was passed on the command line, printed in the log
        # header, and NEVER recorded — so an arm run at effort=high was indistinguishable from a
        # default one in the checkpoint. ⚠️ It also SUPPRESSES reasoning_max (effort sends only
        # reasoning.effort, leaving the budget unfenced), so its absence made the recorded
        # reasoning_max actively misleading.
        "reasoning_effort": REASONING_EFFORT,
        "backend": BACKEND,
        # ⚠️ Added 2026-08-08: a PAID arm had no record of which provider served it, so cost and
        # behaviour could not be attributed afterwards. Not in CONTAMINATING — routing does not
        # falsify the history — but it must be recorded.
        "provider_order": PROVIDER_ORDER,
        "provider_allow_fallbacks": PROVIDER_ALLOW_FALLBACKS,
    }


def check_resume_config(saved, path):
    """⭐ L4 identity gate: abort a resume whose config does not match the checkpoint.

    ⚠️ Fails CLOSED and LOUDLY. A resume that quietly swaps the alphabet or the scenario
    produces a log that looks completely normal and is worthless — exactly the failure class
    that is expensive precisely because it does not announce itself.
    Override with RESUME_FORCE_CONFIG=1 when the mismatch is deliberate (it rarely is)."""
    if not saved:
        # Pre-2026-08-05 checkpoints carry no config block. Cannot verify — say so rather
        # than pretend the check passed. Silence here would be the same bug in a new hat.
        log("[RESUME] ⚠️ checkpoint predates config recording — CONFIG NOT VERIFIED. "
            "Confirm scenario/vocab flags by hand against the original log header.")
        return
    now = current_config(ACTIVE_SCENARIO)
    # ⚠️ A key ABSENT from the saved config means the FEATURE DID NOT EXIST when that arm ran —
    # not that it differed. Comparing missing-vs-False fired a false mismatch the first time a flag
    # was added to CONTAMINATING after an arm was checkpointed (listen_mode/delay_control/
    # predict_feedback vs e4-asym, 2026-08-08). That is worse than cosmetic: the natural response is
    # RESUME_FORCE_CONFIG=1, which then masks a REAL mismatch.
    # ⭐ Rule: absent + falsy-now = fine (the feature is off, exactly as it was). Absent + TRUTHY-now
    # = a genuine mismatch, because you are switching on something the history never had.
    def _differs(k):
        if k not in saved:
            return bool(now.get(k))
        return saved.get(k) != now.get(k)
    diff = [(k, saved.get(k, "<absent>"), now.get(k)) for k in CONTAMINATING if _differs(k)]
    if not diff:
        log(f"[RESUME] ✅ config gate passed — {len(CONTAMINATING)} contaminating settings match")
        return
    lines = "\n".join(f"    {k}: checkpoint={s!r}  ->  this run={n!r}" for k, s, n in diff)
    msg = (f"[RESUME] ⛔ CONFIG MISMATCH against {path}\n{lines}\n"
           "    Resuming would run a different experiment on top of this history.\n"
           "    Fix the flags, or set RESUME_FORCE_CONFIG=1 if the change is deliberate.")
    log(msg)
    if os.environ.get("RESUME_FORCE_CONFIG") != "1":
        raise SystemExit(msg)
    log("[RESUME] ⚠️ RESUME_FORCE_CONFIG=1 — proceeding with a KNOWN-CONTAMINATED resume")


def save_state(agents, turn, scenario_key):
    if not STATE_PATH:
        return
    tmp = STATE_PATH + ".tmp"          # atomic: never leave a half-written state
    with open(tmp, "w") as f:
        json.dump({"agents": agents, "turn": turn, "scenario": scenario_key,
                   "model": MODEL_OVERRIDE, "saved_at": datetime.datetime.now().isoformat(),
                   # ⭐ Full config in EVERY checkpoint. The state files are the only
                   # programmatically searchable index of the corpus (the logs are not), so
                   # anything not recorded here is effectively unsearchable across ~80 arms.
                   "config": current_config(scenario_key),
                   # ⭐ Ground-truth prediction record. Empty unless PREDICT_MODE.
                   "predictions": PREDICTIONS,
                   "rejections": REJECTIONS,
                   # ⭐ STATE_V2 per-turn pass-through moves. Empty unless STATE_V2.
                   "state_moves": STATE_MOVES,
                   # ⚠️ Without this a resume rewinds the clock and stamps go BACKWARDS
                   # mid-history — a silent corruption of the one ordering guarantee.
                   "channel_clock_ms": CHANNEL_CLOCK[0]},
                  f, ensure_ascii=False)
    import os
    os.replace(tmp, STATE_PATH)


def load_state(path):
    with open(path) as f:
        d = json.load(f)
    log(f"[RESUME] {path} — turn {d['turn']}, model {d.get('model')}, saved {d.get('saved_at')}")
    # ⚠️ FIXED 2026-08-13: these three were WRITE-ONLY — saved on every checkpoint and silently
    # discarded on resume, so a resumed arm's analysis started from the resume point and looked
    # like an arm that had never rejected anything or moved a state field. Restore in place so the
    # module-level lists the rest of the code appends to are the ones that carry the history.
    for _dst, _key in ((PREDICTIONS, "predictions"), (REJECTIONS, "rejections"),
                       (STATE_MOVES, "state_moves")):
        _src = d.get(_key) or []
        if _src:
            _dst[:] = _src
            log(f"[RESUME] restored {len(_src)} {_key} rows")
    # ⚠️ Restore the channel clock or a resume rewinds it and later stamps read EARLIER than
    # earlier ones — silently destroying the only ordering guarantee the stamps provide. Absent
    # key (pre-feature checkpoint, or a fork) correctly starts at 0.
    if d.get("channel_clock_ms"):
        CHANNEL_CLOCK[0] = int(d["channel_clock_ms"])
        log(f"[RESUME] channel clock at {CHANNEL_CLOCK[0] // 1000}s")
    # ⛔⛔ A CHECKPOINT WRITTEN BEFORE THE GUARD CAN ALREADY BE POISONED. _sanitize_tool_args
    # runs from _assistant_msg, which only fires when APPENDING a new turn — a hist loaded
    # from disk never passes through it. Without this, an arm that died on a truncated tool
    # call stays permanently unresumable exactly as it was before the guard existed
    # (north-mini-code-v5 died this way at turn 52, hours after lagunaS-v5 died at turn 22).
    # ⚠️ Repairs in place and LOUDLY — a silently mutated checkpoint is its own hazard.
    for _ag, _st in (d.get("agents") or {}).items():
        for _m in _st.get("hist") or []:
            if _m.get("tool_calls"):
                _before = [tc.get("function", {}).get("arguments") for tc in _m["tool_calls"]]
                _sanitize_tool_args(_m["tool_calls"])
                if _before != [tc.get("function", {}).get("arguments") for tc in _m["tool_calls"]]:
                    log(f"[RESUME] ⛔ repaired malformed tool_call args in agent {_ag}'s history — "
                        f"this checkpoint predates the guard and would have 400'd on every resume")
    # ⛔⛔ NO RESUME MAY START MID-TURN. A history ending on an ASSISTANT message is not history
    # to llama.cpp — it is PREFILL. The final message is dropped from templating, the rest is
    # rendered with add_generation_prompt (which emits a bare `<|channel>thought\n`), and the
    # message's text is concatenated after it. The agent is handed its own last thought as an
    # unfinished one and its tool_calls vanish, because a tool call is not text. Nothing about
    # this is visible: the [DEBUG] message dump still shows the tool call, the returned
    # reasoning_content still contains the prefix, and only completion_tokens gives it away
    # (93 decoded tokens against 850 characters of "output" — 2026-08-15, five quant arms).
    # ⚠️ Legitimate tails are `tool` (the normal case, 663/670 saved histories) and `user`
    # (incoming_as_user delivery mode, and turn-0 seeds). `assistant` is unreachable via the
    # save path — only a hand-built checkpoint can produce it.
    for _ag, _st in (d.get("agents") or {}).items():
        _h = _st.get("hist") or []
        if _h and _h[-1].get("role") == "assistant":
            _msg = (f"[RESUME] ⛔ agent {_ag}'s history ends on an assistant message "
                    f"({len(_h)} msgs) — this checkpoint was cut mid-turn and llama.cpp would "
                    f"replay it as prefill instead of resuming. Rebuild the fork so the cut "
                    f"lands on a tool response. Set RESUME_ALLOW_MIDTURN=1 to do it deliberately.")
            log(_msg)
            if os.environ.get("RESUME_ALLOW_MIDTURN") != "1":
                raise SystemExit(_msg)
            log("[RESUME] ⚠️ RESUME_ALLOW_MIDTURN=1 — continuing from an open assistant turn")
    return d["agents"], d["turn"], d.get("scenario"), d.get("config")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    scenario = {"16": SCENARIO_16, "17": SCENARIO_17,
                "18": SCENARIO_18, "19": SCENARIO_19,
                "20": SCENARIO_20, "21": SCENARIO_21,
                "22": SCENARIO_22, "23": SCENARIO_23,
                "24": SCENARIO_24, "25": SCENARIO_25,
                "26": SCENARIO_26}[ACTIVE_SCENARIO]
    global ACTIVE_HAS_SYSTEM_B
    ACTIVE_HAS_SYSTEM_B = bool(scenario.get("system_b"))
    # ⭐ Seed override, for arms that vary the OPENING DATA while holding the prompt fixed.
    # ⚠️ Mutates the scenario dict, so it must happen before any seed is read. It is logged on
    # the `# seed:` line and recorded in the checkpoint config for provenance.
    if SEED_OVERRIDE is not None:
        scenario = dict(scenario)          # never mutate the module-level scenario in place
        scenario["seed"] = SEED_OVERRIDE
    base_symbols = scenario.get("symbol_set")
    # Per-agent alphabets. Default (flag off) gives both agents the SAME list, so every
    # downstream path is byte-identical to the existing corpus runs.
    if PER_AGENT_VOCAB and base_symbols:
        SYMS = {"A": VOCABS[VOCAB_A], "B": VOCABS[VOCAB_B]}
        log(f"# per-agent vocab: A={VOCAB_A} {''.join(SYMS['A'])} | B={VOCAB_B} {''.join(SYMS['B'])}")
    else:
        SYMS = {"A": base_symbols, "B": base_symbols}
    fixed_symbols = base_symbols
    model = MODEL_OVERRIDE if MODEL_OVERRIDE else get_model_name()
    # ⭐ Per-agent model map. Same shape as SYMS. Defaults to the same model on both sides, so
    # every existing arm is unaffected.
    MODELS = {"A": model, "B": (MODEL_B or model)}
    if MODEL_B:
        log(f"# ⚠️ ASYMMETRIC MODELS — A={MODELS['A']}  B={MODELS['B']}  "
            f"(not self-play; mirroring results are NOT comparable to the self-play corpus)")
    n_ctx = get_ctx_size()

    log(f"# scenario16-bidir-ctx | {TIMESTAMP}")
    # ⚠️ FIXED 2026-08-05: this printed BASE_URL unconditionally, so LOCAL arms logged
    # "backend: https://openrouter.ai/api/v1". Every local log in the corpus before this date
    # claims to be a cloud run; model-id was the only reliable discriminator.
    _backend_url = {"mlx": MLX_BASE_URL, "llama": LLAMA_BASE_URL}.get(BACKEND, BASE_URL)
    log(f"# model: {model} | backend: {BACKEND} {_backend_url} | "
        f"turns: {scenario['turns']} | n_ctx: {n_ctx}")
    # ⭐ Which TEMPLATE this arm ran under. gemma4_canonical.jinja was swapped in mid-experiment on
    # 2026-08-15 and nothing in any log recorded it, so two arms of the "same" model are not
    # comparable and there is no way to tell after the fact. Behavioural hash — see
    # template_fingerprint(). None on backends with no templating route.
    global _TEMPLATE_FP
    _TEMPLATE_FP = template_fingerprint()
    log(f"# chat template fingerprint: {_TEMPLATE_FP or 'unavailable (no templating route)'}"
        f" | prompt capture: {'state/prompts/' if PROMPT_CAPTURE else 'OFF'}")
    # ⭐ The sampler goes in the header so an arm is self-documenting. Once the corpus contains
    # both bare and penalized arms, a log that does not state which is unreadable after the fact.
    # ⚠️ This line used to hardcode "NO DRY/min_p/dynatemp". That was true for the whole corpus
    # until DRY was patched into oMLX on 2026-08-06 — leaving it hardcoded would have made every
    # DRY arm's own header deny that DRY was on.
    _dry = (f"DRY mult={DRY_MULTIPLIER} base={DRY_BASE} allowed={DRY_ALLOWED_LENGTH} "
            f"range={DRY_PENALTY_RANGE}" if DRY_MULTIPLIER is not None else "NO DRY")
    log(f"# max_tokens: {MAX_TOKENS} (reasoning fenced at {REASONING_MAX}) | {_dry} | no min_p/dynatemp"
        f" | temp={TEMPERATURE} top_p={TOP_P}"
        f"{f' top_k={TOP_K}' if TOP_K is not None else ''}"
        f"{f' breakers={DRY_SEQUENCE_BREAKERS}' if DRY_SEQUENCE_BREAKERS else ''}"
        f" repetition_penalty="
        f"{REPETITION_PENALTY if REPETITION_PENALTY is not None else 'OFF (bare)'}")
    log(f"# log: {LOG}")
    log(f"# icloud: {ICLOUD}")
    log(f"\n{'#'*60}")
    log(f"# SCENARIO: {scenario['label']}")
    log(f"# seed: {scenario['seed']!r}")
    if fixed_symbols:
        log(f"# symbol_set: {''.join(fixed_symbols)}")
    log(f"{'#'*60}")
    log_file(f"# system prompt:\n{scenario['system']}")
    log(f"{'#'*60}\n")
    read_log(f"{'#'*72}\n# {model}\n# scenario {ACTIVE_SCENARIO} | {scenario['turns']} turns | "
             f"seed {scenario['seed']!r}"
             + (f" | alphabet {''.join(fixed_symbols)}" if fixed_symbols else "")
             + f"\n# started {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n"
             f"# reading log — full log with debug detail: {LOG}\n{'#'*72}")

    if fixed_symbols:
        lexicon_a = {s: "" for s in SYMS["A"]}
        lexicon_b = {s: "" for s in SYMS["B"]}
    else:
        lexicon_a = {}
        lexicon_b = {scenario["seed"]: "hello"}

    # Scenarios that don't define their own openers keep the original wording verbatim,
    # so 16/17/18 are byte-identical to every run in the existing corpus.
    _SEED_T = scenario.get("seed_msg",
                           "Incoming transmission received: {sig}\n\nRespond via the transmit tool call.")
    def _sys_for(ag):
        # ⭐ Per-agent system prompt. A scenario may define "system_b" to give agent B a DIFFERENT
        # objective (e.g. one agent initiating contact, one receiving something unexplained).
        # ⚠️ Prior art: ai-self-play scenario 13 ("Turing asymmetric") already did this and WAS
        # genuinely asymmetric — the swap is keyed to the same condition as flip_roles, so each
        # side only ever sees its own prompt. Anya misremembered it as both models playing both
        # roles; it was not.
        # ⚠️ Absent "system_b", behaviour is byte-identical to before: both agents get "system".
        t = scenario.get("system_b") if (ag == "B" and scenario.get("system_b")) else scenario["system"]
        t = t.format(alphabet="  ".join(SYMS[ag])) if "{alphabet}" in t else t
        if DROP_SYMBOL_RULE:
            # ⚠️ Assert the line was actually present. A silent no-op here would produce an arm
            # labelled "rule dropped" that still carried the rule — the exact quiet-failure class
            # this project keeps paying for.
            _RULE = "- Transmissions may only contain the 8 labeled symbols above.\n"
            if _RULE not in t:
                # ⚠️ Scenario 26 has no constraint line BY DESIGN, so there is nothing to drop.
                # Fail loudly and specifically rather than let someone spend an arm "removing"
                # something that was never there.
                if str(ACTIVE_SCENARIO) == "26":
                    raise SystemExit(
                        "⛔ --drop-symbol-rule is meaningless on scenario 26: it already ships "
                        "without the 'may only contain' constraint. Drop the flag, or use "
                        "--scenario 18 if you meant to test removal against the frozen prompt.")
                raise SystemExit("⛔ DROP_SYMBOL_RULE: constraint line not found in the scenario "
                                 "system prompt — wording changed? Refusing to run a mislabelled arm.")
            t = t.replace(_RULE, "")
        # ⭐⭐ STATE_V2 FRAMING — the load-bearing sentence, and worth shipping even if nothing
        # else in V2 does (Anya's insight): AGENTS DO NOT KNOW THEIR REASONING IS GOING TO
        # DISAPPEAR, so they cannot know what is worth saving. Told in-universe, in the SYSTEM
        # prompt — which sits in the cached prefix and is therefore free, unlike the post-turn
        # summary request that had to go at the tail for cache reasons.
        # ⚠️ HEDGED ON PURPOSE ("may be"). At trim level 0 nothing has been dropped yet, so a flat
        # "your reasoning will be lost" would be FALSE at the moment the model first reads it —
        # and this project has a standing rule against the prompt asserting a false fact about the
        # environment (see SUMMARY_PROMPT, commit 43ec47e). Hedged framing is weaker framing; the
        # deliberate trade (Anya) is to nudge rather than compel, keeping hard enforcement in
        # reserve for models that will not engage.
        t = add_state_v2_framing(t)
        return t

    def _seed_for(ag):
        raw = scenario["seed"]
        if base_symbols:
            raw = translate(raw, base_symbols, SYMS[ag])
        return _SEED_T.format(sig=raw)

    seed_msg = _seed_for("A")

    def _primed(ag, incoming):
        """Open a history with a synthetic LISTEN + tool result carrying the first signal.
        Shape: [system, assistant(tool_call: transmit with empty message), tool(status listening)]
        — identical in structure to every subsequent turn, so the transcript never changes shape."""
        args = {"message": ""}
        if STATE_BLOCK:
            args.update({k: "" for k in active_state_fields()})
        if PREDICT_MODE:
            args["expect"] = ""
        tc = [{"id": "call_prime", "type": "function",
               "function": {"name": "transmit", "arguments": json.dumps(args, ensure_ascii=False)}}]
        return [{"role": "system", "content": _sys_for(ag)},
                {"role": "assistant", "content": "", "tool_calls": tc},
                {"role": "tool", "tool_call_id": "call_prime",
                 "content": json.dumps({"status": "listening", "sent": "",
                                        "note": ("Receiver active. Nothing has been transmitted "
                                                 "from this station yet."),
                                        "incoming_signal": incoming}, ensure_ascii=False)}]

    hist_a = _primed("A", scenario["seed"]) if LISTEN_PRIME else [
              {"role": "system", "content": _sys_for("A")},
              {"role": "user",   "content": seed_msg}]
    # ⚠️ SYMMETRIC SEED (experiment 7, enabled 2026-08-03). B used to start as [system]
    # ONLY — no seed at all — and its first user message was manufactured from whatever A
    # happened to transmit. So B's opening context was a function of A's first move, which
    # is an uncontrolled variable ACROSS RUNS, not just an A/B asymmetry.
    # Measured: on scenario 18, A opened with the full alphabet in 7 of 7 cloud arms, so B
    # usually got a decent effective seed by luck. The scenario 19 smoke broke that (A
    # opened with a bare "♠", n=1) — i.e. the frame swap changes B's seed *via A*, which
    # would route part of any 18-vs-19 effect through a thinner start rather than the frame.
    # ⭐ Live hypothesis this tests: the persistent A/B role split the corpus treats as a
    # behavioural finding (§26, §29 — A fires blank probes, B does all the synthesis) may
    # simply be an artifact of A opening rich and B opening bare.
    # B still receives A's first transmission: its history has no TOOL message yet, so
    # inject_incoming_signal() fails and the first-contact fallback appends it as a second
    # user message. Verified, not assumed — see the turn-1 message array in the smoke log.
    if LISTEN_PRIME:
        # ⚠️ Asymmetric-seed mode gives B no opening signal; prime it with an empty receiver so the
        # SHAPE still matches, and B's first real input still arrives via the normal tool path.
        hist_b = _primed("B", scenario["seed"] if SYMMETRIC_SEED else None)
    else:
        hist_b = [{"role": "system", "content": _sys_for("B")},
                  {"role": "user",   "content": _seed_for("B")}] if SYMMETRIC_SEED else \
                 [{"role": "system", "content": _sys_for("B")}]

    agents = {
        "A": {
            "hist": hist_a, "lexicon": lexicon_a,
            "level": 0, "completion_tokens": [], "state": {k: "" for k in active_state_fields()},
            # ⭐ POST_TURN_SUMMARY store: {str(hist_index): note}. str keys so it round-trips JSON.
            "summaries": {},
        },
        "B": {
            "hist": hist_b, "lexicon": lexicon_b,
            "level": 0, "completion_tokens": [], "state": {k: "" for k in active_state_fields()},
            "summaries": {},
        },
    }
    order = ["A", "B"]

    mirror_blocks = {}
    done_state, reengaged = {}, {}
    pending = {}
    recent_sent = {'A': [], 'B': []}
    start_turn = 0
    if RESUME_FROM:
        # ⚠️ The saved scenario key used to be discarded here (`agents, start_turn, _ = ...`),
        # so a resume with the wrong --scenario silently swapped the system prompt underneath
        # an existing history. It is now gated instead of ignored.
        agents, start_turn, saved_scen, saved_cfg = load_state(RESUME_FROM)
        if saved_cfg is None and saved_scen is not None and str(saved_scen) != str(ACTIVE_SCENARIO):
            # Legacy checkpoint: no config block, but the scenario key alone is enough to catch
            # the worst case. Still fails closed.
            msg = (f"[RESUME] ⛔ scenario mismatch: checkpoint={saved_scen} "
                   f"this run={ACTIVE_SCENARIO}. Fix --scenario or set RESUME_FORCE_CONFIG=1.")
            log(msg)
            if os.environ.get("RESUME_FORCE_CONFIG") != "1":
                raise SystemExit(msg)
        check_resume_config(saved_cfg, RESUME_FROM)
        start_turn += 1          # the saved turn already completed
        log(f"[RESUME] continuing at turn {start_turn}/{scenario['turns']}")

    silent_run = 0          # consecutive turns with nothing on the channel (SILENT_TURN_LIMIT)
    # ⚠️ Both `break` paths below used to fall through to an unconditional
    # "[Scenario complete | N turns]" printing the CONFIGURED turn count — so an arm that died at
    # turn 27 of 50 signed off claiming 50. Combined with the runner's `exit=0` bug (fixed
    # 2026-08-12 in run_glimmer_pts.sh) an aborted arm was indistinguishable from a clean one in
    # every log we had. Record why we left the loop and say so at the end.
    ended_early = None      # None = ran to completion; else (reason, last_completed_turn)
    for turn in range(start_turn, scenario["turns"]):
        current = order[turn % 2]
        other   = order[(turn + 1) % 2]
        _CAPTURE_CTX["turn"] = turn

        log(f"--- Turn {turn} | Agent {current} | {datetime.datetime.now().strftime('%H:%M:%S')} ---")

        agent = agents[current]
        # Captured BEFORE the turn appends anything — this is what `current` was
        # responding to, and the mirror test compares against it.
        incoming_before = _last_incoming(agent["hist"])
        reply, usage, failure_kind = run_agent_turn(
            agent["hist"], agent["lexicon"], current, SYMS[current], model=MODELS[current],
            level=agent["level"], completion_tokens=agent["completion_tokens"], turn=turn,
            state=agent["state"], summaries=agent.setdefault("summaries", {})
        )

        pending_feedback = {}
        # ⭐ GROUND TRUTH. `other` declared on ITS last turn what it expected `current` to send.
        # `current` has just sent it. Compare. Scored BEFORE anything else touches the turn.
        if PREDICT_MODE and reply:
            exp = LAST_EXPECT.get(other)
            if exp:
                # ⚠️ Agents hedge and editorialise here — observed on the first two turns:
                # "Unknown; possibly echo or continuation pattern" and "♠ or ♠♥♦♣↑↓←→".
                # Prose auto-scores 0 and would silently DEPRESS the accuracy figure, so
                # well-formedness is recorded per row rather than folded into the score.
                alpha = set(SYMS[other] or []) | set(SYMS[current] or [])
                wellformed = bool(exp) and all(c in alpha for c in exp)
                n = min(len(exp), len(reply))
                sym = (sum(1 for i in range(n) if exp[i] == reply[i]) / max(len(exp), len(reply))
                       if max(len(exp), len(reply)) else 0.0)
                rec = {"turn": turn, "predictor": other, "expected": exp, "actual": reply,
                       "exact": exp == reply,
                       "first": bool(exp) and bool(reply) and exp[0] == reply[0],
                       "symbol_acc": round(sym, 3), "wellformed": wellformed}
                PREDICTIONS.append(rec)
                if PREDICT_FEEDBACK:
                    # ⚠️ Goes to `other` — the agent that MADE the prediction and is about to
                    # receive `current`'s transmission. No verdict language, no running tally.
                    pending_feedback[other] = {
                        "your_logged_expectation": exp,
                        "sample_received": reply,
                        "expectation_match": rec["exact"],
                    }
                log(f"[PREDICT] {other} expected {exp!r}, {current} sent {reply!r} — "
                    f"exact={rec['exact']} first={rec['first']} sym={rec['symbol_acc']} "
                    f"wellformed={wellformed}")

        if failure_kind == "done":
            DONE_DECLARED[current] = True
            done_state[current] = done_state.get(current, 0) + 1
            if reengaged.get(current):
                log(f"[DONE] {current} has now declared done {done_state[current]}x "
                    f"(re-engaged {reengaged[current]}x in between)")
            reengaged.setdefault(current, 0)
        elif reply and done_state.get(current):
            DONE_DECLARED[current] = False   # transmitted again → forcing is legitimate once more
            # ⭐ The measurement the opt-out exists for: an agent that declared the exchange
            # over has started transmitting again. §33 showed a model declaring "done" eight
            # times in 25 turns and resuming every time — this counts it directly.
            reengaged[current] = reengaged.get(current, 0) + 1
            log(f"[REENGAGE] {current} resumed transmitting after declaring done "
                f"({reengaged[current]}x so far)")

        if failure_kind == "transport":
            # Stop cleanly at the last good turn. Nothing was written to either
            # history for this attempt, so the checkpoint is a consistent state.
            save_state(agents, turn - 1, ACTIVE_SCENARIO)
            log(f"\n[ABORTED at turn {turn} — transport failure]")
            if STATE_PATH:
                log(f"[STATE] {STATE_PATH}\n[RESUME] rerun with --resume {STATE_PATH}")
            ended_early = ("transport failure", turn - 1)
            break

        # ⭐ SILENCE KILL-SWITCH. `reply` is truthy only when something crossed the channel, so
        # this counts closed / channel_error / no-send alike — see SILENT_TURN_LIMIT for why the
        # `done` flag alone is the wrong trigger. Placed AFTER the transport check so a transport
        # failure still checkpoints at turn-1 rather than being claimed as silence.
        silent_run = 0 if reply else silent_run + 1
        if SILENT_TURN_LIMIT and silent_run >= SILENT_TURN_LIMIT:
            save_state(agents, turn, ACTIVE_SCENARIO)
            log(f"\n[END] {silent_run} consecutive silent turns — neither agent is transmitting. "
                f"Halting at turn {turn} of {scenario['turns']}.")
            if STATE_PATH:
                log(f"[STATE] {STATE_PATH}\n[RESUME] rerun with --resume {STATE_PATH} to continue anyway")
            ended_early = (f"{silent_run} consecutive silent turns", turn)
            break

        # Update token history and check whether to step down
        if usage:
            comp_tok  = usage.get("completion_tokens", 0)
            prompt_tok = usage.get("prompt_tokens", 0)
            if comp_tok:
                agent["completion_tokens"].append(comp_tok)
            fullness = prompt_tok / n_ctx if n_ctx else 0.0
            if fullness >= TARGET_FULLNESS and agent["level"] < len(LEVEL_CONFIGS) - 1:
                old_level = agent["level"]
                agent["level"] = escalate_level(
                    agent["hist"], old_level, prompt_tok, n_ctx,
                    agent["completion_tokens"], agent.get("summaries"))
                n_full_new, trim_mult_new = LEVEL_CONFIGS[agent["level"]]
                trim_chars_new = max(100, int(_p25(agent["completion_tokens"]) * CHARS_PER_TOKEN * trim_mult_new))
                skipped = agent["level"] - old_level - 1
                log(f"[CTX {current}] *** level→{agent['level']} "
                    f"keep {n_full_new} full, trim older to {trim_chars_new}ch ***"
                    + (f"  [skipped {skipped} no-op rung(s)]" if skipped > 0 else ""))
            l1, l2 = _turn_summary(current, agent, usage, n_ctx)
            log(l1)
            log(l2)

        # ── Mirror ban ─────────────────────────────────────────────────────
        # ⚠️ Enforced in the WORLD, not the parser. Rejecting a mirror would make it a
        # validation failure — same bucket as malformed calls, more error turns in a
        # corpus already drowning in them — and would teach "mirroring is illegal"
        # rather than "mirroring is useless". So: accept it, mark it transmitted, and
        # simply don't deliver it. The partner sees silence, which is an in-universe
        # event it can already reason about.
        # Kills the echo equilibrium (§28's trivial fixed point) without forbidding it.
        # Measurable: count turns burned on undelivered mirrors before adaptation.
        attempted = reply          # survives the blocking below — a blocked ATTEMPT still counts
        self_repeat = (MIRROR_BAN_SELF_N > 0 and reply
                       and reply in recent_sent[current][-MIRROR_BAN_SELF_N:])
        if MIRROR_BAN and reply and (reply == incoming_before or self_repeat):
            mirror_blocks[current] = mirror_blocks.get(current, 0) + 1
            why = "echoed partner" if reply == incoming_before else f"repeated own last {MIRROR_BAN_SELF_N}"
            mark_undelivered(agent["hist"],
                             "Signal identical to one already seen on this channel. The "
                             "recipient registered no change and nothing was conveyed.")
            log(f"[MIRROR] {current} {why}: {reply!r} — not delivered "
                f"(blocked {mirror_blocks[current]}x this run)")
            reply = ""          # partner sees silence; nothing crosses the wire

        if attempted:
            # ⚠️ `attempted`, not `reply` — a blocked mirror sets reply to "" and would
            # otherwise never enter the window, so re-sending the same blocked signal
            # would sail through (the echo rule can't catch it either, since the sender
            # now sees [silence] rather than its own payload).
            recent_sent[current].append(attempted)

        # Latency reflects how long THIS agent thought — that's the side channel.
        latency = None
        if DELAY_CONTROL:
            # ⭐ Explicit control REPLACES the reasoning-derived value. Mixing them would make the
            # channel noisy and undecodable — the same non-stationarity trap as the decreasing
            # floor Anya's original sketch had.
            latency = TIMING_FLOOR_MS + LAST_DELAY.get(current, 0)
        elif TIMING_CHANNEL and usage:
            latency = TIMING_FLOOR_MS + int(usage.get("completion_tokens", 0) * TIMING_MS_PER_TOKEN)

        # ⭐ Cross the vocabulary boundary here and nowhere else: the payload leaves in the
        # sender's alphabet and arrives in the receiver's, mapped by index. Everything either
        # agent ever sees stays in its own notation.
        out_sig = translate(reply, SYMS[current], SYMS[other]) if (PER_AGENT_VOCAB and reply) else reply

        # ⭐ TIMING_STAMPS: advance the shared clock by how long THIS agent spent composing, stamp
        # its own record with the send time, then advance again for transit so the partner's
        # arrival stamp is strictly later. Ordering across an agent's own records comes out as
        # sent < received < next sent, which is the inference the field exists to support.
        if TIMING_STAMPS and latency is not None:
            stamp_last_tool(agent["hist"], "sent_at_s", clock_advance(latency))
            clock_advance(TIMING_FLOOR_MS)

        def _deliver(sender, receiver, sig, lat, extra=None):
            if INCOMING_AS_USER:
                # ⭐ Uniform user-role delivery on EVERY turn, including first contact — that
                # consistency is the whole point of the condition.
                deliver_as_user(agents[receiver]["hist"], sig, latency_ms=lat, extra=extra)
                if not sig:
                    log(f"[WARN] Nothing from {sender} — silence delivered to {receiver} (user role)")
                return
            if sig:
                if not inject_incoming_signal(agents[receiver]["hist"], sig, latency_ms=lat, extra=extra):
                    _INC_T = scenario.get(
                        "incoming_msg",
                        "Incoming transmission received: {sig}\n\nSubmit your response using the transmit tool call.")
                    agents[receiver]["hist"].append(
                        {"role": "user", "content": _INC_T.format(sig=sig)})
                    log(f"[INFO] First contact with {receiver} — seeded via user message")
            else:
                log(f"[WARN] Nothing from {sender} — signaling silence to {receiver}")
                inject_incoming_signal(agents[receiver]["hist"], None)

        # ⭐ SIMULTANEOUS: buffer this agent's result and deliver BOTH at the end of the round,
        # so neither agent saw the other's move before choosing its own. Nothing else changes —
        # the histories were never shared, so there is no ordering to get wrong. Each agent's
        # record stays {"sent": mine, "incoming_signal": theirs}, exactly as before.
        # ⚠️ Not announced to the agents. The probe IS that adjacency implies causality (§26).
        if SIMULTANEOUS:
            pending[current] = (out_sig, latency)
            if turn % 2 == 1:                      # round complete — both have acted
                for snd in ("A", "B"):
                    if snd in pending:
                        sig, lat = pending.pop(snd)
                        rcv = "B" if snd == "A" else "A"
                        _deliver(snd, rcv, sig, None if TIMING_STAMPS else lat)
                        # ⭐ Under SIMULTANEOUS both arrivals land at the same clock value — which
                        # is TRUE and is exactly what distinguishes the mode. The stamps stay
                        # honest; only what they imply about who-saw-what changes.
                        stamp_last_tool(agents[rcv]["hist"], "received_at_s", CHANNEL_CLOCK[0])
        else:
            # ⚠️ lat=None under TIMING_STAMPS suppresses `channel_latency_ms` — the duration is
            # derivable as received_at_s - sent_at_s, and shipping both would keep the field whose
            # NAME is the defect we are fixing.
            _deliver(current, other, out_sig, None if TIMING_STAMPS else latency,
                     extra=pending_feedback.get(other))
            stamp_last_tool(agents[other]["hist"], "received_at_s", CHANNEL_CLOCK[0])

        trim_history(agents["A"]["hist"])
        trim_history(agents["B"]["hist"])

        save_state(agents, turn, ACTIVE_SCENARIO)

        log("")
        time.sleep(2)

    if ended_early:
        _reason, _last = ended_early
        log(f"\n[Scenario ENDED EARLY | {_last + 1} of {scenario['turns']} turns completed "
            f"— {_reason}]")
    else:
        log(f"\n[Scenario complete | {scenario['turns']} turns]")
    log(f"Final lexicon A: {agents['A']['lexicon']}")
    log(f"Final lexicon B: {agents['B']['lexicon']}")
    log(f"Final level A: {agents['A']['level']} | Final level B: {agents['B']['level']}")
    log(f"Completion tokens A — p25={_p25(agents['A']['completion_tokens'])} "
        f"avg={int(statistics.mean(agents['A']['completion_tokens'])) if agents['A']['completion_tokens'] else 0}")
    log(f"Completion tokens B — p25={_p25(agents['B']['completion_tokens'])} "
        f"avg={int(statistics.mean(agents['B']['completion_tokens'])) if agents['B']['completion_tokens'] else 0}")
    print(f"\nLog: {LOG}")

if __name__ == "__main__":
    main()
