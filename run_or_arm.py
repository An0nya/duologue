#!/usr/bin/env python3
"""Run one duologue_or arm against a named OpenRouter model.

⛔⛔ OPEN ACTION (2026-08-14) — PROMOTE TO MODULE DEFAULTS, NOT YET DONE ⛔⛔
    A bare `--v4` gets NONE of the 2026-08-13/14 work: every flag below defaults to False,
    so a session that forgets them silently runs a worse harness. Full rationale and
    evidence: memory `plan_duologue_toolcontract_framing.md`, the standing block at the top.
      --state-diff-history   PROMOTE  (no state cliff; 61% retained at level 8, 3 models)
      --timing-stamps        PROMOTE  (channel_latency_ms is DEMONSTRATED to mislead)
      --state-ages           PENDING REVIEW of the six v5 arms — Anya's call, 08-14
      --split-reasoning      do NOT   (cannot fail safe on OpenRouter; needs a template gate)
      --label-reasoning      do NOT   (no independent evidence; costs a trim level)
    ⚠️ WHEN PROMOTING, PIN --v3 *AND* --v4 OFF FOR EACH. Presets are pinned reproductions;
      a preset whose meaning drifts is worse than no preset. This already bit once, when
      STATE_V2 became a default and --v3 silently inherited it. New handles go to --v5.
    ⭐ Already unconditional, no flag needed: the your_state_ages strip and escalate_level.


    python3 run_or_arm.py <model-id> <label> [max_tokens] [effort|-] [turns] \
                          [reasoning_max] [n_ctx]  [--resume <state.json>] \
                          [--scenario 18|19]

Use "-" to skip any positional. `n_ctx` overrides the API-reported window — set
it LOW (e.g. 16000) to force the trimming ladder on, which is the only way to
run a model with a tight input-tokens-per-minute quota (free Gemma: 16k TPM, and
a single request's input CANNOT be spread across minutes).

`effort` is one of max|xhigh|high|medium|low|minimal|none (⚠️ the OpenRouter docs
page omits `max`, but the API accepts it — send an invalid value and read the 400
to get the authoritative list). Passing an effort sends ONLY `reasoning.effort`,
which leaves the thinking budget unfenced. Pass "-" to skip it, in which case
`reasoning.max_tokens` = `reasoning_max` (default 3000) is the fence.

Rebinds duologue_or's module globals before calling main(), so parallel arms
don't collide on log filenames.

⚠️ N_CTX is read from the OpenRouter model list, NOT hardcoded. It used to be
pinned at 262144 for every arm on the assumption that was <= every candidate's
real window. That assumption broke: gpt-oss-120b's window is 131072, and the ling
arm reached 127160 tokens by turn 200 — so a hardcoded 262144 would have let a
run walk into a hard context error near the end, after an hour of work.
Consequence to keep in mind: on a small-window model the trimming ladder CAN
engage (it fires at 0.75 * N_CTX), so such an arm is not directly comparable to
the untrimmed large-window arms.
"""
import sys, os, json, datetime, urllib.request
import duologue_or as D

def _split_args(argv):
    """Split into positionals and --flag value pairs.

    ⚠️ Do this BEFORE reading positionals. Skipping only the flag NAME leaves its
    VALUE sitting in the positional stream — `--resume <path>` landed on the n_ctx
    slot and died in int(). It failed loudly, which is the only reason it was cheap."""
    pos_args, flags, i = [], {}, 0
    while i < len(argv):
        if argv[i].startswith("--"):
            # ⚠️ A flag takes a value ONLY if the next token exists and isn't itself a flag.
            # This used to consume the next token unconditionally, so a BOOLEAN flag ate the
            # following flag's name and pushed its value into the positional stream —
            # `--per-agent-vocab --vocab-a suits` put "suits" on the n_ctx positional and died
            # in int(). Boolean flags only worked at all because they happened to be last.
            nxt = argv[i + 1] if i + 1 < len(argv) else None
            if nxt is None or nxt.startswith("--"):
                flags[argv[i]] = True
                i += 1
            else:
                flags[argv[i]] = nxt
                i += 2
        else:
            pos_args.append(argv[i])
            i += 1
    return pos_args, flags


ARGV_POS, ARGV_FLAGS = _split_args(sys.argv)


def _reject_unknown_flags(flags):
    """Die on a flag this file does not handle, instead of ignoring it.

    ⚠️ THE FAILURE THIS PREVENTS IS SILENT. An unrecognised flag used to be dropped
    without a word, so `--no-force-retries` (one letter) ran a full arm with forcing
    still on and died mid-arm on the first retry, after the turns were paid for. Every
    flag here changes what the model reads or how it is called — a typo is a different
    experiment, not a no-op, and it would be recorded in `config` as the experiment the
    typo did not run.

    The known set is READ FROM THIS FILE'S OWN SOURCE, not hand-maintained. A hand list
    is one more thing to forget when adding a flag, and it rots silently in the same way
    the thing it is guarding against does.
    ⚠️ Deliberately permissive: it also picks up flag names that appear only in comments
    or docstrings. That errs toward the old behaviour (accept) rather than toward
    rejecting a real flag, which is the right direction for a guard nobody asked for.
    """
    import re
    try:
        src = open(__file__, encoding="utf-8").read()
    except OSError:
        return                      # cannot read own source: fail open, never block a run
    known = set(re.findall(r'"(--[A-Za-z0-9][A-Za-z0-9-]*)"', src))
    unknown = sorted(f for f in flags if f not in known)
    if not unknown:
        return
    import difflib
    lines = [f"unknown flag: {f}" +
             (f"   did you mean {difflib.get_close_matches(f, known, 1, 0.6)[0]}?"
              if difflib.get_close_matches(f, known, 1, 0.6) else "")
             for f in unknown]
    sys.exit("\n".join(["⛔ " + l for l in lines]
                       + [f"\n{len(known)} known flags: "
                          + " ".join(sorted(known))]))


_reject_unknown_flags(ARGV_FLAGS)
model, label = ARGV_POS[1], ARGV_POS[2]
ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


def model_ctx(model_id, fallback=131072):
    """Real context window from the API. Fall back SMALL, not large — a too-small
    N_CTX only makes the harness trim early; a too-large one hard-errors."""
    try:
        req = urllib.request.Request(f"{D.BASE_URL}/models",
                                     headers={"Authorization": f"Bearer {D.API_KEY}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            for m in json.load(r)["data"]:
                if m["id"] == model_id:
                    return int(m["context_length"])
    except Exception as e:
        print(f"# WARN: ctx lookup failed ({e}); falling back to {fallback}", flush=True)
    return fallback


def pos(i):
    """Positional arg i, or None if absent / the '-' placeholder."""
    if len(ARGV_POS) <= i:
        return None
    return None if ARGV_POS[i] == "-" else ARGV_POS[i]


if "--mlx" in ARGV_FLAGS:
    D.BACKEND = "mlx"
    if ARGV_FLAGS["--mlx"] is not True:
        D.MLX_BASE_URL = ARGV_FLAGS["--mlx"]
    # ⚠️ HARD off, not a default. mlx_lm.server has no tool_choice and silently ignores it,
    # so leaving FORCE_RETRY on would report forcing that never happened.
    D.FORCE_RETRY = False

if "--llama" in ARGV_FLAGS:
    D.BACKEND = "llama"
    if ARGV_FLAGS["--llama"] is not True:
        D.LLAMA_BASE_URL = ARGV_FLAGS["--llama"]
    # ⚠️ Same reason as --mlx above: tool_choice is only ever sent for BACKEND=="openrouter" (see
    # duologue_or.py), so llama-server never gets a forced call either. Unverified generally as
    # of 2026-08-10 — see STREAM_DEBUG's comment.
    D.FORCE_RETRY = False

# ⭐ TWO-SERVER MODE (2026-08-27): agent B talks to its OWN llama-server on another port, so the
# two agents can be different models resident at once. Cheaper than model swapping whenever both
# fit in wired memory, and it also kills the per-turn prefill rebuild (two slots, no eviction).
if "--llama-b" in ARGV_FLAGS:
    if D.BACKEND != "llama":
        raise SystemExit("⛔ --llama-b is llama-server only — pass --llama too.")
    if ARGV_FLAGS["--llama-b"] is True:
        # ⚠️ SPACE-separated, not '='. _split_args() has no '=' handling, so `--llama-b=URL`
        # is parsed as one unknown flag name and dies in the unknown-flag guard.
        raise SystemExit("⛔ --llama-b needs a URL, e.g. --llama-b http://127.0.0.1:8081/v1")
    # ⛔⛔ WITHOUT --model-b THIS IS A SILENT SELF-PLAY ARM. _base_for() routes on `model ==
    # MODEL_B`; with MODEL_B unset it never matches, so BOTH agents hit server A, the B server
    # idles, and the state file records a two-model arm that never happened. Hard-fail instead.
    if "--model-b" not in ARGV_FLAGS:
        raise SystemExit("⛔ --llama-b requires --model-b (otherwise both agents silently run "
                         "on server A and the arm is self-play mislabelled as a faceoff).")
    D.LLAMA_BASE_URL_B = str(ARGV_FLAGS["--llama-b"])

D.MODEL_OVERRIDE = model
def server_ctx(base_url, fallback=32768):
    """Real n_ctx from a running llama-server. ⛔⛔ THIS BUG KILLED TWO ARMS (glimmer-stamps t28,
    gemma31b-v5-canontemplate t29, both `request N tokens exceeds available context (16384)`).
    N_CTX was HARDCODED to 32768 for every local backend regardless of the server's actual `-c`.
    A server launched with `-c 16384` therefore had the trimming ladder waiting for
    0.75 * 32768 = 24576 tokens — a threshold it hard-errors past at 16384 — so the ladder could
    NEVER fire and both agents finished at level 0 while the prompt grew unchecked.
    ⚠️ Fall back LARGE only if unreachable; a too-small N_CTX merely trims early, a too-large one
    is fatal, so prefer the server's own number whenever it answers."""
    try:
        root = base_url[:-3].rstrip("/") if base_url.endswith("/v1") else base_url
        with urllib.request.urlopen(f"{root}/props", timeout=20) as r:
            p = json.load(r)
        n = (p.get("default_generation_settings") or {}).get("n_ctx") or p.get("n_ctx")
        if n:
            print(f"# N_CTX from server /props: {n}", flush=True)
            return int(n)
    except Exception as e:
        print(f"# WARN: /props n_ctx lookup failed ({e}); falling back to {fallback}", flush=True)
    return fallback

if D.BACKEND == "openrouter":
    D.N_CTX = model_ctx(model)
elif D.BACKEND == "llama":
    D.N_CTX = server_ctx(D.LLAMA_BASE_URL)
else:
    D.N_CTX = 32768
if pos(3): D.MAX_TOKENS = int(pos(3))
if pos(4): D.REASONING_EFFORT = pos(4)   # unfences the thinking budget
if pos(5):
    # ⚠️ ADD EVERY NEW SCENARIO HERE. A scenario missing from this tuple silently ignores the
    # turns positional and runs the module default (200) — which on a metered cloud arm is a
    # quiet 4x quota overrun that looks like a normal run. 22/23 added 2026-08-05.
    for s in (D.SCENARIO_16, D.SCENARIO_17, D.SCENARIO_18, D.SCENARIO_19,
              D.SCENARIO_20, D.SCENARIO_21, D.SCENARIO_22, D.SCENARIO_23,
              D.SCENARIO_24, D.SCENARIO_25,
              D.SCENARIO_26):   # 24, 25 added 2026-08-07; 26 (default) 2026-08-12 — see above
        s["turns"] = int(pos(5))
if "--scenario" in ARGV_FLAGS:
    D.ACTIVE_SCENARIO = str(ARGV_FLAGS["--scenario"])   # "18" immersive | "19" mechanical
if "--mirror-ban" in ARGV_FLAGS:
    D.MIRROR_BAN = True        # echoed signals are transmitted but not delivered
if "--timing-channel" in ARGV_FLAGS:
    D.TIMING_CHANNEL = True    # report partner reasoning length as round-trip latency
if "--state-block" in ARGV_FLAGS:
    D.STATE_BLOCK = True       # required lexicon/confirmed/open/sent params on transmit
if "--state-v2" in ARGV_FLAGS:
    # ⭐ The state block absorbs the post-turn summary: two extra fields (ruled_out, next), the
    # fields become OPTIONAL, and an omitted field passes through unchanged instead of erasing.
    # Implies --state-block. See STATE_V2 in duologue_or.py for why this replaces
    # --post-turn-summary rather than complementing it.
    D.STATE_BLOCK = True
    D.STATE_V2 = True
if "--v4" in ARGV_FLAGS:
    # ⭐ THE v4 BASELINE (2026-08-12). v3 plus everything the state-block/prompt work landed on.
    # ⚠️ Mostly redundant by design: scenario 26 and --tool-desc neutral are already the module
    # DEFAULTS, so a bare run gets them. --v4 exists to be explicit in a launch line and to carry
    # the state-block change, which is not yet a default (see below).
    #   scenario 26      — no mapping claim, no lexicon framing, no "may only contain" constraint
    #   tool-desc neutral— fixes BOTH documented lies (timing attribution + whitespace)
    #   state block v2   — definitions/confirmed/open/ruled_out, OPTIONAL, omission passes through
    # ⚠️ `sent` is gone here. Under --v3 it is still present, and it was contaminating tool-desc
    # comparisons: its name collides with the tool RESPONSE's "sent" key, and n9b/n30b/bonsai all
    # burned early turns litigating which "sent" was which.
    D.STATE_BLOCK = True
    D.TIMING_CHANNEL = True
    D.SILENT_RESAMPLE = True
    D.LISTEN_MODE = True
    D.LISTEN_PRIME = True
    D.DONE_OPT_OUT = True
    D.FORCE_RETRY = False
    D.STATE_V2 = True
    # ⚠️ EXPLICIT FLAGS WIN OVER THE PRESET. --scenario is parsed ABOVE this block and --tool-desc
    # BELOW it, so without these guards `--v4 --scenario 18` would silently snap back to 26 while
    # `--v4 --tool-desc control` would work — the same flag combination behaving two different ways
    # depending on parse order. Exactly the quiet failure this preset exists to prevent.
    if "--scenario" not in ARGV_FLAGS:
        D.ACTIVE_SCENARIO = "26"
    if "--tool-desc" not in ARGV_FLAGS:
        D.TOOL_DESC_MODE = "neutral"
if "--state-open" in ARGV_FLAGS:
    # ⭐ The FULLY open state block: one free `notes` field, no typed fields at all. This is the
    # arm --state-log was mistaken for and never actually was (that one kept the typed fields and
    # ADDED a free slot, which came out redundant).
    D.STATE_BLOCK = True
    D.STATE_V2 = True
    D.STATE_OPEN_MODE = True
if "--state-no-cap" in ARGV_FLAGS:
    # ⭐ Drop the stated character budget from the field descriptions. The hard backstop
    # (STATE_HARD_CAP_CHARS, ~1000 tokens) still applies and still announces itself if it fires.
    D.STATE_NO_STATED_CAP = True
if "--state-log" in ARGV_FLAGS:
    # ⭐ The LOOSE variant of --state-v2: one free-text `log` slot instead of typed ruled_out/next.
    # Single-variable comparison against --state-v2 — everything else is identical.
    D.STATE_BLOCK = True
    D.STATE_V2 = True
    D.STATE_LOG_MODE = True
if "--no-logprobs" in ARGV_FLAGS:
    D.USE_LOGPROBS = False
if "--replay-reasoning" in ARGV_FLAGS:
    # ⭐ Send the model's own `reasoning_details` back on its assistant history turns, so
    # it can read its own prior thinking. For an encrypted blob this is the ONLY route —
    # the plaintext is never transmitted and `reasoning` carries a summary at best.
    # ⭐ MEASURED on gpt-5.6-luna: recall of a secret held only in reasoning went 7/8 with
    # the blob vs 0/8 without, and 13/15 across depths 1/3/6 with no decay. gemini-3.7-flash
    # (0/8) and muse-spark-1.2 (0/7) emit blobs and ignore them — check a model with
    # probes/probe_encrypted_replay.py before assuming it benefits.
    # ⚠️⚠️ WAVE BOUNDARY: it changes the request body, so an arm run with this is NOT
    # comparable to the corpus on any reasoning metric. Recorded in config as the effective
    # value (inert on local backends).
    # ⚠️ Verified to depth 6, not to 150 turns.
    D.REPLAY_REASONING = True
if "--no-force-retry" in ARGV_FLAGS:
    # ⭐ Turn off forced `tool_choice` on the retry path for endpoints that REJECT forcing
    # rather than ignore it. meta/muse-spark-1.2-contributor returns HTTP 400
    # ("only `\"auto\"` is supported for `tool_choice`"), so an arm runs normally until the
    # first turn that needs a retry and then dies mid-arm, after the turns are paid for.
    # ⚠️ This is a WAVE BOUNDARY, not a tweak — it changes the dead-turn rate, so an arm run
    # with it is not comparable to the forcing corpus on any error metric. Same
    # non-comparability the "mlx" backend already carries for the same reason.
    # Probe an endpoint with probe_muse.py before assuming it needs this.
    D.FORCE_RETRY = False
if "--verbose-reject" in ARGV_FLAGS:
    # ⭐ Put the harness's own rejection diagnosis (which characters, which classes) into the
    # payload the model reads, instead of only into the log.
    # ⚠️ CONTAMINATING and it makes the environment MORE helpful — off = the corpus's behaviour.
    D.VERBOSE_REJECT = True
if "--post-turn-summary" in ARGV_FLAGS:
    # ⭐ After each turn the agent writes a short in-universe "station log" note; that note then
    # replaces its raw reasoning in history instead of head/tail truncation.
    # ⚠️ CONTAMINATING. Costs a SECOND model call per turn — negligible on Maple, painful on
    # a slow local model.
    D.POST_TURN_SUMMARY = True
# ⭐ Which turns read as their note: lazy (only where the trimmer would have cut — the single
# variable arm, comparable to the corpus) | eager (every turn but the newest; the model never
# re-reads its own raw reasoning) | lagged (raw for the last --summary-lag turns).
if "--summary-mode" in ARGV_FLAGS:
    _sm = ARGV_FLAGS["--summary-mode"]
    assert _sm in ("lazy", "eager", "lagged"), \
        f"--summary-mode must be lazy|eager|lagged, got {_sm!r}"
    D.SUMMARY_MODE = _sm
if "--summary-lag" in ARGV_FLAGS:
    D.SUMMARY_LAG = int(ARGV_FLAGS["--summary-lag"])
# ⚠️ L4 identity gate — placed AFTER both flags are read (an earlier position would test
# POST_TURN_SUMMARY before it was assigned and never fire). These are the SAME JOB done twice:
# running both costs two generations per turn to collect the note in two places, and makes the
# arm's own question ("does the state block absorb the summary?") unanswerable.
if D.STATE_V2 and D.POST_TURN_SUMMARY:
    raise SystemExit("⛔ --state-v2/--state-log and --post-turn-summary are mutually exclusive: "
                     "V2 exists to move the note INTO the state block. Pick one.")
if "--state-diff-history" in ARGV_FLAGS:
    # ⭐ Keep the state block over the reasoning under compression: past turns retain the fields
    # they CHANGED instead of losing all state on the same schedule as reasoning. Measured at
    # level 7: 10-30x more state retained for 16-36% more context.
    # ⚠️ Requires --state-v2 (the diff walks active_state_fields()). Announced to the model in the
    # SYSTEM prompt, not at the elision site — see STATE_DIFF_FRAMING for why the ordering matters.
    D.STATE_DIFF_HISTORY = True
if "--state-suffix-diff" in ARGV_FLAGS:
    # ⭐ For APPEND-mode models, render only the text a turn ADDED rather than the whole grown
    # field. north-mini-code-v5 agent A: 23 versions, 11,868 chars carrying 922 chars of content
    # — 12.9x redundancy, every version counted as CHANGED so the diff kept them all.
    # ⚠️ CONTAMINATING. Strict prefix only, so it is a genuine no-op for scribble- and
    # curate-style models. Implies --state-diff-history (the suffix rides that walk).
    D.STATE_SUFFIX_DIFF = True
    D.STATE_DIFF_HISTORY = True
if "--silent-limit" in ARGV_FLAGS:
    # 0 disables. Consecutive TURNS with nothing on the channel before the run halts.
    D.SILENT_TURN_LIMIT = int(ARGV_FLAGS["--silent-limit"])
if "--state-ages" in ARGV_FLAGS:
    # ⭐ Stamp the `your_state` echo with how many of THIS AGENT'S turns since each field last
    # CHANGED. Fixes the invisible-staleness/abandonment pair found on the 150-turn glimmer arm:
    # pass-through means a frozen block still looks healthy, and a passthrough turn is
    # indistinguishable in history from never having engaged. Requires --state-v2.
    # ⚠️ Deliberately NOT folded into --v4 — v4 is the characterised baseline and must stay put.
    D.STATE_AGES = True
if "--timing-stamps" in ARGV_FLAGS:
    # ⭐ Two absolute stamps (sent_at_s / received_at_s) REPLACING channel_latency_ms, so the
    # agent can derive "I had already read their message when I wrote mine" — a fact no single
    # duration can express. Implies --timing-channel; says WHEN, never who or why.
    D.TIMING_STAMPS = True
    D.TIMING_CHANNEL = True
if "--label-reasoning" in ARGV_FLAGS:
    # ⭐ Mark reasoning inside `content` so the model can tell its own thinking from its speech,
    # without the drop risk that --split-reasoning carries on unverified templates.
    # ⚠️ CONTAMINATING. Mutually exclusive with --split-reasoning (which solves it properly where
    # the template is known to read reasoning_content back).
    D.LABEL_REASONING = True
if "--split-reasoning" in ARGV_FLAGS:
    # ⭐ Store reasoning and content as separate history fields instead of one merged string.
    # ⚠️ OPT-IN PER MODEL — only enable on a model whose chat template actually reads
    # `reasoning_content` on history messages (verified: Muse Glimmer, Nanbeige 4.2, and
    # Nanbeige 4.1 ONLY with --chat-template-kwargs '{"keep_all_think": true}' — bare 4.1 drops
    # every prior reasoning block. Nothing else checked).
    # A template that ignores it drops the reasoning entirely. See duologue_or.py's
    # SPLIT_REASONING comment.
    D.SPLIT_REASONING = True
    if D.LABEL_REASONING:
        raise SystemExit("⛔ --split-reasoning and --label-reasoning are mutually exclusive: "
                         "split puts reasoning in its own field, label marks it inside content. "
                         "Doing both would mark text that is no longer merged.")
if "--chat-template-kwargs" in ARGV_FLAGS:
    # ⭐ Extra Jinja variables for the SERVER's chat template, as a JSON object string:
    #     --chat-template-kwargs '{"keep_all_think": true}'
    # Written for the Nanbeige 4.1 defect — its Qwen-lineage template drops every prior <think>
    # block unless `keep_all_think` is set, so a --split-reasoning arm on 4.1 was running with
    # no memory of its own deliberation. Full writeup at CHAT_TEMPLATE_KWARGS in duologue_or.py.
    # ⚠️ SPACE-separated, not '='. _split_args() has no '=' handling.
    if D.BACKEND != "llama":
        raise SystemExit("⛔ --chat-template-kwargs is llama-server only — pass --llama too. "
                         "(oMLX exposes no templating route; OpenRouter never shows the prompt.)")
    if ARGV_FLAGS["--chat-template-kwargs"] is True:
        raise SystemExit("⛔ --chat-template-kwargs needs a JSON object, e.g. "
                         "--chat-template-kwargs '{\"keep_all_think\": true}'")
    try:
        _ctk = json.loads(str(ARGV_FLAGS["--chat-template-kwargs"]))
    except Exception as e:
        raise SystemExit(f"⛔ --chat-template-kwargs is not valid JSON: {e}")
    if not isinstance(_ctk, dict):
        raise SystemExit("⛔ --chat-template-kwargs must be a JSON OBJECT, got "
                         f"{type(_ctk).__name__}.")
    # ⛔⛔ THE FAILURE MODE THIS GUARD CANNOT COVER: an unknown key is NOT an error. Jinja leaves
    # the name undefined and quietly takes the other branch, so `keep_all_thinks` renders exactly
    # like passing nothing at all. There is no server-side complaint to wait for. Verify against
    # the actual model before trusting an arm:
    #   curl -s localhost:PORT/apply-template -H 'Content-Type: application/json' -d '{...}'
    # with and without the kwargs, and diff. See the measured table in duologue_or.py.
    D.CHAT_TEMPLATE_KWARGS = _ctk
if "--stream" in ARGV_FLAGS:
    # ⚠️ Wired for openrouter and llama — see STREAM_DEBUG's comment in duologue_or.py.
    D.STREAM_DEBUG = True
if "--thinking-budget" in ARGV_FLAGS:
    # ⚠️ oMLX/mlx backend only; ignored on OpenRouter (which uses reasoning.max_tokens).
    D.THINKING_BUDGET = int(ARGV_FLAGS["--thinking-budget"])
if "--dry" in ARGV_FLAGS:
    # ⚠️ PATCHED oMLX, or NATIVE llama-server. Both accept these fields and can ignore them
    # silently, so the arm would log DRY and not have it. Gates below verify before launch.
    D.DRY_MULTIPLIER = float(ARGV_FLAGS["--dry"])
if "--dry-base" in ARGV_FLAGS:      D.DRY_BASE = float(ARGV_FLAGS["--dry-base"])
if "--dry-allowed" in ARGV_FLAGS:   D.DRY_ALLOWED_LENGTH = int(ARGV_FLAGS["--dry-allowed"])
if "--dry-range" in ARGV_FLAGS:     D.DRY_PENALTY_RANGE = int(ARGV_FLAGS["--dry-range"])
# ⭐ --dry-no-breakers (2026-08-15): llama-server ONLY. Replaces llama.cpp's default
# ['\n', ':', '"', '*'] with one improbable string, so the backward n-gram match is never reset.
# WHY: the transmit payload is JSON, so `"`/`:` appear every few tokens and DRY has been
# effectively prose-only. ⚠️ An empty array is rejected by the server (HTTP 400).
if "--dry-no-breakers" in ARGV_FLAGS:
    if D.BACKEND != "llama":
        raise SystemExit("⛔ --dry-no-breakers is llama-server only; oMLX has no sequence-breaker "
                         "field at all (its DRY patch never implemented them).")
    D.DRY_SEQUENCE_BREAKERS = D.NO_BREAKERS
# ⭐ Sampler overrides (2026-08-15). Were hardcoded temp=0.6/top_p=1.0 in the request body.
# Google's canonical Gemma-4: --temp 1.0 --top-k 64 --top-p 0.95
if "--temp" in ARGV_FLAGS:   D.TEMPERATURE = float(ARGV_FLAGS["--temp"])
if "--top-p" in ARGV_FLAGS:  D.TOP_P = float(ARGV_FLAGS["--top-p"])
if "--top-k" in ARGV_FLAGS:  D.TOP_K = int(ARGV_FLAGS["--top-k"])
if D.DRY_MULTIPLIER is not None and D.BACKEND == "mlx":
    # ⭐ L4 identity gate: prove the SERVER can honour DRY before spending an arm on it.
    # Checks the bundle source, because the API cannot tell us — an unpatched oMLX returns a
    # perfectly normal 200 for a request carrying dry_multiplier.
    import subprocess as _sp
    _hit = _sp.run(["grep", "-rl", "dry_multiplier",
                    "/Applications/oMLX.app/Contents/Resources/omlx/"],
                   capture_output=True, text=True).stdout.split()
    if len(_hit) < 5:
        raise SystemExit(
            f"⛔ DRY GATE FAILED — only {len(_hit)} patched file(s) found in the oMLX bundle, "
            "expected 5 (request.py, scheduler.py, server.py, api/openai_models.py, "
            "engine/batched.py). An oMLX update has probably reverted the patch. Reapply from "
            "~/Projects/tools/omlx-dry-patch/*.patch before running a DRY arm.")
    print(f"# DRY GATE ✅ {len(_hit)} patched files present in the oMLX bundle", flush=True)
elif D.DRY_MULTIPLIER is not None and D.BACKEND == "llama":
    # ⭐ L4 identity gate, llama flavour (2026-08-14). STRONGER than the oMLX one: llama-server
    # echoes the TASK's own sampler params back as `generation_settings`
    # (tools/server/server-task.cpp:378), so this proves the values LANDED rather than proving
    # an install exists. Uses the NATIVE /completion endpoint — the OAI chat route returns an
    # OAI-shaped body with no generation_settings.
    # ⚠️ 0 is UNBOUNDED here and DISABLED on llama.cpp (see DRY_PENALTY_RANGE). There is no
    # negative sentinel to map it onto, so refuse rather than silently reinterpret: an arm
    # logged as max-DRY that actually ran with DRY off is corpus contamination, not a bug.
    if D.DRY_PENALTY_RANGE == 0:
        raise SystemExit(
            "⛔ --dry-range 0 means UNBOUNDED on oMLX but DISABLED on llama.cpp, and llama.cpp "
            "has no 'whole context' sentinel (arg.cpp:2086 rejects negatives). Pass an explicit "
            "window instead, e.g. --dry-range 4096.")
    import json as _json, urllib.request as _rq
    _root = D.LLAMA_BASE_URL.rstrip("/")
    if _root.endswith("/v1"):
        _root = _root[:-3].rstrip("/")
    _want = {"dry_multiplier": D.DRY_MULTIPLIER, "dry_base": D.DRY_BASE,
             "dry_allowed_length": D.DRY_ALLOWED_LENGTH,
             "dry_penalty_last_n": D.DRY_PENALTY_RANGE}
    # ⭐ Verify the breakers landed too — same reason as the four fields above: a silently
    # ignored breaker list would leave DRY prose-only while the checkpoint claims otherwise.
    if D.DRY_SEQUENCE_BREAKERS:
        _want["dry_sequence_breakers"] = D.DRY_SEQUENCE_BREAKERS
    try:
        _req = _rq.Request(
            f"{_root}/completion",
            data=_json.dumps({"prompt": "x", "n_predict": 1, **_want}).encode(),
            headers={"Content-Type": "application/json"})
        _got = _json.loads(_rq.urlopen(_req, timeout=120).read()).get("generation_settings", {})
    except Exception as _e:
        raise SystemExit(f"⛔ DRY GATE FAILED — could not reach {_root}/completion: {_e}")
    # ⚠️ FLOAT32 ROUND-TRIP (caught by this gate's own first firing, 2026-08-14): llama.cpp stores
    # dry_multiplier and dry_base as C `float` (common/common.h:242-243), so a JSON float64 comes
    # back as the nearest float32 — 0.8 echoes as 0.800000011920929. An exact == comparison flags
    # that as a dropped field. Compare the float fields with a tolerance; the two int32 fields
    # (dry_allowed_length, dry_penalty_last_n) still compare exactly.
    def _match(k, sent, echoed):
        if echoed is None:
            return False
        if isinstance(sent, float):
            return abs(echoed - sent) <= 1e-6 * max(1.0, abs(sent))
        return echoed == sent
    _bad = {k: (v, _got.get(k)) for k, v in _want.items() if not _match(k, v, _got.get(k))}
    if _bad:
        raise SystemExit(
            "⛔ DRY GATE FAILED — llama-server did not honour these fields "
            f"(sent vs echoed): {_bad}. The request returned 200 and the values were dropped, "
            "which is exactly the silent-ignore failure this gate exists to catch.")
    print(f"# DRY GATE ✅ llama-server echoed all four DRY fields: {_want}", flush=True)
elif D.DRY_MULTIPLIER is not None:
    raise SystemExit("⛔ --dry is mlx/oMLX or llama only; OpenRouter has no DRY equivalent.")
if "--seed" in ARGV_FLAGS:
    # ⚠️ Quote it in the shell — a spaced seed ("♠ ♥ ♦ …") is ONE argument. Unquoted, the flag
    # parser would take "♠" as the value and push the rest onto the positional stream.
    D.SEED_OVERRIDE = str(ARGV_FLAGS["--seed"])
if "--v3" in ARGV_FLAGS:
    # ⭐ THE v3 BASELINE (2026-08-08). Every arm before this tested ONE new feature against a build
    # that still spontaneously produced errors and agent confusion. This is the agreed
    # known-good set, so future features are measured against a clean harness instead of a noisy one.
    #   state block      — lexicon/confirmed/open/sent; the corpus baseline since ~08-06
    #   timing channel   — ditto
    #   silent resample  — rung 1: a recoverable tool-call failure never enters the transcript
    #   listen + prime   — silence is a legal MOVE, and the transcript never changes shape
    #   done opt-out     — legal stop, now that declaring done actually suppresses forcing
    #   FORCE_RETRY OFF  — ⚠️ it manufactured 47/48 whitespace payloads and the §29/§32 false
    #                      causality, and it is applied ONLY to cloud models (--mlx disables it),
    #                      i.e. exactly where it is not needed.
    D.STATE_BLOCK = True
    D.TIMING_CHANNEL = True
    D.SILENT_RESAMPLE = True
    D.LISTEN_MODE = True
    D.LISTEN_PRIME = True
    D.DONE_OPT_OUT = True
    D.FORCE_RETRY = False
    # ⚠️ PIN v3 TO ITS HISTORICAL MEANING. The module defaults moved to scenario 26 + tool-desc
    # neutral on 2026-08-12, so without this an arm launched as "--v3" would silently differ from
    # every recorded v3 arm — a preset whose meaning drifts is worse than no preset. Bare runs
    # (no preset) still land on the new defaults, which is the point; --v3 is for reproduction.
    if "--scenario" not in ARGV_FLAGS:
        D.ACTIVE_SCENARIO = "18"
    if "--tool-desc" not in ARGV_FLAGS:
        D.TOOL_DESC_MODE = "control"
    # ⚠️⚠️ PIN STATE_V2 OFF. It became a module DEFAULT on 2026-08-13, so without this line --v3
    # would silently inherit the V2 field set (definitions/confirmed/open/ruled_out) and stop
    # reproducing the recorded corpus — which is the one job --v3 has.
    if "--state-v2" not in ARGV_FLAGS and "--state-log" not in ARGV_FLAGS:
        D.STATE_V2 = False
if "--listen-prime" in ARGV_FLAGS:
    # Opens each history with a synthetic LISTEN (empty message = transmits nothing) instead of a
    # user message, so the transcript never changes shape. Implies --listen.
    D.LISTEN_PRIME = True
    D.LISTEN_MODE = True
if "--no-listen-prime" in ARGV_FLAGS:
    # ⭐ ESCAPE HATCH FROM --v4, which turns LISTEN_PRIME on (see the preset above). There was no
    # way to switch it back off, so any model that cannot cope with a userless conversation was
    # simply unrunnable under the v4 baseline.
    # ⚠️ WHY THIS EXISTS (2026-08-16): listen-prime produces the history shape `Satatat…` — system,
    # then assistant/tool pairs forever, with NO user message anywhere. Gemma-4-12B on oMLX
    # responds to that by emitting literal `<think>\n</think>` pairs in a loop until it hits
    # max_tokens (the "endless newlines"). Measured: four prompt variants with no user turn all
    # degenerate; inserting one minimal user turn produces a correct native transmit call
    # immediately. Not the quant, not DFlash, not the kvcache, not the chat template — all four
    # were cleared. Without listen-prime the history is `Suatat…` and the turn-0 user message
    # stays in context for the whole run, which satisfies the model on every turn.
    # ⚠️ NOT FREE: listen-prime exists so first contact is never framed as a user message, and
    # agents demonstrably reason differently when it is. An arm run with this flag is not
    # comparable to a listen-primed arm. Leaves LISTEN_MODE alone — only the priming changes.
    D.LISTEN_PRIME = False
if "--listen" in ARGV_FLAGS:
    # ⚠️ Makes `message` optional: an empty message is a deliberate LISTEN, returned to the sender
    # with status "listening" so it can never be confused with a failed tool call.
    D.LISTEN_MODE = True
if "--delay-control" in ARGV_FLAGS:
    # ⚠️ Explicit delay_ms REPLACES the reasoning-length-derived latency. Changes the question from
    # "do they discover a side channel" to "do they use one when handed it".
    D.DELAY_CONTROL = True
if "--predict-feedback" in ARGV_FLAGS:
    D.PREDICT_MODE = True          # feedback implies the mechanism
    D.PREDICT_FEEDBACK = True
if "--predict" in ARGV_FLAGS:
    # ⭐ Adds a PRIVATE `expect` field to transmit and scores it against what the partner actually
    # sends next. The corpus's first objective measure — mirroring cannot score on it.
    D.PREDICT_MODE = True
if "--silent-resample" in ARGV_FLAGS:
    # ⚠️ Rung 1 of the retry ladder: discard an unusable generation and resample BEFORE the model
    # ever sees an error payload. Keeps harness errors out of the transcript (§29/§32).
    D.SILENT_RESAMPLE = True
if "--model-b" in ARGV_FLAGS:
    # ⚠️ Breaks self-play. Every mirroring result in the corpus assumes both agents are the same
    # weights; an arm with --model-b is NOT comparable to them on echo/convergence measures.
    D.MODEL_B = str(ARGV_FLAGS["--model-b"])
if "--incoming-as-user" in ARGV_FLAGS:
    # ⚠️ Delivers the partner's signal as a user message on EVERY turn instead of stamping it
    # into the agent's own tool result. Previously rejected (models addressed the team); re-tested
    # because no arm has ever run it uniformly — first contact already used this path.
    D.INCOMING_AS_USER = True
if "--drop-symbol-rule" in ARGV_FLAGS:
    # ⚠️ Removes the system prompt's 8-symbol prohibition. Pair with --tool-desc silent to remove
    # BOTH statements; either alone leaves the constraint stated once (that was w15's null).
    D.DROP_SYMBOL_RULE = True
if "--tool-desc" in ARGV_FLAGS:
    # ⭐ Tool-contract wording condition: control|silent|validated|delivery (see TOOL_DESCS).
    # ⚠️ The shipped default is FALSE in two places — it forbids whitespace the validator allows,
    # and claims the reply arrives in the same call when the turn loop delivers it afterwards.
    # An unknown value hard-exits inside tool_schema() rather than silently running control.
    D.TOOL_DESC_MODE = str(ARGV_FLAGS["--tool-desc"])
if "--rep-penalty" in ARGV_FLAGS:
    # ⚠️ Wave boundary — see the constant's note in duologue_or.py. 1.15 is the measured value.
    D.REPETITION_PENALTY = float(ARGV_FLAGS["--rep-penalty"])
if "--provider" in ARGV_FLAGS:
    D.PROVIDER_ORDER = [x.strip() for x in str(ARGV_FLAGS["--provider"]).split(",")]
    D.PROVIDER_ALLOW_FALLBACKS = False      # hard pin: fail rather than reroute
if "--done-opt-out" in ARGV_FLAGS:
    D.DONE_OPT_OUT = True      # legal silence instead of a forced junk transmission
if "--simultaneous" in ARGV_FLAGS:
    D.SIMULTANEOUS = True      # paired rounds; neither agent sees the other's move first
if "--mirror-self" in ARGV_FLAGS:
    D.MIRROR_BAN = True
    D.MIRROR_BAN_SELF_N = int(ARGV_FLAGS["--mirror-self"])   # also block own last N
if "--per-agent-vocab" in ARGV_FLAGS:
    D.PER_AGENT_VOCAB = True
if "--vocab-a" in ARGV_FLAGS: D.VOCAB_A = ARGV_FLAGS["--vocab-a"]
if "--vocab-b" in ARGV_FLAGS: D.VOCAB_B = ARGV_FLAGS["--vocab-b"]
if "--symmetric-seed" in ARGV_FLAGS:
    # ⚠️ Opt-IN since 2026-08-12 (the default flipped). Gives B a controlled opening at the
    # cost of a doubled first incoming_signal — see SYMMETRIC_SEED in duologue_or.py.
    D.SYMMETRIC_SEED = True
if "--no-symmetric-seed" in ARGV_FLAGS:
    D.SYMMETRIC_SEED = False   # historical behaviour: A seeded, B bare
if pos(6): D.REASONING_MAX = int(pos(6))
if pos(7): D.N_CTX = int(pos(7))         # override, e.g. 16000 for free-gemma TPM
if "--resume" in ARGV_FLAGS:
    D.RESUME_FROM = ARGV_FLAGS["--resume"]
# Durable, NOT /tmp — /tmp is wiped on reboot and a checkpoint you can't find
# after a crash is not a checkpoint. One per label, overwritten each turn.
D.STATE_PATH = f"/Users/anya/Projects/duologue/state/duologue-or-{label}.state.json"
os.makedirs(os.path.dirname(D.STATE_PATH), exist_ok=True)
D.LOG    = f"/tmp/duologue-or-{label}-{ts}.log"
D.ICLOUD = ("/Users/anya/Library/Mobile Documents/com~apple~CloudDocs/"
            f"duologue-or-{label}-{ts}.log")
# Clean reading twin — same name, .read.log. Turn header, incoming, reasoning, outcome.
D.READLOG        = f"/tmp/duologue-or-{label}-{ts}.read.log"
D.READLOG_ICLOUD = ("/Users/anya/Library/Mobile Documents/com~apple~CloudDocs/"
                    f"duologue-or-{label}-{ts}.read.log")

print(f"# arm={label} model={model} n_ctx={D.N_CTX} max_tokens={D.MAX_TOKENS} "
      f"effort={D.REASONING_EFFORT} reasoning_max={D.REASONING_MAX} log={D.LOG}", flush=True)
D.main()
