#!/usr/bin/env python3
"""Cut a checkpoint back to turn N so a change can be tested from a warm, deep-context start.

    python3 fork_checkpoint.py state/duologue-or-glimmer-diff-smoke.state.json \
        glimmer-ages-fork --at-turn 16 --set state_ages=true

WHY: the interesting failures in this project take 40-150 turns to appear, which is hours of
runtime per arm. Forking a recorded arm just before the failure gives a start that already carries
real context pressure and real accumulated notes, without re-running the boring part.

⚠️⚠️ A FORK IS A SEEDED START, NOT A RESUME. The kept turns were generated under the ORIGINAL
config; from the fork point on the model reads the NEW one. That is a deliberate mid-history config
change — exactly the class of thing CONTAMINATING exists to catch — so `--set` writes the new value
into the saved config on purpose and the gate then passes. Do not describe the result as a
continuation of the original arm: it is a new arm with a borrowed opening.

⚠️ NOT A CONTROLLED COMPARISON either. At temp 0.6 the continuation diverges regardless, so a
matched no-flag fork cannot separate "the code broke it" from "a different sample" at n=1. Prove
flag-off behaviour with the identity gate in selftest_state_v2.py; use forks for smoke-reading
("does the model use it, does it read sensibly, did anything break"), not for measurement.

⚠️⚠️ `level` DEFAULTS TO 0 AND THAT CAN OVERFLOW THE CONTEXT IMMEDIATELY. The first fork of
`glimmer-diff-smoke` died this way: agent B's 8 kept turns render to 12,578 tokens at level 0
against a 12,000-token target (n_ctx 16000 x TARGET_FULLNESS 0.75), so B was over budget before
generating a token and emitted empty tool calls. The ladder cannot rescue it — it only steps AFTER
a turn reports its fullness, which is one turn too late.
⛔ DO NOT copy the level from the source arm's log either. Levels are a RATCHET reached under
whatever n_ctx was in force at the time; glimmer's B was at level 3 here, but that was earned at
n_ctx 7000 and level 3 is IDENTICAL to level 0 for an 8-turn history (the early rungs keep 20/15/10
turns full, and there are only 8). It would have overflowed exactly the same way.
⭐ MEASURE INSTEAD — exactly, with the server's own tokenizer, no char-per-token guessing:
    for lvl in range(9):
        h = D.build_send_history(hist, level=lvl, completion_tokens=ct, summaries={})
        POST h to llama-server /apply-template -> take "prompt" -> POST to /tokenize -> len(tokens)
    pick the lowest level whose count is comfortably under TARGET_FULLNESS * n_ctx
Neither endpoint runs inference, so this is cheap and safe against a busy server.
"""
import json, sys, copy

ARGS = sys.argv[1:]
if len(ARGS) < 2 or "--at-turn" not in ARGS:
    raise SystemExit(__doc__)

SRC, NAME = ARGS[0], ARGS[1]
AT = int(ARGS[ARGS.index("--at-turn") + 1])
SETS = {}
LEVELS = {}
for i, a in enumerate(ARGS):
    if a == "--set":
        k, _, v = ARGS[i + 1].partition("=")
        SETS[k] = {"true": True, "false": False}.get(v.lower(), v)
    elif a in ("--level-a", "--level-b"):
        LEVELS[a[-1].upper()] = int(ARGS[i + 1])

d = json.load(open(SRC))
FIELDS = d.get("config", {}).get("state_fields") or []
if not FIELDS:
    raise SystemExit("⛔ source checkpoint records no state_fields — refusing to guess the field set")

out = copy.deepcopy(d)
report = []
for lab, ag in out["agents"].items():
    # Scenario turns interleave, so agent A holds even turns and B odd — agent turn k is
    # scenario turn 2k + (0 if lab == "A" else 1).
    #
    # ⛔⛔ DO NOT GO BACK TO PAIR ARITHMETIC. This was `hist[:1 + 2*keep]`, which assumed every
    # turn is exactly [assistant, tool]. A turn is 1 + N messages: when a model emits two tool
    # calls in one message the harness answers BOTH, so that turn is 3 messages long and every
    # pair boundary after it is off by one. gemma-4-31B-it i1-IQ2_XS did exactly that at turn 2
    # (agent B, a duplicate call whose second copy was corrupt), so the cut landed one message
    # short and left B's history ending on an ASSISTANT message with an unanswered tool call.
    # llama.cpp treats a trailing assistant message as PREFILL, not history: it drops it from
    # templating, renders the rest with add_generation_prompt (emitting a bare
    # `<|channel>thought\n` opener), then concatenates the message's text on the end. The model
    # is handed its own previous thought as an unfinished one, its tool_calls are discarded
    # because a tool call is not text, and completion_tokens counts only the tail it actually
    # decoded. Five quant-comparison arms ran that way on 2026-08-15 before anyone noticed —
    # they looked like five builds agreeing character-for-character on 627 chars at temp 1.0.
    #
    # Counting assistant messages instead is robust to any turn length: cut immediately BEFORE
    # the assistant message that would start turn `keep`, which keeps every tool response
    # belonging to the previous turn and therefore always ends on a tool (or user) message.
    # The harness now enforces one transmission per turn upstream, so new histories are pair-
    # shaped again — but old checkpoints are not, and those are what we fork from.
    base = 0 if lab == "A" else 1
    n_turns = sum(1 for e in ag["hist"] if e.get("role") == "assistant")
    keep = sum(1 for k in range(n_turns) if 2 * k + base < AT)
    old_pairs = n_turns
    seen = 0
    cut = len(ag["hist"])
    for i, e in enumerate(ag["hist"]):
        if e.get("role") == "assistant":
            if seen == keep:
                cut = i
                break
            seen += 1
    ag["hist"] = ag["hist"][:cut]
    if ag["hist"] and ag["hist"][-1].get("role") == "assistant":
        raise SystemExit(
            f"⛔ {lab}: cut landed on an assistant message — refusing to write a checkpoint "
            f"that llama.cpp would treat as prefill. This should be unreachable; the history "
            f"shape is stranger than 'system, then assistant-led turns'.")
    ag["completion_tokens"] = ag["completion_tokens"][:keep]
    # ⚠️ 0 is a floor, not a safe default — see the overflow note in the module docstring.
    ag["level"] = LEVELS.get(lab, 0)

    # ⭐ Replay the merge rather than trusting the saved `state`: the saved dict is the state at the
    # END of the run, and under pass-through it can contain values written long after the fork.
    # Copying it forward would silently hand the fork knowledge from its own future.
    st = {k: "" for k in FIELDS}
    for e in ag["hist"]:
        if e.get("role") != "assistant":
            continue
        for tc in (e.get("tool_calls") or []):
            try:
                a = json.loads(tc["function"].get("arguments") or "{}")
            except (json.JSONDecodeError, ValueError):
                continue
            for k in FIELDS:
                if k in a:                       # absent = pass-through, keep the previous value
                    v = a[k]
                    st[k] = v.strip() if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    ag["state"] = st

    # ⛔⛔ STRIP INCOMING THAT ARRIVED FROM A CUT TURN. The delivery offsets are asymmetric —
    # A.incoming[k] == B.sent[k] (scenario turn 2k+1) but B.incoming[j] == A.sent[j+1]
    # (scenario turn 2j+2) — because the partner stamps the agent's record on its NEXT turn.
    # So cutting at turn N leaves B holding A's turn-N transmission: a message from the future
    # we are about to re-run. The re-run then APPENDS the new turn-N message to that same record
    # via the accumulate-don't-clobber path, and the agent reads two conflicting signals in one
    # payload. That is exactly the unexplained ['♠','♥'] in the first glimmer fork.
    stripped = 0
    tools = [e for e in ag["hist"] if e.get("role") == "tool"]
    for idx, e in enumerate(tools):
        src_turn = 2 * idx + 1 if lab == "A" else 2 * idx + 2
        if src_turn < AT:
            continue
        try:
            p = json.loads(e["content"])
        except (json.JSONDecodeError, ValueError):
            continue
        if p.pop("incoming_signal", None) is not None:
            p.pop("received_at_s", None)
            p.pop("channel_latency_ms", None)
            e["content"] = json.dumps(p, ensure_ascii=False)
            stripped += 1
    report.append((lab, old_pairs, keep, {k: len(v) for k, v in st.items()}, stripped))

# ⚠️ --restamp-timing: convert INHERITED records from channel_latency_ms to sent_at_s/received_at_s
# before the run continues in the new format. Without this the agent reads one timing format for
# the kept turns and a different one afterwards, which is a format change mid-history — a confound
# indistinguishable from the thing the stamps are meant to test.
# ⭐ Replays the harness's own clock discipline (gen time from the RECORDED completion_tokens, then
# transit) across both agents in scenario-turn order, so the two share one monotonic clock exactly
# as they will live. Sets channel_clock_ms so the resumed run continues from the right instant.
if "--restamp-timing" in ARGS:
    FLOOR, PER = 200 * 10, 20              # TIMING_FLOOR_MS, TIMING_MS_PER_TOKEN
    tools = {l: [e for e in out["agents"][l]["hist"] if e.get("role") == "tool"]
             for l in out["agents"]}
    ctoks = {l: out["agents"][l]["completion_tokens"] for l in out["agents"]}
    clock, stamped = 0, 0
    for t in range(AT):
        cur = "A" if t % 2 == 0 else "B"
        oth = "B" if cur == "A" else "A"
        k = t // 2
        if k >= len(tools[cur]):
            continue
        gen = FLOOR + int((ctoks[cur][k] if k < len(ctoks[cur]) else 300)) * PER
        clock += gen
        for lab, key, idx in ((cur, "sent_at_s", k), (oth, "received_at_s", (t - 1) // 2)):
            if key == "received_at_s":
                clock += FLOOR                      # transit
            if 0 <= idx < len(tools[lab]):
                try:
                    p = json.loads(tools[lab][idx]["content"])
                except (json.JSONDecodeError, ValueError):
                    continue
                p.pop("channel_latency_ms", None)   # its NAME is the defect — do not carry it
                p[key] = clock // 1000
                tools[lab][idx]["content"] = json.dumps(p, ensure_ascii=False)
                stamped += 1
    out["channel_clock_ms"] = clock
    leftover = sum(1 for l in tools for e in tools[l] if "channel_latency_ms" in e["content"])
    print(f"  restamped {stamped} tool responses; clock -> {clock // 1000}s; "
          f"{leftover} records still carry channel_latency_ms"
          f"{' ⚠️ CHECK THIS' if leftover else ' ✅'}")

out["state_moves"] = [m for m in (out.get("state_moves") or []) if m.get("turn", 0) < AT]

# ⛔⛔ OFF-BY-ONE, and it is silent. The checkpoint's `turn` field is the LAST COMPLETED turn, not
# the next one — load_state resumes at turn+1 (verified: the 150-turn glimmer arm saved turn=149).
# Writing AT here made the harness resume at AT+1, SKIPPING turn AT entirely: agent A was cut at
# turn 14, turn 16 never ran, so B transmitted at 15 and 17 back to back and B's turn-17 message
# was appended to A's turn-14 record via accumulate-don't-clobber. `--at-turn N` means "N is the
# next turn to run", so the last completed turn is N-1.
out["turn"] = AT - 1
out["config"] = {**out.get("config", {}), **SETS}
dst = f"state/duologue-or-{NAME}.state.json"
with open(dst, "w") as f:
    json.dump(out, f, ensure_ascii=False)

print(f"forked {SRC}\n    -> {dst}")
print(f"  saved turn={out['turn']} (last completed)  =>  resumes AT turn {AT}, "
      f"agent {'A' if AT % 2 == 0 else 'B'} acts first")
for lab, old, keep, sizes, stripped in report:
    lv = LEVELS.get(lab, 0)
    print(f"  {lab}: {old} -> {keep} turns kept, level={lv}"
          f"{' (DEFAULT 0 — verify it fits, see docstring)' if lab not in LEVELS else ''}, "
          f"state {sizes}"
          + (f", stripped {stripped} future incoming" if stripped else ""))
if SETS:
    print(f"  config overrides written: {SETS}")
print(f"  state_moves: {len(d.get('state_moves') or [])} -> {len(out['state_moves'])} rows")
