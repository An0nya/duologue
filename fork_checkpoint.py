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
    # hist is [system, assistant, tool, assistant, tool, ...]; agent turn k is at 1+2k.
    # Scenario turns interleave, so agent A holds even turns and B odd — agent turn k is
    # scenario turn 2k + (0 if lab == "A" else 1).
    base = 0 if lab == "A" else 1
    keep = sum(1 for k in range(len(ag["hist"]) // 2) if 2 * k + base < AT)
    old_pairs = len(ag["hist"]) // 2
    ag["hist"] = ag["hist"][:1 + 2 * keep]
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
    report.append((lab, old_pairs, keep, {k: len(v) for k, v in st.items()}))

out["state_moves"] = [m for m in (out.get("state_moves") or []) if m.get("turn", 0) < AT]
out["turn"] = AT
out["config"] = {**out.get("config", {}), **SETS}
dst = f"state/duologue-or-{NAME}.state.json"
with open(dst, "w") as f:
    json.dump(out, f, ensure_ascii=False)

print(f"forked {SRC}\n    -> {dst}   at turn {AT}  (next actor: "
      f"{'A' if AT % 2 == 0 else 'B'})")
for lab, old, keep, sizes in report:
    lv = LEVELS.get(lab, 0)
    print(f"  {lab}: {old} -> {keep} turns kept, level={lv}"
          f"{' (DEFAULT 0 — verify it fits, see docstring)' if lab not in LEVELS else ''}, "
          f"state {sizes}")
if SETS:
    print(f"  config overrides written: {SETS}")
print(f"  state_moves: {len(d.get('state_moves') or [])} -> {len(out['state_moves'])} rows")
