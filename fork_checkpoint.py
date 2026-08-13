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

⭐ `level` is reset to 0 by design. The trim level is a ratchet driven by measured context
fullness, so re-deriving it is both unnecessary and less trustworthy than letting the ladder
re-climb from the actual rendered size — which it does within a few turns, since the kept history
is the same bytes it was before. Forcing a level would be asserting a number we did not measure.
"""
import json, sys, copy

ARGS = sys.argv[1:]
if len(ARGS) < 2 or "--at-turn" not in ARGS:
    raise SystemExit(__doc__)

SRC, NAME = ARGS[0], ARGS[1]
AT = int(ARGS[ARGS.index("--at-turn") + 1])
SETS = {}
for i, a in enumerate(ARGS):
    if a == "--set":
        k, _, v = ARGS[i + 1].partition("=")
        SETS[k] = {"true": True, "false": False}.get(v.lower(), v)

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
    ag["level"] = 0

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
    print(f"  {lab}: {old} -> {keep} turns kept, level reset to 0, state {sizes}")
if SETS:
    print(f"  config overrides written: {SETS}")
print(f"  state_moves: {len(d.get('state_moves') or [])} -> {len(out['state_moves'])} rows")
