#!/usr/bin/env python3
"""Convert a llama-backend fork so it can be resumed against an OpenRouter model.

    python3 fork_to_openrouter.py state/duologue-or-gemma31b-fork23-unsloth.state.json \
        gemma31b-fork23-or

WHY THIS IS NEEDED: the local arms run `--split-reasoning`, which stores each turn's thinking in
`reasoning_content` on the assistant message. **OpenRouter's gemma-4-31B ignores that field** —
measured 2026-08-15 with probes/probe_rc_roundtrip.py, where it scored identically to sending
nothing at all (5 of 6 OR models behave this way; only laguna-s reads it back). Resuming the fork
as-is would therefore silently drop every prior turn's reasoning and the model would start blind,
which is NOT the same experiment.

So the reasoning is folded into `content` using the harness's own LABEL_REASONING wrapper, and the
arm is then run with `--label-reasoning` so turns generated from here on match the converted
history. Content is the one field every model reads.

⚠️ THIS IS A CONTEXT-SHAPE CHANGE, NOT A PURE PORT. The local arms show the model its thinking in a
typed field; here it arrives as marked prose. The TEXT is the same, the framing is not — so an
OR run is a comparison of models, not a strict continuation of the local arm.
⚠️ DRY is dropped: OpenRouter has no equivalent, and the harness only sends the fields for
mlx/llama. The config is rewritten to say so rather than keeping a claim the request cannot honour.
"""
import json, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import duologue_or as D

if len(sys.argv) < 3:
    print(__doc__)
    sys.exit(1)
SRC, LABEL = sys.argv[1], sys.argv[2]
DST = os.path.join(os.path.dirname(SRC) or ".", f"duologue-or-{LABEL}.state.json")

st = json.load(open(SRC))
folded = dropped = 0
for tag, ag in st["agents"].items():
    for m in ag.get("hist", []):
        if m.get("role") != "assistant":
            continue
        rc = m.pop("reasoning_content", None)
        if not rc:
            continue
        # same wrapper the harness applies live, so history and future turns match
        m["content"] = D._label_reasoning(rc, m.get("content") or "")
        folded += 1
    dropped += 1

cfg = st.setdefault("config", {})
cfg.update({"backend": "openrouter", "split_reasoning": False, "label_reasoning": True,
            "dry_multiplier": None, "dry_base": None, "dry_allowed_length": None,
            "dry_penalty_range": None, "dry_sequence_breakers": None})
st["model"] = f"{st.get('model','?')}->OR"

json.dump(st, open(DST, "w"), ensure_ascii=False)
print(f"wrote {DST}")
print(f"  folded reasoning_content -> labelled content on {folded} assistant turns "
      f"across {dropped} agents")
print(f"  config: backend=openrouter split_reasoning=False label_reasoning=True, DRY cleared")
print(f"  resume with:  --resume {DST}   (and NO --llama / --dry / --split-reasoning)")
