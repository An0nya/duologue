"""L4 gate for STATE_V2 — the state block absorbing the post-turn summary (2026-08-12).

Run: python3 selftest_state_v2.py            (exit 0 = pass, 1 = fail)

WHAT IT GUARDS
  identity — with STATE_V2 off, tool_schema(), state_from() and the system prompt must be
             BYTE-IDENTICAL to the pre-change code, imported from git rather than reimplemented.
             STATE_FIELDS is the measurement instrument; if this fails, ~80 recorded arms have
             silently changed meaning.
  effect   — with STATE_V2 on: the fields leave `required`, an OMITTED field passes through
             instead of erasing, an EMPTY field still erases, and the echo the model reads is the
             MERGED state rather than its raw submission.

⚠️ The identity half is the load-bearing half. The effect half can be re-derived by reading a
log; a silent corpus change cannot be noticed at all.

⚠️ #17 DISCIPLINE: the effect assertions drive the REAL parser and the REAL merge function, not
hand-made dicts of what they are assumed to return. The one thing still hand-built is the tool
`args` payload — that stands in for the model, which is unavailable in a unit test. The
end-to-end check that the model actually uses the feature is a live 5-turn arm, not this file.
"""
import json, os, subprocess, sys, types

HERE       = os.path.dirname(os.path.abspath(__file__))
PREV_REV   = "824ff16"   # last commit before STATE_V2
sys.path.insert(0, HERE)
import duologue_or as D

FAILS = []
def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def _load_prev_module():
    src = subprocess.run(["git", "show", f"{PREV_REV}:duologue_or.py"],
                         cwd=HERE, capture_output=True, text=True)
    if src.returncode != 0:
        return None
    mod = types.ModuleType("duologue_or_prev")
    exec(compile(src.stdout, f"<git:{PREV_REV}>", "exec"), mod.__dict__)
    return mod


# ── identity: STATE_V2 off must reproduce the pre-change harness exactly ──────
print("\n[identity] STATE_V2 off vs git", PREV_REV)
prev = _load_prev_module()
if prev is None:
    sys.exit(f"⛔ inconclusive: cannot `git show {PREV_REV}:duologue_or.py`")

for flags in ({"STATE_BLOCK": True},
              {"STATE_BLOCK": True, "LISTEN_MODE": True},
              {"STATE_BLOCK": True, "PREDICT_MODE": True},
              {"STATE_BLOCK": False}):
    for mod in (D, prev):
        mod.STATE_V2 = False
        mod.STATE_LOG_MODE = False
        # ⚠️ Pin the tool-desc mode: the module DEFAULT moved control→neutral on 2026-08-12, and
        # this gate is about the STATE_V2 change only. Without pinning, it would fail for the
        # wrong reason and hide whatever it was built to catch.
        mod.TOOL_DESC_MODE = "control"
        for k in ("STATE_BLOCK", "LISTEN_MODE", "PREDICT_MODE", "DONE_OPT_OUT", "DELAY_CONTROL"):
            setattr(mod, k, flags.get(k, False))
    a = json.dumps(D.tool_schema(), sort_keys=True, ensure_ascii=False)
    b = json.dumps(prev.tool_schema(), sort_keys=True, ensure_ascii=False)
    check(f"tool_schema identical {flags}", a == b,
          detail=f"\n    now : {a[:400]}\n    was : {b[:400]}")

# state_from: the V1 contract is a COMPLETE dict (missing key -> "")
D.STATE_BLOCK = prev.STATE_BLOCK = True
D.STATE_V2 = False
args_partial = {"message": "♠", "lexicon": "♠=hello"}
now_v1, was_v1 = D.state_from(args_partial), prev.state_from(args_partial)
check("state_from returns all 4 fields under V1", set(now_v1) == set(prev.STATE_FIELDS))
check("state_from V1 values identical to pre-change", now_v1 == was_v1,
      detail=f"\n    now: {now_v1}\n    was: {was_v1}")

# ⚠️ The ONE deliberate V1 divergence: truncation is now ANNOUNCED on the LISTEN path too. The
# two parsers had drifted (silent vs " …[TRUNCATED]"); the announcing behaviour won on both.
long_args = {"lexicon": "x" * (D.STATE_FIELD_CHARS + 50)}
check("V1 truncation now announced on both paths (known, intended divergence)",
      D.state_from(long_args)["lexicon"].endswith("…[TRUNCATED]")
      and not was_v1.get("lexicon", "").endswith("…[TRUNCATED]"))

# ── effect: STATE_V2 on ──────────────────────────────────────────────────────
print("\n[effect] STATE_V2 on")
D.STATE_V2 = True
D.STATE_BLOCK = True
D.LISTEN_MODE = D.PREDICT_MODE = False

fields = D.active_state_fields()
check("V2 adds ruled_out", "ruled_out" in fields)
# ⚠️ These two are ASSERTED DROPS, not omissions. `sent` duplicates data the trimmer never
# removes; `next` duplicated `open` almost verbatim in both smoke arms. A future re-add should
# have to argue with this gate rather than slip in.
check("V2 drops `sent` (duplicates durable tool_call message args)", "sent" not in fields)
check("V2 drops `next` (was folded into `open`)", "next" not in fields)
# ⚠️ ASSERTED REVERT: `open` must stay NARROW. Widening it to carry "what you intend to try
# next" made it a catch-all and confirmed went unwritten 5/5 turns (glimmer-sv2b-smoke).
check("`open` stays narrow (hypothesis + falsifier only)",
      "intend to try next" not in fields["open"] and "falsify" in fields["open"])
# ⚠️ `confirmed` DELIBERATELY DIVERGES from V1 as of 2026-08-13: V1's "Results that have
# reproduced" invited banking a fitted rule as a fact (gemma's 8/8-then-0/3 formula).
check("`confirmed` is observational, not results-shaped",
      "Observations that have reproduced" in fields["confirmed"]
      and fields["confirmed"] != D.STATE_FIELDS["confirmed"])
check("`ruled_out` is about failed predictions (gives it an inflow)",
      "stopped predicting" in fields["ruled_out"])
check("neither reworded field uses a prohibition",
      not any(x in fields["confirmed"] + fields["ruled_out"]
              for x in ("do not", "Do not", "never", "only if")))
# ⚠️ ASSERTED REVERT: a per-field "leave this out" instruction generalises into a global
# licence to omit — sv2c wrote NOTHING to any field, 20/20 omitted. Say what to write.
check("`definitions` replaces `lexicon` (symbol-dictionary red herring)",
      "definitions" in fields and "lexicon" not in fields)
check("`definitions` is not symbol-only", "sequence, or structure" in fields["definitions"])
check("`definitions` does NOT instruct omission",
      "Leave this field out" not in fields["definitions"])
check("V1 field set is untouched by the revision",
      list(D.STATE_FIELDS) == ["lexicon", "confirmed", "open", "sent"])

# ── open + no-cap variants ───────────────────────────────────────────────────
D.STATE_OPEN_MODE = True
of = D.active_state_fields()
check("open mode is ONE free field only", list(of) == ["notes"], detail=str(list(of)))
check("open mode field is genuinely unstructured", "you decide what belongs here" in of["notes"])
D.STATE_OPEN_MODE = False

D.STATE_NO_STATED_CAP = True
nc = D.tool_schema()["function"]["parameters"]["properties"]["definitions"]["description"]
check("no-cap mode states NO character budget", "characters" not in nc, detail=nc)
check("no-cap mode still explains pass-through", "keep your previous entry unchanged" in nc)
check("no-cap backstop still truncates and ANNOUNCES",
      D.state_from({"definitions": "z" * (D.STATE_HARD_CAP_CHARS + 50)})["definitions"]
      .endswith("…[TRUNCATED]"))
check("no-cap backstop is ~1000 tokens, not unlimited", D.STATE_HARD_CAP_CHARS == 4000)
D.STATE_NO_STATED_CAP = False

sch = D.tool_schema()
req = sch["function"]["parameters"]["required"]
check("state fields are NOT required under V2", not (set(fields) & set(req)), detail=str(req))
check("message is still required", "message" in req)
check("pass-through is explained in the tool description",
      "keep your previous entry unchanged"
      in sch["function"]["parameters"]["properties"]["definitions"]["description"])

# the parser must return a PARTIAL dict — absence is the signal
parsed = D.state_from({"message": "♠", "definitions": "♠=hello", "open": ""})
check("omitted keys absent from parse (not present-and-empty)",
      set(parsed) == {"definitions", "open"}, detail=str(parsed))

# the merge is where pass-through actually lives
state = {k: "" for k in fields}
state.update({"definitions": "OLD-LEX", "confirmed": "OLD-CONF", "open": "OLD-OPEN"})
moves = D.merge_state(state, {"definitions": "NEW-LEX", "confirmed": "OLD-CONF", "open": ""})
check("updated  → value replaced", moves["definitions"] == "updated" and state["definitions"] == "NEW-LEX")
check("unchanged → identical resubmission is labelled, not counted as an update",
      moves["confirmed"] == "unchanged" and state["confirmed"] == "OLD-CONF")
check("cleared  → explicit empty still erases", moves["open"] == "cleared" and state["open"] == "")
check("omitted  → PASSES THROUGH (this is the whole feature)",
      moves["ruled_out"] == "omitted")
check("omitted field keeps its prior value",
      D.merge_state({"definitions": "KEEP"}, {})["definitions"] == "omitted")

# ⭐ the closed-loop guard: the model must be echoed what it HOLDS, not what it just sent
st = {k: "" for k in fields}
st["definitions"] = "CARRIED"
D.STATE_MOVES.clear()
echo = D._merged_state(st, {"confirmed": "fresh"}, "A", 7)
check("echo is the MERGED state, not the raw submission",
      echo.get("definitions") == "CARRIED" and echo.get("confirmed") == "fresh", detail=str(echo))
check("a move row is recorded for the turn",
      len(D.STATE_MOVES) == 1 and D.STATE_MOVES[0]["turn"] == 7
      and D.STATE_MOVES[0]["moves"]["definitions"] == "omitted")

# ── log variant ──────────────────────────────────────────────────────────────
print("\n[effect] STATE_LOG_MODE")
D.STATE_LOG_MODE = True
lf = D.active_state_fields()
check("log variant has one free slot, not ruled_out/next",
      "log" in lf and not ({"ruled_out", "next"} & set(lf)), detail=str(list(lf)))
check("log field gets a bigger budget than the typed ones",
      D.field_cap("log") > D.field_cap("confirmed")
      and D.field_stated_cap("log") > D.field_stated_cap("confirmed"),
      detail=f"log={D.field_cap('log')}/{D.field_stated_cap('log')} "
             f"confirmed={D.field_cap('confirmed')}/{D.field_stated_cap('confirmed')}")
# ⭐ The STATED budget must sit BELOW the one that truncates — invisible bumpers.
check("stated budget is below the hard cap under V2",
      D.field_stated_cap("confirmed") < D.field_cap("confirmed"),
      detail=f"stated={D.field_stated_cap('confirmed')} hard={D.field_cap('confirmed')}")
check("the description quotes the STATED number, not the hard one",
      f"Around {D.field_stated_cap('confirmed')} characters"
      in D.tool_schema()["function"]["parameters"]["properties"]["confirmed"]["description"])
over = D.state_from({"log": "y" * (D.field_cap("log") + 10)})["log"]
check("log truncation is announced", over.endswith("…[TRUNCATED]"))
check("log truncates at ITS cap, not the flat one",
      len(over) > D.STATE_FIELD_CHARS + 100)

# ── framing sentence ─────────────────────────────────────────────────────────
print("\n[effect] system prompt framing")
D.STATE_LOG_MODE = False
BASE = "SCENARIO TEXT."
D.STATE_V2 = False
check("framing ABSENT when V2 is off (corpus prompts untouched)",
      D.add_state_v2_framing(BASE) == BASE)
D.STATE_V2 = True
framed = D.add_state_v2_framing(BASE)
check("framing present when V2 is on", framed.startswith(BASE) and len(framed) > len(BASE))
# ⛔ STANDING RULE (commit 43ec47e): the prompt must never assert a false fact about the
# environment. At trim level 0 nothing has been dropped yet, so "your reasoning IS lost" would be
# false at the moment the model first reads it. The hedge is what keeps this honest.
check("framing is HEDGED, not a false assertion",
      "may not" in framed and "may be compressed or lost" in framed
      and "will be lost" not in framed and "has been lost" not in framed)
check("framing teaches the pass-through move",
      "leave a field out" in framed)

D.STATE_V2 = False
D.STATE_LOG_MODE = False
# ── LABEL_REASONING ──────────────────────────────────────────────────────────
print("\n[effect] LABEL_REASONING")
D.LABEL_REASONING = False
off = D._assistant_msg("RC\nCONTENT", "RC", "CONTENT", [])
check("off is byte-identical to the pre-change merge (corpus safe)",
      off == {"role": "assistant", "content": "RC\nCONTENT", "tool_calls": []}, detail=str(off))
D.LABEL_REASONING = True
on = D._assistant_msg("RC\nCONTENT", "RC", "CONTENT", [])["content"]
check("on marks the reasoning span", on.startswith(D.REASONING_LABEL_OPEN)
      and D.REASONING_LABEL_CLOSE in on)
check("on keeps BOTH the reasoning and the spoken content",
      "RC" in on and on.rstrip().endswith("CONTENT"), detail=repr(on))
check("reasoning-only turns are still labelled",
      D.REASONING_LABEL_OPEN in D._assistant_msg("RC", "RC", "", [])["content"])
# ⚠️ The <think>-recovery case: rc is a SUBSTRING of content, so re-merging would DUPLICATE it.
dup = D._assistant_msg("<think>T</think>SAID", "T", "<think>T</think>SAID", [])["content"]
check("think-tag-recovered turns are left alone (no duplication)",
      dup == "<think>T</think>SAID" and D.REASONING_LABEL_OPEN not in dup, detail=repr(dup))
check("label uses no markup a template could strip",
      "<" not in D.REASONING_LABEL_OPEN and ">" not in D.REASONING_LABEL_OPEN)
D.LABEL_REASONING = False

# ── STATE_DIFF_HISTORY ───────────────────────────────────────────────────────
print("\n[effect] STATE_DIFF_HISTORY")
import json as _json
def _tc(**kw):
    return [{"id":"c","type":"function","function":{"name":"transmit",
             "arguments":_json.dumps(kw, ensure_ascii=False)}}]
_h = [{"role":"system","content":"S"}]
for _v in ("A","A","B"):        # confirmed changes, then repeats, then changes
    _h += [{"role":"assistant","content":"reasoning "*80,"tool_calls":_tc(message="x", confirmed=_v)},
           {"role":"tool","tool_call_id":"c","content":'{"status":"transmitted","sent":"x"}'}]
_h += [{"role":"assistant","content":"r","tool_calls":_tc(message="x", confirmed="B")},
       {"role":"tool","tool_call_id":"c","content":'{"status":"transmitted","sent":"x"}'}]
D.STATE_V2 = True; D.STATE_BLOCK = True
def _fields(msgs):
    out=[]
    for m in msgs:
        if m.get("role")=="assistant" and m.get("tool_calls"):
            a=_json.loads(m["tool_calls"][0]["function"]["arguments"])
            out.append("confirmed" in a)
    return out
D.STATE_DIFF_HISTORY = False
_off = _fields(D.build_send_history(_h, level=7, completion_tokens=[400]*4))
D.STATE_DIFF_HISTORY = True
_on  = _fields(D.build_send_history(_h, level=7, completion_tokens=[400]*4))
check("diff off drops state from trimmed turns (old behaviour)", _off.count(True) < _on.count(True),
      detail=f"off={_off} on={_on}")
check("diff on keeps the turn that CHANGED the field", _on[0] is True, detail=str(_on))
check("diff on drops the turn that merely RESTATED it", _on[1] is False, detail=str(_on))
check("diff on keeps the later CHANGE", _on[2] is True, detail=str(_on))
# ⚠️ The two-phase walk: comparing and updating in one pass made every field equal to itself and
# the diff kept NOTHING — silent deletion rather than compression.
check("diff keeps something at all (guards the one-pass bug)", any(_on))
D.STATE_V2 = True
check("elision is disclosed in the SYSTEM prompt, not at the elision site",
      D.STATE_DIFF_FRAMING in D.add_state_v2_framing("X"))
D.STATE_DIFF_HISTORY = False
check("framing sentence absent when the feature is off",
      D.STATE_DIFF_FRAMING not in D.add_state_v2_framing("X"))

# ── resume gate coverage ─────────────────────────────────────────────────────
print("\n[effect] CONTAMINATING coverage")
for _k in ("state_fields", "state_v2", "state_diff_history", "label_reasoning",
           "state_open_mode", "state_no_stated_cap"):
    check(f"{_k} is gated on resume", _k in D.CONTAMINATING)
# ⚠️ The absent-key rule: a checkpoint predating a flag must NOT false-mismatch when the flag is
# off now, but MUST mismatch when it is on — otherwise the natural fix is RESUME_FORCE_CONFIG=1,
# which then masks real mismatches.
D.STATE_V2 = True
_saved = {k: v for k, v in D.current_config("26").items() if k != "state_v2"}
check("absent key + truthy now = caught", "state_v2" not in _saved)

print("\n" + ("⛔ FAIL: " + ", ".join(FAILS) if FAILS else "GATE PASS"))
sys.exit(1 if FAILS else 0)
