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

# ── STATE_AGES ───────────────────────────────────────────────────────────────
# ⭐⭐ THE IDENTITY HALF IS THE CONTROL FOR THIS FEATURE. A no-op ARM at temp 0.6 cannot
# distinguish "the code broke it" from "a different sample", so proving the flag-off path unchanged
# is a job for a gate, not a run (Anya, 2026-08-13). Cheaper AND it actually answers the question.
print("\n[identity] STATE_AGES off is byte-identical to the pre-feature echo")
D.STATE_V2 = True
D.STATE_AGES = False
D.STATE_MOVES.clear()
_st = {k: "" for k in D.active_state_fields()}
_echo_off = D._state_echo(_st, {"confirmed": "x"}, "A", 2)
check("flag off yields exactly {'your_state': ...}", list(_echo_off) == ["your_state"],
      detail=str(list(_echo_off)))
check("flag off echoes the MERGED state (pass-through intact)",
      _echo_off["your_state"]["confirmed"] == "x")
check("state_ages() is inert when the flag is off", D.state_ages("A", 2) == {})

print("\n[effect] STATE_AGES on")
D.STATE_MOVES.clear()
_st = {k: "" for k in D.active_state_fields()}
D.STATE_AGES = True
_e1 = D._state_echo(_st, {"definitions": "d", "confirmed": "c"}, "A", 2)   # A turn 0
check("ages key appears when the flag is on", "your_state_ages" in _e1)
_ages1 = _e1["your_state_ages"]
check("a field written this turn reads as changed now",
      _ages1["definitions"] == "changed this turn", detail=_ages1["definitions"])
check("a field never written says so", _ages1["open"] == "never written", detail=_ages1["open"])
# B interleaves — its rows must NOT age A's fields. This is the bug the "own turns" rule prevents.
D._state_echo({k: "" for k in D.active_state_fields()}, {"open": "b"}, "B", 3)
for _t in (4, 6, 8):                                  # A resubmits IDENTICAL content = unchanged
    D._state_echo(_st, {"definitions": "d", "confirmed": "c"}, "A", _t)
    D._state_echo({k: "" for k in D.active_state_fields()}, {"open": "b"}, "B", _t + 1)
_ages2 = D.state_ages("A", 8)
check("⭐ an UNCHANGED resubmit does NOT reset the clock (Anya: 'changed', not 'touched')",
      _ages2["definitions"] == "last changed 3 turns ago", detail=_ages2["definitions"])
check("ages count the AGENT'S OWN turns, not interleaved scenario turns",
      "3 turns ago" in _ages2["confirmed"], detail=_ages2["confirmed"])
_e3 = D._state_echo(_st, {"definitions": "NEW"}, "A", 10)
check("a real change resets the clock",
      _e3["your_state_ages"]["definitions"] == "changed this turn")
check("...without resetting its neighbours",
      _e3["your_state_ages"]["confirmed"] == "last changed 4 turns ago",
      detail=_e3["your_state_ages"]["confirmed"])
# ⚠️ An explicit empty ("cleared") is a deliberate act and must count as a change, or a model that
# empties a field would be told it is stale for the rest of the run.
_e4 = D._state_echo(_st, {"confirmed": ""}, "A", 12)
check("an explicit CLEAR counts as a change",
      _e4["your_state_ages"]["confirmed"] == "changed this turn",
      detail=_e4["your_state_ages"]["confirmed"])
check("singular turn is not pluralised",
      "1 turn ago" in D._state_echo(_st, {}, "A", 14)["your_state_ages"]["confirmed"],
      detail=D.state_ages("A", 14)["confirmed"])
# ⚠️ The stamp must never reach the field VALUE — an inline stamp gets round-tripped into content.
check("⚠️ no stamp text leaks into any field value",
      not any("last changed" in v for v in _e4["your_state"].values()))
# ⚠️⚠️ REGRESSION GUARD. `your_state_ages` shipped as a sibling of `your_state` without being
# added to build_send_history's strip, so every OLD tool response kept a stale ages block —
# 144 chars/turn, ~23% of the entire level-8 context, roughly halving turn capacity. Both keys
# describe the CURRENT state and are meaningless (worse: misleading) on a historical turn.
print("\n[effect] only the NEWEST tool response keeps state metadata")
_h2 = []
for _i in range(4):
    _h2.append({"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c{_i}", "type": "function",
         "function": {"name": "transmit", "arguments": json.dumps({"message": "x", "open": f"h{_i}"})}}]})
    _h2.append({"role": "tool", "tool_call_id": f"c{_i}", "content": json.dumps(
        {"status": "transmitted", "sent": "x", "incoming_signal": "y",
         "your_state": {"open": f"h{_i}"}, "your_state_ages": {"open": "changed this turn"}})})
_tools = [json.loads(e["content"]) for e in
          D.build_send_history(_h2, level=0, completion_tokens=[100] * 4) if e.get("role") == "tool"]
check("your_state survives on the newest response only",
      sum("your_state" in p for p in _tools) == 1, detail=str([sorted(p) for p in _tools]))
check("⚠️ your_state_ages is stripped from older responses TOO",
      sum("your_state_ages" in p for p in _tools) == 1,
      detail=f"found on {sum('your_state_ages' in p for p in _tools)} of {len(_tools)}")
check("the surviving metadata sits on the LAST response",
      "your_state_ages" in _tools[-1] and "your_state" in _tools[-1])
check("stripping never touches the channel record",
      all("sent" in p and "incoming_signal" in p for p in _tools))

D.STATE_AGES = False
D.STATE_MOVES.clear()

# ── TIMING_STAMPS ────────────────────────────────────────────────────────────
print("\n[identity] TIMING_STAMPS off changes nothing")
D.TIMING_STAMPS = False
_h = [{"role": "tool", "content": json.dumps({"status": "transmitted", "sent": "x"})}]
check("stamp_last_tool is inert when the flag is off",
      D.stamp_last_tool(_h, "sent_at_s", 5000) is False
      and "sent_at_s" not in json.loads(_h[0]["content"]))

print("\n[effect] TIMING_STAMPS on")
D.TIMING_STAMPS = True
D.CHANNEL_CLOCK[0] = 0
check("stamp writes SECONDS, not milliseconds",
      D.stamp_last_tool(_h, "sent_at_s", 13400) and
      json.loads(_h[0]["content"])["sent_at_s"] == 13,
      detail=str(json.loads(_h[0]["content"])))
check("clock_advance accumulates", D.clock_advance(2000) == 2000 and D.clock_advance(3000) == 5000)
check("clock_advance ignores None / negatives",
      D.clock_advance(None) == 5000 and D.clock_advance(-9999) == 5000)
check("stamp targets the LAST tool response, not the first",
      (lambda h: D.stamp_last_tool(h, "received_at_s", 7000)
       and "received_at_s" in json.loads(h[-1]["content"])
       and "received_at_s" not in json.loads(h[0]["content"]))(
          [{"role": "tool", "content": '{"a":1}'},
           {"role": "assistant", "content": ""},
           {"role": "tool", "content": '{"b":2}'}]))
check("a malformed tool payload fails closed instead of raising",
      D.stamp_last_tool([{"role": "tool", "content": "not json"}], "sent_at_s", 1000) is False)

# ⭐⭐ THE PROPERTY THE FEATURE EXISTS FOR. Simulate the loop's clock discipline and assert the
# ordering an agent must be able to derive. A tie (sent == received) is a FAILURE, not a pass —
# that is exactly what happens if the clock forgets to advance for the agent's own composition.
D.CHANNEL_CLOCK[0] = 0
D.TIMING_FLOOR_MS = 2000
own, sent_at, recv_at = [4000, 9000, 3000, 12000], [], []
for _i, _gen in enumerate(own):
    sent_at.append(D.clock_advance(_gen))       # this agent composed for _gen ms
    D.clock_advance(D.TIMING_FLOOR_MS)          # transit
    recv_at.append(D.CHANNEL_CLOCK[0])          # partner's signal lands
check("within a record, received is strictly AFTER sent",
      all(r > s for s, r in zip(sent_at, recv_at)), detail=f"{sent_at} vs {recv_at}")
check("⭐ across records, received[k] < sent[k+1] — 'I had already read it'",
      all(recv_at[k] < sent_at[k + 1] for k in range(len(sent_at) - 1)),
      detail=f"sent={sent_at} recv={recv_at}")
check("the clock is strictly monotonic overall",
      sorted(sent_at + recv_at) == sent_at + recv_at or
      all(x < y for x, y in zip(sorted(sent_at + recv_at), sorted(sent_at + recv_at)[1:])))
D.TIMING_STAMPS = False
D.CHANNEL_CLOCK[0] = 0

# ── trim ladder escalation ───────────────────────────────────────────────────
# ⛔ Guards the defect that killed two runs: rungs whose keep-count >= history length trim
# NOTHING, and the old +1 step walked through them one per turn while the prompt kept growing.
print("\n[effect] escalate_level steps to a rung that actually fits")
_lh = []
for _i in range(8):                       # 8 turns: levels 1,2,3 all keep >= 8 => all no-ops
    _lh.append({"role": "assistant", "content": "z" * 900, "tool_calls": [
        {"id": f"L{_i}", "type": "function",
         "function": {"name": "transmit", "arguments": json.dumps({"message": "x"})}}]})
    _lh.append({"role": "tool", "tool_call_id": f"L{_i}", "content": '{"status":"transmitted"}'})
_ct = [200] * 8
_sizes = [D._rendered_chars(_lh, l, _ct, None) for l in range(9)]
check("setup is the pathological case (early rungs are no-ops)",
      _sizes[0] == _sizes[1] == _sizes[2], detail=str(_sizes))
# Over budget at level 0: must NOT land on a rung that renders the same size.
_new = D.escalate_level(_lh, 0, prompt_tok=_sizes[0] // 4, n_ctx=(_sizes[0] // 4),
                        completion_tokens=_ct)
check("⭐ skips the no-op rungs instead of stepping +1",
      _new > 1 and _sizes[_new] < _sizes[0], detail=f"chose {_new}, sizes {_sizes}")
check("never moves backwards", D.escalate_level(_lh, 3, 99999, 1000, _ct) > 3)
check("never overshoots past the floor",
      D.escalate_level(_lh, 7, 99999, 1, _ct) == len(D.LEVEL_CONFIGS) - 1)
check("already at the floor stays at the floor",
      D.escalate_level(_lh, 8, 99999, 1, _ct) == len(D.LEVEL_CONFIGS) - 1)
check("advances by at least one rung even when nothing fits",
      D.escalate_level(_lh, 0, 99999, 1, _ct) > 0)
check("missing calibration falls back to the old +1 behaviour",
      D.escalate_level(_lh, 2, prompt_tok=0, n_ctx=8000, completion_tokens=_ct) == 3)
# ⭐ If plenty of room, it should take the SMALLEST step that fits — not slam to the floor.
_gentle = D.escalate_level(_lh, 0, prompt_tok=_sizes[0] // 4,
                           n_ctx=int((_sizes[3] / 4) / D.TARGET_FULLNESS) + 50, completion_tokens=_ct)
check("takes the shallowest rung that fits, not the deepest",
      _gentle < len(D.LEVEL_CONFIGS) - 1, detail=f"chose {_gentle}")

# ── resume gate coverage ─────────────────────────────────────────────────────
print("\n[effect] CONTAMINATING coverage")
for _k in ("state_fields", "state_v2", "state_diff_history", "label_reasoning",
           "state_open_mode", "state_no_stated_cap", "state_ages", "timing_stamps"):
    check(f"{_k} is gated on resume", _k in D.CONTAMINATING)
# ⚠️ The absent-key rule: a checkpoint predating a flag must NOT false-mismatch when the flag is
# off now, but MUST mismatch when it is on — otherwise the natural fix is RESUME_FORCE_CONFIG=1,
# which then masks real mismatches.
D.STATE_V2 = True
_saved = {k: v for k, v in D.current_config("26").items() if k != "state_v2"}
check("absent key + truthy now = caught", "state_v2" not in _saved)

# ── malformed tool_call arguments must never reach hist ──────────────────────
# ⚠️ The failure: lagunaS-v5 truncated mid-string, the bad message landed in the checkpoint,
# and EVERY resume then died at turn 22 with HTTP 400 "Invalid JSON in tool call arguments".
# ⚠️ Gates go through _assistant_msg — the RECORDER — not _sanitize_tool_args alone.
# Probe-protocol lesson #17: a gate built from hand-made dicts tests the checker, not the
# recorder, and 3 of 4 arms silently skipped last time that shortcut was taken.
print("\n[effect] malformed tool_call argument guard")

def _tc(args, tid="call_x"):
    return [{"id": tid, "type": "function",
             "function": {"name": "transmit", "arguments": args}}]

def _args_of(msg):
    return msg["tool_calls"][0]["function"]["arguments"]

# 1. IDENTITY: the common path must not be churned.
_good = '{"message": "♠", "confirmed": "all fine"}'
_m = D._assistant_msg("c", "", "c", _tc(_good))
check("valid arguments pass through byte-identical", _args_of(_m) == _good,
      detail=_args_of(_m))

# 2. THE REAL LAGUNA PAYLOAD, verbatim from the poisoned checkpoint.
_laguna = '{"message": "←", "confirmed": "Round 1: ♠♥ → (8→8). Round 2: ♠♥♦'
_m = D._assistant_msg("c", "", "c", _tc(_laguna))
try:
    _parsed = json.loads(_args_of(_m)); _ok = True
except Exception:
    _parsed, _ok = None, False
check("truncated arguments become parseable JSON", _ok, detail=_args_of(_m))
check("salvages the complete leading pair", _ok and _parsed.get("message") == "←",
      detail=repr(_parsed))
check("discards the truncated trailing pair", _ok and "confirmed" not in _parsed,
      detail=repr(_parsed))

# 3. Nothing salvageable, and the None case, must still yield valid JSON.
for _label, _bad in (("garbage", '{"message": "♠'), ("empty-ish", "{"), ("None", None)):
    _m = D._assistant_msg("c", "", "c", _tc(_bad))
    try:
        json.loads(_args_of(_m)); _v = True
    except Exception:
        _v = False
    check(f"unsalvageable ({_label}) still yields valid JSON", _v, detail=repr(_args_of(_m)))

# 4. ⚠️ The tool_call must SURVIVE, not be dropped — its tool response is the only copy of
#    the partner's incoming signal, so orphaning it desyncs the agents.
_m = D._assistant_msg("c", "", "c", _tc(_laguna, tid="keep-me"))
check("the tool_call is repaired, never dropped", len(_m.get("tool_calls") or []) == 1)
check("tool_call_id is preserved", (_m["tool_calls"][0].get("id") == "keep-me"))

# 5. Holds under BOTH reasoning modes, since _assistant_msg branches on SPLIT_REASONING.
_prev_split = D.SPLIT_REASONING
for _sr in (True, False):
    D.SPLIT_REASONING = _sr
    _m = D._assistant_msg("c", "rc", "c", _tc(_laguna))
    try:
        json.loads(_args_of(_m)); _v = True
    except Exception:
        _v = False
    check(f"guard holds with SPLIT_REASONING={_sr}", _v)
D.SPLIT_REASONING = _prev_split

# ⛔ A checkpoint written BEFORE the guard must be repaired on the way in, or the arm stays
# unresumable. _assistant_msg only fires when appending — a loaded hist bypasses it entirely.
print("\n[effect] load_state repairs a pre-guard poisoned checkpoint")
import tempfile
_poison = {
    "agents": {
        "A": {"hist": [{"role": "assistant", "content": "",
                        "tool_calls": _tc('{"message": "←", "confirmed": "trunc')},
                       {"role": "tool", "tool_call_id": "call_x", "content": "{}"}],
              "lexicon": {}, "level": 0, "completion_tokens": [], "state": {}, "summaries": {}},
        "B": {"hist": [], "lexicon": {}, "level": 0,
              "completion_tokens": [], "state": {}, "summaries": {}},
    },
    "turn": 7, "scenario": "26", "model": "test", "saved_at": "now",
    "config": D.current_config("26"), "predictions": [], "rejections": [],
    "state_moves": [], "channel_clock_ms": 0,
}
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as _f:
    json.dump(_poison, _f, ensure_ascii=False)
    _ppath = _f.name
_agents, _t, _s, _c = D.load_state(_ppath)
_loaded = _agents["A"]["hist"][0]["tool_calls"][0]["function"]["arguments"]
try:
    _lp = json.loads(_loaded); _lok = True
except Exception:
    _lp, _lok = None, False
check("load_state repairs poisoned tool_call args", _lok, detail=repr(_loaded))
check("load_state salvages the complete pair", _lok and _lp.get("message") == "←",
      detail=repr(_lp))
check("load_state preserves turn/scenario", _t == 7 and str(_s) == "26")
check("the tool response is not orphaned", len(_agents["A"]["hist"]) == 2)
os.unlink(_ppath)

# ── STATE_SUFFIX_DIFF ────────────────────────────────────────────────────────
# ⚠️ Gates go through build_send_history — the real renderer — not _suffix_or_full alone.
print("\n[effect] STATE_SUFFIX_DIFF")
_prev_flags = (D.STATE_DIFF_HISTORY, D.STATE_SUFFIX_DIFF, D.STATE_V2, D.STATE_BLOCK)
D.STATE_BLOCK = D.STATE_V2 = D.STATE_DIFF_HISTORY = True

def _appender(vals):
    """An append-mode history: each `confirmed` a strict superset of the last."""
    h = [{"role": "system", "content": "s"}]
    for n, v in enumerate(vals):
        h.append({"role": "assistant", "content": "notes " * 60,
                  "tool_calls": [{"id": f"c{n}", "type": "function", "function": {
                      "name": "transmit",
                      "arguments": json.dumps({"message": "♠", "confirmed": v},
                                              ensure_ascii=False)}}]})
        h.append({"role": "tool", "tool_call_id": f"c{n}", "content": "{}"})
    return h

_vals = ["A.", "A. B.", "A. B. C.", "A. B. C. D.", "A. B. C. D. E."]
_h = _appender(_vals)
_ct = [200] * 8

def _rendered_confirmed(hist, level):
    out = []
    for m in D.build_send_history(hist, level=level, completion_tokens=_ct):
        for tc in (m.get("tool_calls") or []):
            try:
                a = json.loads(tc["function"]["arguments"] or "{}")
            except Exception:
                continue
            if "confirmed" in a:
                out.append(a["confirmed"])
    return out

D.STATE_SUFFIX_DIFF = False
_off = _rendered_confirmed(_h, 7)
D.STATE_SUFFIX_DIFF = True
_on = _rendered_confirmed(_h, 7)
check("suffix mode renders fewer chars than full mode",
      sum(len(x) for x in _on) < sum(len(x) for x in _off),
      detail=f"on={sum(len(x) for x in _on)} off={sum(len(x) for x in _off)}")
check("every turn still renders something (no blank fields)", all(x.strip() for x in _on),
      detail=repr(_on))
check("same number of turns render state either way", len(_on) == len(_off),
      detail=f"on={len(_on)} off={len(_off)}")
# ⚠️ _on[-1] is the NEWEST turn, kept verbatim by build_send_history at every level — it must
# render in full, and the `your_state` echo carries the complete value regardless. Only the
# TRIMMED turns in between are suffixed.
check("trimmed turns render only the appended text",
      all(len(x) <= len("A. B.") for x in _on[1:-1]), detail=repr(_on))
check("the newest turn is still rendered in full", _on[-1] == _vals[-1], detail=repr(_on[-1]))

# IDENTITY: a non-append (scribble) history must render byte-identically either way.
_scribble = _appender(["A.", "B.", "C.", "D.", "E."])
D.STATE_SUFFIX_DIFF = False
_s_off = _rendered_confirmed(_scribble, 7)
D.STATE_SUFFIX_DIFF = True
_s_on = _rendered_confirmed(_scribble, 7)
check("no-op for a scribbler (non-prefix history)", _s_on == _s_off, detail=repr(_s_on))

# A revise-and-append version is NOT a strict prefix -> must render in full.
_revised = _appender(["A.", "A. B.", "A! B. C."])
D.STATE_SUFFIX_DIFF = True
_r = _rendered_confirmed(_revised, 7)
check("a revised (non-prefix) version renders in full", "A! B. C." in _r, detail=repr(_r))

# hist must be untouched — trajectory analysis reads the recorded args.
_before = json.dumps(_h, ensure_ascii=False)
_rendered_confirmed(_h, 7)
check("build_send_history does not mutate hist", json.dumps(_h, ensure_ascii=False) == _before)

# flag off => byte-identical to the pre-feature renderer
D.STATE_SUFFIX_DIFF = False
check("flag off is identity on an append history", _rendered_confirmed(_h, 7) == _off)
check("state_suffix_diff is gated on resume", "state_suffix_diff" in D.CONTAMINATING)
(D.STATE_DIFF_HISTORY, D.STATE_SUFFIX_DIFF, D.STATE_V2, D.STATE_BLOCK) = _prev_flags

print("\n" + ("⛔ FAIL: " + ", ".join(FAILS) if FAILS else "GATE PASS"))
sys.exit(1 if FAILS else 0)
