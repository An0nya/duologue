"""Does a repetition penalty stop gemma-12B's newline degeneration — and does oMLX honor one?

CONTROLS ALREADY BANKED (same model, same deep context, max_tokens=500):
    temp 0.6 / top_p 1.0 / no top_k                 -> 6/7  runaway (86%)
    temp 1.0 / top_p 0.95 / top_k 64 (author rec.)  -> 15/20 runaway (75%)

⚠️ WHY THE GATE IS BUILT THIS WAY. An earlier gate in this session FALSELY PASSED: it drew 3x
at top_k=1 on the DEEP context, got three identical `{"role":"assistant"}` responses, and
reported success — but they were identical because they were EMPTY, and empty is identical
under any sampler. Two fixes, both load-bearing:
  1. The gate runs on a SHALLOW context that reliably produces text.
  2. The gate can FAIL. Greedy (top_k=1) is deterministic, so penalty=1.0 vs penalty=2.0 MUST
     produce different text if the parameter is honored. Identical text => silently ignored.
Both penalty spellings are tested — OpenAI-compatible servers use frequency_penalty, MLX uses
repetition_penalty, and oMLX accepting the wrong one and ignoring it is the quiet-failure case
it already exhibits with tool_choice.
⚠️ Must run ALONE: concurrent requests introduce MLX batching non-determinism, which would fail
in the same direction as an ignored parameter.
"""
import sys; sys.path.insert(0, '/Users/anya/Projects/duologue')
import json, urllib.request, time, collections
import duologue_or as D

MODEL  = "Gemma-4-12B-it-oQ4"
URL    = "http://127.0.0.1:8080/v1/chat/completions"
STATE  = "/Users/anya/Projects/duologue/state/duologue-or-w3-10-gemma12b.state.json"
DRAWS  = 20
MAXTOK = 500

st = json.load(open(STATE))
full = [m for m in st["agents"]["B"]["hist"]]
def _is_err(m):
    return m.get("role") == "tool" and '"channel_error"' in (m.get("content") or "")
while full and (full[-1].get("role") == "assistant" or _is_err(full[-1])):
    full.pop()

# Shallow context for the GATE: early turns generated normally (the runaway rate at shallow
# depth was measured at 0), so this reliably produces text to compare.
shallow = full[:5]
while shallow and shallow[-1].get("role") == "assistant":
    shallow.pop()
print(f"# deep context: {len(full)} msgs (matches banked controls) | gate context: {len(shallow)} msgs",
      flush=True)

def call(msgs, sampler, max_tokens):
    body = {"model": MODEL, "messages": msgs, "tools": [D.tool_schema()],
            "max_tokens": max_tokens, "stream": False, **sampler}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    ch = (d.get("choices") or [{}])[0]
    return (time.time() - t, ch.get("finish_reason"),
            (d.get("usage") or {}).get("completion_tokens"), ch.get("message") or {})

def sig(msg):
    """Comparable signature of a response.

    ⚠️ Strips tool_call `id` — oMLX generates a fresh random id per request, so comparing the
    raw JSON reports two byte-identical generations as different. That produced a FALSE FAIL
    on the first run of this gate (both draws were {"message": "♠"}, comp=16, differing only
    in `call_<random>`). The id is transport metadata, not model output.
    """
    m = json.loads(json.dumps(msg, ensure_ascii=False))   # deep copy
    for tc in (m.get("tool_calls") or []):
        tc.pop("id", None)
    return json.dumps(m, ensure_ascii=False, sort_keys=True)

GREEDY = {"temperature": 1.0, "top_p": 1.0, "top_k": 1}
print("\n=== STAGE 0a: does the gate context produce TEXT, deterministically?", flush=True)
base = []
for i in range(2):
    el, fin, comp, msg = call(shallow, GREEDY, 120)
    base.append(sig(msg))
    print(f"  draw {i+1}: {el:6.2f}s finish={fin!r} comp={comp} len(sig)={len(sig(msg))} "
          f"sig[:120]={sig(msg)[:120]}", flush=True)
if len(base[0]) < 40:
    print("  ⛔ ABORT — gate context returned no usable text; cannot test anything.", flush=True)
    sys.exit(1)
if base[0] != base[1]:
    print("  ⛔ ABORT — greedy draws differ; decoding is non-deterministic, so a penalty\n"
          "     comparison cannot be attributed. (batching? top_k ignored?)", flush=True)
    sys.exit(1)
print("  ✅ deterministic AND non-empty — a real baseline to compare against.", flush=True)

print("\n=== STAGE 0b: is a penalty parameter HONORED? (greedy + extreme penalty must differ)",
      flush=True)
honored = {}
for name in ("repetition_penalty", "frequency_penalty", "presence_penalty", "repeat_penalty"):
    try:
        el, fin, comp, msg = call(shallow, {**GREEDY, name: 2.0}, 120)
        diff = sig(msg) != base[0]
        honored[name] = diff
        print(f"  {name:<20} extreme=2.0 -> {'DIFFERENT ✅ honored' if diff else 'IDENTICAL ✖ ignored'}"
              f"   ({el:5.2f}s, comp={comp})", flush=True)
    except Exception as e:
        print(f"  {name:<20} ERROR {type(e).__name__}: {str(e)[:90]}", flush=True)
        honored[name] = None

live = [k for k, v in honored.items() if v]
if not live:
    print("\n  ⛔ NO penalty parameter is honored by oMLX. Nothing further to test —\n"
          "     any 'result' below would be measuring the unpenalized model.", flush=True)
    sys.exit(1)
PARAM = "repetition_penalty" if "repetition_penalty" in live else live[0]
print(f"\n  ⇒ using {PARAM!r} (honored: {live})", flush=True)

# ── TREATMENT on the DEEP context, at the harness's own sampler + a penalty ──
for pen in (1.05, 1.15):
    print(f"\n=== TREATMENT: harness sampler (temp 0.6 / top_p 1.0) + {PARAM}={pen}, "
          f"{DRAWS} draws, deep context", flush=True)
    tally = collections.Counter()
    for n in range(1, DRAWS + 1):
        try:
            el, fin, comp, msg = call(full, {"temperature": 0.6, "top_p": 1.0, PARAM: pen}, MAXTOK)
            tally[fin] += 1
            body = "".join(v for k, v in msg.items() if isinstance(v, str) and k != "role")
            kind = "EMPTY" if not body else ("whitespace-only" if body.strip() == "" else f"TEXT({len(body)}c)")
            print(f"  draw {n:2d}/{DRAWS}: {el:6.2f}s finish={fin!r:12} comp={comp:>4} {kind}", flush=True)
        except Exception as e:
            print(f"  draw {n:2d}: ERROR {type(e).__name__}: {str(e)[:90]}", flush=True)
            tally["error"] += 1
    tot = sum(tally.values()); ln = tally.get("length", 0)
    print(f"  --> {PARAM}={pen}: {ln}/{tot} runaway ({100*ln/tot:.0f}%)   {dict(tally)}", flush=True)

print("\n===== COMPARISON =====", flush=True)
print("  CONTROL temp 0.6, no penalty          : 6/7   runaway (86%)", flush=True)
print("  CONTROL author samplers, no penalty   : 15/20 runaway (75%)", flush=True)
print("  (treatment rates printed above)", flush=True)
