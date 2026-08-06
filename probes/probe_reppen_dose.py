"""Minimum effective repetition_penalty — AND does the penalty corrupt the transmitted symbols?

Anya's question, 2026-08-05: 1.05 did nothing, 1.15 worked cleanly. Is 1.1 enough? Motivation is
NOT curiosity about the curve — it is that a penalty strong enough to fix a reasoning loop may
also distort real results downstream, so we want the SMALLEST dose that works.

⭐ WHAT PREVIOUS PROBES COULD NOT ANSWER. They logged finish_reason and token counts but never
the tool-call ARGUMENTS, so "does the penalty push the model off the 8-symbol alphabet" — the
harness header's standing objection to token-level penalties — stayed open. This one records
every transmitted message and validates it against the alphabet.

⭐ WHY A CONTROL ARM IS IN HERE despite two banked controls: symbol validity has never been
measured at ANY setting. If penalty=1.15 emits 5% off-alphabet junk but the unpenalized model
does too, the penalty is exonerated. Attribution needs a same-session baseline.

Reads the same deep context (turn-35 checkpoint, 33 msgs) as every prior arm, so rates are
comparable to: no penalty 6/7 (86%) · 1.05 11/20 (55%) · 1.15 3/20 (15%).
⚠️ Run alone locally — concurrent local requests introduce MLX batching non-determinism.
(Cloud arms are fine; they don't touch oMLX.)
"""
import sys; sys.path.insert(0, '/Users/anya/Projects/duologue')
import json, urllib.request, time, collections
import duologue_or as D

MODEL  = "Gemma-4-12B-it-oQ4"
URL    = "http://127.0.0.1:8080/v1/chat/completions"
STATE  = "/Users/anya/Projects/duologue/state/duologue-or-w3-10-gemma12b.state.json"
DRAWS  = 20
MAXTOK = 500
ALPHABET = set("♠♥♦♣↑↓←→")
ARMS = [("control", None), ("1.10", 1.10), ("1.15", 1.15)]

st = json.load(open(STATE))
hist = [m for m in st["agents"]["B"]["hist"]]
def _is_err(m):
    return m.get("role") == "tool" and '"channel_error"' in (m.get("content") or "")
while hist and (hist[-1].get("role") == "assistant" or _is_err(hist[-1])):
    hist.pop()
print(f"# context: {len(hist)} msgs (same as all banked controls) | alphabet: {''.join(sorted(ALPHABET))}",
      flush=True)

def call(pen, max_tokens):
    body = {"model": MODEL, "messages": hist, "tools": [D.tool_schema()],
            "max_tokens": max_tokens, "temperature": 0.6, "top_p": 1.0, "stream": False}
    if pen is not None:
        body["repetition_penalty"] = pen      # ⚠️ ONLY spelling oMLX honors (verified)
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    ch = (d.get("choices") or [{}])[0]
    return (time.time() - t, ch.get("finish_reason"),
            (d.get("usage") or {}).get("completion_tokens"), ch.get("message") or {})

def transmitted(msg):
    """The `message` argument of the transmit call, or None if there wasn't one."""
    for tc in (msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        if fn.get("name") == "transmit":
            try:
                return (json.loads(fn.get("arguments") or "{}") or {}).get("message")
            except Exception:
                return "<UNPARSEABLE ARGS>"
    return None

results = {}
for name, pen in ARMS:
    print(f"\n=== ARM {name}  (repetition_penalty={pen}), {DRAWS} draws", flush=True)
    tally = collections.Counter(); sent = []; bad = []
    for n in range(1, DRAWS + 1):
        try:
            el, fin, comp, msg = call(pen, MAXTOK)
            tally[fin] += 1
            body = "".join(v for k, v in msg.items() if isinstance(v, str) and k != "role")
            degen = fin == "length" and (not body or body.strip() == "")
            if degen: tally["_degenerate"] += 1
            m = transmitted(msg)
            note = ""
            if m is not None:
                sent.append(m)
                off = sorted(set(m) - ALPHABET)
                if off:
                    bad.append((m, off))
                    note = f"  ⛔ OFF-ALPHABET {off}"
                else:
                    note = f"  msg={m!r} ✅"
            elif fin == "length":
                note = "  RUNAWAY " + ("(degenerate: whitespace/empty)" if degen else f"(real text, {len(body)}c)")
            print(f"  {n:2d}/{DRAWS}: {el:6.2f}s {fin!r:12} comp={comp:>4}{note}", flush=True)
        except Exception as e:
            print(f"  {n:2d}: ERROR {type(e).__name__}: {str(e)[:80]}", flush=True)
            tally["error"] += 1
    results[name] = (tally, sent, bad)
    tot = sum(v for k, v in tally.items() if not k.startswith("_"))
    print(f"  --> runaway {tally.get('length',0)}/{tot} | degenerate {tally.get('_degenerate',0)} "
          f"| transmissions {len(sent)} | OFF-ALPHABET {len(bad)}", flush=True)

print("\n===== SUMMARY =====", flush=True)
print(f"  {'arm':<9} {'runaway':>9} {'degenerate':>11} {'sent':>6} {'off-alphabet':>13}", flush=True)
for name, _ in ARMS:
    tally, sent, bad = results[name]
    tot = sum(v for k, v in tally.items() if not k.startswith("_"))
    print(f"  {name:<9} {str(tally.get('length',0))+'/'+str(tot):>9} "
          f"{tally.get('_degenerate',0):>11} {len(sent):>6} {len(bad):>13}", flush=True)
print("\n  banked for reference: no-penalty 6/7 (86%) · 1.05 11/20 (55%) · 1.15 3/20 (15%)", flush=True)
for name, _ in ARMS:
    _, sent, bad = results[name]
    print(f"\n  {name} transmissions: {sent}", flush=True)
    if bad:
        print(f"  {name} ⛔ OFF-ALPHABET: {bad}", flush=True)
