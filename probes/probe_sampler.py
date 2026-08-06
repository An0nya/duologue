"""Does running gemma-4-12B at its AUTHOR-RECOMMENDED sampler settings stop the newline loop?

CONTROL (banked, /tmp/baseline_temp06.out): same model, same context, temp 0.6 / top_p 1.0 /
no top_k  =>  6 of 7 draws ran away to the cap (86%), emitting pure newlines.
TREATMENT: google/gemma-4-12B-it card recommends temperature=1.0, top_p=0.95, top_k=64.

⭐ STAGE 0 IS AN IDENTITY GATE, NOT A FORMALITY. oMLX already accepts `tool_choice` and
SILENTLY IGNORES IT, so an unsupported sampler field is the quiet-failure case: the run would
look clean and mean nothing. top_k=1 forces greedy decoding, so if top_k is honored the draws
must be IDENTICAL. If they differ, top_k is being dropped and the treatment result below is
uninterpretable — the script aborts rather than reporting a number it cannot defend.
"""
import sys; sys.path.insert(0, '/Users/anya/Projects/duologue')
import json, urllib.request, time, collections
import duologue_or as D

MODEL  = "Gemma-4-12B-it-oQ4"
URL    = "http://127.0.0.1:8080/v1/chat/completions"
MAXTOK = 500
DRAWS  = 20
STATE  = "/Users/anya/Projects/duologue/state/duologue-or-w3-10-gemma12b.state.json"
RECOMMENDED = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}   # google/gemma-4-12B-it card

st = json.load(open(STATE))
hist = [m for m in st["agents"]["B"]["hist"]]
def _is_err(m):
    return m.get("role") == "tool" and '"channel_error"' in (m.get("content") or "")
while hist and (hist[-1].get("role") == "assistant" or _is_err(hist[-1])):
    hist.pop()
print(f"# context: {len(hist)} messages (identical to the banked baseline)", flush=True)

def call(sampler, max_tokens, stream=False):
    body = {"model": MODEL, "messages": hist, "tools": [D.tool_schema()],
            "max_tokens": max_tokens, "stream": stream, **sampler}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    ch = (d.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    return (time.time() - t, ch.get("finish_reason"),
            (d.get("usage") or {}).get("completion_tokens"), msg)

# ── STAGE 0 ── top_k must actually do something ─────────────────────────────
print("\n=== STAGE 0: is top_k honored? (top_k=1 => greedy => identical draws)", flush=True)
sigs = []
for i in range(3):
    el, fin, comp, msg = call({"temperature": 1.0, "top_p": 1.0, "top_k": 1}, 40)
    sig = json.dumps(msg, ensure_ascii=False, sort_keys=True)
    sigs.append(sig)
    print(f"  draw {i+1}: {el:6.2f}s finish={fin!r} comp={comp} sig[:110]={sig[:110]}", flush=True)
if len(set(sigs)) == 1:
    print("  ✅ GATE PASS — identical across 3 greedy draws; top_k is honored.", flush=True)
else:
    print(f"  ⛔ GATE FAIL — {len(set(sigs))} distinct outputs under top_k=1.\n"
          "     top_k is being ignored (or decoding is non-deterministic for another reason).\n"
          "     ABORTING: a treatment result that depends on top_k would be meaningless.", flush=True)
    sys.exit(1)

# ── TREATMENT ── author-recommended settings ────────────────────────────────
print(f"\n=== TREATMENT: {RECOMMENDED}  ({DRAWS} draws, max_tokens={MAXTOK})", flush=True)
tally = collections.Counter(); runaway_text = []
for n in range(1, DRAWS + 1):
    try:
        el, fin, comp, msg = call(RECOMMENDED, MAXTOK)
        tally[fin] += 1
        keys = list(msg)
        note = ""
        if fin == "length":
            body = "".join(v for k, v in msg.items() if isinstance(v, str) and k != "role")
            allnl = bool(body) and body.strip() == ""
            note = f"  <-- RUNAWAY, whitespace_only={allnl}"
            runaway_text.append(body[:200])
        print(f"  draw {n:2d}/{DRAWS}: {el:6.2f}s finish={fin!r:12} comp={comp:>4} keys={keys}{note}", flush=True)
    except Exception as e:
        print(f"  draw {n:2d}: ERROR {type(e).__name__}: {e}", flush=True)
        tally["error"] += 1

print("\n===== RESULT =====", flush=True)
n_len = tally.get("length", 0); n_tot = sum(tally.values())
print(f"  CONTROL   temp 0.6 / top_p 1.0 / no top_k : 6/7 runaway (86%)", flush=True)
print(f"  TREATMENT {RECOMMENDED} : {n_len}/{n_tot} runaway "
      f"({100*n_len/n_tot:.0f}%)" if n_tot else "  no draws", flush=True)
print(f"  finish breakdown: {dict(tally)}", flush=True)
