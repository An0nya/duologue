"""Localize where a gemma-12B runaway's tokens go.

DESIGN. The runaway is stochastic (byte-faithful replay of a triggering context returned
16 tokens in 5.8s), so there is no context that provokes it — we draw repeatedly and wait.
max_tokens=500 instead of 3000: normal turns use 127-350 tokens so they finish untouched,
and only a genuine runaway hits the cap. ~6x cheaper per runaway than the live arm.

THE COMPARISON THAT MATTERS: each condition is drawn BOTH streamed and non-streamed, same
context, same sampler. Streaming deltas arrive before oMLX assembles the final message, so:
  streamed has text + non-streamed empty  => loss is in oMLX's FINAL PARSE
  both empty                              => model emits something the parser eats IN FLIGHT
                                             (consistent with the unclosed-<|channel>thought guess)
  both have text at finish='length'       => length matters; channel-parse theory is dead

Sampler matches the harness exactly (temp 0.6 / top_p 1.0) — a probe at different settings
would not be measuring the same phenomenon.
"""
import sys; sys.path.insert(0, '/Users/anya/Projects/duologue')
import json, urllib.request, time, collections
import duologue_or as D

MODEL   = "Gemma-4-12B-it-oQ4"
URL     = "http://127.0.0.1:8080/v1/chat/completions"
MAXTOK  = 500
DRAWS   = 40          # at ~1-in-7, expect ~5 runaways
STATE   = "/Users/anya/Projects/duologue/state/duologue-or-w3-10-gemma12b.state.json"

# Real context from the killed arm's checkpoint, not a synthetic stub. Agent B — it produced
# the turn-35 runaway. Trailing assistant turn dropped so the model generates that turn itself.
st = json.load(open(STATE))
hist = [m for m in st["agents"]["B"]["hist"]]
while hist and hist[-1].get("role") == "assistant":
    hist.pop()
# ⚠️ The checkpoint's tail is a channel_error — the retry prompt injected BY the runaway we
# are chasing. That is not a representative turn (it asks the model to try again rather than
# to act), so trim back to the last ordinary "transmitted" tool response: the modal context.
def _is_err(m):
    return m.get("role") == "tool" and '"channel_error"' in (m.get("content") or "")
while hist and (_is_err(hist[-1]) or hist[-1].get("role") == "assistant"):
    hist.pop()
print(f"# context: {len(hist)} messages, roles={collections.Counter(m['role'] for m in hist)}", flush=True)

def body(stream):
    return {"model": MODEL, "messages": hist, "tools": [D.tool_schema()],
            "max_tokens": MAXTOK, "temperature": 0.6, "top_p": 1.0, "stream": stream}

def post(stream):
    req = urllib.request.Request(URL, data=json.dumps(body(stream)).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=900)

def draw_stream(n):
    t = time.time(); keys = collections.Counter(); buf = {}; finish = None; nch = 0
    with post(True) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            p = line[5:].strip()
            if p == "[DONE]": break
            try: obj = json.loads(p)
            except Exception: continue
            nch += 1
            ch = (obj.get("choices") or [{}])[0]
            finish = ch.get("finish_reason") or finish
            for k, v in (ch.get("delta") or {}).items():
                keys[k] += 1
                if isinstance(v, str): buf[k] = buf.get(k, "") + v
                else: buf.setdefault(k, ""); buf[k] += json.dumps(v, ensure_ascii=False)
    el = time.time() - t
    chars = {k: len(v) for k, v in buf.items()}
    print(f"  STREAM  {el:7.2f}s finish={finish!r:12} chunks={nch:4d} chars={chars}", flush=True)
    if finish == "length":
        print(f"  {'*'*70}\n  *** STREAMED RUNAWAY — RAW TEXT PER DELTA KEY ***", flush=True)
        for k, v in buf.items():
            print(f"  --- delta[{k}] {len(v)} chars ---\n{v[:1500]}\n", flush=True)
        print(f"  {'*'*70}", flush=True)
    return finish

def draw_plain(n):
    t = time.time()
    with post(False) as r:
        d = json.load(r)
    el = time.time() - t
    ch = (d.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    finish = ch.get("finish_reason")
    usage = d.get("usage") or {}
    chars = {k: (len(v) if isinstance(v, str) else len(json.dumps(v, ensure_ascii=False)))
             for k, v in msg.items() if v}
    print(f"  PLAIN   {el:7.2f}s finish={finish!r:12} comp={usage.get('completion_tokens')} "
          f"keys={list(msg)} chars={chars}", flush=True)
    if finish == "length":
        print(f"  {'*'*70}\n  *** NON-STREAMED RUNAWAY — FULL RAW MESSAGE ***\n"
              f"{json.dumps(msg, ensure_ascii=False)[:2000]}\n  {'*'*70}", flush=True)
    return finish

tally = collections.Counter()
for n in range(1, DRAWS + 1):
    print(f"\ndraw {n}/{DRAWS}", flush=True)
    try:
        tally[("stream", draw_stream(n))] += 1
        tally[("plain",  draw_plain(n))]  += 1
    except Exception as e:
        print(f"  ERROR {type(e).__name__}: {e}", flush=True)
        tally[("error", None)] += 1

print("\n===== TALLY =====", flush=True)
for k, v in sorted(tally.items(), key=lambda x: str(x)):
    print(f"  {k}: {v}", flush=True)
