#!/usr/bin/env python3
"""Matched control-vs-DRY run that PERSISTS EVERY GENERATION to disk.

⚠️⚠️ WHY THIS EXISTS: the first mix grid (probe_dry_sweep.py) computed `max_repeat` and a CJK
count and then THREW THE TEXT AWAY. Anya's call, and she is right — `max_repeat` is a 6-15 word
n-gram counter standing in for "is it looping", which is narrow, and nothing about the run could
be re-examined afterwards. Every generation here is written to a .jsonl so the raw output can be
read directly and any later metric can be recomputed without re-running the model.

⚠️ Also settles the open garbling question with MATCHED n. The grid compared 18 DRY generations
against 3 control generations — unequal, no dose-response, and the earlier "DRY causes garbling"
verdict was measured on the pre-fix sampler whose dedup was silently broken.

⚠️ N_CTX pinned — a probe importing duologue_or inherits 262144, which disables the trimming
ladder silently.
⚠️ Kill the server with `pkill -f omlx-server` (NOT "omlx serve" — that is the CLI wrapper and
the server survives it, reparented to PPID 1) and verify ELAPSED before trusting any measurement.
"""
import sys, json, time, re, subprocess, urllib.request

sys.path.insert(0, "/Users/anya/Projects/duologue")
sys.path.insert(0, "/Users/anya/Projects/tools")
import duologue_or as D
from loop_analysis import max_repeat

D.N_CTX = 32768
D.BACKEND = "mlx"
MODEL  = "maple-preview-2bit-mlx"
URL    = "http://127.0.0.1:8124/v1"
MAXTOK = 2000
SEEDS  = tuple(range(101, 109))          # 8 per arm, matched
OUT    = "/tmp/dry_matched_gens.jsonl"
CJK    = re.compile(r"[一-鿿]")
SYMS   = "♠♥♦♣↑↓←→"

st = json.load(open("/Users/anya/Projects/duologue/state/"
                    "duologue-or-w11-maple-s18-dry.state.json"))
msgs = D.build_send_history(st["agents"]["A"]["hist"])

def gen(tag, mult, allowed, seed, fh):
    body = {"model": MODEL, "messages": msgs, "tools": [D.tool_schema()],
            "max_tokens": MAXTOK, "temperature": 0.6, "top_p": 1.0, "seed": seed}
    if mult > 0:
        body.update(dry_multiplier=mult, dry_base=1.75,
                    dry_allowed_length=allowed, dry_penalty_range=512)
    req = urllib.request.Request(f"{URL}/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    dt = time.time() - t0
    ch = d["choices"][0]
    # ⚠️ oMLX splits output across BOTH fields. Measuring `content` alone (as the first run did)
    # silently drops part of the generation, and a tool-call finish can leave `content` EMPTY —
    # which scored as rep=0 and looked like perfect delooping when it was nothing to measure.
    txt = (ch["message"].get("content") or "") + "\n" + (ch["message"].get("reasoning_content") or "")
    txt = txt.strip()
    calls = ch["message"].get("tool_calls") or []
    msg = ""
    if calls:
        try:
            msg = json.loads(calls[0]["function"]["arguments"]).get("message", "")
        except Exception:
            msg = "<unparsed>"
    comp = (d.get("usage") or {}).get("completion_tokens") or 0
    rec = {"arm": tag, "seed": seed, "mult": mult, "allowed": allowed,
           "comp": comp, "secs": round(dt, 1), "tps": round(comp / dt, 1) if dt else 0,
           "rep": max_repeat(txt), "cjk": len(CJK.findall(txt)),
           "finish": ch.get("finish_reason"), "tool_msg": msg,
           # ⭐ the whole point: the raw text, so looping can be judged by reading it
           "text": txt, "content_only": len(ch["message"].get("content") or "")}
    fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
    print(f"  {tag:12} seed {seed} | {rec['tps']:5.1f} tok/s {comp:5} tok | "
          f"rep {rec['rep']:3} cjk {rec['cjk']:2} | {rec['finish']:<11} msg={msg!r}",
          flush=True)
    return rec

print(f"### matched control vs DRY 0.3/allowed2 | {len(SEEDS)} seeds each | "
      f"saving full text -> {OUT}", flush=True)
rows = []
with open(OUT, "w") as fh:
    for tag, mult, allowed in (("control", 0.0, 0), ("dry0.3/2", 0.3, 2)):
        for s in SEEDS:
            try:
                rows.append(gen(tag, mult, allowed, s, fh))
            except Exception as e:
                print(f"  {tag} seed {s} FAILED: {type(e).__name__}: {str(e)[:90]}", flush=True)

print("\n### summary", flush=True)
for tag in ("control", "dry0.3/2"):
    g = [r for r in rows if r["arm"] == tag]
    if not g:
        continue
    n = len(g)
    print(f"  {tag:10} n={n}  tok/s {sum(r['tps'] for r in g)/n:5.1f}  "
          f"rep mean {sum(r['rep'] for r in g)/n:5.1f} max {max(r['rep'] for r in g):3}  "
          f"CJK total {sum(r['cjk'] for r in g):3} (in {sum(1 for r in g if r['cjk'])}/{n} gens)  "
          f"tool-calls {sum(1 for r in g if r['tool_msg'])}/{n}", flush=True)
print(f"\n### read the raw output:  python3 -c \"import json;[print(json.loads(l)['text'][:2000]) "
      f"for l in open('{OUT}')]\"", flush=True)
