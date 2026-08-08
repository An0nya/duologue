#!/usr/bin/env python3
"""DRY mix sweep on Maple: what multiplier x allowed_length gives max delooping, min damage?

⭐ WHY A PROBE AND NOT ARMS: the garbling evidence was n=3 across 13 turns of one arm. At the
pre-fix 16 tok/s a 50-turn arm costs ~2h to produce a handful of events. This replays the REAL
context from the arm that garbled (w11, Agent A) and varies only the sampler, so every cell is
one generation instead of one arm.

⚠️⚠️ N_CTX IS SET EXPLICITLY ON LINE ONE OF THE SETUP. A probe that imports duologue_or inherits
the module default of 262144, which disables the trimming ladder SILENTLY — that is what took the
machine into swap on 2026-08-05. Every real mlx arm runs 32768 via run_or_arm.py.

⭐ Metrics per cell, all three needed to answer "which mix":
    tok/s        — did the .tolist() fix hold, and does DRY still cost throughput
    max_repeat   — the DELOOPING effect. Reused from ~/Projects/tools/loop_analysis.py rather
                   than reinvented; LOOP_THRESHOLD there is 15, ordinary reuse tops out ~2-9.
    cjk          — the DAMAGE. CJK intrusions where a symbol belongs (需/昵/以), DRY-exclusive
                   in the four Maple arms so far (0 in 136 non-DRY turns, 3 in 13 DRY turns).
⚠️ The control (multiplier 0) is the ONLY cell where allowed_length is meaningless — DRY is off
entirely — so it is run once, not once per allowed_length.
"""
import sys, json, time, re, subprocess, urllib.request

sys.path.insert(0, "/Users/anya/Projects/duologue")
sys.path.insert(0, "/Users/anya/Projects/tools")
import duologue_or as D
from loop_analysis import max_repeat          # established metric, do not reinvent

D.N_CTX = 32768                               # ⚠️ see header — never inherit 262144
D.BACKEND = "mlx"
MODEL = "maple-preview-2bit-mlx"
URL   = "http://127.0.0.1:8124/v1"
MAXTOK = 2000
SEEDS  = (11, 22, 33)
ABORT_WIRED_GB = 11.0

CJK = re.compile(r"[一-鿿]")

def wired_gb():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    for ln in out.splitlines():
        if "Pages wired down" in ln:
            return int(ln.split(":")[1].strip().rstrip(".")) * 16384 / 1024**3
    return -1.0

st = json.load(open("/Users/anya/Projects/duologue/state/"
                    "duologue-or-w11-maple-s18-dry.state.json"))
msgs = D.build_send_history(st["agents"]["A"]["hist"])

def gen(mult, allowed, seed):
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
    txt = (ch["message"].get("content") or "")
    comp = (d.get("usage") or {}).get("completion_tokens") or 0
    calls = ch["message"].get("tool_calls") or []
    return dict(tps=comp / dt if dt else 0, comp=comp, secs=dt,
                rep=max_repeat(txt), cjk=len(CJK.findall(txt)),
                call=bool(calls), finish=ch.get("finish_reason"))

CELLS = [(0.0, 0)] + [(m, a) for m in (0.3, 0.8) for a in (2, 5, 8)]
print(f"### DRY mix sweep — {MODEL} | replaying w11 Agent A (turn {st['turn']}) | "
      f"max_tokens={MAXTOK} | {len(SEEDS)} seeds/cell")
print(f"### {'mult':>5} {'allow':>5} | {'tok/s':>6} {'comp':>5} | {'rep':>4} {'cjk':>4} "
      f"{'call':>5}  finish")
rows = []
for mult, allowed in CELLS:
    w = wired_gb()
    if w > ABORT_WIRED_GB:
        print(f"⛔ ABORT — wired {w:.2f} GB > {ABORT_WIRED_GB}"); break
    acc = []
    for s in SEEDS:
        try:
            acc.append(gen(mult, allowed, s))
        except Exception as e:
            print(f"  {mult:5} {allowed:5} | seed {s} FAILED: {type(e).__name__}: {str(e)[:80]}", flush=True)
    if not acc:
        continue
    avg = lambda k: sum(a[k] for a in acc) / len(acc)
    tot = lambda k: sum(a[k] for a in acc)
    row = dict(mult=mult, allowed=allowed, tps=avg("tps"), comp=avg("comp"),
               rep=avg("rep"), cjk=tot("cjk"), calls=sum(1 for a in acc if a["call"]),
               n=len(acc), finishes=[a["finish"] for a in acc])
    rows.append(row)
    tag = "control" if mult == 0 else ""
    print(f"  {mult:5} {allowed:5} | {row['tps']:6.1f} {row['comp']:5.0f} | "
          f"{row['rep']:4.1f} {row['cjk']:4} {row['calls']}/{row['n']:<3}  "
          f"{','.join(row['finishes'])} {tag}")

json.dump(rows, open("/tmp/dry_sweep_results.json", "w"), indent=1)
print("\n### raw rows -> /tmp/dry_sweep_results.json", flush=True)
print("### read: rep = delooping (lower better, threshold 15) | cjk = damage (0 wanted) | "
      "tok/s vs control = cost")
