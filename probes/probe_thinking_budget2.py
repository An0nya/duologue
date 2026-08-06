#!/usr/bin/env python3
"""Does oMLX honour request-level thinking_budget? — attempt 2, with memory discipline.

⚠️ ATTEMPT 1 TOOK THE MACHINE DOWN. Three probes ran back-to-back against a loaded model with
NO unload and NO cache clear between them; the third used a 26-message deep context at
max_tokens=8000 and bonsai reached ~14 GB, forcing a manual kill of oMLX. TurboQuant 4-bit KV
was enabled throughout, so the quantized cache was NOT the cause — the accumulation across
three distinct prompt contexts is the leading suspect (unconfirmed).

⭐ WHAT THIS DOES DIFFERENTLY
  1. Samples SYSTEM-WIDE WIRED memory (vm_stat) before and after every single request — the
     binding constraint on this machine, not per-process RSS.
  2. HARD ABORT at ABORT_WIRED_GB, checked before each request. Fails safe, not brave.
  3. UNLOADS the model between arms so no prompt cache carries over.
  4. Runs ONE draw per arm. Attempt 1's extra draws bought noise, not signal.

⭐ WHY THE FIRST TWO ATTEMPTS PROVED NOTHING: both ran on a SHALLOW prompt whose natural
reasoning (~290 tok) sat at or below the cap being tested (700, then 120). A budget cannot be
observed to fire when the model never reaches it. The failure condition must be REPRODUCED, so
this uses the actual deep context from w5-a3 — the arm that lost 7/7 turns to truncation.

PASS  = capped finishes with a TOOL CALL at ~budget+overhead tokens.
FAIL  = capped still runs to the cap with finish='length' and no call (budget ignored).
"""
import sys, json, subprocess, time
sys.path.insert(0, "/Users/anya/Projects/duologue")
import duologue_or as D

MODEL   = "Ternary-Bonsai-27B-mlx-2bit"
URL     = "http://127.0.0.1:8080/v1"
MAXTOK  = 6000
BUDGET  = 1500
ABORT_WIRED_GB = 11.0        # machine ceiling is iogpu.wired_limit_mb=13336 (~13.0 GB)

def wired_gb():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    for ln in out.splitlines():
        if "Pages wired down" in ln:
            return int(ln.split(":")[1].strip().rstrip(".")) * 16384 / 1024**3
    return -1.0

def guard(where):
    w = wired_gb()
    print(f"      [mem] {where:<22} wired {w:.2f} GB")
    if w > ABORT_WIRED_GB:
        print(f"   ⛔ ABORT — wired {w:.2f} GB exceeds {ABORT_WIRED_GB} GB ceiling.")
        unload(); sys.exit(1)
    return w

def unload():
    subprocess.run(["curl", "-s", "-m", "25", "-X", "POST",
                    f"{URL}/models/{MODEL}/unload"], capture_output=True)
    time.sleep(4)

D.BACKEND = "mlx"; D.BASE_URL = D.MLX_BASE_URL
D.MODEL_OVERRIDE = MODEL; D.MAX_TOKENS = MAXTOK; D.REPETITION_PENALTY = 1.10

st = json.load(open("/Users/anya/Projects/duologue/state/duologue-or-w5-a3-bonsai27.state.json"))
msgs = D.build_send_history(st["agents"]["A"]["hist"])
print(f"### thinking_budget attempt 2 — {MODEL}")
print(f"### deep context: {len(msgs)} msgs from w5-a3 turn {st['turn']} | max_tokens={MAXTOK} "
      f"| budget={BUDGET} | abort>{ABORT_WIRED_GB}GB\n")

results = {}
for tag, budget in (("control", None), ("capped", BUDGET)):
    print(f"  --- {tag} (thinking_budget={budget}) ---")
    guard("before load")
    D.THINKING_BUDGET = budget
    t0 = time.time()
    try:
        rc, content, calls, _lp, _lpc, usage = D.ask_with_tool(msgs, max_tokens=MAXTOK)
    except Exception as e:
        print(f"      ✖ request failed: {type(e).__name__}: {str(e)[:120]}")
        unload(); guard("after unload"); continue
    dt = time.time() - t0
    comp = (usage or {}).get("completion_tokens")
    peak = guard("after generation")
    print(f"      comp_tok={comp}  tool_call={'YES' if calls else 'NO ✖'}  {dt:.0f}s")
    results[tag] = (comp, bool(calls))
    unload(); guard("after unload")
    print()

print("### VERDICT")
c, k = results.get("control"), results.get("capped")
if not c or not k:
    print("  ⚠️ INCONCLUSIVE — an arm did not complete.")
elif c[0] is None or k[0] is None:
    print("  ⚠️ INCONCLUSIVE — no usage returned.")
elif c[0] < BUDGET * 1.2:
    # ⭐ The check attempts 1 and 2 lacked: did the CONTROL even reach the budget?
    print(f"  ⚠️ INCONCLUSIVE — control only used {c[0]} tok, at/below the {BUDGET} budget. "
          "The cap had no occasion to fire; this measures nothing.")
elif k[0] < c[0] * 0.75 and k[1]:
    print(f"  ✅ HONOURED — control {c[0]} tok vs capped {k[0]} tok, and capped still tool-called.")
elif k[0] >= c[0] * 0.75:
    print(f"  ⛔ IGNORED — control {c[0]} vs capped {k[0]}; the cap did not bite.")
else:
    print(f"  ⚠️ MIXED — control {c[0]} vs capped {k[0]}, tool_call={k[1]}.")
