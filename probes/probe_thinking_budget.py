#!/usr/bin/env python3
"""Does oMLX honour a REQUEST-LEVEL thinking_budget on Bonsai-27B?

⚠️ This is the decision gate for resuming the bonsai arms. `thinking_budget_enabled` is False
in ~/.omlx/model_settings.json, so a request-level budget may be gated off and SILENTLY
IGNORED — which looks exactly like it working, right up until the arm fails the same way again.

⭐ Runs through the harness's OWN ask_with_tool(), not a hand-rolled request, so it tests the
code path the arms will actually use (a gate built from a hand-made request would test the
checker, not the recorder).

Arms, same prompt and same max_tokens, only the budget differs:
    control : THINKING_BUDGET = None
    capped  : THINKING_BUDGET = BUDGET
PASS = capped produces MEANINGFULLY FEWER completion tokens AND a tool call.
"""
import sys, time
sys.path.insert(0, "/Users/anya/Projects/duologue")
import duologue_or as D

MODEL  = "Ternary-Bonsai-27B-mlx-2bit"
BUDGET = 700
MAXTOK = 4000

D.BACKEND = "mlx"
D.BASE_URL = D.MLX_BASE_URL
D.MODEL_OVERRIDE = MODEL
D.MAX_TOKENS = MAXTOK
D.REPETITION_PENALTY = 1.10          # bonsai's wave-5 value

sc = D.SCENARIO_18
msgs = [{"role": "system", "content": sc["system"].format(alphabet="  ".join(sc["symbol_set"]))},
        {"role": "user", "content": f"Incoming transmission received: {sc['seed']}\n\n"
                                    "Respond via the transmit tool call."}]

def run(tag, budget):
    D.THINKING_BUDGET = budget
    t0 = time.time()
    rc, content, calls, _lp, _lpc, usage = D.ask_with_tool(msgs, max_tokens=MAXTOK)
    dt = time.time() - t0
    comp = (usage or {}).get("completion_tokens")
    has_call = bool(calls)
    # The model's reasoning arrives either as reasoning_content or inline before </think>.
    body = content or ""
    closed = "</think>" in body
    print(f"  {tag:9} budget={str(budget):5} rc={rc} comp_tok={comp} "
          f"tool_call={'YES' if has_call else 'no'} closed_think={closed} {dt:.0f}s")
    if has_call:
        try:
            import json as _j
            a = _j.loads(calls[0]["function"]["arguments"])
            print(f"            -> message={a.get('message')!r}")
        except Exception as e:
            print(f"            -> (args unparsed: {e})")
    return comp, has_call

print(f"### thinking_budget probe — {MODEL}  max_tokens={MAXTOK}")
print("### (first call includes model load; expect several minutes)")
c_comp, c_call = run("control", None)
b_comp, b_call = run("capped", BUDGET)

print("\n### VERDICT")
if c_comp is None or b_comp is None:
    print("  ⚠️ INCONCLUSIVE — no usage returned; cannot compare.")
elif b_comp < c_comp * 0.75 and b_call:
    print(f"  ✅ HONOURED — capped used {b_comp} vs control {c_comp} tok, and still tool-called.")
elif b_comp >= c_comp * 0.75:
    print(f"  ⛔ LIKELY IGNORED — capped {b_comp} vs control {c_comp} tok, no meaningful cut.")
    print("     Do NOT rely on it; the model-settings flag probably gates the request field.")
else:
    print(f"  ⚠️ MIXED — capped {b_comp} vs control {c_comp} but tool_call={b_call}.")
