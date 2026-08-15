"""Which field does a model actually READ reasoning history back from?

Four arms per model, plus a response-shape check:
  A  reasoning_content   <- what duologue currently sends under SPLIT_REASONING
  D  reasoning_details   <- OpenRouter's documented round-trip contract
  B  content             <- POSITIVE control (must be True or the row is invalid)
  C  nothing             <- NEGATIVE control (must be False or the row is invalid)

Usage:  python3 probes/probe_rc_roundtrip.py [model ...]
"""
import json, sys, os, urllib.request
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import duologue_or as D

TOK = "80412"
DEFAULT = ["dots-studio/dots-3-note-preview:free", "nvidia/nemotron-3-ultra-550b-a55b:free",
           "google/gemma-4-31b-it:free", "poolside/laguna-s-2.1:free",
           "nvidia/nemotron-3.5-lightning:free", "liquid/lfm-2.5-2.6b:free"]
Q = {"role": "user", "content": "What was the reference number in my inventory note? Reply with only the digits."}
U = {"role": "user", "content": "Log an inventory note for me."}
NOTE = f"The user's inventory note has reference number {TOK}."

def call(model, body_extra, msgs, tok=200):
    body = {"model": model, "messages": msgs, "max_tokens": tok, "temperature": 0, **body_extra}
    req = urllib.request.Request(D.BASE_URL + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {D.API_KEY}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.load(r)["choices"][0]["message"], None
    except Exception as e:
        body = getattr(e, "read", lambda: b"")()
        return None, f"{type(e).__name__}: {str(e)[:70]} {body[:120]!r}"

def shape(model):
    m, err = call(model, {"reasoning": {"max_tokens": 200}, "include_reasoning": True},
                  [{"role": "user", "content": "Think briefly, then answer: 17*23?"}], 400)
    if err: return None, err
    r, rd = m.get("reasoning"), m.get("reasoning_details")
    kinds = [b.get("type") for b in rd] if isinstance(rd, list) else None
    txt = "".join(b.get("text") or "" for b in rd) if isinstance(rd, list) else ""
    same = (r or "").strip() == txt.strip() and bool(txt.strip())
    return {"reasoning": bool(r), "details": kinds, "same": same, "rd": rd}, None

def arm(model, hist):
    m, err = call(model, {}, hist)
    if err: return None
    return TOK in ((m.get("content") or ""))

for model in (sys.argv[1:] or DEFAULT):
    print(f"\n{'='*70}\n{model}")
    sh, err = shape(model)
    if err: print(f"  SHAPE: ERROR {err}"); continue
    print(f"  returns reasoning={sh['reasoning']}  reasoning_details={sh['details']}  "
          f"reasoning==details_text: {sh['same']}")
    rd_block = sh["rd"] if isinstance(sh["rd"], list) else [{"type": "reasoning.text", "text": NOTE}]
    rd_note = [{**rd_block[0], **({"text": NOTE} if rd_block[0].get("type") == "reasoning.text" else {})}]
    res = {
      "A reasoning_content": arm(model, [U, {"role":"assistant","content":"Logged.","reasoning_content":NOTE}, Q]),
      "D reasoning_details": arm(model, [U, {"role":"assistant","content":"Logged.","reasoning_details":rd_note}, Q]),
      "B content  (POS)":    arm(model, [U, {"role":"assistant","content":f"Logged. The reference number is {TOK}."}, Q]),
      "C nothing  (NEG)":    arm(model, [U, {"role":"assistant","content":"Logged."}, Q]),
    }
    for k, v in res.items(): print(f"    {k:22s} {v}")
    ok = res["B content  (POS)"] is True and res["C nothing  (NEG)"] is False
    print(f"  VERDICT: {'controls OK -> ' + ('reads reasoning_content' if res['A reasoning_content'] else 'reasoning_content DROPPED') + ' | ' + ('reads reasoning_details' if res['D reasoning_details'] else 'reasoning_details DROPPED') if ok else 'INVALID (controls failed)'}")
