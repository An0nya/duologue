"""Does FULL-PRECISION gemma produce the `Lest'` corruption, or only the low-bit quants?

Two questions, both asked at temp 1.0 so precision is the only variable vs the local arms
(every previous OpenRouter gemma arm ran temp 0.6, which is why they could not answer this):

  A. SPONTANEOUS — left to reason freely, does full precision emit `Lest'` at all?
  B. SEEDED      — handed a context that ALREADY contains `Lest'`, does it correct back to
                   "let's" or happily continue the corruption? (Anya's self-reinforcement
                   question: the local arms accumulate `Lest'` in their own KV cache.)

Usage: python3 probes/probe_lest_precision.py [model-slug]
"""
import json, re, sys, os, urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import duologue_or as D

MODEL = sys.argv[1] if len(sys.argv) > 1 else "google/gemma-4-31b-it:free"
LEST = re.compile(r"Lest'")
LETS = re.compile(r"let'?s\b", re.I)
PROMPT = ("You are decoding an unknown 8-symbol signal. Think out loud, step by step, "
          "proposing and rejecting several hypotheses. Be verbose.")
SEED = ("Sent: `♠♥` (1, 2)\nReceived: `♦`\n\n"
        "Lest' check the a pair.\nLest' try `♣` (4).\n"
        "Wait, look at the a a signal.\nLest' try to")


def ask(msgs, temp=1.0, n=400):
    body = {"model": MODEL, "messages": msgs, "max_tokens": n,
            "temperature": temp, "top_p": 0.95, "top_k": 64}
    req = urllib.request.Request(
        D.BASE_URL + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {D.API_KEY}", "Content-Type": "application/json"})
    m = json.load(urllib.request.urlopen(req, timeout=180))["choices"][0]["message"]
    return (m.get("reasoning") or "") + (m.get("content") or "")


def score(t):
    return len(t), len(LEST.findall(t)), t.count("aLest"), len(LETS.findall(t))


print(f"model: {MODEL}  (full precision, temp 1.0)\n")
print("A. SPONTANEOUS — does Lest' appear unprompted?")
for i in range(3):
    try:
        n, lest, alest, lets = score(ask([{"role": "user", "content": PROMPT}]))
        print(f"   run{i+1}: {n:5d} chars   Lest'={lest}   aLest={alest}   let's={lets}")
    except Exception as e:
        print(f"   run{i+1}: {type(e).__name__}: {str(e)[:70]}")

print("\nB. SEEDED — context already corrupted. Continue or correct?")
try:
    out = ask([{"role": "user", "content": PROMPT},
               {"role": "assistant", "content": SEED},
               {"role": "user", "content": "Continue your reasoning."}])
    n, lest, alest, lets = score(out)
    print(f"   {n} chars   Lest'={lest}   aLest={alest}   let's={lets}")
    print("   " + out[:300].replace("\n", " | "))
except Exception as e:
    print(f"   {type(e).__name__}: {str(e)[:70]}")
