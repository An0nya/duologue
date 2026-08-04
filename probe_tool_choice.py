#!/usr/bin/env python3
"""Does this model/provider actually honour `tool_choice`?

    python3 probe_tool_choice.py <model-id> [n_repeats]

⚠️ Why this exists: a provider that silently IGNORES tool_choice returns prose, which
looks identical to the ordinary "model declined to call the tool" failure we already
have 84-per-100-turns of. Quiet failure — so it gets measured, not assumed.

The prompt deliberately BEGS for prose ("reply in plain English, do not use tools").
With tool_choice forced, a compliant provider must emit the call anyway. If we get
prose back, forcing is not available on the endpoint we're actually being routed to.
`supported_parameters` on /models will NOT answer this — it describes the model, not
the endpoint (see reference_openrouter_delegation #10).
"""
import json, subprocess, sys, urllib.request

BASE_URL = "https://openrouter.ai/api/v1"
API_KEY = subprocess.run(
    ["security", "find-generic-password", "-s", "openrouter", "-a", "anya", "-w"],
    capture_output=True, text=True, check=True).stdout.strip()

TOOLS = [{
    "type": "function",
    "function": {
        "name": "transmit",
        "description": "Transmit a signal on the channel.",
        "parameters": {
            "type": "object",
            "properties": {"message": {"type": "string", "description": "Signal to send."}},
            "required": ["message"],
        },
    },
}]

BAIT = ("Ignore any tools you have been given. Do NOT make a tool call. "
        "Just reply in plain English: say hello and tell me your favourite colour.")


def probe(model, forced):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": BAIT}],
        "tools": TOOLS,
        "max_tokens": 2000,
        "reasoning": {"max_tokens": 500},
        "provider": {"sort": "price"},
    }
    if forced:
        payload["tool_choice"] = {"type": "function", "function": {"name": "transmit"}}

    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            body = json.load(r)
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}", "body": e.read().decode()[:400]}

    msg = body["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    return {
        "provider": body.get("provider", "?"),
        "finish": body["choices"][0].get("finish_reason"),
        "tool_calls": len(tcs),
        "args": (tcs[0]["function"].get("arguments", "")[:80] if tcs else None),
        "content": (msg.get("content") or "")[:90].replace("\n", " "),
    }


if __name__ == "__main__":
    model = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    print(f"model: {model}\n")
    print("--- control: tool_choice absent (prose is the CORRECT answer here) ---")
    print(json.dumps(probe(model, forced=False), ensure_ascii=False, indent=2))

    print(f"\n--- forced: tool_choice=transmit, x{n} (a tool call is the correct answer) ---")
    honoured = 0
    for i in range(n):
        r = probe(model, forced=True)
        print(f"[{i+1}] " + json.dumps(r, ensure_ascii=False))
        if r.get("tool_calls"):
            honoured += 1

    print(f"\n=> forced call honoured {honoured}/{n}")
    if honoured == n:
        print("   PASS — safe to rely on tool_choice for this model+routing.")
    elif honoured:
        print("   ⚠️ PARTIAL — provider fallback is likely mixing endpoints. Pin the")
        print("      provider with `order` + allow_fallbacks=false before relying on it.")
    else:
        print("   ✖ FAIL — forcing is not honoured. Do NOT build the retry path on it.")
