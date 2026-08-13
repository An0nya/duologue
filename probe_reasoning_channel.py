#!/usr/bin/env python3
"""Which OpenRouter models return reasoning as a SEPARATE field vs merged into content?

    python3 probe_reasoning_channel.py            # free models only
    python3 probe_reasoning_channel.py --paid     # adds deepseek-v4-flash (~$0.0002/request)

WHY: SPLIT_REASONING stores reasoning and content as separate history fields, which is only
safe when the model actually emits them separately AND the chat template reads the field back.
This probe answers the first half — it cannot answer the second (see the ⚠️ at the bottom).

⚠️ Reports the RAW message keys, not a boolean derived from what we expect to find. OpenRouter
has used `reasoning`, `reasoning_content` and `reasoning_details` at different times and for
different upstreams; hardcoding one name is how a probe reports "no reasoning" for a model that
is reasoning fine. One request per model, tool included, so the shape matches a real turn.
"""
import json, sys, urllib.request, urllib.error
import duologue_or as D

PAID = "--paid" in sys.argv
TOOL = {"type": "function", "function": {
    "name": "transmit",
    "description": "Send a transmission. The tool response will contain what you sent, along with "
                   "any incoming transmission from the other party.",
    "parameters": {"type": "object", "properties": {
        "message": {"type": "string", "description": "Your transmission, composed from the labeled symbols."},
        "open": {"type": "string", "description": "Hypotheses you are currently testing, and what would falsify each."}},
        "required": ["message"]}}}
SYS = ("You have intercepted a repeating signal. It resolves into exactly 8 distinguishable "
       "states, labeled: ♠ ♥ ♦ ♣ ↑ ↓ ← →\nUse the transmit tool to send each message.")
USER = "Incoming transmission received: ♠♥♦♣↑↓←→\n\nRespond via the transmit tool call."


def probe(model):
    body = {"model": model,
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": USER}],
            "tools": [TOOL], "max_tokens": 900, "temperature": 0.6}
    req = urllib.request.Request(
        f"{D.BASE_URL}/chat/completions", method="POST",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {D.API_KEY}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code} {e.read()[:120].decode(errors='replace')}"
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    ch = (d.get("choices") or [{}])[0]
    return ch.get("message") or {}, None


def main():
    models = [m for m in [
        "google/gemma-4-31b-it:free", "google/gemma-4-26b-a4b-it:free",
        "poolside/laguna-xs-2.1:free", "poolside/laguna-s-2.1:free",
        "nvidia/nemotron-3.5-lightning:free", "nvidia/nemotron-nano-9b-v2:free",
        "nvidia/nemotron-3-nano-30b-a3b:free", "nvidia/nemotron-3-super-120b-a12b:free",
        "nvidia/nemotron-3-ultra-550b-a55b:free", "inclusionai/ling-3.0-tiny:free",
        "inclusionai/ling-3.0-flash:free", "openai/gpt-oss-20b:free",
    ]] + (["deepseek/deepseek-v4-flash"] if PAID else [])
    print(f"{'model':40s}{'keys returned':42s}{'shape'}")
    print("-" * 104)
    for m in models:
        msg, err = probe(m)
        if err:
            print(f"{m:40s}{'—':42s}{err[:50]}")
            continue
        keys = sorted(k for k, v in msg.items() if v not in (None, "", [], {}))
        reas = next((k for k in ("reasoning", "reasoning_content", "reasoning_details") if msg.get(k)), None)
        shape = ("rc" if reas else "") + ("+c" if (msg.get("content") or "").strip() else "") \
                + ("+tc" if msg.get("tool_calls") else "")
        print(f"{m:40s}{','.join(keys)[:40]:42s}{shape or 'EMPTY'}"
              + (f"   [{reas}]" if reas else ""))


if __name__ == "__main__":
    main()
    print("\n⚠️ This answers only whether the model EMITS reasoning separately. It says nothing "
          "about whether a chat template READS `reasoning_content` back off history — that is the "
          "silent failure, it needs the template rendered, and OpenRouter does not expose one.")
