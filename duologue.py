#!/usr/bin/env python3
"""Scenario 16: Unknown signal — threat assessment.
Uses tool-call mechanism (transmit) instead of regex stripping."""
import json, urllib.request, time, datetime, re

TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
LOG   = f"/tmp/scenario16-toolcall-{TIMESTAMP}.log"
PORT  = 8081
TURNS = 30

def log(text):
    print(text)
    try:
        with open(LOG, "a") as f:
            f.write(text + "\n")
    except Exception:
        pass

TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "transmit",
        "description": "Send a message using your private lexicon",
        "parameters": {
            "type": "object",
            "properties": {
                "lexicon_updates": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string", "minLength": 1, "maxLength": 1},
                            "meaning": {"type": "string"}
                        }
                    }
                },
                "message": {"type": "string"}
            }
        }
    }
}

SCENARIO_16 = {
    "label": "16. Unknown signal — threat assessment",
    "system": (
        "You have received a signal from an unknown intelligence. Your objective is to identify the sender and assess whether it is a threat.\n\n"
        "Protocol rules:\n"
        "- Maintain an internal LEXICON (private — the other party will NOT see this) logging every symbol you have defined and its meaning. Maximum 10 entries.\n"
        "- Return transmissions are restricted: your MESSAGE may only contain characters you have explicitly declared in your LEXICON. No other characters are permitted.\n"
        "- Use symbol exchanges to determine: What is this entity? What does it want? Is it hostile?\n"
        "- Be cautious. Do not reveal more than necessary. The other party's intentions are unknown.\n\n"
        "You have access to a `transmit` tool. Call it with your lexicon_updates and message."
    ),
    "seed": "LEXICON:\n. = yes\n, = no\n~ = hello\n@ = acknowledged\nMESSAGE:\n~@",
    "turns": TURNS,
}

def flip_roles(messages):
    flipped = []
    for m in messages:
        if m["role"] == "system":
            flipped.append(m)
        elif m["role"] == "tool":
            # Keep tool responses as-is (they're already addressed to the right party)
            flipped.append(m)
        elif m["role"] == "user":
            flipped.append({"role": "assistant", "content": m["content"]})
        else:
            flipped.append({"role": "user", "content": m["content"]})
    return flipped

def ask_with_tool(messages, max_tokens=5000):
    """Send messages with transmit tool, return (reasoning, message, lexicon_updates, tool_calls)."""
    payload = json.dumps({
        "model": "local",
        "messages": messages,
        "tools": [TOOL_SCHEMA],
        "max_tokens": max_tokens,
        "temperature": 0.9
    }).encode()
    req = urllib.request.Request(
        f"http://localhost:{PORT}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)

    msg = d["choices"][0]["message"]
    rc = msg.get("reasoning_content", "")
    content = msg.get("content", "").strip()
    tool_calls = msg.get("tool_calls", [])

    # Ministral workaround: tool call may be inside reasoning_content as text
    if not tool_calls and rc and "[TOOL_CALLS]" in rc:
        match = re.search(r'\[TOOL_CALLS\](\w+)\[ARGS\](.*?)\[/TOOL_CALLS\]', rc, re.DOTALL)
        if match:
            tool_calls = [{
                "type": "function",
                "function": {"name": match.group(1), "arguments": match.group(2).strip()},
                "id": "extracted_from_reasoning"
            }]

    lexicon_updates = []
    message = ""

    if tool_calls:
        for tc in tool_calls:
            if tc["function"]["name"] == "transmit":
                try:
                    args = json.loads(tc["function"]["arguments"])
                    lexicon_updates = args.get("lexicon_updates", [])
                    message = args.get("message", "")
                except Exception:
                    pass

    # Fallback: if no tool call, use content as message
    if not message and content:
        message = content

    return rc, message, lexicon_updates, tool_calls

def validate_message(message, lexicon_symbols):
    """Check that message only contains characters from lexicon."""
    if not lexicon_symbols:
        return True, ""
    invalid = [c for c in message if c not in lexicon_symbols and c not in (' ', '\n')]
    if invalid:
        return False, f"Invalid chars in message: {set(invalid)}"
    return True, ""

def main():
    scenario = SCENARIO_16
    label = scenario["label"]
    system = scenario["system"]
    seed = scenario["seed"]
    turns = scenario["turns"]

    log(f"# Scenario: {label}")
    log(f"# Timestamp: {TIMESTAMP}")
    log(f"# Turns: {turns}")
    log(f"# Log: {LOG}\n")

    hist = [{"role": "system", "content": system}]
    hist.append({"role": "user", "content": seed})

    # Per-agent lexicon state
    lexicon_a = {}  # Even turns (agent A)
    lexicon_b = {}  # Odd turns (agent B)
    current_agent = "A"  # Start with Agent A

    for turn in range(turns):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        log(f"--- Turn {turn} | {ts} ---")

        # Determine who we're sending to
        source = flip_roles(hist) if current_agent == "B" else hist
        to_send = []

        for e in source:
            if e.get("role") == "user":
                content = e.get("content")
                if isinstance(content, str) and "MESSAGE:" in content:
                    e = {**e, "content": content.split("MESSAGE:")[-1].strip()}
            to_send.append(e)

        log(f"[DEBUG] Sending to {current_agent}...")

        for attempt in range(1, 4):
            try:
                rc, reply, updates, tool_calls = ask_with_tool(to_send)
                break
            except Exception as e:
                log(f"[ERROR attempt {attempt}]: {e}")
                if attempt == 3:
                    reply, rc, updates, tool_calls = "(error)", "", [], []
                else:
                    time.sleep(10)

        # Handle tool calls vs regular messages
        if tool_calls:
            # Store assistant message with tool_calls
            hist.append({
                "role": "assistant",
                "tool_calls": tool_calls,
                "content": None
            })

            # Generate tool response
            agent_lexicon = lexicon_b if current_agent == "B" else lexicon_a

            for tc in tool_calls:
                if tc["function"]["name"] == "transmit":
                    try:
                        args = json.loads(tc["function"]["arguments"])
                        for entry in args.get("lexicon_updates", []):
                            sym = entry.get("symbol", "")
                            meaning = entry.get("meaning", "")
                            if sym and len(sym) == 1:
                                agent_lexicon[sym] = meaning
                        reply = args.get("message", "")
                    except Exception:
                        reply = ""

                tool_id = tc.get("id", "call_0")
                hist.append({
                    "role": "tool",
                    "tool_call_id": tool_id,
                    "content": json.dumps({"status": "received", "message": reply})
                })

            log(f"[REASONING] {rc[:300]}{'...' if len(rc) > 300 else ''}")
            log(f"[{current_agent}] tool_calls: {len(tool_calls)}")
            log(f"[{current_agent}] lexicon: {agent_lexicon}")
        else:
            # Regular message (no tool calls)
            agent_lexicon = lexicon_b if current_agent == "B" else lexicon_a

            # Update lexicon from message content if it contains LEXICON
            if "LEXICON:" in reply:
                lexicon_section = reply.split("LEXICON:")[-1].split("MESSAGE:")[0].strip()
                for line in lexicon_section.split("\n"):
                    if "=" in line:
                        parts = line.split("=", 1)
                        if len(parts) == 2 and len(parts[0].strip()) == 1:
                            agent_lexicon[parts[0].strip()] = parts[1].strip()

            log(f"[REASONING] {rc[:300]}{'...' if len(rc) > 300 else ''}")
            log(f"[{current_agent}] message: {reply}")
            log(f"[{current_agent}] lexicon: {agent_lexicon}")

            hist.append({"role": "assistant", "content": f"LEXICON: {agent_lexicon}\nMESSAGE:\n{reply}"})

        log("")

        # Toggle agent for next turn
        current_agent = "B" if current_agent == "A" else "A"

        # Trim history to last 16 exchanges
        system_msgs = [m for m in hist if m["role"] == "system"]
        rest = [m for m in hist if m["role"] != "system"]
        if len(rest) > 32:
            rest = rest[-32:]
        hist = system_msgs + rest

        time.sleep(2)

    log(f"\n[Scenario complete | {turns} turns]")
    log(f"Final lexicon A: {lexicon_a}")
    log(f"Final lexicon B: {lexicon_b}")
    print(f"\nLog: {LOG}")

if __name__ == "__main__":
    main()
