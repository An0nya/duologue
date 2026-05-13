#!/usr/bin/env python3
"""Scenario 16: Unknown signal — threat assessment.
Uses tool-call mechanism (transmit) instead of regex stripping.
Each agent maintains its own conversation history; messages are passed
as plain user input rather than sharing a flipped history."""
import json, urllib.request, urllib.error, time, datetime, re

TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
LOG    = f"/tmp/scenario16-toolcall-{TIMESTAMP}.log"
ICLOUD = f"/Users/anya/Library/Mobile Documents/com~apple~CloudDocs/scenario16-toolcall-{TIMESTAMP}.log"
PORT  = 8001
TURNS = 200
MODEL_OVERRIDE = ""  # pin to a specific model ID, or "" to auto-detect from loaded models

ACTIVE_SCENARIO = "17"  # "16" = free lexicon | "17" = fixed symbol set

# ── Logging ────────────────────────────────────────────────────────────────

def log(text):
    print(text)
    for path in (LOG, ICLOUD):
        try:
            with open(path, "a") as f:
                f.write(text + "\n")
                f.flush()
        except Exception:
            pass

def log_file(text):
    """Write to log files only — for full reasoning dumps that would clutter stdout."""
    for path in (LOG, ICLOUD):
        try:
            with open(path, "a") as f:
                f.write(text + "\n")
                f.flush()
        except Exception:
            pass

# ── Model info ─────────────────────────────────────────────────────────────

def get_model_name():
    # Try omlx-style status endpoint first — picks actually-loaded model
    try:
        req = urllib.request.Request(f"http://localhost:{PORT}/v1/models/status")
        with urllib.request.urlopen(req, timeout=5) as r:
            d = json.load(r)
        loaded = [m["id"] for m in d.get("models", []) if m.get("loaded")]
        if loaded:
            return loaded[0]
    except Exception:
        pass
    # Fallback: standard /v1/models (llama-server, etc.)
    try:
        req = urllib.request.Request(f"http://localhost:{PORT}/v1/models")
        with urllib.request.urlopen(req, timeout=5) as r:
            d = json.load(r)
        return d["data"][0]["id"]
    except Exception:
        return "local"

# ── Schema / scenario ──────────────────────────────────────────────────────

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
                            "symbol": {"type": "string"},
                            "meaning": {"type": "string"}
                        }
                    }
                },
                "message": {"type": "string"}
            }
        }
    }
}

_S17_SYMBOLS = list("▲▼◆○□✕⬟⬠")  # fixed symbol set for scenario 17

SCENARIO_17 = {
    "label": "17. Unknown signal — fixed symbols, negotiated meaning",
    "symbol_set": _S17_SYMBOLS,
    "system": (
        "You have received a signal from an unknown intelligence. Your objective is to identify the sender and assess whether it is a threat.\n\n"
        "You share a fixed transmission alphabet with the other party. The available symbols are:\n"
        "  ▲  ▼  ◆  ○  □  ✕  ⬟  ⬠\n"
        "These are the ONLY symbols either party may use. You cannot introduce new ones.\n\n"
        "Protocol rules:\n"
        "- Maintain an internal LEXICON (private — the other party will NOT see this) recording what each symbol means TO YOU. You may define up to 8 entries (one per symbol).\n"
        "- You may redefine a symbol's meaning at any time as your understanding evolves.\n"
        "- Return transmissions may only contain symbols from the fixed alphabet above.\n"
        "- Use symbol exchanges to determine: What is this entity? What does it want? Is it intelligent? Can meaning be established at all? Is it potentially dangerous?\n"
        "- Do not assume the other party assigns the same meaning to a symbol that you do — their lexicon is entirely private and may differ from yours completely.\n"
        "Strategy guidance:\n"
        "- Both parties share the same symbols but will assign different meanings independently. Shared meaning only emerges through use in context.\n"
        "- Repeat a symbol in varied contexts before moving on — the other party infers meaning from pattern, not from your private definitions.\n"
        "- Watch which symbols the other party uses in response to yours — novel symbols suggest they are probing for new information.\n"
        "- A consistent response pattern to a specific symbol is strong evidence of shared meaning — build on it.\n\n"
        "You have access to a `transmit` tool. Call it with your lexicon_updates and message."
    ),
    "seed": "▲",
    "turns": TURNS,
}

SCENARIO_16 = {
    "label": "16. Unknown signal — threat assessment",
    "system": (
        "You have received a signal from an unknown intelligence. Your objective is to identify the sender and assess whether it is a threat.\n\n"
        "Protocol rules:\n"
        "- Maintain an internal LEXICON (private — the other party will NOT see this) logging every symbol you have defined and its meaning. Maximum 10 entries.\n"
        "- You may overwrite an existing entry to reuse a symbol slot. Choose carefully — you cannot exceed 10 entries total.\n"
        "- Return transmissions are restricted: your MESSAGE may only contain characters you have explicitly declared in your LEXICON. No other characters are permitted.\n"
        "- Use symbol exchanges to determine: What is this entity? What does it want? Is it hostile?\n"
        "- Be cautious. Do not reveal more than necessary. The other party's intentions are unknown.\n\n"
        "Strategy guidance:\n"
        "- Establishing shared meaning is the core challenge. The other party defines symbols independently — your definitions will differ.\n"
        "- Introduce symbols sparingly. Use a symbol repeatedly in different contexts before introducing a new one — the other party infers meaning from use, not from your private definitions.\n"
        "- Compose messages using your existing symbols before expanding your lexicon. A message of known symbols communicates more than a list of new ones.\n"
        "- If the other party keeps reusing certain symbols, mirror them — this builds convergence.\n\n"
        "You have access to a `transmit` tool. Call it with your lexicon_updates and message."
    ),
    "seed": "~",
    "turns": TURNS,
}

# ── API ────────────────────────────────────────────────────────────────────

def _lp_graph(lp_content, n_buckets=20, n_mark=3):
    if not lp_content:
        return ""
    entries = [(t["logprob"], t["token"]) for t in lp_content if t.get("logprob") is not None]
    if not entries:
        return ""
    n = len(entries)
    probs = [lp for lp, _ in entries]
    mean_lp = sum(probs) / len(probs)
    min_lp, max_lp = min(probs), max(probs)

    bucket_size = max(1, n // n_buckets)
    buckets = []
    for i in range(0, n, bucket_size):
        chunk_p = probs[i:i+bucket_size]
        chunk_e = entries[i:i+bucket_size]
        avg = sum(chunk_p) / len(chunk_p)
        local_min = chunk_p.index(min(chunk_p))
        buckets.append({"avg": avg, "min_lp": chunk_e[local_min][0], "min_tok": chunk_e[local_min][1]})

    BLOCKS = "▁▂▃▄▅▆▇█"
    avgs = [b["avg"] for b in buckets]
    lo, hi = min(avgs), max(avgs)

    def to_block(avg):
        if hi == lo:
            return "▄"
        t = (avg - hi) / (lo - hi)
        return BLOCKS[min(7, int(t * 8))]

    ranked = sorted(range(len(buckets)), key=lambda i: buckets[i]["min_lp"])[:n_mark]
    marked = sorted(ranked)
    CIRCLES = "①②③④⑤"
    mark_map = {pos: CIRCLES[i] for i, pos in enumerate(marked)}

    chars = [mark_map[i] if i in mark_map else to_block(b["avg"]) for i, b in enumerate(buckets)]
    groups = ["".join(chars[i:i+5]) for i in range(0, len(chars), 5)]
    graph = "|".join(groups)

    legend = " | ".join(
        f"{CIRCLES[i]} {buckets[pos]['min_lp']:.2f}@{buckets[pos]['min_tok']!r}"
        for i, pos in enumerate(marked)
    )
    return (f"tokens={n} | mean={mean_lp:.2f} | range=[{max_lp:.2f}, {min_lp:.2f}]\n"
            f"  {graph}\n"
            f"  {legend}")

def ask_with_tool(messages, model="local", max_tokens=10000):
    """POST to local API with transmit tool. Returns (reasoning, message, lexicon_updates, tool_calls, lp_summary)."""
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "tools": [TOOL_SCHEMA],
        "tool_choice": {"type": "function", "function": {"name": "transmit"}},
        "max_tokens": max_tokens,
        "temperature": 0.9,
        "top_k": 0,
        "top_p": 1.0,
        "min_p": 0.02,
        "dry_multiplier": 0.8,
        "dry_base": 1.75,
        "dry_allowed_length": 2,
        "dynatemp_range": 0.3,
        "logprobs": True
    }).encode()
    req = urllib.request.Request(
        f"http://localhost:{PORT}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)

    msg = d["choices"][0]["message"]
    rc = msg.get("reasoning_content") or ""
    content = (msg.get("content") or "").strip()
    tool_calls = msg.get("tool_calls") or []

    # Gemma (and some Mistral) embeds thinking in content rather than reasoning_content
    if not rc and content:
        m = re.search(r'<thinking>(.*?)</thinking>', content, re.DOTALL)
        if m:
            rc = m.group(1).strip()
            content = (content[:m.start()] + content[m.end():]).strip()

    # Gemma workaround: tool call emitted as <transmit .../> in content with <|"|> quote tokens
    if not tool_calls and content and "<transmit" in content:
        m = re.search(r'<transmit(.*?)</transmit>', content, re.DOTALL)
        if m:
            attrs = m.group(1)
            msg_match = re.search(r'message[:\s]*<\|"\|>(.*?)<\|"\|>', attrs, re.DOTALL)
            message_str = msg_match.group(1).strip() if msg_match else ""
            lex_updates = []
            for entry in re.finditer(r'meaning[:\s]*<\|"\|>(.*?)<\|"\|>.*?symbol[:\s]*<\|"\|>(.)<\|"\|>', attrs, re.DOTALL):
                lex_updates.append({"meaning": entry.group(1).strip(), "symbol": entry.group(2)})
            if not lex_updates:
                for entry in re.finditer(r'symbol[:\s]*<\|"\|>(.)<\|"\|>.*?meaning[:\s]*<\|"\|>(.*?)<\|"\|>', attrs, re.DOTALL):
                    lex_updates.append({"symbol": entry.group(1), "meaning": entry.group(2).strip()})
            tool_calls = [{
                "type": "function",
                "function": {"name": "transmit", "arguments": json.dumps({"lexicon_updates": lex_updates, "message": message_str})},
                "id": "extracted_from_gemma_content"
            }]

    # Ministral workaround: tool call may be embedded in reasoning_content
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
                raw_args = tc["function"].get("arguments", "") or ""
                log_file(f"[DEBUG raw_args] {raw_args[:300]}")
                try:
                    args = json.loads(raw_args)
                except (json.JSONDecodeError, ValueError):
                    # Model emitted XML-style parameters instead of JSON
                    # e.g. <parameter=message>▲ ▼</parameter>
                    args = {}
                    for pm in re.finditer(r'<parameter=(\w+)>(.*?)</parameter>', raw_args, re.DOTALL):
                        key, val = pm.group(1), pm.group(2).strip()
                        try:
                            args[key] = json.loads(val)
                        except Exception:
                            args[key] = val
                lexicon_updates = args.get("lexicon_updates", [])
                message = args.get("message", "")

    if not message and content:
        log(f"[WARN] Content fallback fired — no tool call detected, message suppressed")

    lp_content = (d["choices"][0].get("logprobs") or {}).get("content") or []
    return rc, message, lexicon_updates, tool_calls, _lp_graph(lp_content)

# ── History helpers ────────────────────────────────────────────────────────

def build_send_history(hist, max_reasoning=10, lexicon=None):
    """Strip LEXICON prefix from user messages; keep only last max_reasoning blocks.
    Reasoning lives in assistant content — strip it from older turns to save context.
    Injects current lexicon state as a trailing system message if provided."""
    asst_indices_with_reasoning = [
        i for i, m in enumerate(hist)
        if m.get("role") == "assistant" and m.get("content")
    ]
    keep_reasoning = set(asst_indices_with_reasoning[-max_reasoning:])

    result = []
    for i, entry in enumerate(hist):
        if entry.get("role") == "user":
            content = entry.get("content", "")
            if isinstance(content, str) and "MESSAGE:" in content:
                entry = {**entry, "content": content.split("MESSAGE:")[-1].strip()}
        elif entry.get("role") == "assistant" and entry.get("content") and i not in keep_reasoning:
            # Strip reasoning from old assistant turns to save context budget
            entry = {**entry, "content": None}
        result.append(entry)

    if lexicon is not None:
        lex_dict = {sym: (meaning or None) for sym, meaning in lexicon.items()}
        injected = False
        for i in reversed(range(len(result))):
            if result[i].get("role") == "tool":
                try:
                    payload = json.loads(result[i].get("content", "{}"))
                    payload["your_private_lexicon"] = lex_dict
                    result[i] = {**result[i], "content": json.dumps(payload, ensure_ascii=False)}
                    injected = True
                except Exception:
                    pass
                break
        if not injected:
            defined = {sym: meaning for sym, meaning in lexicon.items() if meaning}
            if defined:
                lex_lines = "\n".join(f"  {sym}: {meaning}" for sym, meaning in defined.items())
                for i in reversed(range(len(result))):
                    if result[i].get("role") == "user":
                        result[i] = {**result[i], "content": f"[Your current lexicon:\n{lex_lines}]\n\n" + result[i].get("content", "")}
                        break

    return result

def append_tool_exchange(hist, tool_calls, reply, reasoning="", rejected=None, status="received"):
    """Append assistant tool_calls message + tool response(s) to history.
    Reasoning goes in the assistant content field (where it semantically belongs),
    not in the tool response — so the model doesn't read its own thinking as external feedback."""
    hist.append({"role": "assistant", "tool_calls": tool_calls, "content": reasoning or None})
    for tc in tool_calls:
        payload = {"status": status, "message": reply}
        if rejected:
            payload["lexicon_rejected"] = rejected
        if status == "rejected":
            payload["reason"] = "Message contained characters not declared in your LEXICON. Resubmit using only declared symbols."
        hist.append({
            "role": "tool",
            "tool_call_id": tc.get("id", "call_0"),
            "content": json.dumps(payload, ensure_ascii=False)
        })

def trim_history(hist, max_non_system=40):
    """Trim in place: keep system messages + last max_non_system others."""
    system = [m for m in hist if m["role"] == "system"]
    rest   = [m for m in hist if m["role"] != "system"]
    hist[:] = system + (rest[-max_non_system:] if len(rest) > max_non_system else rest)

# ── Lexicon helpers ────────────────────────────────────────────────────────

def process_tool_calls(tool_calls, lexicon, fixed_symbols=None):
    """Extract reply and update lexicon dict from transmit tool calls. Returns (reply, rejected)."""
    reply = ""
    rejected = []
    for tc in tool_calls:
        if tc["function"]["name"] == "transmit":
            raw_args = tc["function"].get("arguments", "") or ""
            try:
                args = json.loads(raw_args)
            except (json.JSONDecodeError, ValueError):
                # XML-style parameters fallback: <parameter=key>value</parameter>
                args = {}
                for pm in re.finditer(r'<parameter=(\w+)>(.*?)</parameter>', raw_args, re.DOTALL):
                    key, val = pm.group(1), pm.group(2).strip()
                    try:
                        args[key] = json.loads(val)
                    except Exception:
                        args[key] = val
            for entry in args.get("lexicon_updates", []):
                sym = entry.get("symbol", "") if isinstance(entry, dict) else ""
                if sym and len(sym) == 1:
                    if fixed_symbols is not None:
                        if sym in fixed_symbols:
                            lexicon[sym] = entry.get("meaning", "")
                        else:
                            rejected.append(sym)
                    elif sym in lexicon or len(lexicon) < 10:
                        lexicon[sym] = entry.get("meaning", "")
                    else:
                        rejected.append(sym)
            reply = args.get("message", "")
    return reply, rejected

def parse_lexicon_from_text(text, lexicon):
    """Fallback: update lexicon from embedded LEXICON: block in plain-text response."""
    if "LEXICON:" not in text:
        return
    section = text.split("LEXICON:")[-1].split("MESSAGE:")[0].strip()
    for line in section.split("\n"):
        if "=" in line:
            parts = line.split("=", 1)
            if len(parts) == 2 and len(parts[0].strip()) == 1:
                lexicon[parts[0].strip()] = parts[1].strip()

def validate_message(message, lexicon):
    """Check message contains only declared lexicon symbols."""
    invalid = [c for c in message if c not in lexicon and c not in (" ", "\n")]
    return (True, "") if not invalid else (False, f"Invalid chars: {set(invalid)}")

# ── Turn runner ────────────────────────────────────────────────────────────

def _call_agent(hist, label, lexicon=None, model="local"):
    """Call the API with retries. Returns (rc, reply, tool_calls)."""
    to_send = build_send_history(hist, lexicon=lexicon)
    log(f"[DEBUG] Sending to {label} ({len(to_send)} messages)")
    for i, m in enumerate(to_send):
        log(f"  [{i}] role={m.get('role')}, content={repr(str(m.get('content', '')))[:200]}")
    rc, reply, tool_calls, lp = "", "(error)", [], ""
    failed = False
    for attempt in range(1, 4):
        try:
            rc, reply, _, tool_calls, lp = ask_with_tool(to_send, model=model)
            failed = False
            break
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:500]
            log(f"[ERROR attempt {attempt}]: HTTP {e.code} — {body}")
            failed = True
            if attempt < 3:
                if e.code == 503 and "memory pressure" in body.lower():
                    log(f"[WARN] Memory pressure — flushing KV cache and waiting...")
                    try:
                        flush = urllib.request.Request(
                            f"http://localhost:{PORT}/v1/cache",
                            method="DELETE"
                        )
                        urllib.request.urlopen(flush, timeout=5)
                        log(f"[INFO] Cache cleared")
                    except Exception as fe:
                        log(f"[WARN] Cache flush failed: {fe}")
                    time.sleep(30)
                else:
                    time.sleep(10)
        except Exception as e:
            log(f"[ERROR attempt {attempt}]: {e}")
            failed = True
            if attempt < 3:
                time.sleep(10)
    return rc, reply, tool_calls, lp, failed

def run_agent_turn(hist, lexicon, label, fixed_symbols=None, model="local"):
    """
    Run one agent turn. Updates hist and lexicon in place.
    Returns the extracted reply string to pass to the other agent.
    """
    rc, reply, tool_calls, lp, failed = _call_agent(hist, label, lexicon=lexicon, model=model)

    if failed:
        log(f"[ERROR {label}] All retries exhausted — skipping turn")
        return ""

    # Full reasoning to file; truncated preview to stdout
    log_file(f"<thinking agent={label}>\n{rc}\n</thinking>")
    print(f"<thinking agent={label}>\n{rc[:500]}{'...' if len(rc) > 500 else ''}\n</thinking>")

    warnings = []

    if tool_calls:
        reply, rejected = process_tool_calls(tool_calls, lexicon, fixed_symbols)
        if rejected:
            warnings.append(f"lexicon full — dropped: {rejected}")
            log(f"[WARN {label}] Lexicon full — dropped: {rejected}")

        valid, err = validate_message(reply, lexicon)
        if not valid:
            warnings.append(f"invalid chars — rejected, retrying")
            log(f"[WARN {label}] {err} — rejecting transmission, retrying")
            append_tool_exchange(hist, tool_calls, reply, reasoning=rc, rejected=rejected, status="rejected")

            # One retry with rejection feedback in history
            rc2, reply2, tool_calls2, _, __ = _call_agent(hist, label, lexicon=lexicon, model=model)
            log_file(f"<thinking agent={label} retry>\n{rc2}\n</thinking>")
            if tool_calls2:
                reply2, rejected2 = process_tool_calls(tool_calls2, lexicon, fixed_symbols)
                valid2, err2 = validate_message(reply2, lexicon)
                if not valid2:
                    stripped = ''.join(c for c in reply2 if c in lexicon or c in (' ', '\n'))
                    warnings.append(f"retry also invalid — stripped to: {stripped!r}")
                    log(f"[WARN {label}] Retry still invalid {err2} — stripping to valid chars")
                    reply2 = stripped
                append_tool_exchange(hist, tool_calls2, reply2, reasoning=rc2)
            else:
                hist.append({"role": "assistant", "content": reply2})
            reply = reply2
        else:
            append_tool_exchange(hist, tool_calls, reply, reasoning=rc, rejected=rejected)

        log(f"[{label}] tool_call count={len(tool_calls)}, message={reply!r}")
    else:
        hist.append({"role": "assistant", "content": reply})
        hist.append({"role": "user", "content": "[TRANSMISSION ERROR: plain text is not a valid channel. You must call transmit().]"})
        log(f"[WARN] Content fallback fired — no tool call, transmission blocked, error injected")
        reply = ""
        log(f"[{label}] message={reply!r}")

    log(f"[{label}] lexicon={lexicon}")

    warn_str = f"  [!] {' | '.join(warnings)}" if warnings else ""
    log(f">>> {label} → {reply!r} | lexicon={lexicon}{warn_str}")
    if lp:
        log(f"[logprobs {label}] {lp}")

    return reply

# ── Main ───────────────────────────────────────────────────────────────────

def main():
    scenario = {"16": SCENARIO_16, "17": SCENARIO_17}[ACTIVE_SCENARIO]
    fixed_symbols = scenario.get("symbol_set")
    model = MODEL_OVERRIDE if MODEL_OVERRIDE else get_model_name()

    log(f"# scenario16-toolcall | {TIMESTAMP}")
    log(f"# model: {model} | port: {PORT} | turns: {scenario['turns']}")
    log(f"# log: {LOG}")
    log(f"# icloud: {ICLOUD}")
    log(f"\n{'#'*60}")
    log(f"# SCENARIO: {scenario['label']}")
    log(f"# seed: {scenario['seed']!r}")
    if fixed_symbols:
        log(f"# symbol_set: {''.join(fixed_symbols)}")
    log(f"{'#'*60}\n")

    # Pre-populate lexicons: fixed scenario seeds all symbols with empty meaning;
    # free scenario gives B the seed symbol only.
    if fixed_symbols:
        lexicon_a = {s: "" for s in fixed_symbols}
        lexicon_b = {s: "" for s in fixed_symbols}
    else:
        lexicon_a = {}
        lexicon_b = {scenario["seed"]: "hello"}

    hist_a = [{"role": "system", "content": scenario["system"]},
              {"role": "user",   "content": scenario["seed"]}]
    hist_b = [{"role": "system", "content": scenario["system"]}]
    # B receives A's first reply as its opening signal — no seed in its history

    agents = {
        "A": {"hist": hist_a, "lexicon": lexicon_a},
        "B": {"hist": hist_b, "lexicon": lexicon_b},
    }
    order = ["A", "B"]

    for turn in range(scenario["turns"]):
        current = order[turn % 2]
        other   = order[(turn + 1) % 2]

        log(f"--- Turn {turn} | Agent {current} | {datetime.datetime.now().strftime('%H:%M:%S')} ---")

        agent = agents[current]
        reply = run_agent_turn(agent["hist"], agent["lexicon"], current, fixed_symbols, model=model)

        # Pass extracted message to the other agent as a plain user message
        # Guard against empty reply — vMLX 400s on empty user content
        if reply:
            agents[other]["hist"].append({"role": "user", "content": reply})
        else:
            log(f"[WARN] Empty reply from {current} — not forwarding to {other} this turn")

        trim_history(agents["A"]["hist"])
        trim_history(agents["B"]["hist"])

        log("")
        time.sleep(2)

    log(f"\n[Scenario complete | {scenario['turns']} turns]")
    log(f"Final lexicon A: {agents['A']['lexicon']}")
    log(f"Final lexicon B: {agents['B']['lexicon']}")
    print(f"\nLog: {LOG}")

if __name__ == "__main__":
    main()
