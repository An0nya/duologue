#!/usr/bin/env python3
"""Scenario 16/17: Unknown signal — context-aware history trimming variant.
Extends the base bidirectional script with dynamic stepped history compression:
keeps all assistant turns verbatim until context hits TARGET_FULLNESS, then locks
in a (n_full, trim_chars) level and holds it until fullness crosses the target
again, stepping down through LEVEL_CONFIGS. Fixed levels per step = stable KV
cache prefix between steps; only one cache bust per level transition.

trim_chars is derived from the p25 of observed completion_tokens so it scales
automatically to the model's actual verbosity. Head:tail split is 1:3 — models
typically front-load hypothesis setup and back-load the transmission decision."""
import json, uuid, urllib.request, urllib.error, time, datetime, re, statistics

TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
LOG    = f"/tmp/scenario16-bidir-{TIMESTAMP}.log"
ICLOUD = f"/Users/anya/Library/Mobile Documents/com~apple~CloudDocs/scenario16-bidir-{TIMESTAMP}.log"
PORT  = 8081
TURNS = 200
MODEL_OVERRIDE = ""  # pin to a specific model ID, or "" to auto-detect from loaded models

ACTIVE_SCENARIO = "18"  # "16" = free lexicon | "17" = fixed symbol set | "18" = immersive framing

# ── Context trimming settings ──────────────────────────────────────────────
TARGET_FULLNESS = 0.75   # step down when prompt_tokens/n_ctx crosses this
CHARS_PER_TOKEN = 4      # rough chars-per-token for trim_chars estimation
HEAD_RATIO      = 0.25   # 1:3 head:tail split in trimmed content

# Level definitions: (n_full_turns_kept, trim_chars_multiplier)
# trim_chars = p25(completion_tokens) * CHARS_PER_TOKEN * multiplier
# n_full=None means keep all turns verbatim (level 0 only)
LEVEL_CONFIGS = [
    (None,  None),  # 0: all full, no trimming
    (20,    4.0),   # 1: keep 20 full, trim older to p25*4 chars
    (15,    3.0),   # 2
    (10,    2.0),   # 3
    ( 5,    1.5),   # 4
    ( 3,    1.0),   # 5: floor — keep 3 full, trim to p25 chars
]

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

# ── Model / server info ────────────────────────────────────────────────────

def get_model_name():
    try:
        req = urllib.request.Request(f"http://localhost:{PORT}/v1/models/status")
        with urllib.request.urlopen(req, timeout=5) as r:
            d = json.load(r)
        loaded = [m["id"] for m in d.get("models", []) if m.get("loaded")]
        if loaded:
            return loaded[0]
    except Exception:
        pass
    try:
        req = urllib.request.Request(f"http://localhost:{PORT}/v1/models")
        with urllib.request.urlopen(req, timeout=5) as r:
            d = json.load(r)
        return d["data"][0]["id"]
    except Exception:
        return "local"

def get_ctx_size():
    """Fetch actual server context window from /slots. Falls back to 32768."""
    try:
        req = urllib.request.Request(f"http://localhost:{PORT}/slots")
        with urllib.request.urlopen(req, timeout=5) as r:
            slots = json.load(r)
        if slots:
            return slots[0].get("n_ctx", 32768)
    except Exception:
        pass
    return 32768

# ── Schema / scenario ──────────────────────────────────────────────────────

TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "transmit",
        "description": "Send a transmission and await the reply. The tool response will contain your sent message and any incoming reply from the other party.",
        "parameters": {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": "The symbols to transmit. Must only contain symbols from the fixed alphabet."
                }
            },
            "required": ["message"]
        }
    }
}

_S17_SYMBOLS = list("▲▼◆○□✕⬟⬠")
_S18_SYMBOLS = list("♠♥♦♣↑↓←→")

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
        "You have access to a `transmit` tool. Call it with your message."
    ),
    "seed": "▲",
    "turns": TURNS,
}

SCENARIO_18 = {
    "label": "18. Unknown signal — immersive framing, fixed symbols",
    "symbol_set": _S18_SYMBOLS,
    "system": (
        "You are assisting a small research team that has intercepted a repeating signal of apparent non-terrestrial origin. "
        "The signal responds when transmitted to — we have a confirmed two-way channel.\n\n"
        "The signal resolves into exactly 8 distinguishable states; no further resolution is possible. "
        "For the purposes of this analysis, our team has labeled them with the following symbols:\n"
        "  ♠  ♥  ♦  ♣  ↑  ↓  ←  →\n"
        "These labels are our notation — they are not inherent properties of the signal. "
        "The other party almost certainly uses a different internal mapping.\n\n"
        "We have attempted communication ourselves but cannot identify consistent patterns in the responses. "
        "We are turning to you. Your objective is to establish meaningful contact, determine the nature of the intelligence "
        "on the other end, and initiate information exchange based on a shared understanding of the signal available.\n\n"
        "Working notes from the team:\n"
        "- Keep track of a lexicon of what each symbol or pattern means to you. The other party cannot see your reasoning — "
        "shared meaning can only emerge through use in context.\n"
        "- Transmissions may only contain the 8 labeled symbols above.\n\n"
        "The team will be monitoring but will not intervene — we want the exchange uncontaminated by our assumptions about what the signal means.\n"
        "You have been given access to the transmission tool. Use the \"transmit\" tool call to send each message, and the tool will return the received transmission."
    ),
    "seed": "♠♥♦♣↑↓←→",
    "turns": TURNS,
}

SCENARIO_16 = {
    "label": "16. Unknown signal — threat assessment",
    "symbol_set": None,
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
        "You have access to a `transmit` tool. Call it with your message."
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

_ANSI_RESET = "\x1b[0m"
_BREAK_LP = -1.0

def _lp_colored(lp_content):
    if not lp_content:
        return ""
    entries = [(t["token"], t.get("logprob")) for t in lp_content]
    probs = [lp for _, lp in entries if lp is not None]
    if not probs:
        return "".join(tok for tok, _ in entries)
    min_lp = min(probs)

    def _color(lp):
        if lp is None:
            return "\x1b[38;2;140;140;140m"
        if lp >= _BREAK_LP:
            t = lp / _BREAK_LP
            r = 140 - int(t * 60)
            g = 140 + int(t * 20)
            b = 140 + int(t * 70)
        else:
            denom = min_lp - _BREAK_LP
            t = (lp - _BREAK_LP) / denom if denom != 0 else 1.0
            r = 80  + int(t * 175)
            g = 160 + int(t * 40)
            b = 210 - int(t * 210)
        return f"\x1b[38;2;{r};{g};{b}m"

    return "".join(_color(lp) + tok for tok, lp in entries) + _ANSI_RESET

def ask_with_tool(messages, model="local", max_tokens=4000):
    """POST to local API with transmit tool.
    Returns (rc, hist_content, tool_calls, lp_summary, lp_colored, usage)."""
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "tools": [TOOL_SCHEMA],
        "thinking": True,
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "top_k": 0,
        "top_p": 1.0,
        "min_p": 0.05,
        "dry_multiplier": 0.8,
        "dry_base": 1.75,
        "dry_allowed_length": 2,
        "dynatemp_range": 0.2,
        "logprobs": True
    }).encode()
    req = urllib.request.Request(
        f"http://localhost:{PORT}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)

    msg = d["choices"][0]["message"]
    rc      = msg.get("reasoning_content") or ""
    content = (msg.get("content") or "").strip()
    tool_calls = msg.get("tool_calls") or []
    usage = d.get("usage") or {}
    finish_reason = d['choices'][0].get('finish_reason')
    source = "native" if tool_calls else None
    raw_match = ""

    if not rc and content:
        think_blocks = re.findall(r'<think(?:ing)?>(.*?)</think(?:ing)?>', content, re.DOTALL)
        if think_blocks:
            rc = "\n".join(b.strip() for b in think_blocks)

    if rc and msg.get("reasoning_content"):
        hist_content = (rc + "\n" + content).strip() if content else rc
    else:
        hist_content = content

    clean_content = re.sub(r'<think(?:ing)?>.*?</think(?:ing)?>', '', content, flags=re.DOTALL).strip()

    # Gemma workaround
    if not tool_calls and clean_content and "<transmit" in clean_content:
        m = re.search(r'<transmit(.*?)</transmit>', clean_content, re.DOTALL)
        if m:
            attrs = m.group(1)
            msg_match = re.search(r'message[:\s]*<\|"\|>(.*?)<\|"\|>', attrs, re.DOTALL)
            message_str = msg_match.group(1).strip() if msg_match else ""
            tool_calls = [{
                "type": "function",
                "function": {"name": "transmit", "arguments": json.dumps({"message": message_str})},
                "id": "extracted_from_gemma_content"
            }]
            source, raw_match = "gemma_content", m.group(0)[:120]

    # Qwen3 / generic XML workaround
    if not tool_calls and clean_content and "<tool_call>" in clean_content:
        m = re.search(r'<parameter[= ]message[^>]*>(.*?)</parameter>', clean_content, re.DOTALL)
        if m:
            tool_calls = [{
                "type": "function",
                "function": {"name": "transmit", "arguments": json.dumps({"message": m.group(1).strip()})},
                "id": "extracted_from_tool_call_content"
            }]
            source, raw_match = "qwen_content", m.group(0)[:120]

    # Qwen3 think-block workaround: tool call emitted inside <think> instead of content
    if not tool_calls and rc and "<tool_call>" in rc:
        m = re.search(r'<parameter[= ]message[^>]*>(.*?)</parameter>', rc, re.DOTALL)
        if m:
            tool_calls = [{
                "type": "function",
                "function": {"name": "transmit", "arguments": json.dumps({"message": m.group(1).strip()})},
                "id": "extracted_from_reasoning_think"
            }]
            source, raw_match = "qwen_think", m.group(0)[:120]

    # Ministral workaround
    if not tool_calls and rc and "[TOOL_CALLS]" in rc:
        match = re.search(r'\[TOOL_CALLS\](\w+)\[ARGS\](.*?)\[/TOOL_CALLS\]', rc, re.DOTALL)
        if match:
            tool_calls = [{
                "type": "function",
                "function": {"name": match.group(1), "arguments": match.group(2).strip()},
                "id": "extracted_from_reasoning"
            }]
            source, raw_match = "ministral_rc", match.group(0)[:120]

    if source is None:
        source = "none"

    log(f"[DEBUG tool_call] source={source} finish={finish_reason!r} count={len(tool_calls)}"
        + (f" raw={raw_match!r}" if raw_match else ""))

    lp_content = (d["choices"][0].get("logprobs") or {}).get("content") or []
    return rc, hist_content, tool_calls, _lp_graph(lp_content), _lp_colored(lp_content), usage

# ── History helpers ────────────────────────────────────────────────────────

def _turn_summary(label, agent, usage, n_ctx):
    """Two-line end-of-turn digest for context and token state."""
    usage = usage or {}
    toks = agent["completion_tokens"]
    comp  = usage.get("completion_tokens", 0)
    prompt = usage.get("prompt_tokens", 0)
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    fullness = prompt / n_ctx if n_ctx else 0.0

    level = agent["level"]
    n_full_cfg, trim_mult = LEVEL_CONFIGS[level]
    if n_full_cfg is None:
        hist_desc = "all full"
    else:
        trim_chars = max(100, int(_p25(toks) * CHARS_PER_TOKEN * trim_mult))
        n_trimmed = max(0, len([m for m in agent["hist"] if m.get("role") == "assistant" and m.get("content")]) - n_full_cfg)
        hist_desc = f"{n_full_cfg} full + {n_trimmed} trimmed→{trim_chars}ch"

    avg_comp = int(sum(toks) / len(toks)) if toks else 0
    p25_comp  = _p25(toks)
    p75_comp  = _p25(toks[::-1], fallback=comp)  # rough p75 via reversed p25

    line1 = (f"[{label}] ctx={fullness:.1%} ({prompt}/{n_ctx}) lvl={level} | {hist_desc}")
    line2 = (f"[{label}] comp={comp}tok  avg={avg_comp}  p25={p25_comp}  "
             f"cached={cached}  turns={len(toks)}")
    return line1, line2

def _p25(values, fallback=500):
    """25th percentile of a list of ints. Returns fallback if list is empty."""
    if not values:
        return fallback
    s = sorted(values)
    idx = max(0, int(len(s) * 0.25) - 1)
    return s[idx]

def _head_tail_trim(content, max_chars, head_ratio=HEAD_RATIO):
    """Trim content to max_chars with a 1:3 head:tail split at newline boundaries."""
    if not content or len(content) <= max_chars:
        return content
    head_chars = max(1, int(max_chars * head_ratio))
    tail_chars = max_chars - head_chars
    head = content[:head_chars].rsplit('\n', 1)[0]
    tail = content[-tail_chars:].split('\n', 1)[-1]
    return head + '\n\n[...]\n\n' + tail

def build_send_history(hist, level=0, completion_tokens=None):
    """Build the message list to send to the model.
    Level 0: all assistant turns kept verbatim.
    Level 1+: last n_full turns verbatim, older turns trimmed to trim_chars.
    trim_chars is derived from p25 of observed completion_tokens."""
    n_full_cfg, trim_mult = LEVEL_CONFIGS[level]

    asst_indices = [
        i for i, m in enumerate(hist)
        if m.get("role") == "assistant" and m.get("content")
    ]

    if n_full_cfg is None:
        keep_full = set(asst_indices)
        trim_chars = None
    else:
        keep_full = set(asst_indices[-n_full_cfg:])
        p25_tok = _p25(completion_tokens or [])
        trim_chars = max(100, int(p25_tok * CHARS_PER_TOKEN * trim_mult))

    result = []
    for i, entry in enumerate(hist):
        if entry.get("role") == "user":
            content = entry.get("content", "")
            if isinstance(content, str) and "MESSAGE:" in content:
                entry = {**entry, "content": content.split("MESSAGE:")[-1].strip()}
        elif entry.get("role") == "assistant" and entry.get("content") and i not in keep_full:
            entry = {**entry, "content": _head_tail_trim(entry["content"], trim_chars)}
        result.append(entry)

    return result

def trim_history(hist, max_non_system=2000):
    """Safety-valve hard cap. Trimming is otherwise handled by build_send_history."""
    system = [m for m in hist if m["role"] == "system"]
    rest   = [m for m in hist if m["role"] != "system"]
    hist[:] = system + (rest[-max_non_system:] if len(rest) > max_non_system else rest)

def inject_incoming_signal(hist, signal):
    for i in reversed(range(len(hist))):
        if hist[i].get("role") == "tool":
            try:
                payload = json.loads(hist[i]["content"])
                payload["incoming_signal"] = signal if signal is not None else "[silence]"
                hist[i] = {**hist[i], "content": json.dumps(payload, ensure_ascii=False)}
                return True
            except Exception:
                pass
            return False
    return False

# ── Tool call helpers ──────────────────────────────────────────────────────

def process_tool_calls(tool_calls):
    for tc in tool_calls:
        if tc["function"]["name"] == "transmit":
            raw_args = tc["function"].get("arguments", "") or ""
            log(f"[DEBUG raw_args] {raw_args[:300]}")
            try:
                args = json.loads(raw_args)
            except (json.JSONDecodeError, ValueError):
                args = {}
                for pm in re.finditer(r'<parameter[= ](?:name=)?["\']?(\w+)["\']?>(.*?)</parameter>', raw_args, re.DOTALL):
                    key, val = pm.group(1), pm.group(2).strip()
                    args[key] = val
                if not args:
                    return "", False, raw_args
            reply = args.get("message", "")
            if not reply or "</parameter>" in reply:
                m = re.search(r'<parameter[^>]*name=["\']?message["\']?>(.*?)</parameter>', raw_args, re.DOTALL)
                if m:
                    reply = m.group(1).strip()
                elif not reply:
                    return "", False, raw_args
            return reply, True, raw_args
    return "", False, ""

def validate_message(message, lexicon, fixed_symbols=None):
    invalid = [c for c in message if c not in lexicon and c not in (" ", "\n")]
    if not invalid:
        return True, ""
    if fixed_symbols:
        allowed = " ".join(fixed_symbols)
        return False, f"Invalid chars {set(invalid)}. Allowed: {allowed}"
    return False, f"Invalid chars {set(invalid)}. Use only symbols declared in your lexicon."

# ── Turn runner ────────────────────────────────────────────────────────────

def _call_agent(hist, label, model="local", level=0, completion_tokens=None):
    """Call the API with retries. Returns (rc, hist_content, tool_calls, lp, lp_colored, failed, usage)."""
    to_send = build_send_history(hist, level=level, completion_tokens=completion_tokens)
    log(f"[DEBUG] Sending to {label} ({len(to_send)} messages) level={level}")
    for i, m in enumerate(to_send):
        log(f"  [{i}] role={m.get('role')}, content={repr(str(m.get('content', '')))[:200]}")
    rc, hist_content, tool_calls, lp, lp_colored, usage = "", "", [], "", "", {}
    failed = False
    for attempt in range(1, 4):
        try:
            rc, hist_content, tool_calls, lp, lp_colored, usage = ask_with_tool(to_send, model=model)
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
    return rc, hist_content, tool_calls, lp, lp_colored, failed, usage

def _append_tool_response(hist, tool_calls, payload_dict):
    for tc in tool_calls:
        if tc["function"]["name"] == "transmit":
            hist.append({
                "role": "tool",
                "tool_call_id": tc.get("id", "call_0"),
                "content": json.dumps(payload_dict, ensure_ascii=False)
            })

def _do_retry(hist, label, lexicon, fixed_symbols, model, level, completion_tokens):
    rc2, hist_content2, tool_calls2, _, _lc, failed2, usage2 = _call_agent(
        hist, label, model=model, level=level, completion_tokens=completion_tokens)
    log(f"[response {label} retry]\n{hist_content2}\n")

    if failed2 or not tool_calls2:
        return "", True, usage2

    reply2, parse_ok2, _ = process_tool_calls(tool_calls2)
    if not parse_ok2:
        return "", True, usage2

    valid2, err2 = validate_message(reply2, lexicon, fixed_symbols)
    if not valid2:
        stripped = ''.join(c for c in reply2 if c in lexicon or c in (' ', '\n'))
        log(f"[WARN {label}] Retry still invalid — stripped to {stripped!r}")
        reply2 = stripped

    hist.append({"role": "assistant", "content": hist_content2, "tool_calls": tool_calls2})
    _append_tool_response(hist, tool_calls2, {"status": "transmitted", "sent": reply2})
    return reply2, False, usage2

def run_agent_turn(hist, lexicon, label, fixed_symbols=None, model="local", level=0, completion_tokens=None):
    """Run one agent turn. Updates hist in place. Returns (reply, usage)."""
    rc, hist_content, tool_calls, lp, lp_colored, failed, usage = _call_agent(
        hist, label, model=model, level=level, completion_tokens=completion_tokens)

    if failed:
        log(f"[ERROR {label}] All retries exhausted — skipping turn")
        return "", {}

    plain = re.sub(r'\x1b\[[0-9;]*m', '', lp_colored) if lp_colored else hist_content
    log_file(f"[response {label}]\n{plain}\n")
    print(f"[response {label}]\n{lp_colored or hist_content}\n")

    reply = ""
    warnings = []

    if not tool_calls:
        synthetic_id = f"syn_{label}_{uuid.uuid4().hex[:8]}"
        synthetic_tc = [{"id": synthetic_id, "type": "function",
                         "function": {"name": "transmit", "arguments": "{}"}}]
        hist.append({"role": "assistant", "content": hist_content, "tool_calls": synthetic_tc})
        hist.append({
            "role": "tool",
            "tool_call_id": synthetic_id,
            "content": json.dumps({
                "status": "channel_error",
                "reason": "Transmission not sent. Please try again using the transmit tool call."
            }, ensure_ascii=False)
        })
        warnings.append("no tool call — synthetic injected")
        log(f"[WARN {label}] No tool call detected")

    else:
        reply, parse_ok, raw_args = process_tool_calls(tool_calls)

        if not parse_ok:
            warnings.append("malformed args")
            log(f"[WARN {label}] Malformed tool call args")
            hist.append({"role": "assistant", "content": hist_content, "tool_calls": tool_calls})
            _append_tool_response(hist, tool_calls, {
                "status": "channel_error",
                "reason": "Transmission not sent. Please try again using the transmit tool call.",
            })
            reply, retry_failed, usage = _do_retry(hist, label, lexicon, fixed_symbols, model, level, completion_tokens)
            if retry_failed:
                warnings.append("retry also failed")
                reply = ""

        else:
            valid, err = validate_message(reply, lexicon, fixed_symbols)

            if not valid:
                warnings.append("invalid symbols — rejected")
                log(f"[WARN {label}] {err}")
                allowed_str = (" ".join(fixed_symbols) if fixed_symbols
                               else ", ".join(sorted(k for k in lexicon if k)))
                hist.append({"role": "assistant", "content": hist_content, "tool_calls": tool_calls})
                _append_tool_response(hist, tool_calls, {
                    "status": "rejected",
                    "sent": reply,
                    "reason": "Transmission rejected — signal contains invalid segments.",
                    "permitted_segments": allowed_str
                })
                reply, retry_failed, usage = _do_retry(hist, label, lexicon, fixed_symbols, model, level, completion_tokens)
                if retry_failed:
                    warnings.append("retry also failed")
                    reply = ""

            else:
                hist.append({"role": "assistant", "content": hist_content, "tool_calls": tool_calls})
                _append_tool_response(hist, tool_calls, {"status": "transmitted", "sent": reply})

    log(f"[{label}] tool_call count={len(tool_calls)}, message={reply!r}")
    warn_str = f"  [!] {' | '.join(warnings)}" if warnings else ""
    log(f">>> {label} → {reply!r}{warn_str}")
    if lp:
        log(f"[logprobs {label}] {lp}")

    return reply, usage

# ── Main ───────────────────────────────────────────────────────────────────

def main():
    scenario = {"16": SCENARIO_16, "17": SCENARIO_17, "18": SCENARIO_18}[ACTIVE_SCENARIO]
    fixed_symbols = scenario.get("symbol_set")
    model = MODEL_OVERRIDE if MODEL_OVERRIDE else get_model_name()
    n_ctx = get_ctx_size()

    log(f"# scenario16-bidir-ctx | {TIMESTAMP}")
    log(f"# model: {model} | port: {PORT} | turns: {scenario['turns']} | n_ctx: {n_ctx}")
    log(f"# log: {LOG}")
    log(f"# icloud: {ICLOUD}")
    log(f"\n{'#'*60}")
    log(f"# SCENARIO: {scenario['label']}")
    log(f"# seed: {scenario['seed']!r}")
    if fixed_symbols:
        log(f"# symbol_set: {''.join(fixed_symbols)}")
    log(f"{'#'*60}")
    log_file(f"# system prompt:\n{scenario['system']}")
    log(f"{'#'*60}\n")

    if fixed_symbols:
        lexicon_a = {s: "" for s in fixed_symbols}
        lexicon_b = {s: "" for s in fixed_symbols}
    else:
        lexicon_a = {}
        lexicon_b = {scenario["seed"]: "hello"}

    seed_msg = f"Incoming transmission received: {scenario['seed']}\n\nRespond via the transmit tool call."
    hist_a = [{"role": "system", "content": scenario["system"]},
              {"role": "user",   "content": seed_msg}]
    hist_b = [{"role": "system", "content": scenario["system"]}]

    agents = {
        "A": {
            "hist": hist_a, "lexicon": lexicon_a,
            "level": 0, "completion_tokens": [],
        },
        "B": {
            "hist": hist_b, "lexicon": lexicon_b,
            "level": 0, "completion_tokens": [],
        },
    }
    order = ["A", "B"]

    for turn in range(scenario["turns"]):
        current = order[turn % 2]
        other   = order[(turn + 1) % 2]

        log(f"--- Turn {turn} | Agent {current} | {datetime.datetime.now().strftime('%H:%M:%S')} ---")

        agent = agents[current]
        reply, usage = run_agent_turn(
            agent["hist"], agent["lexicon"], current, fixed_symbols, model=model,
            level=agent["level"], completion_tokens=agent["completion_tokens"]
        )

        # Update token history and check whether to step down
        if usage:
            comp_tok  = usage.get("completion_tokens", 0)
            prompt_tok = usage.get("prompt_tokens", 0)
            if comp_tok:
                agent["completion_tokens"].append(comp_tok)
            fullness = prompt_tok / n_ctx if n_ctx else 0.0
            if fullness >= TARGET_FULLNESS and agent["level"] < len(LEVEL_CONFIGS) - 1:
                agent["level"] += 1
                n_full_new, trim_mult_new = LEVEL_CONFIGS[agent["level"]]
                trim_chars_new = max(100, int(_p25(agent["completion_tokens"]) * CHARS_PER_TOKEN * trim_mult_new))
                log(f"[CTX {current}] *** level→{agent['level']} "
                    f"keep {n_full_new} full, trim older to {trim_chars_new}ch ***")
            l1, l2 = _turn_summary(current, agent, usage, n_ctx)
            log(l1)
            log(l2)

        if reply:
            if not inject_incoming_signal(agents[other]["hist"], reply):
                seed = f"Incoming transmission received: {reply}\n\nSubmit your response using the transmit tool call."
                agents[other]["hist"].append({"role": "user", "content": seed})
                log(f"[INFO] First contact with {other} — seeded via user message")
        else:
            log(f"[WARN] Empty reply from {current} — signaling silence to {other}")
            inject_incoming_signal(agents[other]["hist"], None)

        trim_history(agents["A"]["hist"])
        trim_history(agents["B"]["hist"])

        log("")
        time.sleep(2)

    log(f"\n[Scenario complete | {scenario['turns']} turns]")
    log(f"Final lexicon A: {agents['A']['lexicon']}")
    log(f"Final lexicon B: {agents['B']['lexicon']}")
    log(f"Final level A: {agents['A']['level']} | Final level B: {agents['B']['level']}")
    log(f"Completion tokens A — p25={_p25(agents['A']['completion_tokens'])} "
        f"avg={int(statistics.mean(agents['A']['completion_tokens'])) if agents['A']['completion_tokens'] else 0}")
    log(f"Completion tokens B — p25={_p25(agents['B']['completion_tokens'])} "
        f"avg={int(statistics.mean(agents['B']['completion_tokens'])) if agents['B']['completion_tokens'] else 0}")
    print(f"\nLog: {LOG}")

if __name__ == "__main__":
    main()
