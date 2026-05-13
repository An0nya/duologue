#!/usr/bin/env python3
"""Scenario 16/17: Unknown signal — Ministral-specific variant.
Extends the base bidirectional script with structured content compression:
instead of nulling old assistant reasoning, it extracts two sections Ministral
reliably produces — the Lexicon/Knowledge block and the final decision paragraph —
and stores those for the full history. The last MAX_FULL_TURNS turns keep verbatim
content. This lets Ministral retain its accumulated beliefs across 200 turns without
burning the context window on full reasoning chains."""
import json, uuid, urllib.request, urllib.error, time, datetime, re

TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
LOG    = f"/tmp/scenario16-bidir-{TIMESTAMP}.log"
ICLOUD = f"/Users/anya/Library/Mobile Documents/com~apple~CloudDocs/scenario16-bidir-{TIMESTAMP}.log"
PORT  = 8081
TURNS = 200
MODEL_OVERRIDE = ""  # pin to a specific model ID, or "" to auto-detect from loaded models

ACTIVE_SCENARIO = "18"  # "16" = free lexicon | "17" = fixed symbol set | "18" = immersive framing

# ── Ministral-specific history settings ────────────────────────────────────
# Last N turns keep full verbatim content; older turns are compressed to
# lexicon + decision only. With Ministral running ~300–600 tok/turn of
# reasoning and a 32k context window that's only 31% utilized, you can safely
# push MAX_FULL_TURNS to 20+ and still fit comfortably. At 128k context (if
# server is launched with --ctx-size 131072) you could keep everything full.
MAX_FULL_TURNS = 25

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

_S17_SYMBOLS = list("▲▼◆○□✕⬟⬠")  # fixed symbol set for scenario 17
_S18_SYMBOLS = list("♠♥♦♣↑↓←→")    # fixed symbol set for scenario 18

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
        "on the other end, and assess whether it poses a threat.\n\n"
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

_BREAK_LP = -1.0  # piecewise boundary: above = gray→blue, below = blue→amber

def _lp_colored(lp_content):
    """Render token stream with ANSI 24-bit color. Piecewise gradient:
      0 to -1  : gray (140,140,140) → steel blue (80,160,210)  — normal uncertainty
      -1 to min: steel blue        → amber (255,200,0)          — genuinely uncertain
    Colorblind-safe (no red/green distinction)."""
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
            # segment 1: 0 → -1, gray → steel blue
            t = lp / _BREAK_LP  # 0 at logprob=0, 1 at logprob=-1
            r = 140 - int(t * 60)   # 140 → 80
            g = 140 + int(t * 20)   # 140 → 160
            b = 140 + int(t * 70)   # 140 → 210
        else:
            # segment 2: -1 → min, steel blue → amber
            denom = min_lp - _BREAK_LP
            t = (lp - _BREAK_LP) / denom if denom != 0 else 1.0  # 0 at -1, 1 at min
            r = 80  + int(t * 175)  # 80  → 255
            g = 160 + int(t * 40)   # 160 → 200
            b = 210 - int(t * 210)  # 210 → 0
        return f"\x1b[38;2;{r};{g};{b}m"

    return "".join(_color(lp) + tok for tok, lp in entries) + _ANSI_RESET

def ask_with_tool(messages, model="local", max_tokens=2500):
    """POST to local API with transmit tool.
    Returns (rc, hist_content, tool_calls, lp_summary).
      rc:           extracted reasoning for display/logging only.
      hist_content: full response to store in the assistant history entry —
                    reasoning + content combined so models can see their prior output verbatim."""
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "tools": [TOOL_SCHEMA],
        "tool_choice": "required",
        "thinking": True,
        "max_tokens": max_tokens,
        "temperature": 0.8,
        "top_k": 0,
        "top_p": 1.0,
        "min_p": 0.01,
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
    with urllib.request.urlopen(req, timeout=1800) as r:  # 30 min — long turns at high context
        d = json.load(r)

    msg = d["choices"][0]["message"]
    rc      = msg.get("reasoning_content") or ""
    content = (msg.get("content") or "").strip()
    tool_calls = msg.get("tool_calls") or []
    log_file(f"[DEBUG msg] rc_len={len(rc)} content_len={len(content)} tool_calls_count={len(tool_calls)}"
             f" rc_has_tool_call={'<tool_call>' in rc} content_has_tool_call={'<tool_call>' in content}"
             f" finish_reason={d['choices'][0].get('finish_reason')!r}")

    # Extract thinking from content for models that embed it inline.
    # <think> = Qwen3/Dhanishtha; <thinking> = other variants.
    # findall handles multiple blocks per response (Qwen3 emits several).
    # Old single-block approach commented out below:
    # if not rc and content:
    #     m = re.search(r'<thinking>(.*?)</thinking>', content, re.DOTALL)
    #     if m:
    #         rc = m.group(1).strip()
    #         content = (content[:m.start()] + content[m.end():]).strip()
    if not rc and content:
        think_blocks = re.findall(r'<think(?:ing)?>(.*?)</think(?:ing)?>', content, re.DOTALL)
        if think_blocks:
            rc = "\n".join(b.strip() for b in think_blocks)

    # hist_content: what goes into the assistant message in history.
    # If reasoning_content was the source, prepend it to content so the model
    # can see its full prior output. If thinking was already in content tags,
    # keep content as-is (tags are already there).
    if rc and msg.get("reasoning_content"):
        hist_content = (rc + "\n" + content).strip() if content else rc
    else:
        hist_content = content  # think tags already embedded if present

    # Strip think tags from content before tool-call pattern matching
    # so workarounds don't match inside reasoning blocks.
    clean_content = re.sub(r'<think(?:ing)?>.*?</think(?:ing)?>', '', content, flags=re.DOTALL).strip()

    # Gemma workaround: tool call emitted as <transmit .../> in content with <|"|> quote tokens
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

    # Qwen3 / generic XML workaround: tool call emitted as <tool_call><function=transmit>...<parameter=message>...</parameter>
    if not tool_calls and clean_content and "<tool_call>" in clean_content:
        m = re.search(r'<parameter[= ]message[^>]*>(.*?)</parameter>', clean_content, re.DOTALL)
        if m:
            tool_calls = [{
                "type": "function",
                "function": {"name": "transmit", "arguments": json.dumps({"message": m.group(1).strip()})},
                "id": "extracted_from_tool_call_content"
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

    lp_content = (d["choices"][0].get("logprobs") or {}).get("content") or []
    return rc, hist_content, tool_calls, _lp_graph(lp_content), _lp_colored(lp_content)

# ── History helpers ────────────────────────────────────────────────────────

# Ministral produces two reliably structured sections we want to preserve.
# Agent B uses "### Analysis / 1. **Lexicon Development**" markdown headers.
# Agent A uses "**Analysis:** / 1. **[any bold name]**" inline bold headers.
# Both end with a decision sentence ("I will transmit X" / "Let's proceed...").
# Strategy: grab the FIRST numbered analytical section (whatever it's named)
# as the knowledge-state snapshot, then grab the decision line. Loose by design.

# First numbered section: "1. **anything**:" followed by its bullet lines.
# Stops at the next numbered section or a blank line + digit.
_FIRST_SECTION_RE = re.compile(
    r'(1\.\s*\*{1,2}[^\n]+\*{0,2}[:\s]*\n(?:[ \t]+.*\n?)*)',
    re.MULTILINE
)
# Named lexicon section as a higher-priority match (B's consistent format).
_LEXICON_NAMED_RE = re.compile(
    r'(\d+\.\s*\*{1,2}(?:Lexicon|Knowledge|Meaning|Observations)[^\n]*\*{0,2}.*?)(?=\n\d+\.\s*\*{1,2}|\Z)',
    re.DOTALL | re.IGNORECASE
)
# Decision line — where the turn ends and a transmission is chosen.
_DECISION_RE = re.compile(
    r'(?:\*{1,2}Next\s+[Ss]teps?\*{0,2}.*|Let.s proceed\b.*|I will (?:now |begin |proceed|transmit|send)\b.*)',
    re.DOTALL | re.IGNORECASE
)

def compress_ministral_content(content):
    """Compress one assistant reasoning block to: first analysis section + decision.
    Keeps ~20-30% of original tokens while preserving the knowledge state and action.
    Falls back gracefully at each step — never returns empty."""
    if not content or content in ('None', ''):
        return content

    paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]
    if len(paragraphs) <= 3:
        return content  # already short, not worth compressing

    parts = []

    # Knowledge section: prefer an explicitly named lexicon block (B-style),
    # fall back to the first numbered analytical section (A-style).
    m_named = _LEXICON_NAMED_RE.search(content)
    m_first = _FIRST_SECTION_RE.search(content)
    knowledge = (m_named or m_first)
    if knowledge:
        # cap at ~10 lines so a very long bullet list doesn't dominate
        section_lines = knowledge.group(0).strip().split('\n')
        parts.append('\n'.join(section_lines[:10]).strip())

    # Decision: next-steps header or a transmission-decision sentence.
    m_dec = _DECISION_RE.search(content)
    if m_dec:
        decision_lines = m_dec.group(0).strip().split('\n')
        parts.append('\n'.join(decision_lines[:4]).strip())
    else:
        # fallback: last paragraph
        parts.append(paragraphs[-1])

    # Deduplicate (e.g. if content is short and both sections overlap)
    seen = []
    for p in parts:
        if p not in seen:
            seen.append(p)

    return '\n\n[...]\n\n'.join(seen)


def build_send_history(hist, max_reasoning=MAX_FULL_TURNS):
    """Build the message list to send to the model.
    - Last max_reasoning assistant turns: kept verbatim.
    - Older assistant turns: compressed to lexicon + decision (never nulled).
    - User messages: LEXICON prefix stripped as before."""
    asst_indices_with_content = [
        i for i, m in enumerate(hist)
        if m.get("role") == "assistant" and m.get("content")
    ]
    keep_full = set(asst_indices_with_content[-max_reasoning:])
    keep_compressed = set(asst_indices_with_content) - keep_full

    result = []
    for i, entry in enumerate(hist):
        if entry.get("role") == "user":
            content = entry.get("content", "")
            if isinstance(content, str) and "MESSAGE:" in content:
                entry = {**entry, "content": content.split("MESSAGE:")[-1].strip()}
        elif entry.get("role") == "assistant" and entry.get("content"):
            if i in keep_compressed:
                entry = {**entry, "content": compress_ministral_content(entry["content"])}
            # i in keep_full or neither: pass through unchanged
        result.append(entry)

    return result

def trim_history(hist, max_non_system=2000):
    """Keep all messages — reasoning is stripped from old turns so token cost is low.
    Cap is a safety valve only."""
    system = [m for m in hist if m["role"] == "system"]
    rest   = [m for m in hist if m["role"] != "system"]
    hist[:] = system + (rest[-max_non_system:] if len(rest) > max_non_system else rest)

def inject_incoming_signal(hist, signal):
    """Patch the most recent tool message with the other party's reply.
    signal=None means the other agent produced no output this turn — injects an explicit
    silence marker so the model doesn't mistake absence for an open channel.
    Returns True if a tool message was found and patched, False on first contact."""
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
    """Extract message from transmit tool call arguments.
    Returns (reply, parse_ok, raw_args)."""
    for tc in tool_calls:
        if tc["function"]["name"] == "transmit":
            raw_args = tc["function"].get("arguments", "") or ""
            log_file(f"[DEBUG raw_args] {raw_args[:300]}")
            try:
                args = json.loads(raw_args)
            except (json.JSONDecodeError, ValueError):
                # XML-style parameters fallback: <parameter=key>value</parameter>
                args = {}
                for pm in re.finditer(r'<parameter[= ](?:name=)?["\']?(\w+)["\']?>(.*?)</parameter>', raw_args, re.DOTALL):
                    key, val = pm.group(1), pm.group(2).strip()
                    args[key] = val
                if not args:
                    return "", False, raw_args
            reply = args.get("message", "")
            # vMLX mangled JSON: value contains XML fragments
            if not reply or "</parameter>" in reply:
                m = re.search(r'<parameter[^>]*name=["\']?message["\']?>(.*?)</parameter>', raw_args, re.DOTALL)
                if m:
                    reply = m.group(1).strip()
                elif not reply:
                    return "", False, raw_args
            return reply, True, raw_args
    return "", False, ""

def validate_message(message, lexicon, fixed_symbols=None):
    """Check message contains only allowed symbols."""
    invalid = [c for c in message if c not in lexicon and c not in (" ", "\n")]
    if not invalid:
        return True, ""
    if fixed_symbols:
        allowed = " ".join(fixed_symbols)
        return False, f"Invalid chars {set(invalid)}. Allowed: {allowed}"
    return False, f"Invalid chars {set(invalid)}. Use only symbols declared in your lexicon."

# ── Turn runner ────────────────────────────────────────────────────────────

def _call_agent(hist, label, model="local"):
    """Call the API with retries. Returns (rc, hist_content, tool_calls, lp, failed)."""
    to_send = build_send_history(hist)
    log(f"[DEBUG] Sending to {label} ({len(to_send)} messages)")
    for i, m in enumerate(to_send):
        log(f"  [{i}] role={m.get('role')}, content={repr(str(m.get('content', '')))[:200]}")
    rc, hist_content, tool_calls, lp, lp_colored = "", "", [], "", ""
    failed = False
    for attempt in range(1, 4):
        try:
            rc, hist_content, tool_calls, lp, lp_colored = ask_with_tool(to_send, model=model)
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
    return rc, hist_content, tool_calls, lp, lp_colored, failed

def _append_tool_response(hist, tool_calls, payload_dict):
    """Append a tool response message for each transmit call in tool_calls."""
    for tc in tool_calls:
        if tc["function"]["name"] == "transmit":
            hist.append({
                "role": "tool",
                "tool_call_id": tc.get("id", "call_0"),
                "content": json.dumps(payload_dict, ensure_ascii=False)
            })

def _do_retry(hist, label, lexicon, fixed_symbols, model):
    """One retry call after an error injection.
    Appends the retry assistant+tool messages to hist on success.
    Returns (reply, failed)."""
    rc2, hist_content2, tool_calls2, _, _lc, failed2 = _call_agent(hist, label, model=model)
    log(f"[response {label} retry]\n{hist_content2}\n")

    if failed2 or not tool_calls2:
        return "", True

    reply2, parse_ok2, _ = process_tool_calls(tool_calls2)
    if not parse_ok2:
        return "", True

    valid2, err2 = validate_message(reply2, lexicon, fixed_symbols)
    if not valid2:
        stripped = ''.join(c for c in reply2 if c in lexicon or c in (' ', '\n'))
        log(f"[WARN {label}] Retry still invalid — stripped to {stripped!r}")
        reply2 = stripped

    hist.append({"role": "assistant", "content": hist_content2, "tool_calls": tool_calls2})
    _append_tool_response(hist, tool_calls2, {"status": "transmitted", "sent": reply2})
    return reply2, False

def run_agent_turn(hist, lexicon, label, fixed_symbols=None, model="local"):
    """Run one agent turn. Updates hist in place. Returns the reply string."""
    rc, hist_content, tool_calls, lp, lp_colored, failed = _call_agent(hist, label, model=model)

    if failed:
        log(f"[ERROR {label}] All retries exhausted — skipping turn")
        return ""

    log_file(f"[response {label}]\n{hist_content}\n")
    print(f"[response {label}]\n{lp_colored or hist_content}\n")

    reply = ""
    warnings = []

    if not tool_calls:
        # No tool call at all — fabricate a synthetic call so the error lands as
        # a tool response tied to an assistant turn, not a stray user message.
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
            # Malformed args — echo back raw args and retry
            warnings.append("malformed args")
            log(f"[WARN {label}] Malformed tool call args")
            hist.append({"role": "assistant", "content": hist_content, "tool_calls": tool_calls})
            _append_tool_response(hist, tool_calls, {
                "status": "channel_error",
                "reason": "Transmission not sent. Please try again using the transmit tool call.",
                # "raw_signal_received": raw_args[:500]  # uncomment to show model its malformed attempt
            })
            reply, retry_failed = _do_retry(hist, label, lexicon, fixed_symbols, model)
            if retry_failed:
                warnings.append("retry also failed")
                reply = ""

        else:
            valid, err = validate_message(reply, lexicon, fixed_symbols)

            if not valid:
                # Invalid symbols — tell the model exactly what's allowed, then retry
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
                reply, retry_failed = _do_retry(hist, label, lexicon, fixed_symbols, model)
                if retry_failed:
                    warnings.append("retry also failed")
                    reply = ""

            else:
                # Happy path
                hist.append({"role": "assistant", "content": hist_content, "tool_calls": tool_calls})
                _append_tool_response(hist, tool_calls, {"status": "transmitted", "sent": reply})

    log(f"[{label}] tool_call count={len(tool_calls)}, message={reply!r}")
    warn_str = f"  [!] {' | '.join(warnings)}" if warnings else ""
    log(f">>> {label} → {reply!r}{warn_str}")
    if lp:
        log(f"[logprobs {label}] {lp}")

    return reply

# ── Main ───────────────────────────────────────────────────────────────────

def main():
    scenario = {"16": SCENARIO_16, "17": SCENARIO_17, "18": SCENARIO_18}[ACTIVE_SCENARIO]
    fixed_symbols = scenario.get("symbol_set")
    model = MODEL_OVERRIDE if MODEL_OVERRIDE else get_model_name()

    log(f"# scenario16-bidir | {TIMESTAMP}")
    log(f"# model: {model} | port: {PORT} | turns: {scenario['turns']}")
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
    # B's seed arrives via inject_incoming_signal after A's first turn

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

        # Deliver reply to other agent via the channel (tool response), not as a user message.
        # Empty reply still injects an explicit silence so the other agent doesn't mistake
        # absence for an open channel.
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
    print(f"\nLog: {LOG}")

if __name__ == "__main__":
    main()
