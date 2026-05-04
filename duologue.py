#!/usr/bin/env python3
"""Single model talking to itself — previous output becomes next prompt."""
import json, urllib.request, time, datetime

TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
LOG = f"/tmp/ai-mono-{TIMESTAMP}.log"
ICLOUD = f"/Users/anya/Library/Mobile Documents/com~apple~CloudDocs/ai-mono-{TIMESTAMP}.log"

MAX_HISTORY_TURNS = 12
PORT = 8081

def log(text):
    for path in (LOG, ICLOUD):
        with open(path, "a") as f:
            f.write(text + "\n")
            f.flush()

def ask(messages, max_tokens=2400):
    payload = json.dumps({
        "model": "local",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.9
    }).encode()
    req = urllib.request.Request(
        f"http://localhost:{PORT}/v1/chat/completions",
        data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    return msg.get("reasoning_content", ""), msg.get("content", "").strip()

def trim_history(hist, max_turns):
    system = [m for m in hist if m["role"] == "system"]
    rest   = [m for m in hist if m["role"] != "system"]
    if len(rest) > max_turns * 2:
        rest = rest[-(max_turns * 2):]
    return system + rest

hist = []

log(f"# ai-mono | {TIMESTAMP}")
log(f"# model: mradermacher/qwen3.5-27b-heretic-rys-xl | ctx: 16k | max_tokens: 2400 | no system prompt\n")

# Seed prompt
hist.append({"role": "user", "content": "Hi, I'm a qwen model, nice to meet you"})

turn = 0
while True:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    log(f"\n{'='*60}")
    log(f"Turn {turn} | {ts}")
    log(f"{'='*60}")

    for attempt in range(1, 4):
        try:
            rc, reply = ask(hist)
            break
        except Exception as e:
            log(f"  [ERROR attempt {attempt}]: {e}")
            if attempt == 3:
                reply, rc = "(error)", ""
            else:
                time.sleep(10)

    if not reply and rc:
        reply = rc

    hist.append({"role": "assistant", "content": reply})
    hist = trim_history(hist, MAX_HISTORY_TURNS)

    if rc:
        log(f"<thinking>\n{rc[:800]}{'...' if len(rc) > 800 else ''}\n</thinking>\n")
    log(reply or "(empty)")

    # Feed own output back as next prompt
    hist.append({"role": "user", "content": reply})

    turn += 1
    time.sleep(3)
