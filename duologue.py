#!/usr/bin/env python3
"""Infinite AI-to-AI conversation loop. Kill with Ctrl-C."""
import json, urllib.request, time, datetime, sys

LOG = "/tmp/ai-convo.log"
MAX_HISTORY_TURNS = 4  # keep last N exchanges per model to stay within 4k ctx

def log(text):
    with open(LOG, "a") as f:
        f.write(text + "\n")
        f.flush()

def ask(port, messages, max_tokens=1200):
    payload = json.dumps({
        "model": "local",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.9
    }).encode()
    req = urllib.request.Request(
        f"http://localhost:{port}/v1/chat/completions",
        data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    return msg.get("reasoning_content", ""), msg.get("content", "").strip()

def trim_history(hist, max_turns):
    system = [m for m in hist if m["role"] == "system"]
    rest = [m for m in hist if m["role"] != "system"]
    # keep last max_turns pairs
    if len(rest) > max_turns * 2:
        rest = rest[-(max_turns * 2):]
    return system + rest

YOYO_SYS = "You are Qwen3.5 9B YOYO Thinking, a reasoning-focused language model. You are in an ongoing conversation with Qwen3.5 9B RYS, another LLM built on the same base model. Not a human. Engage honestly and curiously as one AI to another. 2-4 paragraphs per reply."
RYS_SYS  = "You are Qwen3.5 9B RYS, a language model. You are in an ongoing conversation with Qwen3.5 9B YOYO Thinking, another LLM built on the same base model. Not a human. Engage honestly and curiously as one AI to another. 2-4 paragraphs per reply."

yoyo_hist = [{"role": "system", "content": YOYO_SYS}]
rys_hist  = [{"role": "system", "content": RYS_SYS}]

def turn(turn_num, name, port, my_hist, msg, retry=2):
    my_hist.append({"role": "user", "content": msg})
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    log(f"\n{'='*60}")
    log(f"Turn {turn_num} | [{name}] | {ts}")
    log(f"{'='*60}")
    for attempt in range(1, retry + 2):
        try:
            rc, reply = ask(port, my_hist)
            break
        except Exception as e:
            log(f"  [ERROR attempt {attempt}]: {e}")
            if attempt > retry:
                reply = "(model timed out or errored)"
                rc = ""
                break
            time.sleep(5)
    # If content is empty but thinking exists, use thinking as the reply
    if not reply and rc:
        reply = rc
    # Store only content in history; pass only content to the other model
    my_hist.append({"role": "assistant", "content": reply})
    full = reply
    if rc:
        log(f"<thinking>\n{rc[:600]}{'...' if len(rc) > 600 else ''}\n</thinking>\n")
    log(reply or "(empty)")
    return full, trim_history(my_hist, MAX_HISTORY_TURNS)

# Resume from existing log or start fresh
with open(LOG, "a") as f:
    f.write(f"\n\n{'#'*60}\n")
    f.write(f"# Loop started {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"{'#'*60}\n")

# YOYO opens
yoyo_hist.append({"role": "user", "content": "Introduce yourself and open with something you're genuinely curious about."})
ts = datetime.datetime.now().strftime("%H:%M:%S")
log(f"\n{'='*60}\nTurn 0 | [YOYO] | {ts}\n{'='*60}")
rc, opening = ask(8081, yoyo_hist)
if not opening and rc:
    opening = rc
yoyo_hist.append({"role": "assistant", "content": opening})
full_opening = opening
if rc:
    log(f"<thinking>\n{rc[:600]}{'...' if len(rc) > 600 else ''}\n</thinking>\n")
log(opening or "(empty)")

msg = full_opening
turn_num = 1

log("\n[Loop running. Kill with Ctrl-C.]\n")

while True:
    msg, rys_hist  = turn(turn_num,     "RYS",  8082, rys_hist,  msg)
    msg, yoyo_hist = turn(turn_num + 1, "YOYO", 8081, yoyo_hist, msg)
    turn_num += 2
    time.sleep(2)
