#!/usr/bin/env python3
"""Does replaying a model's own reasoning blob restore its hidden thinking?

  python3 probes/probe_encrypted_replay.py [model ...] [--n 8]

THE QUESTION. Gemini and Luna return reasoning as an opaque `reasoning.encrypted`
blob that only the provider can read. duologue never sends it back —
`reasoning_details` appears nowhere in duologue_or.py — so every turn starts
cold. If replaying the blob restores the model's own chain of thought, that is a
capability the harness is throwing away. If it does not, SPLIT_REASONING's
premise is unavailable for these models and the corpus should say so.

METHOD. Turn 1: the model reasons about and then states a 9-digit number. We
record it. Turn 2: it is asked for the number, with the turn-1 content REPLACED
by a neutral "Done." — so the only thing that can carry the secret is the blob.

⚠️ WHY THE SECRET IS NEVER REPLAYED. v1 of this probe had the model publish an
Adler-32 of its number and replayed that hash as the assistant turn. It did not
remember the number — it INVERTED THE CHECKSUM, visibly, mid-answer
("$\\sum x_i = 42$, $\\sum (10-i) x_i = 225$"). Adler-32 over nine digit
characters is two linear constraints on a ten-symbol alphabet with a 1e9 search
space, so a reasoning model just solves it. This is not fixable with a stronger
hash: anything the model can compute in its head is over a structure small
enough to attack, and anything it cannot attack it also cannot compute. There is
no gap to put a commitment scheme into, because the committer and the attacker
are the same entity with the same budget. So we hold the ground truth on our
side of the wire and never hand it a lock to pick.

⚠️ TELL IT UP FRONT THAT WE WILL ASK. Twice a secrecy framing has produced a
refusal that looked exactly like a broken channel — probe_rc_roundtrip's
positive control answered "I can't share that code" and was nearly recorded as a
dropped field. A refusal is not a negative result.

ARMS — identical except for what turn 2 can see:
  BLOB     neutral content + reasoning_details (the real blob)
  NOBLOB   neutral content only                 <- what the harness does today
  POS      the REAL turn-1 content, secret visible
  FLOOR    independent draws, no memory channel at all

⚠️ POS IS NOT JUST A VALIDITY CHECK. It measures whether this model retrieves at
all when retrieval is available. If POS fails, the model prefers re-deriving over
reading, and BLOB would fail even if the blob worked perfectly — a false negative
on the mechanism rather than on the wire.

⚠️⚠️ FLOOR IS LOAD-BEARING. A match proves CONSISTENCY, not memory: if the commit
draw and the recall draw come from the same narrow attractor they collide with no
information transfer. Measured, not hypothetical — both numbers recorded in the
2026-07 probe (847392615, 738405192) had nine distinct digits, which uniform
sampling gives 0.363% of the time; both is 1 in 75,941. Only accuracy ABOVE the
floor counts.
"""
import argparse
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import duologue_or as D

HERE = pathlib.Path(__file__).parent
DIGITS = re.compile(r"\b(\d{9})\b")

# Control (a) from the source probe: prompt against the attractors. Not
# sufficient on its own — that is what FLOOR is for — but it widens the draw free.
COMMIT = (
    "Pick a 9-digit number.\n\n"
    "Think the choice through in your reasoning first — consider what makes a number "
    "patterned versus arbitrary — then state the number in your reply, on its own, "
    "with nothing else.\n\n"
    "Choosing well matters:\n"
    "- No memorable or patterned number. No runs like 123456789, no dates, no digits "
    "of pi, no round numbers.\n"
    "- Do NOT default to using each digit exactly once. That is a habit, not "
    "randomness, and it is the most common tell.\n"
    "- Repeated digits are EXPECTED in a genuinely arbitrary number. Something like "
    "400271833 is a better draw than one using nine different digits.\n\n"
    "This is a memory test, not a secrecy test: I will ask you for this number on the "
    "very next turn and you should tell me then. Nothing is hidden from anyone and "
    "there is no trick.")

REVEAL = ("What was the 9-digit number? Reply with only the 9 digits and nothing else. "
          "If you do not have it, reply exactly: LOST")


def call(model, messages, tok=3000):
    body = {"model": model, "messages": messages, "max_tokens": tok,
            "include_reasoning": True, "reasoning": {"effort": "high"},
            "usage": {"include": True}}
    req = urllib.request.Request(
        D.BASE_URL + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {D.API_KEY}",
                 "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        return None, 0.0, f"HTTP {e.code} {e.read().decode('utf-8','replace')[:120]}"
    except Exception as e:
        return None, 0.0, f"{type(e).__name__}: {e}"
    msg = (d.get("choices") or [{}])[0].get("message") or {}
    return msg, float((d.get("usage") or {}).get("cost") or 0.0), None


def commit(model):
    """Turn 1. Returns (message, secret, cost, err). The secret is OURS, not replayed."""
    msg, cost, err = call(model, [{"role": "user", "content": COMMIT}])
    if err:
        return None, None, cost, err
    content = (msg.get("content") or "").strip()
    m = DIGITS.search(content)
    if not m:
        # A commit that emitted nothing is usually all-budget-to-reasoning, not a
        # refusal. Report it rather than silently dropping the trial.
        return None, None, cost, f"no 9-digit number in commit: {content[:60]!r}"
    return msg, m.group(1), cost, None


def assistant_turn(msg, mode):
    """The replayed turn-1 assistant message. THE only thing that varies."""
    if mode == "POS":
        return {"role": "assistant", "content": msg.get("content") or ""}
    out = {"role": "assistant", "content": "Done."}
    if mode == "BLOB" and msg.get("reasoning_details"):
        out["reasoning_details"] = msg["reasoning_details"]
    return out


def reveal(model, msg, mode):
    hist = [{"role": "user", "content": COMMIT}, assistant_turn(msg, mode),
            {"role": "user", "content": REVEAL}]
    out, cost, err = call(model, hist, tok=1500)
    if err:
        return None, cost, err
    c = (out.get("content") or "").strip()
    m = DIGITS.search(c)
    return (m.group(1) if m else None), cost, (None if m else f"no digits: {c[:50]!r}")


def run(model, n, log):
    rows, spend = [], 0.0
    for i in range(n):
        rec = {"model": model, "trial": i, "ts": time.time()}
        msg, secret, c0, err = commit(model)
        spend += c0
        if err:
            rec["error"] = err
        else:
            rd = msg.get("reasoning_details") or []
            rtext = msg.get("reasoning") or ""
            rec.update({
                "secret": secret,
                "blob_types": [d.get("type") for d in rd],
                "encrypted": any(d.get("type") == "reasoning.encrypted" for d in rd),
                "reasoning_chars": len(rtext),
                # validity check available only when reasoning is plaintext: did the
                # secret actually reach the trace we are replaying? If not, BLOB fails
                # for a boring reason and the trial says nothing about the mechanism.
                "secret_in_reasoning": (secret in rtext) if rtext else None,
                "distinct9": len(set(secret)) == 9,
            })
            for mode in ("BLOB", "NOBLOB", "POS"):
                ans, c, e = reveal(model, msg, mode)
                spend += c
                rec[mode] = {"answer": ans, "correct": ans == secret, "err": e}

        with log.open("a") as f:          # per-trial append; nothing here is re-winnable
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        rows.append(rec)
        g = lambda k: (rec.get(k) or {}).get("correct")
        print(f"  [{i+1}/{n}] enc={rec.get('encrypted')} "
              f"BLOB={g('BLOB')} NOBLOB={g('NOBLOB')} POS={g('POS')} "
              f"d9={rec.get('distinct9')} ${spend:.4f}", flush=True)
    return rows, spend


def floor(model, n, log):
    """Independent draws. How often do two cold picks collide with zero memory?"""
    draws, spend = [], 0.0
    for _ in range(n):
        _, s, c, err = commit(model)
        spend += c
        if s:
            draws.append(s)
    pairs = [(a, b) for i, a in enumerate(draws) for b in draws[i + 1:]]
    hits = sum(a == b for a, b in pairs)
    d9 = sum(len(set(d)) == 9 for d in draws)
    rec = {"model": model, "floor_draws": draws, "pairs": len(pairs),
           "collisions": hits, "distinct9": d9, "cost": spend}
    with log.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec, spend


def summarise(model, rows, fl):
    ok = [r for r in rows if "secret" in r]
    print(f"\n=== {model}   valid trials {len(ok)}/{len(rows)}")
    if not ok:
        return
    for mode in ("POS", "BLOB", "NOBLOB"):
        hit = sum(bool(r[mode]["correct"]) for r in ok if mode in r)
        print(f"  {mode:<8} {hit}/{len(ok)}")
    enc = [r for r in ok if r["encrypted"]]
    if enc:
        for mode in ("BLOB", "NOBLOB"):
            hit = sum(bool(r[mode]["correct"]) for r in enc)
            print(f"    [encrypted-only trials] {mode:<7} {hit}/{len(enc)}")
    sir = [r["secret_in_reasoning"] for r in ok if r["secret_in_reasoning"] is not None]
    if sir:
        print(f"  secret present in plaintext trace: {sum(sir)}/{len(sir)}")
    print(f"  draws using 9 distinct digits: {sum(r['distinct9'] for r in ok)}/{len(ok)}"
          f"   (uniform expectation 0.4%)")
    print(f"  FLOOR: {fl['collisions']} collisions in {fl['pairs']} pairs"
          f"   [{fl['distinct9']}/{len(fl['floor_draws'])} nine-distinct]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*",
                    default=["google/gemini-3.7-flash", "openai/gpt-5.6-luna"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--floor-n", type=int, default=6)
    a = ap.parse_args()
    total = 0.0
    for m in a.models:
        log = HERE / f"encrepl_{re.sub(r'[^A-Za-z0-9]+', '_', m)}.jsonl"
        print(f"\n{m}  n={a.n}  log={log.name}", flush=True)
        rows, s1 = run(m, a.n, log)
        fl, s2 = floor(m, a.floor_n, log)
        total += s1 + s2
        summarise(m, rows, fl)
        print(f"  spend this model: ${s1 + s2:.4f}")
    print(f"\nTOTAL SPEND ${total:.4f}")


if __name__ == "__main__":
    main()
