#!/usr/bin/env python3
"""Does encrypted-reasoning replay survive a CHAIN of turns, or only one hop?

  python3 probes/probe_replay_depth.py [model] [--n 5] [--depths 1,3,6]

WHY THIS GATES THE HARNESS CHANGE. probe_encrypted_replay showed that replaying
a genuine `reasoning.encrypted` blob restores gpt-5.6-luna's memory of a secret
(BLOB 7/8 vs NOBLOB 0/8). But it tested ONE blob in a two-message history, and
duologue would send a hundred and fifty. If recall only survives a single hop,
wiring `reasoning_details` through the harness buys one turn of memory in
exchange for a wave boundary — not worth it. If it survives depth, it is.

STRUCTURE. Turn 1 commits a secret (stated in content, recorded by us, and — as
in the parent probe — NEVER replayed; the assistant turn is a neutral "Done.").
Then `depth` filler exchanges, each generating and carrying its OWN blob, so the
history looks like a real run rather than a padded one. Then the reveal.

  BLOB     every assistant turn carries its reasoning_details
  NOBLOB   none do                                    <- the harness today

⚠️ Filler must not mention numbers, memory, or the secret. Anything that invites
the model to restate the secret turns a memory test into a copying test — the
same way the parent probe's v1 replayed a hash and got a checksum inversion.

⚠️ Depth is confounded with context length by construction: more turns is also
more tokens. This probe cannot separate "the blob went stale" from "the blob got
crowded out". It answers the practical question (does it survive a realistic
chain), not the mechanistic one.
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import probe_encrypted_replay as P

HERE = os.path.dirname(os.path.abspath(__file__))

# Neutral, self-contained, and deliberately about anything but numbers or recall.
FILLER = [
    "Name one bird that cannot fly. Just the name.",
    "What colour do you get mixing blue and yellow? One word.",
    "Name a country whose capital is a coastal city. Just the country.",
    "What is the opposite of 'concave'? One word.",
    "Name a musical instrument with strings. Just the name.",
    "What season follows summer? One word.",
    "Name a metal that is liquid at room temperature. Just the name.",
]


def build(commit_msg, filler_msgs, with_blob):
    """History: commit (secret withheld) + `len(filler_msgs)` real exchanges."""
    hist = [{"role": "user", "content": P.COMMIT},
            P.assistant_turn(commit_msg, "BLOB" if with_blob else "NOBLOB")]
    for q, m in filler_msgs:
        hist.append({"role": "user", "content": q})
        turn = {"role": "assistant", "content": (m.get("content") or "").strip() or "OK"}
        if with_blob and m.get("reasoning_details"):
            turn["reasoning_details"] = m["reasoning_details"]
        hist.append(turn)
    return hist


def trial(model, depth):
    """One trial at one depth. Both arms share the SAME commit and filler
    responses, so the only difference between them is the blobs."""
    msg, secret, cost, err = P.commit(model)
    if err:
        return {"depth": depth, "error": err, "cost": cost}

    # generate filler turns once and reuse across arms — regenerating them would
    # add sampling noise to the one comparison this probe exists to make
    filler, hist = [], [{"role": "user", "content": P.COMMIT},
                        P.assistant_turn(msg, "NOBLOB")]
    for q in FILLER[:depth]:
        hist.append({"role": "user", "content": q})
        m, c, e = P.call(model, hist, tok=1500)
        cost += c
        if e:
            return {"depth": depth, "error": f"filler: {e}", "cost": cost}
        filler.append((q, m))
        hist.append({"role": "assistant",
                     "content": (m.get("content") or "").strip() or "OK"})

    rec = {"depth": depth, "secret": secret,
           "blob_types": [d.get("type") for d in (msg.get("reasoning_details") or [])],
           "filler_with_blobs": sum(bool(m.get("reasoning_details")) for _, m in filler)}
    for arm, wb in (("BLOB", True), ("NOBLOB", False)):
        h = build(msg, filler, wb) + [{"role": "user", "content": P.REVEAL}]
        out, c, e = P.call(model, h, tok=1500)
        cost += c
        ans = None
        if out:
            mm = P.DIGITS.search((out.get("content") or "").strip())
            ans = mm.group(1) if mm else None
        rec[arm] = {"answer": ans, "correct": ans == secret, "err": e}
    rec["cost"] = cost
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="openai/gpt-5.6-luna")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--depths", default="1,3,6")
    a = ap.parse_args()
    depths = [int(x) for x in a.depths.split(",")]
    log = os.path.join(HERE, "replay_depth_"
                       + re.sub(r"[^A-Za-z0-9]+", "_", a.model) + ".jsonl")
    print(f"{a.model}  depths={depths}  n={a.n}  log={os.path.basename(log)}\n", flush=True)

    total, table = 0.0, {}
    for d in depths:
        rows = []
        for i in range(a.n):
            r = trial(a.model, d)
            total += r.get("cost", 0.0)
            with open(log, "a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            rows.append(r)
            g = lambda k: (r.get(k) or {}).get("correct")
            print(f"  depth {d}  [{i+1}/{a.n}] BLOB={g('BLOB')} NOBLOB={g('NOBLOB')} "
                  f"blobs_in_filler={r.get('filler_with_blobs')} ${total:.4f}"
                  + (f"  ERR {r['error'][:50]}" if "error" in r else ""), flush=True)
        ok = [r for r in rows if "secret" in r]
        table[d] = (sum(bool(r["BLOB"]["correct"]) for r in ok),
                    sum(bool(r["NOBLOB"]["correct"]) for r in ok), len(ok))
        print()

    print(f"=== {a.model}")
    print(f"{'depth':>6}{'BLOB':>10}{'NOBLOB':>10}")
    for d in depths:
        b, nb, n = table[d]
        print(f"{d:>6}{f'{b}/{n}':>10}{f'{nb}/{n}':>10}")
    print(f"\nTOTAL SPEND ${total:.4f}")
    print("\nRead: BLOB holding up as depth grows => the harness change is worth a wave\n"
          "boundary. BLOB collapsing to NOBLOB by depth 3-6 => it buys ~one turn and is not.")


if __name__ == "__main__":
    main()
