#!/usr/bin/env python3
"""Behavioural measures for one or more duologue arms, from the .read.log twin.

    python3 analyze_arm.py /tmp/duologue-or-*.read.log

⚠️ DELIBERATELY NO KEYWORD COUNTING. On 2026-08-03 keyword regexes over reasoning traces
produced three separate results that evaporated under normalisation — longer reasoning gets
proportionally more matches for free, so any raw count is really a length measurement wearing
a hat. Everything here is computed from what was actually SENT and RECEIVED on the channel,
which is length-independent by construction.

Measures, and what each is aimed at:
  mirror_rate     fraction of turns where the agent sent exactly what it just received.
                  The echo equilibrium (§28's trivial fixed point).
  repeat_rate     fraction of turns whose payload the SAME agent had already sent before.
                  Aimed at §27 — re-deriving a probe as novel when the literal string was
                  sitting in context. Distinguishes exploration from treading water.
  novel_at_N      how many DISTINCT payloads exist in the first N turns. Exploration breadth.
  cycle_period    shortest p where the last 6 payloads repeat with period p (0 = none).
                  Catches the degenerate 2-cycle the mirror ban does NOT catch: two agents
                  alternating fixed responses without ever echoing each other.
  mean_len        mean symbols per transmission.
  silence_rate    fraction of turns that received [silence].
"""
import re, sys, glob, collections

TURN_RE = re.compile(r"^Turn (\d+) \| Agent ([AB])")
IN_RE   = re.compile(r"^IN:  (.*)$")
OUT_RE  = re.compile(r"^OUT: (.*)$")


def parse(path):
    """(turn, agent, incoming, sent-or-None). None = the turn produced no transmission."""
    turns, cur = [], None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if m := TURN_RE.match(line):
            cur = {"turn": int(m.group(1)), "agent": m.group(2), "in": None, "out": None}
            turns.append(cur)
        elif cur is not None and (m := IN_RE.match(line)):
            cur["in"] = m.group(1).strip()
        elif cur is not None and (m := OUT_RE.match(line)):
            # ⚠️ DO NOT .strip() the payload. Whitespace is a LEGAL channel character
            # (validate_message permits ' ' and '\n'), and agents do send pure-whitespace
            # transmissions. Stripping turned them into "" — which silently vanished from
            # every measure AND got miscounted as a dead turn. That is how the timing arm
            # reported 126 live of 150 with zero failures.
            body = m.group(1).rstrip("\n")
            if body.startswith("✖"):
                cur["out"] = None              # failed turn, nothing crossed the wire
            elif body.startswith("→ "):
                cur["out"] = body[2:]          # plain success: "→ <payload>", whitespace preserved
            elif " → " in body:
                cur["out"] = body.rsplit(" → ", 1)[1]           # recovered: "⟳ … → <payload>"
            else:
                cur["out"] = None
    return turns


def cycle_period(seq, window=6, max_p=3):
    """Shortest period p<=max_p such that the last `window` items repeat with that period."""
    tail = seq[-window:]
    if len(tail) < window:
        return 0
    for p in range(1, max_p + 1):
        if all(tail[i] == tail[i - p] for i in range(p, len(tail))):
            return p
    return 0


def analyse(path):
    turns = parse(path)
    if not turns:
        return None
    live = [t for t in turns if t["out"] is not None and t["out"] != ""]
    mirrors = sum(1 for t in live if t["in"] == t["out"])
    silence = sum(1 for t in turns if t["in"] == "[silence]")

    seen, repeats = collections.defaultdict(set), 0
    for t in live:
        if t["out"] in seen[t["agent"]]:
            repeats += 1
        seen[t["agent"]].add(t["out"])

    payloads = [t["out"] for t in live]
    first50 = payloads[:50]

    return {
        "arm":          re.sub(r"duologue-or-|-\d{8}-\d{6}\.read\.log", "", path.split("/")[-1]),
        "turns":        len(turns),
        "live":         len(live),
        "mirror_rate":  mirrors / len(live) if live else 0,
        "repeat_rate":  repeats / len(live) if live else 0,
        "novel_at_50":  len(set(first50)),
        "distinct":     len(set(payloads)),
        "cycle_period": cycle_period(payloads),
        "mean_len":     sum(len(p) for p in payloads) / len(payloads) if payloads else 0,
        "silence_rate": silence / len(turns) if turns else 0,
    }


if __name__ == "__main__":
    paths = [p for a in sys.argv[1:] for p in sorted(glob.glob(a))]
    rows = [r for r in (analyse(p) for p in paths) if r]
    if not rows:
        sys.exit("no parseable read logs")

    hdr = ["arm", "turns", "live", "mirror_rate", "repeat_rate", "novel_at_50",
           "distinct", "cycle_period", "mean_len", "silence_rate"]
    w = {h: max(len(h), max(len(f"{r[h]:.2f}" if isinstance(r[h], float) else str(r[h]))
                            for r in rows)) for h in hdr}
    print("  ".join(h.ljust(w[h]) for h in hdr))
    print("  ".join("-" * w[h] for h in hdr))
    for r in rows:
        print("  ".join((f"{r[h]:.2f}" if isinstance(r[h], float) else str(r[h])).ljust(w[h])
                        for h in hdr))
