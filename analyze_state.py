#!/usr/bin/env python3
"""Did the state block change what agents CARRY FORWARD?

    python3 analyze_state.py /tmp/duologue-or-stateblock-*.read.log

The whole point of the state block was to make the corpus's signature failure — noticing a
confirmed result and then abandoning it (§22 three times with zero exceptions, §23, §26, §31,
§33) — mechanically visible. Before, finding it meant reading 4MB of log. Here it is a claim
that disappears between turn N and N+1.

⚠️ NO keyword counting. A "claim" is a maximal run of alphabet symbols appearing in the field —
i.e. a concrete thing the agent said about a specific signal. That is length-independent: a
longer state does not manufacture claims, it has to actually name sequences.

⚠️ Truncated fields are excluded from drop-counting. A field cut at STATE_FIELD_CHARS loses
claims because WE cut it, not because the agent chose to. Counting those would measure the
harness, which is the trap this whole file exists to avoid.
"""
import re, sys, glob, collections

SYMS = "♠♥♦♣↑↓←→"
CLAIM = re.compile(f"[{SYMS}]{{1,}}")
TURN  = re.compile(r"^Turn (\d+) \| Agent ([AB])")
FIELD = re.compile(r"^  (lexicon|confirmed|open|sent): (.*)$")


def parse_states(path):
    out, cur = [], None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if m := TURN.match(line):
            cur = {"turn": int(m.group(1)), "agent": m.group(2), "fields": {}}
            out.append(cur)
        elif cur is not None and (m := FIELD.match(line)):
            cur["fields"][m.group(1)] = m.group(2)
    return [s for s in out if s["fields"]]


def run(path):
    states = parse_states(path)
    if not states:
        return print(f"{path}: no state blocks found")
    print(f"{path.split('/')[-1]}  —  {len(states)} turns with state\n")

    for field in ("confirmed", "open", "sent"):
        per_agent = collections.defaultdict(list)
        for s in states:
            if field in s["fields"]:
                per_agent[s["agent"]].append((s["turn"], s["fields"][field]))

        drops = kept = trunc = 0
        dropped_examples = []
        for agent, seq in per_agent.items():
            for (t0, a), (t1, b) in zip(seq, seq[1:]):
                if "[TRUNCATED]" in a or "[TRUNCATED]" in b:
                    trunc += 1
                    continue
                ca, cb = set(CLAIM.findall(a)), set(CLAIM.findall(b))
                lost = ca - cb
                if lost:
                    drops += 1
                    if len(dropped_examples) < 3:
                        dropped_examples.append((agent, t0, t1, sorted(lost)[:4]))
                else:
                    kept += 1
        total = drops + kept
        rate = drops / total if total else 0
        print(f"  {field:<10} transitions={total:<4} lost-a-claim={drops:<4} "
              f"({rate:.0%})   truncation-skipped={trunc}")
        for agent, t0, t1, lost in dropped_examples:
            print(f"      e.g. agent {agent} T{t0}→T{t1} dropped {' '.join(lost)}")
    print()


if __name__ == "__main__":
    for a in sys.argv[1:]:
        for p in sorted(glob.glob(a)):
            run(p)
