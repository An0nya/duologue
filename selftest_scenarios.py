#!/usr/bin/env python3
"""Stage-0 gate for the scenario/vocab additions (2026-08-04).

    python3 selftest_scenarios.py

Two gate classes, per playbook_executable_gates:
  IDENTITY — the things that must NOT have changed. Scenarios 16/17/18/19 are the
             existing corpus; if this file altered them by a byte, every prior arm
             stops being comparable and we would never notice from a log.
  EFFECT   — the new things must actually do what they claim. A scenario that
             registers but whose opener _last_incoming cannot parse looks perfect
             in the read log and silently disables MIRROR_BAN (that exact bug shipped
             once already with scenario 19).

Exit 0 = safe to launch. Exit 1 = do not launch.
"""
import sys, hashlib
import duologue_or as D

fails, checks = [], 0


def check(name, cond, detail=""):
    global checks
    checks += 1
    if not cond:
        fails.append(f"{name}: {detail}")
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{'' if cond else '  → ' + detail}")


# ── IDENTITY ───────────────────────────────────────────────────────────────
# Frozen 2026-08-04 from the versions every corpus arm ran against. If a hash
# moves, either the change was unintended, or it was intended and this constant
# needs updating IN THE SAME COMMIT with a note saying why.
# ⚠️ These were verified EQUAL TO GIT HEAD on 2026-08-04, not simply read out of the
# working tree — a hash frozen from an already-broken file gates nothing.
#   git show HEAD:duologue_or.py  →  load both  →  compare  (see session log)
FROZEN = {
    "16": "c116ee71d5278438", "17": "990527d5eed96926",
    "18": "875326a3eebe019f", "19": "d1ff9c997ea26dc9",
}
print("IDENTITY — existing corpus scenarios unchanged")
for k, s in (("16", D.SCENARIO_16), ("17", D.SCENARIO_17),
             ("18", D.SCENARIO_18), ("19", D.SCENARIO_19)):
    h = hashlib.sha256(s["system"].encode()).hexdigest()[:16]
    if FROZEN[k] == "TBD":
        print(f"  ..   scenario {k} hash = {h}   (unfrozen — paste into FROZEN)")
    else:
        check(f"scenario {k} system prompt", h == FROZEN[k], f"hash {h} != {FROZEN[k]}")

# ── EFFECT: registration ───────────────────────────────────────────────────
print("\nEFFECT — new scenarios reachable")
for k in ("20", "21"):
    try:
        D.ACTIVE_SCENARIO = k
        s = {"16": D.SCENARIO_16, "17": D.SCENARIO_17, "18": D.SCENARIO_18,
             "19": D.SCENARIO_19, "20": D.SCENARIO_20, "21": D.SCENARIO_21,
             "26": D.SCENARIO_26}[k]
        check(f"scenario {k} registered", True)
        check(f"scenario {k} has symbol_set", bool(s.get("symbol_set")))
        check(f"scenario {k} templates {{alphabet}}", "{alphabet}" in s["system"])
    except KeyError as e:
        check(f"scenario {k} registered", False, str(e))

# ── EFFECT: every opener is parseable by _last_incoming ────────────────────
# This is the one that failed silently last time. A scenario whose opener is not
# in the prefix list returns "[nothing]" — cosmetic in the read log, but MIRROR_BAN
# compares against it, so the ban never fires and the arm is quietly a control.
print("\nEFFECT — _last_incoming parses every scenario opener (the silent one)")
for k, s in (("18", D.SCENARIO_18), ("19", D.SCENARIO_19),
             ("20", D.SCENARIO_20), ("21", D.SCENARIO_21)):
    tmpl = s.get("seed_msg",
                 "Incoming transmission received: {sig}\n\nRespond via the transmit tool call.")
    probe = "♠♥♦♣"
    hist = [{"role": "system", "content": "x"},
            {"role": "user", "content": tmpl.format(sig=probe)}]
    got = D._last_incoming(hist)
    check(f"scenario {k} opener → signal", got == probe, f"got {got!r}, expected {probe!r}")

# ── EFFECT: digits vocab ───────────────────────────────────────────────────
print("\nEFFECT — digits vocab, symmetric and asymmetric")
check("digits registered", "digits" in D.VOCABS)
d = D.VOCABS.get("digits", [])
check("digits is 8 symbols", len(d) == 8, f"len={len(d)}")
check("digits are single chars", all(len(c) == 1 for c in d))
suits = D.VOCABS["suits"]
check("suits→digits translates seed",
      D.translate("♠♥♦♣↑↓←→", suits, d) == "12345678",
      D.translate("♠♥♦♣↑↓←→", suits, d))
check("digits→digits is identity (the symmetric hack)",
      D.translate("12345678", d, d) == "12345678")
check("translate passes whitespace through",
      D.translate("♠ ♥\n", suits, d) == "1 2\n", repr(D.translate("♠ ♥\n", suits, d)))

# ── EFFECT: validation is scoped per agent, not to the base alphabet ───────
# If validate_message were handed the scenario's base symbols instead of the agent's,
# a digits-vocab agent would have every legal message rejected. Verified by reading
# the call site (SYMS[current]); this pins it so a refactor cannot undo it quietly.
print("\nEFFECT — per-agent validation")
lex_digits = {s: "" for s in d}
ok, err = D.validate_message("1234", lex_digits, d)
check("digits message valid under digits lexicon", ok, err)
ok2, _ = D.validate_message("♠♥", lex_digits, d)
check("suits message REJECTED under digits lexicon", not ok2)

print(f"\n{'='*60}")
if fails:
    print(f"✖ {len(fails)} of {checks} checks FAILED — do not launch")
    for f in fails:
        print(f"   - {f}")
    sys.exit(1)
print(f"✔ all {checks} checks passed")
