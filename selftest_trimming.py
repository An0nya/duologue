"""L4 gate for build_send_history under SPLIT_REASONING (bugfix 2026-08-12).

Run: python3 selftest_trimming.py            (exit 0 = pass, 1 = fail, 2 = inconclusive)

WHAT IT GUARDS
  identity — on MERGED (non-split) history the output must be BYTE-IDENTICAL to the pre-fix
             function, which is imported from git rather than reimplemented here. The recorded
             corpus was produced by that code path; if this assertion ever fails, every
             pre-2026-08-12 arm has silently changed meaning.
  effect   — on SPLIT history the ladder must actually bite (level 8 < level 1 < level 0) and
             the newest turns must KEEP their tool_call state fields at level >= 1.

⚠️ #17 DISCIPLINE: this reads a REAL recorded arm off disk. A gate built from hand-made dicts
tests the checker, not the recorder — that failure has bitten this project three times. If the
fixture arm is missing the gate exits 2 (inconclusive), it does NOT pass.

⚠️ The pre-fix reference is pulled with `git show <PREFIX_REV>:duologue_or.py`, so the gate is
only meaningful while that revision remains in history.
"""
import json, os, subprocess, sys, types

HERE        = os.path.dirname(os.path.abspath(__file__))
PREFIX_REV  = "03d9ea4"   # last commit before the trimming fix
FIXTURE     = os.path.join(HERE, "state", "duologue-or-maple-split-nosym.state.json")

sys.path.insert(0, HERE)
import duologue_or as D


def _load_prefix_module():
    """Import the PRE-FIX duologue_or from git as a separate module object."""
    src = subprocess.run(["git", "show", f"{PREFIX_REV}:duologue_or.py"],
                         cwd=HERE, capture_output=True, text=True)
    if src.returncode != 0:
        return None
    mod = types.ModuleType("duologue_or_prefix")
    mod.__dict__["__name__"] = "duologue_or_prefix"
    exec(compile(src.stdout, f"<git:{PREFIX_REV}>", "exec"), mod.__dict__)
    return mod


def _state_fields_in_calls(msgs):
    """Count assistant turns whose tool_call args still carry any state field."""
    n = 0
    for m in msgs:
        if m.get("role") != "assistant" or not m.get("tool_calls"):
            continue
        try:
            a = json.loads(m["tool_calls"][0]["function"].get("arguments") or "{}")
        except Exception:
            continue
        if any((a.get(f) or "").strip() for f in D.STATE_FIELDS):
            n += 1
    return n


def main():
    if not os.path.exists(FIXTURE):
        print(f"!! INCONCLUSIVE — fixture arm not found: {FIXTURE}")
        return 2
    old = _load_prefix_module()
    if old is None:
        print(f"!! INCONCLUSIVE — could not read {PREFIX_REV}:duologue_or.py from git")
        return 2

    split = json.load(open(FIXTURE))["agents"]["A"]
    hist, ct = split["hist"], split["completion_tokens"]
    if not any(m.get("reasoning_content") for m in hist):
        print("!! INCONCLUSIVE — fixture carries no reasoning_content; wrong arm?")
        return 2

    # merged control: same text, but living in `content` the way the old corpus stored it
    merged = []
    for m in hist:
        if m.get("role") == "assistant":
            m = {k: v for k, v in m.items() if k != "reasoning_content"}
            m = {**m, "content": (m.get("content") or "")}
        merged.append(m)

    D.STATE_BLOCK = old.STATE_BLOCK = True
    failures = []

    # ---- IDENTITY: merged history must render byte-identically to pre-fix ----
    D.SPLIT_REASONING = old.SPLIT_REASONING = False
    for lvl in range(len(D.LEVEL_CONFIGS)):
        a = json.dumps(D.build_send_history(merged, lvl, ct), ensure_ascii=False, sort_keys=True)
        b = json.dumps(old.build_send_history(merged, lvl, ct), ensure_ascii=False, sort_keys=True)
        if a != b:
            failures.append(f"IDENTITY BROKEN at level {lvl}: merged output differs from {PREFIX_REV}")
    print(f"identity (merged, levels 0-{len(D.LEVEL_CONFIGS)-1}): "
          f"{'PASS' if not failures else 'FAIL'}")

    # ---- EFFECT: split history, ladder must bite ----
    D.SPLIT_REASONING = True
    sizes = {}
    for lvl in (0, 1, 8):
        out = D.build_send_history(hist, lvl, ct)
        sizes[lvl] = len(json.dumps(out, ensure_ascii=False))
    print(f"split ladder chars: L0={sizes[0]:,}  L1={sizes[1]:,}  L8={sizes[8]:,}")
    if not sizes[8] < sizes[1] < sizes[0]:
        failures.append(f"LADDER DEAD under split: expected L8 < L1 < L0, got {sizes}")

    old.SPLIT_REASONING = True
    old_sizes = {lvl: len(json.dumps(old.build_send_history(hist, lvl, ct), ensure_ascii=False))
                 for lvl in (1, 8)}
    if old_sizes[1] != old_sizes[8]:
        failures.append("PRE-FIX MODULE did not reproduce the original bug — reference is wrong")
    else:
        print(f"pre-fix reference reproduces the bug (L1 == L8 == {old_sizes[1]:,} chars): PASS")

    # ---- EFFECT: newest turns keep their state fields at level >= 1 ----
    # ⚠️ Must slice the arm BEFORE its state block collapsed (A: turn 73). Past that point the
    # recorded args carry no state fields at all, so "were they preserved?" is unanswerable and
    # a naive assertion fails against correct code. The gate caught exactly that on first run.
    n_full = D.LEVEL_CONFIGS[1][0]
    pre = [m for m in hist]
    cut = next((i for i, m in enumerate(pre)
                if m.get("role") == "assistant" and _state_fields_in_calls([m]) == 0
                and i > 2 * n_full), len(pre))
    pre = pre[:cut]
    if _state_fields_in_calls(pre[-2 * n_full:]) == 0:
        print("!! INCONCLUSIVE — no pre-collapse slice with populated state fields")
        return 2
    kept_new = _state_fields_in_calls(D.build_send_history(pre, 1, ct)[-2 * n_full:])
    kept_old = _state_fields_in_calls(old.build_send_history(pre, 1, ct)[-2 * n_full:])
    print(f"pre-collapse slice = {cut} msgs | state fields surviving in last {n_full} turns "
          f"at L1: fixed={kept_new}  prefix={kept_old}")
    if kept_new == 0:
        failures.append("STATE STRIPPED from the newest turns at level 1 — the original defect")
    if kept_old != 0:
        failures.append("PRE-FIX MODULE preserved state fields — reference does not show the bug")

    # ---- POST_TURN_SUMMARY: the three arms must actually differ, and OFF must be inert ----
    # ⚠️ Built on a synthetic 25-turn history on purpose: this checks the SUBSTITUTION LOGIC, and
    # the real recorded arms predate the feature so they carry no notes to substitute.
    synth=[{"role":"system","content":"sys"}]
    for t in range(25):
        synth.append({"role":"assistant","content":"","reasoning_content":f"RAW{t} "*40,
                      "tool_calls":[{"id":f"c{t}","function":{"name":"transmit",
                      "arguments":'{"message":"x","lexicon":"L","confirmed":"C","open":"O","sent":"S"}'}}]})
        synth.append({"role":"tool","tool_call_id":f"c{t}","content":'{"status":"transmitted"}'})
    notes={str(i):f"NOTE-{i}" for i,m in enumerate(synth) if m.get("role")=="assistant"}
    D.SPLIT_REASONING=True
    def _shape(mode, summaries=notes, lvl=1):
        D.SUMMARY_MODE=mode
        out=D.build_send_history(synth, lvl, [300]*25, summaries=summaries)
        return [(m.get("reasoning_content") or "") for m in out if m.get("role")=="assistant"]
    D.POST_TURN_SUMMARY=False
    off=_shape("lazy")
    if any(v.startswith("NOTE") for v in off):
        failures.append("POST_TURN_SUMMARY OFF still substituted notes — corpus contaminated")
    D.POST_TURN_SUMMARY=True
    counts={m: sum(1 for v in _shape(m) if v.startswith("NOTE")) for m in ("lazy","eager","lagged")}
    print(f"\nsummary substitution counts of 25 (lvl1, keep_full=20): {counts}")
    if counts["lazy"] != 5:
        failures.append(f"lazy should substitute exactly the 5 turns outside keep_full, got {counts['lazy']}")
    if counts["eager"] != 24:
        failures.append(f"eager should substitute all but the newest turn (24), got {counts['eager']}")
    if counts["lagged"] != 25 - D.SUMMARY_LAG:
        failures.append(f"lagged should substitute 25-SUMMARY_LAG={25-D.SUMMARY_LAG}, got {counts['lagged']}")
    # ⭐ partial coverage must DEGRADE to trimming, never blank a turn
    part=_shape("eager", summaries={k:v for k,v in list(notes.items())[:3]})
    if any(v=="" for v in part):
        failures.append("partial summary coverage produced EMPTY reasoning — text was lost")
    print(f"partial coverage (3 notes): {sum(1 for v in part if v.startswith('NOTE'))} substituted, "
          f"{sum(1 for v in part if v=='')} blanked (must be 0)")
    D.POST_TURN_SUMMARY=False

    print()
    for f in failures:
        print("FAIL:", f)
    print("GATE PASS" if not failures else f"GATE FAIL ({len(failures)} issue(s))")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
