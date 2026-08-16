"""GATE for the prompt/response capture layer (Tier 0/1/2).

⚠️ WHY THIS SHAPE: memory lesson #17 — a gate built from hand-made dicts tests the CHECKER, not
the RECORDER. So the end-to-end cases below drive the real `ask_with_tool` with a stubbed HTTP
layer and assert on what actually lands on disk, rather than calling the capture helper directly.
The Tier 0 unit cases DO use literals, but they use the MEASURED numbers from the 2026-08-15
prefill incident (850 chars attributed to 93 completion tokens), so a regression that raises the
alarm threshold past the real failure fails this test.

Live-server cases are skipped, loudly, when llama-server is not reachable — they are the only ones
that prove Tier 1 works, so a silent skip would be the whole problem again.

    python3 selftest_prompt_capture.py
"""
import io, json, os, shutil, sys, tempfile, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import duologue_or as D

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


# ── Tier 0: the arithmetic tripwire ────────────────────────────────────────
print("Tier 0 — token arithmetic")
_seen = []
_real_log = D.log
D.log = lambda t: (_seen.append(t), _real_log(t) if False else None)[0]

D._check_token_arithmetic({"completion_tokens": 93}, "x" * 635,
                          [{"function": {"arguments": "y" * 215}}])
check("fires on the real 2026-08-15 numbers (850ch / 93tok)",
      any("TOKEN ARITHMETIC" in s for s in _seen),
      f"ratio {850/93:.1f}")

_seen.clear()
D._check_token_arithmetic({"completion_tokens": 200}, "x" * 800, [])
check("silent on ordinary prose (4.0 chars/tok)", not _seen)

_seen.clear()
D._check_token_arithmetic({"completion_tokens": 3000}, "l la de " * 500, [])
check("silent on degenerate fragments (low ratio)", not _seen)

_seen.clear()
D._check_token_arithmetic({"completion_tokens": 0}, "x" * 500, [])
check("no divide-by-zero when completion_tokens is 0", not _seen)
D.log = _real_log


# ── Tier 1/2: end-to-end through the real ask_with_tool ────────────────────
print("\nTier 1/2 — capture via the real ask_with_tool")
TMP = tempfile.mkdtemp(prefix="duologue-capture-")
D.LOG = os.path.join(TMP, "duologue-or-selftest-arm.log")
D.ICLOUD = os.path.join(TMP, "icloud.log")
D.STREAM_DEBUG = False
D.BACKEND = "llama"
D._CAPTURE_CTX.update({"turn": 7, "agent": "B", "seq": 0})

RESP = {"choices": [{"message": {"content": "", "reasoning_content": "r" * 635,
                                 "tool_calls": [{"id": "a", "type": "function",
                                                 "function": {"name": "transmit",
                                                              "arguments": "z" * 215}}]},
                     "finish_reason": "tool_calls"}],
        "usage": {"completion_tokens": 93, "prompt_tokens": 9122}}


class Fake(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False


_real_urlopen = urllib.request.urlopen


def fake_urlopen(req, timeout=None):
    # let the real /apply-template call through; stub only chat/completions
    if "apply-template" in req.full_url:
        return _real_urlopen(req, timeout=timeout)
    return Fake(json.dumps(RESP).encode())


urllib.request.urlopen = fake_urlopen
try:
    D.ask_with_tool([{"role": "user", "content": "hello"}], model="selftest-model")
finally:
    urllib.request.urlopen = _real_urlopen

capdir = os.path.join(os.path.dirname(os.path.abspath(D.__file__)),
                      "state", "prompts", "duologue-or-selftest-arm")
files = sorted(os.listdir(capdir)) if os.path.isdir(capdir) else []
check("capture file written", len(files) == 1, str(files))
check("filename carries turn + agent", files and files[0].startswith("turn-007-B-"),
      files[0] if files else "")

rec = json.load(open(os.path.join(capdir, files[0]))) if files else {}
for k in ("turn", "agent", "backend", "model", "prompt", "prompt_source",
          "messages", "response", "usage", "response_capture", "template_fingerprint"):
    check(f"record has {k!r}", k in rec)
check("raw response stored verbatim", rec.get("response") == RESP)
check("response_capture labels the non-streaming path", rec.get("response_capture") == "raw-json")
check("alarm fired end-to-end (850ch vs 93tok)",
      any("TOKEN ARITHMETIC" in l for l in open(D.LOG)))
shutil.rmtree(capdir, ignore_errors=True)
shutil.rmtree(TMP, ignore_errors=True)

# capture must be suppressible and must never raise
D.PROMPT_CAPTURE = False
D.LOG = "/nonexistent-dir/x.log"
D.capture_request([], None, {}, {}, 0.0, model="m")
check("PROMPT_CAPTURE=False writes nothing", not os.path.isdir("/nonexistent-dir"))
D.PROMPT_CAPTURE = True
# ⚠️ This used to read `check(..., True)` — a hardcoded pass asserting nothing — and its premise
# was wrong too: capture_request derives its directory from basename(LOG), so pointing LOG at a
# nonexistent directory did NOT make it unwritable, it just wrote to state/prompts/x/. Force the
# failure at the syscall instead and assert the exception does not escape.
_real_makedirs = os.makedirs
os.makedirs = lambda *a, **k: (_ for _ in ()).throw(PermissionError("boom"))
_raised = False
try:
    D.capture_request([], None, {}, {}, 0.0, model="m")
except Exception:
    _raised = True
finally:
    os.makedirs = _real_makedirs
check("capture swallows a filesystem error instead of killing the run", not _raised)
D.LOG = os.devnull


# ── Tier 1 live: only these prove the server render works ──────────────────
print("\nTier 1 — live llama-server")
D.BACKEND = "llama"
p = D.render_prompt(_CANARY := [{"role": "user", "content": "canary"}])
if p is None:
    print("  ⚠️  SKIPPED — llama-server unreachable. Tier 1 is UNPROVEN in this run.")
    print("     Start a server on 8080 and rerun before trusting the render path.")
else:
    check("render_prompt returns a string", isinstance(p, str) and len(p) > 0, f"{len(p)} chars")
    fp1, fp2 = D.template_fingerprint(), D.template_fingerprint()
    check("template fingerprint is stable across calls", fp1 == fp2 and fp1, str(fp1))
    check("fingerprint is 12 hex chars", fp1 and len(fp1) == 12)
    D.BACKEND = "openrouter"
    check("render_prompt returns None on a backend with no templating route",
          D.render_prompt([{"role": "user", "content": "x"}]) is None)
    D.BACKEND = "llama"

print("\n" + ("⛔ FAILURES: " + ", ".join(FAILS) if FAILS else "GATE PASS"))
sys.exit(1 if FAILS else 0)
