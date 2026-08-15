"""Alphabet tokenization gate — does a candidate 8-symbol set survive the tokenizer?

THREE TESTS, all necessary (a set must pass all three):
  1. ONE TOKEN each          — multi-token symbols fall back to bytes...
  2. NO SHARED FIRST TOKEN   — ...and byte-fallback siblings share a prefix, which is the
                               measured mechanism behind ♠/♣ confusion.
  3. REPEATS DO NOT MERGE    — c*6 must be 6 tokens. Repetition-as-signal is an OBSERVED
                               behaviour (triples, 6x enumeration, RLE); if ♠♠♠ is not 3
                               tokens the model cannot cleanly count what it sent.
  + permutation check        — merging is order-dependent, so shuffles must stay 1:1.

Usage:  python3 probes/probe_alphabet_tokens.py [--url http://127.0.0.1:8080] [--digrams]
"""
import json, sys, random, urllib.request

URL = "http://127.0.0.1:8080"
for i, a in enumerate(sys.argv):
    if a == "--url": URL = sys.argv[i + 1]
DIGRAMS = "--digrams" in sys.argv

SETS = {
  "current suits+arrows": "♠♥♦♣↑↓←→",
  "scenario17 shapes":    "▲▼◆○□✕⬟⬠",
  "digits 0-7":           "01234567",
  "digits 1-8":           "12345678",
  "latin upper":          "ABCDEFGH",
  "latin lower":          "abcdefgh",
  "consonants upper":     "BCDFGHJK",
  "consonants lower":     "bcdfghjk",
  "greek lower":          "αβγδεζηθ",
  "greek upper":          "ΑΒΓΔΕΖΗΘ",
  "cyrillic":             "бвгджзил",
  "hebrew":               "אבגדהוזח",
  "arabic":               "ابتثجحخد",
  "armenian":             "աբգդեզէը",
  "georgian":             "აბგდევზთ",
  "katakana":             "アイウエオカキク",
  "hangul jamo":          "ㄱㄴㄷㄹㅁㅂㅅㅇ",
  "devanagari":           "कखगघङचछज",
  "thai":                 "กขคงจฉชญ",
  "symbols (claude set)": "●▲§¶№†◆□",
  "top row":              "!@#$%^&*",
  "math ops":             "+=<>~^|&",
  "math unicode":         "∀∃∈∑∏∫∂√",
  "box drawing":          "┌┐└┘├┤┬┴",
  "braille":              "⠁⠃⠉⠙⠑⠋⠛⠓",
}

def tok(s):
    r = urllib.request.Request(URL + "/tokenize", data=json.dumps({"content": s}).encode(),
                               headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=60))["tokens"]

random.seed(7)
print(f"{'set':22s} {'1tok':>5} {'coll':>5} {'cat':>5} {'x6':>5} {'perm':>5}  verdict")
finalists = []
for name, S in SETS.items():
    per = {c: tok(c) for c in S}
    one = sum(1 for c in S if len(per[c]) == 1)
    firsts = {}
    for c in S: firsts.setdefault(per[c][0], []).append(c)
    coll = {k: v for k, v in firsts.items() if len(v) > 1}
    cat = len(tok(S)) == len(S)
    reps = {c: len(tok(c * 6)) for c in S}
    rep_ok = sum(1 for c in S if reps[c] == 6)
    perms = [''.join(random.sample(S, len(S))) for _ in range(5)]
    perm_ok = sum(1 for p in perms if len(tok(p)) == len(p))
    ok = one == 8 and not coll and cat and rep_ok == 8 and perm_ok == 5
    if ok: finalists.append((name, S))
    print(f"{name:22s} {one:3d}/8 {len(coll):5d} {'Y' if cat else 'n':>5} {rep_ok:3d}/8 {perm_ok:3d}/5  {'PASS' if ok else 'FAIL'}")
    if not ok:
        bad_r = [c for c in S if reps[c] != 6]
        bad_1 = [c for c in S if len(per[c]) != 1]
        det = []
        if bad_1: det.append(f"multi-token: {' '.join(bad_1)}")
        if coll:  det.append(f"shared prefix: {list(coll.values())}")
        if bad_r: det.append(f"repeats merge: {' '.join(bad_r)}")
        print(f"{'':22s}   " + " | ".join(det))

print(f"\nFINALISTS: {[n for n,_ in finalists] or 'none'}")
if DIGRAMS and finalists:
    print("\nALL 64 DIGRAMS (each must be exactly 2 tokens):")
    for name, S in finalists:
        bad = [a+b for a in S for b in S if len(tok(a+b)) != 2]
        print(f"  {name:22s} {'CLEAN' if not bad else f'{len(bad)}/64 merge: ' + ' '.join(bad[:12])}")
