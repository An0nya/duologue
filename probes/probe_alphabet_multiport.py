"""Run the alphabet tokenization gate across several llama-servers at once.

Usage: python3 probes/probe_alphabet_multiport.py 8080 8081 8082 8083 8084
Tests each candidate set for: 1 token/symbol, no shared first token, concat 1:1,
c*6 == 6, and permutation stability. Digrams only for sets that otherwise pass.
"""
import json, sys, random, urllib.request

PORTS = sys.argv[1:] or ["8080"]
SETS = {
  "current  ♠♥♦♣↑↓←→": "♠♥♦♣↑↓←→",
  "greek    ΓΔΘΛΞΠΣΩ": "ΓΔΘΛΞΠΣΩ",
  "latin1   §¶¤©®¢£¥": "§¶¤©®¢£¥",
  "lat1+ops §¶¤¬±÷©®": "§¶¤¬±÷©®",
  "digits   01234567": "01234567",
}

def mk(port):
    def tok(s):
        r = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize",
            data=json.dumps({"content": s}).encode(), headers={"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(r, timeout=90))["tokens"]
    return tok

def model(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=30) as r:
            return (json.load(r).get("model_path") or "?").split("/")[-1]
    except Exception as e:
        return f"<{type(e).__name__}>"

for port in PORTS:
    tok = mk(port)
    print(f"\n{'='*74}\nPORT {port}  —  {model(port)}")
    try: tok("x")
    except Exception as e:
        print(f"  unreachable: {e}"); continue
    # is the current alphabet's ♠/♣ collision present here?
    try:
        ts, tc = tok('♠'), tok('♣')
        col = ts[0] == tc[0] and (len(ts) > 1 or len(tc) > 1)
        print(f"  ♠={ts} ♣={tc}  -> shared-prefix collision: {'YES' if col else 'no'}")
    except Exception as e:
        print("  symbol probe failed:", e)
    random.seed(13)
    for name, S in SETS.items():
        try:
            per = {c: tok(c) for c in S}
            f = {}
            for c in S: f.setdefault(per[c][0], []).append(c)
            coll = {k: v for k, v in f.items() if len(v) > 1}
            bad1 = [c for c in S if len(per[c]) != 1]
            badr = [c for c in S if len(tok(c*6)) != 6]
            cat  = len(tok(S)) == 8
            perm = all(len(tok(''.join(random.sample(S, 8)))) == 8 for _ in range(3))
            ok = not bad1 and not coll and cat and not badr and perm
            dig = len([1 for a in S for b in S if len(tok(a+b)) != 2]) if ok else None
            ok = ok and dig == 0
            det = []
            if bad1: det.append(f"multi-tok: {' '.join(bad1)}")
            if coll: det.append(f"prefix-collision: {list(coll.values())}")
            if not cat: det.append(f"concat={len(tok(S))}/8")
            if badr: det.append(f"repeats merge: {' '.join(badr)}")
            if not perm: det.append("perms merge")
            if dig: det.append(f"{dig}/64 digrams merge")
            print(f"  {name:20s} {'PASS' if ok else 'FAIL'}" + (f"   {' | '.join(det)}" if det else ""))
        except Exception as e:
            print(f"  {name:20s} ERROR {type(e).__name__}")
