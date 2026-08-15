"""Find symbols that are 1-token AND survive x6 repetition on EVERY given llama-server.
Usage: python3 probes/probe_alphabet_intersect.py 8080 8081 8082 8083 8084"""
import json, sys, os, urllib.request
# ⭐ Results PERSIST to probes/alphabet_tokenizer_map.json so the intersection accumulates across
# model swaps — servers come and go, and re-deriving a family costs a reload.
STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alphabet_tokenizer_map.json")
PORTS = sys.argv[1:] or ["8080"]
POOL = ("§¶¤¬±÷©®¢£¥°†№‰µ¡¿«»¦ªº¹²³×ØÆÞß"
        "ΓΔΘΛΞΠΣΩΦΨ"
        "←→↑↓★☆■□●○◆◇▲▼✓✗♪♫∞√∑"
        "0123456789"
        "@#$%&*+=<>~^|")
def mk(p):
    def tok(s):
        r=urllib.request.Request(f"http://127.0.0.1:{p}/tokenize",
            data=json.dumps({"content":s}).encode(),headers={"Content-Type":"application/json"})
        return json.load(urllib.request.urlopen(r,timeout=90))["tokens"]
    return tok
def name(p):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{p}/props",timeout=30) as r:
            return (json.load(r).get("model_path") or "?").split("/")[-1][:34]
    except Exception: return p
try: DB=json.load(open(STORE))
except Exception: DB={}
survivors=set(POOL); first={}
for p in PORTS:
    tok=mk(p); ok=set(); f={}
    for c in POOL:
        try:
            t=tok(c)
            if len(t)==1 and len(tok(c*6))==6:
                ok.add(c); f.setdefault(t[0],[]).append(c)
        except Exception: pass
    print(f"{name(p):36s} {len(ok):3d}/{len(POOL)} symbols clean")
    survivors &= ok
    first[p]=f
    DB[name(p)] = {"clean": ''.join(sorted(ok, key=POOL.index)),
                   "collisions": [v for v in f.values() if len(v) > 1]}
json.dump(DB, open(STORE,"w"), ensure_ascii=False, indent=1)
print(f"\n[stored {len(DB)} families in {os.path.basename(STORE)}]")
allfam = set(POOL)
for fam, rec in DB.items(): allfam &= set(rec["clean"])
print(f"ACCUMULATED intersection across ALL {len(DB)} recorded families: {len(allfam)}")
print("  " + ' '.join(sorted(allfam, key=POOL.index)))
print(f"\nINTERSECTION across {len(PORTS)} tokenizers this run: {len(survivors)} symbols")
print("  " + ' '.join(sorted(survivors, key=POOL.index)))
# no symbol in the intersection may share a first token with another, on any port
bad=set()
for p in PORTS:
    for tid,cs in first[p].items():
        inter=[c for c in cs if c in survivors]
        if len(inter)>1: bad.update(inter); print(f"  ⚠ collision on {name(p)}: {inter}")
final=sorted(survivors-bad, key=POOL.index)
print(f"\nCOLLISION-FREE EVERYWHERE: {len(final)} symbols")
print("  " + ' '.join(final))
