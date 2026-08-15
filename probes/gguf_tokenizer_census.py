"""Census of DISTINCT tokenizers across the GGUFs on disk.

Fingerprints each GGUF's embedded vocab (streamed from the header — never reads the tensor data)
rather than trusting `general.architecture`: Bonsai proved byte-identical to Qwen, and
Ministral-3-14B to Nemotron3-Nano, so arch labels do NOT determine vocab.

One file per model directory (quants of a model share a tokenizer). Directory names seen on more
than one drive are read from the FASTEST drive available; WD is only touched for models unique to it.

Usage: python3 probes/gguf_tokenizer_census.py [--test] [--include-wd]
"""
import json, struct, hashlib, os, sys, collections, glob

ROOTS = ["/Volumes/NVME External", "/Volumes/Archive", "/Volumes/WD-elements"]
def rd(f,n):
    b=f.read(n)
    if len(b)!=n: raise EOFError
    return b
def u32(f): return struct.unpack("<I", rd(f,4))[0]
def u64(f): return struct.unpack("<Q", rd(f,8))[0]
def gstr(f): return rd(f, u64(f))
SC={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def skip(f,t):
    if t==8: gstr(f)
    elif t==9:
        et=u32(f); n=u64(f)
        if et==8:
            for _ in range(n): gstr(f)
        else: f.seek(SC[et]*n,1)
    else: f.seek(SC[t],1)

def fingerprint(path):
    with open(path,"rb") as f:
        if rd(f,4)!=b"GGUF": return None
        u32(f); u64(f); nkv=u64(f)
        arch=tm=None; vn=None; h=None
        for _ in range(nkv):
            k=gstr(f).decode("utf-8","replace"); t=u32(f)
            if   k=="general.architecture" and t==8: arch=gstr(f).decode("utf-8","replace")
            elif k=="tokenizer.ggml.model" and t==8: tm=gstr(f).decode("utf-8","replace")
            elif k=="tokenizer.ggml.tokens" and t==9:
                u32(f); vn=u64(f); md=hashlib.md5()
                for _ in range(vn): md.update(gstr(f))
                h=md.hexdigest()[:16]
            else: skip(f,t)
            if arch and tm and h: break
        return {"arch":arch,"tok":tm,"vocab":vn,"hash":h}

# one representative file per model dir, fastest drive wins
best={}
for prio,root in enumerate(ROOTS):
    if not os.path.isdir(root): continue
    if "WD-elements" in root and "--include-wd" not in sys.argv and "--test" not in sys.argv:
        pass  # still index, filtered below
    for p in glob.iglob(os.path.join(root,"**","*.gguf"), recursive=True):
        if "mmproj" in os.path.basename(p).lower(): continue   # projector files: arch=clip, no tokenizer
        d=os.path.dirname(p); name=os.path.basename(d)
        if name not in best or prio < best[name][0]:
            best[name]=(prio,[])
        if name in best and best[name][0]==prio:
            best[name][1].append(p)
if "--test" in sys.argv:
    for name,(prio,ps) in list(best.items())[:3]:
        print(name, "->", fingerprint(ps[0]))
    sys.exit()
wd_only=[n for n,v in best.items() if v[0]==2]
print(f"{len(best)} unique model dirs  ({len(wd_only)} only on WD)", flush=True)
rows=[]
for i,(name,(prio,ps)) in enumerate(sorted(best.items())):
    if prio==2 and "--include-wd" not in sys.argv: continue
    fp=None
    for cand in ps[:3]:                      # fall through if a file yields no tokenizer
        try:
            fp=fingerprint(cand)
            if fp and fp["hash"]: break
        except Exception: fp=None
    if fp and fp.get("hash"): rows.append((name,fp))
    else: print(f"  ! {name[:50]}: no tokenizer found", flush=True)
    if i%40==0: print(f"  …{i}/{len(best)}", flush=True)
g=collections.defaultdict(list)
for name,fp in rows: g[fp["hash"]].append((name,fp))
print(f"\nscanned {len(rows)} models -> DISTINCT TOKENIZERS: {len(g)}\n")
for h,mem in sorted(g.items(), key=lambda kv:-len(kv[1])):
    a=mem[0][1]
    print(f"[{h}] {str(a['tok']):8s} vocab={a['vocab']:>7} arch={str(a['arch'])[:14]:14s} {len(mem):3d} model(s)")
    for n,_ in mem[:4]: print(f"       {n[:66]}")
    if len(mem)>4: print(f"       … +{len(mem)-4} more")
json.dump({h:[n for n,_ in v] for h,v in g.items()},
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"tokenizer_census.json"),"w"),indent=1)
