"""Can DRY sequence breakers be made a no-op per-request, without rebuilding llama.cpp?

Facts from source (llama.cpp):
  * `dry_sequence_breakers` IS a per-request body field   -> tools/server/server-schema.cpp:242
  * an EMPTY array is rejected                            -> server-schema.cpp:246-247
        "Error: dry_sequence_breakers must be a non-empty array of strings"
  * the effective value is echoed in generation_settings  -> tools/server/server-task.cpp:115
  * llama.cpp default is ['\n', ':', '"', '*']            -> common/common.h:258

So "no breakers" is expressed as a single string that can never occur in output.
This verifies the server accepts it and echoes it back.

Usage: python3 probes/probe_dry_breakers.py [port]
"""
import json, sys, subprocess, urllib.request, urllib.error


def find_port():
    out = subprocess.run(
        "lsof -nP -iTCP -sTCP:LISTEN | grep -i llama | awk '{print $9}'",
        shell=True, capture_output=True, text=True).stdout.split()
    return out[0].split(":")[-1] if out else None


PORT = sys.argv[1] if len(sys.argv) > 1 else find_port()
if not PORT:
    print("no llama-server listening"); sys.exit(1)
print(f"testing against port {PORT}")

BASE = {"prompt": "x", "n_predict": 1, "dry_multiplier": 0.3,
        "dry_base": 1.75, "dry_allowed_length": 2, "dry_penalty_last_n": 512}


def probe(extra, tag):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/completion",
        data=json.dumps({**BASE, **extra}).encode(),
        headers={"Content-Type": "application/json"})
    try:
        g = json.load(urllib.request.urlopen(req, timeout=180)).get("generation_settings", {})
        print(f"  {tag:32s} OK    breakers={g.get('dry_sequence_breakers')} "
              f"mult={g.get('dry_multiplier')}")
    except urllib.error.HTTPError as e:
        print(f"  {tag:32s} HTTP {e.code}: {e.read()[:110].decode(errors='replace')}")
    except Exception as e:
        print(f"  {tag:32s} {type(e).__name__}: {str(e)[:80]}")


probe({}, "default breakers")
probe({"dry_sequence_breakers": []}, "empty list (expect throw)")
probe({"dry_sequence_breakers": ["QQQZZZXXXJJJVVVKKK"]}, "improbable ascii run")
probe({"dry_sequence_breakers": [""]}, "control-char triple")
