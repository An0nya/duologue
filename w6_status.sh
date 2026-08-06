#!/bin/bash
# Wave 6 progress at a glance.  bash w6_status.sh
# live = transmissions delivered · fail = failed turns · turn = latest turn reached
set -u
cd /Users/anya/Projects/duologue
printf "%-26s %6s %6s %6s  %s\n" ARM TURN LIVE FAIL STATUS
for st in state/duologue-or-w6-*.state.json; do
  [ -e "$st" ] || continue
  lbl=$(basename "$st" .state.json); lbl=${lbl#duologue-or-}
  turn=$(python3 -c "import json;print(json.load(open('$st'))['turn'])" 2>/dev/null || echo '?')
  lg=$(ls -t /tmp/duologue-or-${lbl}-*.read.log 2>/dev/null | head -1)
  live=0; fail=0
  [ -n "$lg" ] && { live=$(grep -c '^OUT: → ' "$lg"); fail=$(grep -c '^OUT: ✖' "$lg"); }
  alive=$(pgrep -f "run_or_arm.py .* $lbl " >/dev/null && echo RUNNING || echo stopped)
  printf "%-26s %6s %6s %6s  %s\n" "$lbl" "$turn" "$live" "$fail" "$alive"
done
echo
# ⚠️ macOS pgrep has no -c. `pgrep -fc` fails usage and the `|| echo 0` then reports ZERO
# running arms while twelve are alive — a monitor that lies in the reassuring direction.
echo "processes: $(pgrep -f 'run_or_arm.py' | wc -l | tr -d ' ')"
KEY=$(python3 -c "import duologue_or as D; print(D.API_KEY)" 2>/dev/null)
curl -s -H "Authorization: Bearer $KEY" https://openrouter.ai/api/v1/key \
  | python3 -c "import json,sys;d=json.load(sys.stdin)['data'];print(f\"spend today: \${d['usage_daily']:.4f}  (paid usage only; :free requests are quota-counted, not billed)\")" 2>/dev/null
