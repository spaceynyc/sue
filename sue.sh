#!/bin/bash
# Screen Understanding Engine v2 CLI wrapper

SUE_URL="http://localhost:7890"
SUE_DIR="$(cd "$(dirname "$0")" && pwd)"
SCREENSHOT="/tmp/sue_screenshot.png"

ensure_running() {
  if ! curl -s "$SUE_URL/health" > /dev/null 2>&1; then
    cd "$SUE_DIR" || exit 1
    if [ -d ".venv" ]; then
      source .venv/bin/activate
    elif [ -d "venv" ]; then
      source venv/bin/activate
    fi
    uvicorn main:app --port 7890 &>/dev/null &
    sleep 2
  fi
}

take_screenshot() {
  /usr/sbin/screencapture -x -D1 "$SCREENSHOT"
  echo "$SCREENSHOT"
}

case "${1:-analyze}" in
  start)
    ensure_running
    echo "Engine running at $SUE_URL"
    ;;
  stop)
    pkill -f "uvicorn main:app --port 7890" 2>/dev/null
    echo "Engine stopped"
    ;;
  health)
    ensure_running
    curl -s "$SUE_URL/health"
    ;;
  state)
    ensure_running
    curl -s "$SUE_URL/state"
    ;;
  analyze)
    ensure_running
    IMG="${2:-$(take_screenshot)}"
    FORCE="${3:-false}"
    curl -s -X POST "$SUE_URL/analyze" -H "Content-Type: application/json" \
      -d "{\"image_path\": \"$IMG\", \"force_full\": $FORCE}"
    ;;
  type)
    ensure_running
    TEXT="$2"
    python3 - <<'PY'
import subprocess, sys
text = sys.argv[1] if len(sys.argv) > 1 else ""
if text:
    subprocess.run(["osascript", "-e", f'tell application \"System Events\" to keystroke "{text}"'])
print('{"typed": true}')
PY
    ;;
  find)
    ensure_running
    LABEL="$2"
    IMG="${3:-$(take_screenshot)}"
    curl -s -X POST "$SUE_URL/analyze" -H "Content-Type: application/json" \
      -d "{\"image_path\": \"$IMG\"}" | python3 - "$LABEL" <<'PY'
import json, sys
label = (sys.argv[1] if len(sys.argv) > 1 else "").lower()
conf = {'l':'1','1':'l','0':'o','o':'0','i':'l','s':'5','5':'s'}
def ocr_match(q, t):
    q, t = q.lower(), t.lower()
    if q in t: return True
    for i, c in enumerate(t):
        if c in conf and q in (t[:i] + conf[c] + t[i+1:]):
            return True
    return False
data = json.load(sys.stdin)
regions = data.get('screen_map', {}).get('regions', [])
out = []
for r in regions:
    for e in r.get('elements', []):
        if e.get('label') and ocr_match(label, e['label']):
            out.append({'region_type': r.get('type'), **e})
print(json.dumps(sorted(out, key=lambda x: -x.get('confidence',0))[:10], indent=2))
PY
    ;;
  diff)
    ensure_running
    curl -s -X POST "$SUE_URL/diff" -H "Content-Type: application/json" \
      -d "{\"before_path\": \"$2\", \"after_path\": \"$3\"}"
    ;;
  verify)
    ensure_running
    curl -s -X POST "$SUE_URL/verify" -H "Content-Type: application/json" \
      -d "{\"action\": \"$2\", \"expected_outcome\": \"$3\", \"before_path\": \"$4\", \"after_path\": \"$5\"}"
    ;;
  remember)
    ensure_running
    IMG="${3:-$(take_screenshot)}"
    curl -s -X POST "$SUE_URL/remember" -H "Content-Type: application/json" \
      -d "{\"name\": \"$2\", \"image_path\": \"$IMG\"}"
    ;;
  recognize)
    ensure_running
    IMG="${2:-$(take_screenshot)}"
    curl -s -X POST "$SUE_URL/recognize" -H "Content-Type: application/json" \
      -d "{\"image_path\": \"$IMG\"}"
    ;;
  execute)
    ensure_running
    BODY="$2"
    if [ -z "$BODY" ]; then
      echo "Usage: sue.sh execute '{\"plan\":[{...}]}'"
      exit 1
    fi
    curl -s -X POST "$SUE_URL/execute" -H "Content-Type: application/json" -d "$BODY"
    ;;
  *)
    echo "Usage: sue.sh {start|stop|health|state|analyze|find|diff|verify|remember|recognize|type|execute}"
    exit 1
    ;;
esac
