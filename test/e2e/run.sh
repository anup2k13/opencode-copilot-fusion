#!/usr/bin/env bash
# End-to-end run: OpenCode v2 with this plugin against the mock Copilot API.
#   OPENCODE_BIN=/path/to/opencode test/e2e/run.sh "<model>" "<prompt>" [billing]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN="${OPENCODE_BIN:-opencode}"
MODEL="${1:-copilot-fusion/fusion#max}"
PROMPT="${2:-hello}"
BILLING="${3:-discount}"
PORT="${PORT:-4141}"
WORK="$(mktemp -d)"
LOG="$WORK/mock.log"

bun "$ROOT/test/e2e/mock-copilot.ts" "$PORT" "$LOG" >/dev/null &
MOCK=$!
trap 'kill $MOCK 2>/dev/null || true' EXIT
for _ in $(seq 50); do curl -s -o /dev/null "http://127.0.0.1:$PORT/models" && break; sleep 0.1; done

mkdir -p "$WORK/project" "$WORK/home"
cat > "$WORK/project/opencode.json" <<EOF
{
  "\$schema": "https://opencode.ai/config.json",
  "plugins": [
    {
      "package": "$ROOT",
      "options": {
        "baseURL": "http://127.0.0.1:$PORT",
        "token": "test-token",
        "plan": "pro_plus",
        "endpoint": "chat",
        "billing": "$BILLING",
        "anchors": ["gpt-6.2-sol#high", "claude-opus-5.5#high"]
      }
    }
  ]
}
EOF
cd "$WORK/project"
export COPILOT_FUSION_DEBUG="$WORK/events.log" HOME="$WORK/home" XDG_DATA_HOME="$WORK/data" XDG_CONFIG_HOME="$WORK/config" XDG_CACHE_HOME="$WORK/cache" XDG_STATE_HOME="$WORK/state" OPENCODE_DISABLE_AUTOUPDATE=1
timeout 180 "$BIN" run --standalone --thinking --auto -m "$MODEL" "$PROMPT" 2>&1 || echo "[opencode exited with $?]"
echo "----- mock copilot requests"
cat "$LOG"
echo "----- fusion events"
cat "$WORK/events.log" 2>/dev/null || true
