#!/usr/bin/env bash
# gpu_state is set by the gpu-governor service (phase 4, §11). This script shows it or pins a manual override:
#   host/gpu-state.sh                      show state, override and the governor's last sample
#   host/gpu-state.sh FREE|BUSY|GAMING     pin (the governor publishes it within poll_s; GAMING unloads Ollama VRAM)
#   host/gpu-state.sh auto                 clear the override (back to measured state)
#   host/gpu-state.sh history [N]          last N VRAM snapshots (default 30; one per minute + each transition)
set -euo pipefail
cd "$(dirname "$0")/.."
pw=$(grep '^REDIS_PASSWORD=' .env | cut -d= -f2-)
rc() { docker compose exec -T agent-redis redis-cli --no-auth-warning -a "$pw" "$@"; }
case "${1:-}" in
  history)
    rc LRANGE gpu_governor:vram 0 $(( ${2:-30} - 1 )) | tac | python3 -c '
import json, sys, time
print("time            state   used  free ollama other util enc steam models")
for line in sys.stdin:
    d = json.loads(line)
    nums = " ".join("%5.1f" % d[k] for k in ("used_gb", "free_gb", "ollama_gb", "other_gb"))
    models = " ".join("%s=%s" % kv for kv in d["models"].items())
    print(time.strftime("%m-%d %H:%M:%S", time.localtime(d["at"])), "%-6s" % d["state"], nums,
          "%4d %3d" % (d["util"], d["enc"]), "Y" if d["steam"] else "-", "   ", models)' ;;
  FREE|BUSY|GAMING)
    rc SET gpu_state_override "$1" >/dev/null
    echo "override=$1 (run '$0 auto' to clear)" ;;
  auto)
    rc DEL gpu_state_override >/dev/null
    echo "override cleared" ;;
  "")
    echo "gpu_state=$(rc GET gpu_state) override=$(rc GET gpu_state_override)"
    echo "heartbeat=$(rc GET gpu_governor:heartbeat)" ;;
  *) echo "usage: $0 [FREE|BUSY|GAMING|auto|history [N]]" >&2; exit 2 ;;
esac
