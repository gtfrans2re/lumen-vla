#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/.venv/bin/activate"
export PYTHONPATH="$ROOT_DIR"

if ! curl -s http://127.0.0.1:11434/api/tags >/dev/null; then
  echo "Error: Ollama is not running. Start it with: ollama serve"
  exit 1
fi

PIDS=()
cleanup() {
  echo -e "\nShutting down Lumen-VLA processes..."
  for pid in "${PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

python3 -m vla_core.kinematic_actuator & PIDS+=($!)
sleep 1
python3 -m vla_core.vlm_perception & PIDS+=($!)
python3 -m vla_core.multimodal_audio & PIDS+=($!)
python3 -m vla_core.vla_policy & PIDS+=($!)

echo "Lumen-VLA is live. Press Ctrl+C to stop."
wait