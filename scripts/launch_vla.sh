#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  echo "Using active virtual environment: $VIRTUAL_ENV"
elif [[ -f "$ROOT_DIR/.venv/bin/activate" ]]; then
  source "$ROOT_DIR/.venv/bin/activate"
elif [[ -f "$ROOT_DIR/../pair_venv/bin/activate" ]]; then
  source "$ROOT_DIR/../pair_venv/bin/activate"
else
  echo "Error: No Python virtual environment found. Activate one or create .venv first."
  exit 1
fi

export PYTHONPATH="$ROOT_DIR"

if ! curl -s http://127.0.0.1:11434/api/tags >/dev/null; then
  echo "Error: Ollama is not running. Start it with: ollama serve"
  exit 1
fi

PIDS=()
cleanup() {
  trap - EXIT INT TERM
  echo -e "\nShutting down Lumen-VLA processes..."
  for pid in "${PIDS[@]}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
  sleep 1
  for pid in "${PIDS[@]}"; do
    kill -KILL "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
  echo "Shutdown complete."
}
trap cleanup EXIT INT TERM

python3 -m vla_core.kinematic_actuator & PIDS+=($!)
sleep 1
python3 -m vla_core.vlm_perception & PIDS+=($!)
python3 -m vla_core.multimodal_audio & PIDS+=($!)
python3 -m vla_core.vla_policy & PIDS+=($!)

echo "Lumen-VLA is live. Press Ctrl+C to stop."
wait