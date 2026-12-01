# Lumen-VLA: Live Character Robot Agent

A closed-loop **Vision-Language-Action (VLA)** character system built around the 5-DOF articulated lamp robot (`dummy_lamp_5dof.urdf`). Engineered to run locally on a CPU-only **Ubuntu 24.04 LTS** laptop (4 cores, 8 GB RAM) with no discrete GPU or cloud API keys required.

## Core Capabilities
* **Gaze-Driven Engagement:** Real-time face and head-pose tracking (`OpenCV` + `MediaPipe`) detects user attention and triggers smooth engagement/disengagement transitions.
* **Multimodal Character Expression:** Synchronizes 5-DOF articulated motion, dynamic lamp light state, local neural speech (`Piper TTS`), sound effects, and ducked ambient music (`pygame.mixer`).
* **VLM Scene Memory:** Captures on-demand visual observations via a local Vision-Language Model (`Ollama` / `moondream`) and persists structured object facts for later spoken recall.
* **Closed-Loop Goal-Directed Action (VLA):** Translates spoken scene goals into semantic lamp actions, executes velocity-clamped trajectories in `PyBullet`, and re-observes the scene via the VLM before confirming completion.

## Architecture Overview
The system is decoupled into independent processes communicating over **ZeroMQ** using strict `Pydantic` schemas (`vla_core/action_protocol.py`):
1. `vlm_perception.py` — 30 FPS gaze engagement + on-demand VLM visual grounding.
2. `multimodal_audio.py` — `Silero VAD` + `faster-whisper` STT + `Piper TTS` + multi-channel audio mixer.
3. `vla_policy.py` — Finite State Machine (`IDLE` → `ENGAGING` → `LISTENING` → `THINKING` → `ACTING` → `SPEAKING`), Scene Memory, and closed-loop VLA planner.
4. `kinematic_actuator.py` — 50 Hz `PyBullet` simulation enforcing URDF soft joint limits and velocity caps.

See [`docs/TECHNICAL_NOTE.md`](docs/TECHNICAL_NOTE.md) for the full architecture diagram, protocol boundaries, physical reasoning tradeoffs, and CPU/RAM/latency measurements.

## Setup (Ubuntu 24.04 LTS)

### 1. System Dependencies
```bash
sudo apt update && sudo apt install -y \
    python3-venv python3-pip portaudio19-dev ffmpeg libgl1
```

### 2. Local VLM & LLM Runtime (Ollama)
```bash
curl -fsSL [https://ollama.com/install.sh](https://ollama.com/install.sh) | sh
ollama pull moondream
ollama pull qwen2.5:1.5b
```

### 3. Python Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Running the System
```bash
chmod +x scripts/launch_vla.sh
./scripts/launch_vla.sh
```

## AI-Assisted Development
This project was developed with AI-assisted coding and architectural review. All system architecture, protocol design, physical constraints, benchmarks, and final code integration were reviewed and verified by the author.