# Lumen-VLA: Live Character Robot Agent

A closed-loop **Vision-Language-Action (VLA)** character system built around the 5-DOF articulated lamp robot (`dummy_lamp_5dof.urdf`). Engineered to run locally on a CPU-only **Ubuntu 24.04 LTS** laptop (4 cores, 8 GB RAM) with no discrete GPU or cloud API keys required.

![Lumen-VLA live 5-DOF lamp simulation in PyBullet](assets/lumen_pybullet_demo.png)

## Table of Contents
- [Core Capabilities](#core-capabilities)
- [Architecture Overview](#architecture-overview)
- [Development Milestones](#development-milestones)
- [Setup (Ubuntu 24.04 LTS)](#setup-ubuntu-2404-lts)
- [Running the System](#running-the-system)
- [Troubleshooting & Environment Notes](#troubleshooting--environment-notes)
- [AI-Assisted Development](#ai-assisted-development)
- [References](#references)

## Core Capabilities
- **Gaze-Driven Engagement:** Real-time face and head-pose tracking (`OpenCV` + `MediaPipe FaceLandmarker`) with hysteresis detects user attention and triggers smooth engagement/disengagement transitions.
- **Multimodal Character Expression:** Synchronizes 5-DOF articulated motion, dynamic lamp light state, local speech (`Piper TTS` / `espeak-ng`), sound effects, and ducked ambient music (`pygame.mixer`).
- **VLM Scene Memory:** Captures on-demand visual observations via a local Vision-Language Model (`Ollama` / `moondream`) and persists structured object facts in SQLite for later spoken recall.
- **Closed-Loop Goal-Directed Action (VLA):** Translates spoken scene goals into semantic lamp actions, executes velocity-clamped trajectories in `PyBullet`, and re-observes the scene via the VLM before confirming completion.

## Architecture Overview
The system is decoupled into four independent processes communicating over **ZeroMQ** using strict `Pydantic` schemas (`vla_core/action_protocol.py`):

```mermaid
flowchart LR
    CAM["Laptop Camera (/dev/video*)"] --> PERC["vlm_perception.py\nMediaPipe FaceLandmarker + Ollama moondream"]
    MIC["Laptop Mic (PortAudio/ALSA)"] --> AUD["multimodal_audio.py\nRMS VAD + faster-whisper + TTS + pygame"]

    PERC -- "ZMQ PUB :5555\nEngagementEvent" --> POL["vla_policy.py\nFSM + SQLite Scene Memory + qwen2.5:1.5b"]
    POL <-- "ZMQ REQ/REP :5559\nVisualQuery / VisualObservation" --> PERC
    AUD -- "ZMQ PUB :5558\nSpeechEvent" --> POL

    POL -- "ZMQ PUB :5557\nAudioCommand (TTS/SFX/BGM)" --> AUD
    AUD --> SPK["Laptop Speaker"]

    POL -- "ZMQ PUB :5556\nBodyCommand (Semantic Action + Light)" --> ACT["kinematic_actuator.py\n50 Hz PyBullet 5-DOF Sim + Safety Clamping"]
    POL --> MEM[("scene_memory.db")]
    POL --> TEL[("telemetry_metrics.csv")]
```

1. `vlm_perception.py` — 30 FPS gaze engagement (~15 FPS measured on CPU) + on-demand local VLM (`moondream`) visual grounding.
2. `multimodal_audio.py` — Local RMS VAD + `faster-whisper` (`tiny.en` int8) STT + `Piper TTS` / `espeak-ng` + multi-channel audio mixer.
3. `vla_policy.py` — Finite State Machine (`IDLE` → `ENGAGED` → `THINKING` → `ACTING`), SQLite Scene Memory, and closed-loop VLA planner.
4. `kinematic_actuator.py` — 50 Hz `PyBullet` simulation enforcing URDF soft joint limits and velocity caps.

See [`docs/TECHNICAL_NOTE.md`](docs/TECHNICAL_NOTE.md) for the full architecture details, protocol boundaries, physical reasoning tradeoffs, and CPU/RAM/latency measurements.

## Development Milestones
- [x] **Milestone 1:** Repository scaffolding, URDF integration, and pure-NumPy local audio asset synthesis (`scripts/generate_audio_assets.py`).
- [x] **Milestone 2:** Typed ZMQ action protocol (`vla_core/action_protocol.py`) and 50 Hz velocity/soft-limit clamped PyBullet simulator (`vla_core/kinematic_actuator.py`).
- [x] **Milestone 3:** MediaPipe `FaceLandmarker` gaze engagement (with hysteresis) and on-demand local VLM (`moondream`) RPC service (`vla_core/vlm_perception.py`).
- [x] **Milestone 4:** Local RMS VAD, `faster-whisper` (`tiny.en` int8) STT, TTS (`piper` / `espeak-ng`), and `pygame.mixer` with automatic music ducking (`vla_core/multimodal_audio.py`).
- [x] **Milestone 5:** Closed-loop VLA policy, SQLite Scene Memory, and CSV telemetry profiler (`vla_core/vla_policy.py`, `vla_core/telemetry_profiler.py`).
- [x] **Milestone 6:** End-to-end live demo run, benchmark capture, and 2-page technical note (`docs/TECHNICAL_NOTE.md`).

## Setup (Ubuntu 24.04 LTS)

### 1. System Dependencies
```bash
sudo apt update && sudo apt install -y \
    python3-venv python3-pip libportaudio2 portaudio19-dev ffmpeg libgl1 espeak-ng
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
python3 scripts/generate_audio_assets.py
```

## Running the System
```bash
chmod +x scripts/launch_vla.sh
./scripts/launch_vla.sh
```
*(If a virtual environment such as `~/PAIR/pair_venv` is already active, `launch_vla.sh` uses it automatically.)*

## Troubleshooting & Environment Notes
- **`OSError: PortAudio library not found`:** `sounddevice` requires the system shared library `libportaudio2` (not just Python packages). Install via `sudo apt install -y libportaudio2 portaudio19-dev`.
- **Dependency Version Conflicts (`pydantic`, `protobuf`, `psutil`):** Pinned updated compatible versions in `requirements.txt` (`pydantic==2.14.4`, `protobuf==7.36.2`, `mediapipe==0.10.35`, `psutil==7.2.2`) and migrated gaze tracking to the modern MediaPipe Tasks API (`FaceLandmarker`).
- **MediaPipe EGL ES3 Fallback Warnings:** On CPU-only Linux laptops, MediaPipe logs `Creating a context with OpenGL ES 3 failed... Fall back on OpenGL ES 2` before initializing the TensorFlow Lite XNNPACK CPU delegate. This is expected and non-fatal.
- **Virtual Environment Path Detection:** Updated `scripts/launch_vla.sh` to respect any active `$VIRTUAL_ENV` before falling back to `.venv` or `../pair_venv`.
- **`Command 'ollama' not found` / `Error: Ollama is not running`:** Ollama must be installed and running as a local service before launching. On Ubuntu 24.04, install via the official script (`curl -fsSL https://ollama.com/install.sh | sh`) rather than `snap` so the background `ollama` systemd service starts cleanly, then pull `moondream` and `qwen2.5:1.5b`.
- **Clean Process Shutdown (`Ctrl+C`):** Blocking ZMQ/PyBullet/PortAudio threads can ignore `SIGINT`/`SIGTERM`. `scripts/launch_vla.sh` unsets its trap on first interrupt, sends `SIGTERM`, waits 1 second, and issues `SIGKILL` to any remaining child processes.
- **PyBullet STL Mesh Warning:** PyBullet logs `cannot extract anything useful from mesh '.../lamp_shade.stl'` via TinyRenderer; the lamp's articulated kinematics, light emitter, and collision geometry continue to run normally.
- **Camera Index Auto-Detection (Intel IPU6 / USB Webcams):** Laptops with Intel IPU6 MIPI drivers expose dozens of non-capture `/dev/video0..47` nodes, placing USB webcams at higher indices (e.g., `/dev/video48`). `vla_core/vlm_perception.py` automatically probes `/dev/video*` via V4L2 for the first readable stream, and supports manual override via `CAMERA_INDEX=<N>`.
- **PyBullet Joint Stiffness & Timestep:** Matched `p.setTimeStep(1/50)` to the 50 Hz control loop, initialized the lamp upright via `p.resetJointState`, applied per-joint URDF effort limits with tuned PD gains (`positionGain=0.4, velocityGain=1.0`), and set `cameraYaw=-75` so the lamp faces the user.

## AI-Assisted Development
This project was developed with AI-assisted coding and architectural review. All system architecture, protocol design, physical constraints, benchmarks, and final code integration were reviewed and verified by the author.

## References
- **PyBullet Physics Simulation:** Coumans, E., & Bai, Y. *PyBullet, a Python module for physics simulation for games, robotics and machine learning.* https://pybullet.org/
- **ZeroMQ (PyZMQ):** Distributed Messaging Library. https://zeromq.org/
- **Pydantic:** Data validation and schema serialization using Python type annotations. https://docs.pydantic.dev/
- **MediaPipe Face Landmarker:** Google AI Edge MediaPipe Tasks Vision API. https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
- **OpenCV:** Open Source Computer Vision Library. https://opencv.org/
- **Ollama:** Local LLM & VLM inference runtime (`moondream`, `qwen2.5:1.5b`). https://ollama.com/
- **Faster-Whisper:** CTranslate2-accelerated Whisper speech-to-text inference. https://github.com/SYSTRAN/faster-whisper
- **Piper TTS & eSpeak NG:** Fast local neural text-to-speech and lightweight speech synthesizer. https://github.com/rhasspy/piper | https://github.com/espeak-ng/espeak-ng
- **Pygame Mixer & python-sounddevice:** Cross-platform audio mixing and PortAudio bindings. https://www.pygame.org/docs/ref/mixer.html | https://python-sounddevice.readthedocs.io/