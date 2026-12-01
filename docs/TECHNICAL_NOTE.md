# Lumen-VLA: Technical Note

## 1. Architecture and Data Flow

`lumen-vla` is a decoupled, four-process **composed Vision-Language-Action (VLA)** system running 100% locally on Ubuntu 24.04 LTS (CPU-only, no cloud APIs). Each process owns one hardware or cognitive boundary and communicates over localhost **ZeroMQ** using typed `Pydantic` schemas (`vla_core/action_protocol.py`).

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

## 2. Key Design Choices & Boundaries

* **Protocol & Model-to-Action Boundary:** `vla_policy.py` never emits raw motor torques or joint trajectories. Models (`qwen2.5:1.5b` for intent/planning, `moondream` for visual grounding) operate strictly in a **high-level semantic action space** (`BodyCommand`: `idle_pose`, `engage_pose`, `think_pose`, `spotlight_pose`, `look_at`, `nod`, `shake`, plus RGB light intensity). `kinematic_actuator.py` owns all physical execution, translating semantic actions into 50 Hz velocity- and soft-limit-clamped joint commands.
* **Closed-Loop VLA Verification:** For goal-directed commands (e.g., spotlighting the desk), the policy issues a `BodyCommand`, waits `1.3 s` for the physical 5-DOF trajectory to settle, then issues a synchronous `VisualQuery` RPC to `vlm_perception.py` to re-observe the live scene via `moondream` before confirming completion to the user and logging the result to SQLite Scene Memory.
* **Simulation & Physical Reasoning:** `PyBullet` loads `robot/dummy_lamp_5dof.urdf` with `useFixedBase=True` (since `base_link` has no world joint), `setTimeStep(1/50)` matched to the 50 Hz loop, and `resetJointState` for upright startup. Every joint target is clamped to the URDF `<safety_controller>` soft limits (`base_yaw` `±2.45 rad`, `shoulder_pitch` `[-0.65, 0.95]`, `elbow_pitch` `[-1.70, 0.30]`, `neck_yaw` `±1.25`, `head_pitch` `[-0.80, 0.60]`), velocity-capped at `80%` of URDF `maxVelocity`, and driven with PD gains (`positionGain=0.4`, `velocityGain=1.0`) to prevent teleportation or gravity slump. `light_emitter_link` RGBA is updated dynamically to reflect character state.
* **Local-First Deployment (Ubuntu 24.04 Target):** Running `Ollama` (`moondream` ~1.7 GB + `qwen2.5:1.5b` ~1.0 GB) and `faster-whisper` (`tiny.en`, CPU `int8`) locally eliminates API keys, cloud latency variance, and external privacy exposure. `scripts/launch_vla.sh` launches all four processes with a single command and cleanly terminates blocking threads on `Ctrl+C`. `vlm_perception.py` auto-probes `/dev/video*` via V4L2 to handle multi-node Intel IPU6 laptops and USB webcams seamlessly.

## 3. Live Measurements & Benchmarks

Measured during a continuous 219-second live interaction on Ubuntu 24.04 LTS (CPU-only Ollama, Intel integrated graphics, USB webcam at `/dev/video48`), logged via `vla_core/telemetry_profiler.py`:

| Metric | Measured Result | Notes |
| :--- | :--- | :--- |
| **Gaze Tracking Rate** | **15.1 FPS** median (14.9–19.4 FPS) | MediaPipe `FaceLandmarker` on CPU XNNPACK delegate. |
| **Engagement Reliability** | **9 engage / 8 disengage** transitions | 0.5 s engage & 2.5 s disengage hysteresis eliminated single-frame flicker. |
| **VLM Inference Latency** | **11.7 s** mean (10.9 s – 12.5 s) | Local `moondream` on CPU over 512×384 JPEG snapshots. |
| **End-to-End Voice Latency (Text/Recall)** | **4.75 s** mean (4.68 s – 4.83 s) | VAD end → `faster-whisper` → `qwen2.5:1.5b` JSON → TTS start. |
| **End-to-End Voice Latency (Vision/Observe)** | **17.0 s** mean (15.4 s – 18.5 s) | Dominated by CPU VLM forward pass; masked with `think_pose` + hum SFX. |
| **CPU Utilization (System)** | **15–20%** idle/tracking; **26–44%** inference | Brief 100% spike during concurrent Whisper + LLM execution. |
| **Memory Delta (VLM + LLM Load)** | **+3.4 to +3.6 GB** over system baseline | Baseline 8.26 GB (dev host w/ IDE) → 11.85 GB with both Ollama models resident. |

## 4. Known Limitations & Tradeoffs

1. **8 GB RAM Headroom with Dual Models:** Keeping both `moondream` (~1.7 GB) and `qwen2.5:1.5b` (~1.0 GB) resident simultaneously adds ~3.5 GB on top of the Python/PyBullet/Whisper runtime (~1.0 GB). On a strictly 8 GB Ubuntu laptop, setting Ollama `keep_alive: "0"` (or consolidating onto a single 3B VLM) trades ~1–2 s model reload time for ~1.5 GB lower peak RAM.
2. **CPU VLM Latency (11–12 s):** Local CPU visual inference introduces noticeable pauses during scene observation and closed-loop verification. We mitigate perceived latency with immediate multimodal feedback (`think_pose`, cool blue light shift, thinking hum SFX), but a quantized NPU/cloud VLM would reduce this to <1.5 s.
3. **Small-LLM Intent & STT Sensitivity:** `faster-whisper` (`tiny.en`) occasionally mishears domain words (e.g., *"desk"* as *"disc"*), and `qwen2.5:1.5b` can misclassify edge-case intents between `observe`, `recall`, and `vla_goal`. Lightweight deterministic intent guards improve reliability without adding latency.
4. **PyBullet STL Shade Rendering:** PyBullet's TinyRenderer logs a non-fatal warning on `robot/assets/lamp_shade.stl`; kinematics, collision bodies, and `light_emitter_link` illumination operate normally.
5. **Intentionally Left Out (6–8 h Timebox):** Continuous full-duplex barge-in (interrupting TTS mid-sentence) and inverse-kinematics (IK) Cartesian targeting for arbitrary 3D room coordinates were deferred in favor of reliable joint-space semantic actions and echo-safe half-duplex mic gating.