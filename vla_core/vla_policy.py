import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import zmq

from vla_core.action_protocol import (
    AudioCommand,
    BodyCommand,
    EngagementEvent,
    LightCommand,
    PORT_AUDIO_CMD,
    PORT_BODY_CMD,
    PORT_ENGAGEMENT,
    PORT_SPEECH_EVT,
    PORT_VISUAL_RPC,
    SpeechEvent,
    VisualObservation,
    VisualQuery,
)
from vla_core.telemetry_profiler import TelemetryProfiler

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:1.5b")
DB_PATH = Path(__file__).resolve().parent.parent / "scene_memory.db"


class SceneMemory:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                summary TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def add(self, summary: str) -> None:
        self.conn.execute(
            "INSERT INTO observations (ts, summary) VALUES (?, ?)",
            (time.time(), summary.strip()),
        )
        self.conn.commit()

    def recent(self, limit: int = 5) -> List[str]:
        cur = self.conn.execute(
            "SELECT summary FROM observations ORDER BY id DESC LIMIT ?", (limit,)
        )
        return [row[0] for row in cur.fetchall()]


class VLAPolicyAgent:
    def __init__(self) -> None:
        self.memory = SceneMemory()
        self.telemetry = TelemetryProfiler()
        self.state = "IDLE"
        self.is_engaged = False
        self.latest_fps = 0.0
        self.last_track_ts = 0.0
        self.busy_lock = threading.Lock()
        self.running = True

        self.ctx = zmq.Context()

        self.sub_eng = self.ctx.socket(zmq.SUB)
        self.sub_eng.connect(f"tcp://127.0.0.1:{PORT_ENGAGEMENT}")
        self.sub_eng.setsockopt_string(zmq.SUBSCRIBE, "")

        self.sub_speech = self.ctx.socket(zmq.SUB)
        self.sub_speech.connect(f"tcp://127.0.0.1:{PORT_SPEECH_EVT}")
        self.sub_speech.setsockopt_string(zmq.SUBSCRIBE, "")

        self.pub_body = self.ctx.socket(zmq.PUB)
        self.pub_body.connect(f"tcp://127.0.0.1:{PORT_BODY_CMD}")

        self.pub_audio = self.ctx.socket(zmq.PUB)
        self.pub_audio.connect(f"tcp://127.0.0.1:{PORT_AUDIO_CMD}")

        self.req_vis = self.ctx.socket(zmq.REQ)
        self.req_vis.connect(f"tcp://127.0.0.1:{PORT_VISUAL_RPC}")

    def send_body(self, cmd: BodyCommand) -> None:
        self.pub_body.send_string(cmd.model_dump_json())

    def send_audio(self, cmd: AudioCommand) -> None:
        self.pub_audio.send_string(cmd.model_dump_json())

    def query_vision(self, prompt: str) -> VisualObservation:
        q = VisualQuery(prompt=prompt)
        self.req_vis.send_string(q.model_dump_json())
        raw = self.req_vis.recv_string()
        obs = VisualObservation.model_validate_json(raw)
        self.telemetry.log("vlm_query", latency_ms=obs.latency_ms, gaze_fps=self.latest_fps, detail=prompt)
        return obs

    def _call_llm_json(self, user_text: str, memory_ctx: List[str]) -> Dict[str, Any]:
        mem_str = "\n".join(f"- {m}" for m in memory_ctx) if memory_ctx else "None yet."
        prompt = f"""You are Lumen, a warm, curious 5-DOF desk lamp character.
Scene memory from earlier observations:
{mem_str}

User said: "{user_text}"

Classify the intent and respond ONLY with valid JSON:
{{
  "intent": "observe" | "recall" | "vla_goal" | "chat",
  "action": "engage_pose" | "spotlight_pose" | "look_at" | "nod" | "shake",
  "target_yaw": 0.0,
  "target_pitch": 0.0,
  "reply": "One short, expressive sentence."
}}
Rules:
- Use "observe" if the user asks you to look at, see, or remember an object.
- Use "recall" if the user asks about something you saw earlier.
- Use "vla_goal" if the user gives a physical/lighting goal (e.g., shine light, look left/right, spotlight desk).
- Keep target_yaw in [-1.2, 1.2] and target_pitch in [-0.6, 0.4]."""

        try:
            resp = requests.post(
                OLLAMA_URL,
                json={"model": LLM_MODEL, "prompt": prompt, "format": "json", "stream": False},
                timeout=25,
            )
            resp.raise_for_status()
            return json.loads(resp.json().get("response", "{}"))
        except Exception as exc:
            print(f"[VLAPolicy] LLM error: {exc}")
            return {"intent": "chat", "action": "nod", "reply": "I heard you, though my circuits flickered for a moment."}

    def _on_engage(self) -> None:
        self.state = "ENGAGED"
        print("[VLAPolicy] State -> ENGAGED")
        self.telemetry.log("engage", gaze_fps=self.latest_fps)
        self.send_body(BodyCommand(action="engage_pose", light=LightCommand(r=1.0, g=0.95, b=0.78, intensity=0.95)))
        self.send_audio(AudioCommand(sfx="engage", bgm_mode="start", speak_text="Oh, hello there! I'm Lumen. What are we working on?"))

    def _on_disengage(self) -> None:
        self.state = "IDLE"
        print("[VLAPolicy] State -> IDLE (disengaged)")
        self.telemetry.log("disengage", gaze_fps=self.latest_fps)
        self.send_body(BodyCommand(action="idle_pose", light=LightCommand(r=1.0, g=0.90, b=0.70, intensity=0.25)))
        self.send_audio(AudioCommand(sfx="disengage", bgm_mode="stop"))

    def _handle_speech(self, evt: SpeechEvent) -> None:
        with self.busy_lock:
            if not self.is_engaged:
                print(f"[VLAPolicy] Ignored speech while disengaged: {evt.text}")
                return

            self.state = "THINKING"
            self.send_body(BodyCommand(action="think_pose", light=LightCommand(r=0.75, g=0.88, b=1.0, intensity=0.75)))
            self.send_audio(AudioCommand(sfx="think"))

            plan = self._call_llm_json(evt.text, self.memory.recent())
            intent = plan.get("intent", "chat")
            low = evt.text.lower()
            if any(k in low for k in ("shine", "spotlight", "light down", "look left", "look right")):
                intent = "vla_goal"
            elif any(k in low for k in ("remember", "look at this", "what is this")):
                intent = "observe"
            print(f"[VLAPolicy] Plan: {plan}")

            if intent == "observe":
                obs = self.query_vision("Briefly name the main object the person is showing and its color or key detail in one sentence.")
                if obs.ok and obs.description:
                    self.memory.add(obs.description)
                    reply = f"Got it! I see {obs.description}. I'll remember that."
                else:
                    reply = "I tried to take a look, but the camera view wasn't clear."
                self.send_body(BodyCommand(action="nod", light=LightCommand(r=1.0, g=0.95, b=0.78, intensity=0.95)))

            elif intent == "vla_goal":
                self.state = "ACTING"
                action = plan.get("action", "spotlight_pose")
                yaw = float(plan.get("target_yaw", 0.0))
                pitch = float(plan.get("target_pitch", -0.35))
                # Step 1: Execute lamp motion + bright spotlight
                self.send_body(BodyCommand(
                    action=action if action in ("spotlight_pose", "look_at", "engage_pose") else "spotlight_pose",
                    target_yaw=yaw,
                    target_pitch=pitch,
                    light=LightCommand(r=1.0, g=0.98, b=0.88, intensity=1.0),
                ))
                time.sleep(1.3)  # Wait for physical 5-DOF trajectory to settle

                # Step 2: Closed-loop re-observation before confirming goal completion
                verify = self.query_vision(
                    f"The user asked: '{evt.text}'. Describe what is visible in the scene right now in one short sentence."
                )
                if verify.ok and verify.description:
                    self.memory.add(f"After goal '{evt.text}': {verify.description}")
                    reply = f"Done! I adjusted my lamp and checked the scene: {verify.description}"
                else:
                    reply = plan.get("reply", "I've moved into position for you.")
                self.send_body(BodyCommand(action="nod"))

            else:
                # "recall" or "chat"
                reply = plan.get("reply", "I'm right here with you.")
                self.send_body(BodyCommand(action="nod", light=LightCommand(r=1.0, g=0.95, b=0.78, intensity=0.95)))

            e2e_ms = (time.time() - evt.vad_end_ts) * 1000.0
            self.telemetry.log("voice_response", latency_ms=e2e_ms, gaze_fps=self.latest_fps, detail=f"{intent}: {evt.text}")
            self.send_audio(AudioCommand(speak_text=reply))
            self.state = "ENGAGED"

    def run(self) -> None:
        print("[VLAPolicy] Policy loop active. Waiting for engagement...")
        poller = zmq.Poller()
        poller.register(self.sub_eng, zmq.POLLIN)
        poller.register(self.sub_speech, zmq.POLLIN)

        try:
            while self.running:
                socks = dict(poller.poll(timeout=100))

                if self.sub_eng in socks:
                    raw = self.sub_eng.recv_string()
                    evt = EngagementEvent.model_validate_json(raw)
                    self.latest_fps = evt.fps

                    if evt.is_engaged and not self.is_engaged:
                        self.is_engaged = True
                        self._on_engage()
                    elif not evt.is_engaged and self.is_engaged:
                        self.is_engaged = False
                        self._on_disengage()
                    elif self.is_engaged and self.state == "ENGAGED" and (time.time() - self.last_track_ts) > 0.25:
                        self.last_track_ts = time.time()
                        self.send_body(BodyCommand(action="look_at", target_yaw=evt.gaze_yaw, target_pitch=evt.gaze_pitch))

                if self.sub_speech in socks:
                    raw = self.sub_speech.recv_string()
                    evt = SpeechEvent.model_validate_json(raw)
                    threading.Thread(target=self._handle_speech, args=(evt,), daemon=True).start()
        except KeyboardInterrupt:
            pass
        finally:
            self.running = False


if __name__ == "__main__":
    VLAPolicyAgent().run()