import base64
import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import requests
import zmq

from vla_core.action_protocol import (
    EngagementEvent,
    PORT_ENGAGEMENT,
    PORT_VISUAL_RPC,
    VisualObservation,
    VisualQuery,
)

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
VLM_MODEL = os.getenv("VLM_MODEL", "moondream")
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
LANDMARKER_PATH = MODEL_DIR / "face_landmarker.task"
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


class GazeDetector:
    """Uses MediaPipe FaceLandmarker (Tasks API) with automatic OpenCV fallback."""

    def __init__(self) -> None:
        self.landmarker = None
        self.haar = None
        self._init_detector()

    def _init_detector(self) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            if not LANDMARKER_PATH.exists():
                print("[VLMPerception] Downloading MediaPipe face_landmarker.task...")
                urllib.request.urlretrieve(LANDMARKER_URL, LANDMARKER_PATH)

            base_opts = mp_python.BaseOptions(model_asset_path=str(LANDMARKER_PATH))
            opts = vision.FaceLandmarkerOptions(
                base_options=base_opts,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.landmarker = vision.FaceLandmarker.create_from_options(opts)
            self._mp = mp
            print("[VLMPerception] MediaPipe FaceLandmarker ready.")
        except Exception as exc:
            print(f"[VLMPerception] MediaPipe unavailable ({exc}); falling back to OpenCV Haar.")
            cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.haar = cv2.CascadeClassifier(cascade)

    def detect(self, frame_bgr: np.ndarray) -> Tuple[bool, float, float, bool]:
        """Returns (face_detected, gaze_yaw_rad, gaze_pitch_rad, looking_at_camera)."""
        h, w = frame_bgr.shape[:2]

        if self.landmarker is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self.landmarker.detect(mp_img)
            if not res.face_landmarks:
                return False, 0.0, 0.0, False

            lm = res.face_landmarks[0]
            # Key landmarks: nose tip (1), left cheek (234), right cheek (454), forehead (10), chin (152)
            nose = lm[1]
            left_x, right_x = lm[234].x, lm[454].x
            top_y, bot_y = lm[10].y, lm[152].y

            face_w = max(abs(right_x - left_x), 1e-4)
            face_h = max(abs(bot_y - top_y), 1e-4)

            # Normalized head turn relative to face center (-1..1)
            turn_x = ((nose.x - (left_x + right_x) * 0.5) / face_w) * 2.0
            turn_y = ((nose.y - (top_y + bot_y) * 0.5) / face_h) * 2.0

            # Map face position in frame to lamp yaw/pitch targets (radians)
            gaze_yaw = float(np.clip((0.5 - nose.x) * 1.4, -1.2, 1.2))
            gaze_pitch = float(np.clip((0.5 - nose.y) * 0.8, -0.5, 0.5))

            looking = abs(turn_x) < 0.35 and abs(turn_y) < 0.40
            return True, gaze_yaw, gaze_pitch, looking

        # OpenCV Haar fallback
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.haar.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
        if len(faces) == 0:
            return False, 0.0, 0.0, False
        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        cx = (x + fw * 0.5) / w
        cy = (y + fh * 0.5) / h
        gaze_yaw = float(np.clip((0.5 - cx) * 1.4, -1.2, 1.2))
        gaze_pitch = float(np.clip((0.5 - cy) * 0.8, -0.5, 0.5))
        return True, gaze_yaw, gaze_pitch, True


class VLMPerceptionService:
    @staticmethod
    def _open_camera() -> cv2.VideoCapture:
        env_idx = os.getenv("CAMERA_INDEX")
        if env_idx is not None:
            candidates = [int(env_idx)]
        else:
            # Scan existing /dev/video* nodes (USB cameras often appear at higher indices)
            devs = sorted(Path("/dev").glob("video*"), key=lambda p: int(p.name.replace("video", "")), reverse=True)
            candidates = [int(p.name.replace("video", "")) for p in devs if p.name.replace("video", "").isdigit()]

        for idx in candidates:
            cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                ok, _ = cap.read()
                if ok:
                    print(f"[VLMPerception] Opened camera at /dev/video{idx}")
                    return cap
            cap.release()

        raise RuntimeError("No readable V4L2 camera found. Set CAMERA_INDEX=<N> or check /dev/video*.")

    def __init__(self) -> None:
        self.cap = self._open_camera()
        self.detector = GazeDetector()
        self.latest_frame: Optional[np.ndarray] = None
        self.frame_lock = threading.Lock()
        self.running = True

        # Hysteresis state to avoid engagement flicker
        self.is_engaged = False
        self.look_start_ts: Optional[float] = None
        self.away_start_ts: Optional[float] = None
        self.engage_hold_s = 0.5
        self.disengage_hold_s = 2.5

        self.ctx = zmq.Context()
        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.bind(f"tcp://127.0.0.1:{PORT_ENGAGEMENT}")

        self.rep = self.ctx.socket(zmq.REP)
        self.rep.bind(f"tcp://127.0.0.1:{PORT_VISUAL_RPC}")

    def _query_vlm(self, query: VisualQuery) -> VisualObservation:
        t0 = time.time()
        with self.frame_lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()

        if frame is None:
            return VisualObservation(ok=False, description="No camera frame available.")

        # Resize for fast CPU VLM inference
        small = cv2.resize(frame, (512, 384))
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return VisualObservation(ok=False, description="Failed to encode frame.")

        img_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
        payload = {
            "model": VLM_MODEL,
            "prompt": query.prompt,
            "images": [img_b64],
            "stream": False,
        }
        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=45)
            resp.raise_for_status()
            text = resp.json().get("response", "").strip()
            latency_ms = (time.time() - t0) * 1000.0
            return VisualObservation(ok=True, description=text, latency_ms=latency_ms)
        except Exception as exc:
            latency_ms = (time.time() - t0) * 1000.0
            return VisualObservation(
                ok=False,
                description=f"VLM error: {exc}",
                latency_ms=latency_ms,
            )

    def _rpc_loop(self) -> None:
        print(f"[VLMPerception] Visual RPC ready on tcp://127.0.0.1:{PORT_VISUAL_RPC}")
        while self.running:
            try:
                raw = self.rep.recv_string()
                query = VisualQuery.model_validate_json(raw)
                obs = self._query_vlm(query)
                self.rep.send_string(obs.model_dump_json())
            except Exception as exc:
                print(f"[VLMPerception] RPC error: {exc}")
                try:
                    self.rep.send_string(
                        VisualObservation(ok=False, description=str(exc)).model_dump_json()
                    )
                except Exception:
                    pass

    def _update_hysteresis(self, looking: bool, now: float) -> bool:
        if looking:
            self.away_start_ts = None
            if not self.is_engaged:
                if self.look_start_ts is None:
                    self.look_start_ts = now
                elif (now - self.look_start_ts) >= self.engage_hold_s:
                    self.is_engaged = True
        else:
            self.look_start_ts = None
            if self.is_engaged:
                if self.away_start_ts is None:
                    self.away_start_ts = now
                elif (now - self.away_start_ts) >= self.disengage_hold_s:
                    self.is_engaged = False
        return self.is_engaged

    def run(self) -> None:
        rpc_thread = threading.Thread(target=self._rpc_loop, daemon=True)
        rpc_thread.start()
        print(f"[VLMPerception] Gaze loop publishing on tcp://127.0.0.1:{PORT_ENGAGEMENT}")

        prev_ts = time.time()
        fps_ema = 15.0

        try:
            while self.running:
                ok, frame = self.cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue

                with self.frame_lock:
                    self.latest_frame = frame

                face_detected, yaw, pitch, looking = self.detector.detect(frame)
                now = time.time()
                dt = max(now - prev_ts, 1e-4)
                prev_ts = now
                fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

                engaged = self._update_hysteresis(looking, now)
                evt = EngagementEvent(
                    face_detected=face_detected,
                    is_engaged=engaged,
                    gaze_yaw=yaw,
                    gaze_pitch=pitch,
                    fps=round(fps_ema, 1),
                    timestamp=now,
                )
                self.pub.send_string(evt.model_dump_json())
                time.sleep(0.01)
        except KeyboardInterrupt:
            pass
        finally:
            self.running = False
            self.cap.release()


if __name__ == "__main__":
    VLMPerceptionService().run()