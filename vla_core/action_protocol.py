import time
from typing import Dict, Literal, Optional
from pydantic import BaseModel, Field

# Localhost ZMQ Bus Ports
PORT_ENGAGEMENT = 5555      # PUB: vlm_perception  -> SUB: vla_policy
PORT_BODY_CMD = 5556        # PUB: vla_policy      -> SUB: kinematic_actuator
PORT_AUDIO_CMD = 5557       # PUB: vla_policy      -> SUB: multimodal_audio
PORT_SPEECH_EVT = 5558      # PUB: multimodal_audio -> SUB: vla_policy
PORT_VISUAL_RPC = 5559      # REP: vlm_perception  <- REQ: vla_policy

ActionType = Literal[
    "idle_pose",
    "engage_pose",
    "listen_pose",
    "think_pose",
    "spotlight_pose",
    "look_at",
    "nod",
    "shake",
]


class LightCommand(BaseModel):
    r: float = Field(1.0, ge=0.0, le=1.0)
    g: float = Field(0.95, ge=0.0, le=1.0)
    b: float = Field(0.76, ge=0.0, le=1.0)
    intensity: float = Field(0.8, ge=0.0, le=1.0)


class BodyCommand(BaseModel):
    action: ActionType
    target_yaw: Optional[float] = None
    target_pitch: Optional[float] = None
    light: Optional[LightCommand] = None
    timestamp: float = Field(default_factory=time.time)


class EngagementEvent(BaseModel):
    face_detected: bool
    is_engaged: bool
    gaze_yaw: float = 0.0
    gaze_pitch: float = 0.0
    fps: float = 0.0
    timestamp: float = Field(default_factory=time.time)


class AudioCommand(BaseModel):
    speak_text: Optional[str] = None
    sfx: Optional[Literal["engage", "think", "disengage"]] = None
    bgm_mode: Optional[Literal["start", "duck", "unduck", "stop"]] = None
    timestamp: float = Field(default_factory=time.time)


class SpeechEvent(BaseModel):
    text: str
    vad_end_ts: float
    stt_done_ts: float = Field(default_factory=time.time)


class VisualQuery(BaseModel):
    prompt: str
    save_to_memory: bool = False
    timestamp: float = Field(default_factory=time.time)


class VisualObservation(BaseModel):
    ok: bool
    description: str
    objects: Dict[str, str] = Field(default_factory=dict)
    latency_ms: float = 0.0
    timestamp: float = Field(default_factory=time.time)