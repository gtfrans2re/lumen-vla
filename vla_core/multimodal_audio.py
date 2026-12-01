import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pygame
import sounddevice as sd
import zmq
from faster_whisper import WhisperModel

from vla_core.action_protocol import (
    AudioCommand,
    PORT_AUDIO_CMD,
    PORT_SPEECH_EVT,
    SpeechEvent,
)

AUDIO_DIR = Path(__file__).resolve().parent.parent / "assets" / "audio"
WHISPER_SIZE = os.getenv("WHISPER_MODEL", "tiny.en")
PIPER_MODEL = os.getenv("PIPER_MODEL", "")  # Optional path to .onnx voice file

SAMPLE_RATE = 16000
BLOCK_MS = 30
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_MS / 1000)


class MultimodalAudioService:
    def __init__(self) -> None:
        pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=1024)

        self.sfx = {
            "engage": self._load_sound("sfx_engage.wav"),
            "think": self._load_sound("sfx_think.wav"),
            "disengage": self._load_sound("sfx_disengage.wav"),
        }
        self.bgm_path = AUDIO_DIR / "bgm_ambient.wav"
        self.bgm_normal_vol = 0.28
        self.bgm_duck_vol = 0.06
        self.bgm_running = False

        print(f"[MultimodalAudio] Loading faster-whisper ({WHISPER_SIZE}, CPU int8)...")
        self.whisper = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8")

        self.is_speaking = threading.Event()
        self.running = True
        self.audio_q: "queue.Queue[np.ndarray]" = queue.Queue()

        self.ctx = zmq.Context()
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.bind(f"tcp://127.0.0.1:{PORT_AUDIO_CMD}")
        self.sub.setsockopt_string(zmq.SUBSCRIBE, "")

        self.pub = self.ctx.socket(zmq.PUB)
        self.pub.bind(f"tcp://127.0.0.1:{PORT_SPEECH_EVT}")

    @staticmethod
    def _load_sound(filename: str) -> Optional[pygame.mixer.Sound]:
        path = AUDIO_DIR / filename
        return pygame.mixer.Sound(str(path)) if path.exists() else None

    def _set_bgm(self, mode: str) -> None:
        if mode == "start" and self.bgm_path.exists():
            if not self.bgm_running:
                pygame.mixer.music.load(str(self.bgm_path))
                pygame.mixer.music.set_volume(self.bgm_normal_vol)
                pygame.mixer.music.play(-1)
                self.bgm_running = True
        elif mode == "duck" and self.bgm_running:
            pygame.mixer.music.set_volume(self.bgm_duck_vol)
        elif mode == "unduck" and self.bgm_running:
            pygame.mixer.music.set_volume(self.bgm_normal_vol)
        elif mode == "stop" and self.bgm_running:
            pygame.mixer.music.fadeout(400)
            self.bgm_running = False

    def _speak(self, text: str) -> None:
        if not text.strip():
            return
        self.is_speaking.set()
        self._set_bgm("duck")
        try:
            piper_bin = shutil.which("piper")
            if piper_bin and PIPER_MODEL and Path(PIPER_MODEL).exists():
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    wav_path = tf.name
                try:
                    subprocess.run(
                        [piper_bin, "--model", PIPER_MODEL, "--output_file", wav_path],
                        input=text.encode("utf-8"),
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    snd = pygame.mixer.Sound(wav_path)
                    ch = snd.play()
                    while ch and ch.get_busy():
                        time.sleep(0.05)
                finally:
                    Path(wav_path).unlink(missing_ok=True)
            elif shutil.which("espeak-ng"):
                subprocess.run(["espeak-ng", "-s", "165", "-p", "55", text], check=False)
            elif shutil.which("spd-say"):
                subprocess.run(["spd-say", "-w", text], check=False)
            else:
                print(f"[TTS Fallback Console]: {text}")
                time.sleep(max(1.0, len(text) * 0.04))
        finally:
            self._set_bgm("unduck")
            time.sleep(0.25)  # Tail guard so mic doesn't catch room echo
            self.is_speaking.clear()

    def _cmd_loop(self) -> None:
        print(f"[MultimodalAudio] Listening for AudioCommand on tcp://127.0.0.1:{PORT_AUDIO_CMD}")
        while self.running:
            try:
                raw = self.sub.recv_string()
                cmd = AudioCommand.model_validate_json(raw)
                if cmd.bgm_mode:
                    self._set_bgm(cmd.bgm_mode)
                if cmd.sfx and self.sfx.get(cmd.sfx):
                    self.sfx[cmd.sfx].play()
                if cmd.speak_text:
                    self._speak(cmd.speak_text)
            except Exception as exc:
                print(f"[MultimodalAudio] Command error: {exc}")

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if not self.is_speaking.is_set():
            self.audio_q.put(indata[:, 0].copy())

    def _vad_stt_loop(self) -> None:
        print(f"[MultimodalAudio] Mic VAD + Whisper active, publishing on tcp://127.0.0.1:{PORT_SPEECH_EVT}")
        speech_threshold = 0.018
        silence_blocks_needed = int(0.85 / (BLOCK_MS / 1000.0))  # 0.85s end-of-speech
        min_speech_blocks = int(0.35 / (BLOCK_MS / 1000.0))

        recording = []
        in_speech = False
        silence_count = 0

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=BLOCK_SIZE,
            callback=self._audio_callback,
        ):
            while self.running:
                try:
                    chunk = self.audio_q.get(timeout=0.2)
                except queue.Empty:
                    continue

                if self.is_speaking.is_set():
                    recording.clear()
                    in_speech = False
                    silence_count = 0
                    continue

                rms = float(np.sqrt(np.mean(chunk ** 2)))
                if rms > speech_threshold:
                    if not in_speech:
                        in_speech = True
                        silence_count = 0
                    recording.append(chunk)
                    silence_count = 0
                elif in_speech:
                    recording.append(chunk)
                    silence_count += 1
                    if silence_count >= silence_blocks_needed:
                        vad_end_ts = time.time()
                        if len(recording) >= min_speech_blocks:
                            audio_np = np.concatenate(recording)
                            segments, _ = self.whisper.transcribe(
                                audio_np, language="en", beam_size=1, vad_filter=True
                            )
                            text = " ".join(s.text.strip() for s in segments).strip()
                            if len(text) >= 2:
                                evt = SpeechEvent(text=text, vad_end_ts=vad_end_ts)
                                print(f"[MultimodalAudio] Heard: {text}")
                                self.pub.send_string(evt.model_dump_json())
                        recording.clear()
                        in_speech = False
                        silence_count = 0

    def run(self) -> None:
        cmd_thread = threading.Thread(target=self._cmd_loop, daemon=True)
        cmd_thread.start()
        try:
            self._vad_stt_loop()
        except KeyboardInterrupt:
            pass
        finally:
            self.running = False
            pygame.mixer.quit()


if __name__ == "__main__":
    MultimodalAudioService().run()