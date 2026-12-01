import wave
from pathlib import Path
import numpy as np

SR = 44100
OUT_DIR = Path(__file__).resolve().parent.parent / "assets" / "audio"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def save_wav(filename: str, samples: np.ndarray) -> None:
    samples = np.clip(samples, -1.0, 1.0)
    pcm = (samples * 32767).astype(np.int16)
    with wave.open(str(OUT_DIR / filename), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print(f"Generated {OUT_DIR / filename}")


def make_engage_chime() -> np.ndarray:
    """Warm rising two-note chime (C5 -> G5)."""
    t1 = np.linspace(0, 0.22, int(SR * 0.22), False)
    t2 = np.linspace(0, 0.45, int(SR * 0.45), False)
    n1 = np.sin(2 * np.pi * 523.25 * t1) * np.exp(-6.0 * t1)
    n2 = np.sin(2 * np.pi * 783.99 * t2) * np.exp(-4.5 * t2)
    return 0.45 * np.concatenate([n1, n2])


def make_think_hum() -> np.ndarray:
    """Soft pulsing harmonic hum."""
    t = np.linspace(0, 0.9, int(SR * 0.9), False)
    env = np.sin(np.pi * t / 0.9) ** 2
    tone = 0.6 * np.sin(2 * np.pi * 330.0 * t) + 0.4 * np.sin(2 * np.pi * 495.0 * t)
    return 0.25 * tone * env


def make_disengage_tone() -> np.ndarray:
    """Gentle descending power-down (E5 -> A4)."""
    t = np.linspace(0, 0.55, int(SR * 0.55), False)
    freq = np.linspace(659.25, 440.0, len(t))
    phase = 2 * np.pi * np.cumsum(freq) / SR
    env = np.exp(-4.0 * t)
    return 0.35 * np.sin(phase) * env


def make_ambient_bed() -> np.ndarray:
    """Smooth 8-second loopable warm pad (C major 9th chord)."""
    dur = 8.0
    t = np.linspace(0, dur, int(SR * dur), False)
    freqs = [130.81, 196.00, 246.94, 293.66]
    pad = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
    lfo = 0.75 + 0.25 * np.sin(2 * np.pi * (1.0 / dur) * t)
    return 0.14 * pad * lfo


if __name__ == "__main__":
    save_wav("sfx_engage.wav", make_engage_chime())
    save_wav("sfx_think.wav", make_think_hum())
    save_wav("sfx_disengage.wav", make_disengage_tone())
    save_wav("bgm_ambient.wav", make_ambient_bed())