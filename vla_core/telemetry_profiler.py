import csv
import time
from pathlib import Path
from typing import Optional
import psutil

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = LOG_DIR / "telemetry_metrics.csv"


class TelemetryProfiler:
    def __init__(self, csv_path: Path = CSV_PATH) -> None:
        self.csv_path = csv_path
        self.proc = psutil.Process()
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp",
                    "event",
                    "latency_ms",
                    "gaze_fps",
                    "cpu_percent",
                    "ram_mb",
                    "detail",
                ])

    def log(
        self,
        event: str,
        latency_ms: Optional[float] = None,
        gaze_fps: Optional[float] = None,
        detail: str = "",
    ) -> None:
        cpu = psutil.cpu_percent(interval=None)
        ram_mb = psutil.virtual_memory().used / (1024 * 1024)
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                round(time.time(), 3),
                event,
                round(latency_ms, 1) if latency_ms is not None else "",
                round(gaze_fps, 1) if gaze_fps is not None else "",
                round(cpu, 1),
                round(ram_mb, 1),
                detail[:120],
            ])