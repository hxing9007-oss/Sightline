from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

PACKAGE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SIGHTLINE_HOME", PACKAGE.parent)).resolve()
MODELS = ROOT / "models"
SAMPLES = PACKAGE / "samples"
STATIC = PACKAGE / "static"
BENCH_REPORT = ROOT / "reports" / "benchmark.json"
YOLO_PATH = MODELS / "yolo11n.pt"
ONNX_PATH = MODELS / "yolo11n.onnx"
CLIP_PATH = MODELS / "ViT-B-32.pt"
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = os.environ.get("SIGHTLINE_MODEL", "qwen2.5:3b")
THREADS = max(1, min(6, (os.cpu_count() or 4) // 2))
IMAGE_MAX = 20 * 1024**2
VIDEO_MAX = 80 * 1024**2
PIXEL_MAX = 24_000_000
MAX_OBJECTS = 100
MODEL_LIMIT = 12

# No downloads, telemetry, or pip installs while handling user inputs.
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".work" / "ultralytics")
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(exist_ok=True, parents=True)
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".work" / "mpl"))


class Options(BaseModel):
    """The only per-job configuration accepted from a web client."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    backend: Literal["torch", "onnx"] = "torch"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    confidence: float = Field(0.35, ge=0.15, le=0.95)
    iou: float = Field(0.55, ge=0.2, le=0.9)
    clip: bool = True
    ocr: Literal["sensitive", "all_text", "off"] = "sensitive"
    faces: bool = False
    llm: bool = True
    max_crops: int = Field(12, ge=1, le=32)

    @property
    def detector(self) -> str:
        return "YOLO11n · " + ("ONNX Runtime" if self.backend == "onnx" else "PyTorch")


class VisionError(Exception):
    """A controlled, non-sensitive message suitable for the UI."""


class PrivacyError(VisionError):
    """Do not emit an unprotected frame on privacy-filter failure."""
