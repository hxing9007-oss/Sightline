from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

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
MASK_BGR = (31, 27, 24)

# No downloads, telemetry, or pip installs while handling user inputs.
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".work" / "ultralytics")
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(exist_ok=True, parents=True)
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".work" / "mpl"))


HISTORY = ROOT / "history"
REPORT_DIR = ROOT / "reports" / "upgrade"


@dataclass(frozen=True, slots=True)
class Policy:
    """Central policy. Calibration, privacy and evidence are independent of UI display thresholds."""

    min_detector: float = 0.50
    min_area: int = 24 * 24
    clip_cosine: float = 0.19
    clip_margin: float = 0.010
    conflict_gap: float = 0.035
    fine_margin: float = 0.015
    ocr_unknown: float = 0.52
    ocr_keyword: float = 0.75
    ocr_overlap: float = 0.65
    small_text_height: int = 16
    small_text_count: int = 2
    small_text_scale: float = 2.2
    fusion_min: float = 0.56
    review_min: float = 0.70
    review_iou: float = 0.62
    review_relabel_iou: float = 0.72
    review_clip_margin: float = 0.020
    review_detector_only: float = 0.82
    review_initial_floor: float = 0.40
    max_reviews: int = 2
    max_review_objects: int = 6
    min_brightness: float = 62.0
    max_brightness: float = 211.0
    min_contrast: float = 28.0
    min_sharpness: float = 52.0
    max_noise: float = 11.0
    low_memory_mb: int = 950
    min_gpu_mb: int = 480
    cache_items: int = 48
    cache_seconds: int = 300
    event_limit: int = 300
    event_images: int = 24
    max_track_vectors: int = 48
    video_samples: int = 12
    requery_seconds: float = 4.0
    max_tasks: int = 2
    llm_retries: int = 1
    max_entries: int = 25000


POLICY = Policy()
EVENT_TYPES = ("enter", "exit", "appear", "disappear", "dwell", "stationary", "count")
EVENT_NAMES = dict(
    zip(
        EVENT_TYPES, ("进入区域", "离开区域", "出现", "消失", "长时间滞留", "静止", "数量变化"), strict=True
    )
)


def _segments_cross(a, b, c, d):
    """Check non-neighbor edges, including touches and collinear overlap."""

    def turn(p, q, r):
        cross = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return (cross > 1e-10) - (cross < -1e-10)

    for axis in (0, 1):
        left, right = sorted((a[axis], b[axis]))
        low, high = sorted((c[axis], d[axis]))
        if right < low or high < left:
            return False
    return turn(a, b, c) * turn(a, b, d) <= 0 and turn(c, d, a) * turn(c, d, b) <= 0


class Region(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    id: str = Field(default="R1", pattern=r"^R[1-9][0-9]?$")
    points: tuple[tuple[float, float], ...] = Field(
        default=((0, 0), (1, 0), (1, 1), (0, 1)), min_length=3, max_length=24
    )

    @model_validator(mode="after")
    def validate_polygon(self):
        pts = self.points
        if any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in pts) or len(set(pts)) != len(pts):
            raise ValueError("区域应包含不同的归一化坐标")
        area = sum(x * pts[i - 1][1] - y * pts[i - 1][0] for i, (x, y) in enumerate(pts))
        if abs(area) < 0.0002:
            raise ValueError("区域面积太小")
        for i in range(len(pts)):
            for j in range(i + 2, len(pts)):
                if i == 0 and j == len(pts) - 1:
                    continue
                if _segments_cross(pts[i - 1], pts[i], pts[j - 1], pts[j]):
                    raise ValueError("区域边界不能交叉或重叠")
        return self


class EventRules(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    regions: tuple[Region, ...] = Field(default=(Region(),), min_length=1, max_length=8)
    enabled: tuple[str, ...] = Field(default=EVENT_TYPES, max_length=len(EVENT_TYPES))
    categories: tuple[str, ...] = Field(default=(), max_length=80)
    confirm: int = Field(default=3, ge=1, le=60)
    lost_seconds: float = Field(default=0.6, ge=0.05, le=60)
    dwell_seconds: float = Field(default=5, ge=0.1, le=86400)
    still_seconds: float = Field(default=3, ge=0.1, le=86400)
    still_ratio: float = Field(default=0.018, ge=0.001, le=0.25)
    cooldown: float = Field(default=1, ge=0, le=600)
    count_window: float = Field(default=0.3, ge=0, le=60)

    @model_validator(mode="after")
    def limits(self):
        from .catalog import LABELS

        if set(self.enabled) - set(EVENT_TYPES) or set(self.categories) - set(LABELS):
            raise ValueError("不支持的事件或类别")
        if len(set(r.id for r in self.regions)) != len(self.regions):
            raise ValueError("检测区域编号必须唯一")
        return self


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

    task: Literal["auto", "detect", "fine", "text", "organize"] = "auto"
    adaptive: bool = True
    reviews: int = Field(1, ge=0, le=POLICY.max_reviews)
    cache: bool = True
    history: bool = False
    rules: EventRules = EventRules()

    @property
    def detector(self) -> str:
        return "YOLO11n · " + ("ONNX Runtime" if self.backend == "onnx" else "PyTorch")


class VisionError(Exception):
    """A controlled, non-sensitive message suitable for the UI."""


class PrivacyError(VisionError):
    """Do not emit an unprotected frame on privacy-filter failure."""
