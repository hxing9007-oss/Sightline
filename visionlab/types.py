"""Only these public types can cross from perception into reports or inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import ceil, floor, isfinite

from .catalog import LABELS, NAMES

Box = tuple[int, int, int, int]


def fit_box(coords, width: int, height: int, pad: int = 0) -> Box | None:
    if len(coords) != 4 or not all(isfinite(float(c)) for c in coords):
        return None
    x1, y1, x2, y2 = coords
    if x1 >= x2 or y1 >= y2:
        return None
    x1, y1 = max(0, floor(x1) - pad), max(0, floor(y1) - pad)
    x2, y2 = min(width, ceil(x2) + pad), min(height, ceil(y2) + pad)
    if x1 >= x2 or y1 >= y2:
        return None
    return x1, y1, x2, y2


def area(box: Box) -> int:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def intersection(a: Box, b: Box) -> int:
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def overlap(a: Box, b: Box) -> float:
    shared = intersection(a, b)
    return shared / max(1, area(a) + area(b) - shared)


@dataclass(slots=True)
class Similarity:
    label: str
    name: str
    score: float
    margin: float
    expected: float
    state: str  # aligned, ambiguous, conflict
    detail: str = ""
    detail_score: float | None = None
    detail_margin: float | None = None
    detail_supported: bool = False
    candidates: list[dict] = field(default_factory=list)


@dataclass(slots=True)
class TextEvidence:
    id: str
    box: Box
    score: float | None
    kinds: list[str]
    masked: bool
    terms: list[str] = field(default_factory=list)
    supports: list[str] = field(default_factory=list)
    owner: str = ""


@dataclass(slots=True)
class Object:
    id: str
    cls: int
    box: Box
    confidence: float
    track_id: int | None = None
    clip: Similarity | None = None
    text: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    color: str = ""
    evidence: dict = field(default_factory=dict)
    stable_id: str = ""

    @property
    def label(self) -> str:
        return LABELS[self.cls]

    @property
    def name(self) -> str:
        return NAMES[self.label]

    @property
    def detail(self) -> str:
        if self.clip and self.clip.detail_supported and not self.warnings:
            return self.clip.detail
        return ""

    def export(self) -> dict:
        return {
            **asdict(self),
            "label": self.label,
            "name": self.name,
            "detail": self.detail,
            "verified": not self.warnings,
        }


@dataclass(slots=True)
class Scan:
    objects: list[Object]
    texts: list[TextEvidence]
    timings: dict[str, float]
    width: int
    height: int
    device: str
    notes: list[str] = field(default_factory=list)
    quality: dict = field(default_factory=dict)
    route: dict = field(default_factory=dict)

    def export(self) -> dict:
        return {
            "objects": [obj.export() for obj in self.objects],
            "texts": [asdict(row) for row in self.texts],
            "timings_ms": dict(self.timings),
            "width": self.width,
            "height": self.height,
            "device": self.device,
            "notes": self.notes,
            "quality": self.quality,
            "route": self.route,
            "counts": {
                "objects": len(self.objects),
                "classes": len({obj.cls for obj in self.objects}),
                "review": sum(bool(obj.warnings) for obj in self.objects),
                "redacted": sum(row.masked for row in self.texts),
                "injections": sum("指令风险" in row.kinds for row in self.texts),
                "ocr": sum("人脸" not in row.kinds for row in self.texts),
            },
        }
