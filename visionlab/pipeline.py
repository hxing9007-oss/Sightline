"""Lazy model ownership, per-frame perception and per-job semantic analysis."""

from __future__ import annotations

import copy
import threading
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter

import cv2
import numpy as np

from . import __version__
from .config import Options, PrivacyError, VisionError
from .detection import OnnxDetector, TorchDetector, automatic_device, detect
from .embedding import ClipClassifier, color_hint
from .privacy import FaceFilter, Reader, associate, mask
from .reasoning import check_evidence, decide
from .tracking import Tracker
from .types import Scan


def elapsed(start: float) -> float:
    return round(1000 * (perf_counter() - start), 2)


@dataclass(slots=True)
class Result:
    frame: np.ndarray  # already processed according to the requested privacy policy
    report: dict


class Engine:
    """One inference resource pool, shared by jobs. Each stream owns its tracker."""

    def __init__(self) -> None:
        self.models: dict[str, object] = {}
        self._automatic: dict[str, str] = {}
        self._locks = {name: threading.Lock() for name in ("detector", "privacy", "clip", "llm")}
        cv2.setNumThreads(2)

    def _get(self, key, constructor, *args):
        if key not in self.models:
            self.models[key] = constructor(*args)
        return self.models[key]

    def _objects(self, frame: np.ndarray, options: Options, tracking: bool):
        with self._locks["detector"]:
            backend = TorchDetector if options.backend == "torch" else OnnxDetector
            device = options.device
            if device == "auto":
                if options.backend not in self._automatic:
                    self._automatic[options.backend] = automatic_device(options.backend)
                device = self._automatic[options.backend]
            key = f"{options.backend}/{device}"
            if key not in self.models:
                detector = backend(options.device)
                actual = detector.device.split(":")[0]
                if options.device == "auto":
                    self._automatic[options.backend] = actual
                    key = f"{options.backend}/{actual}"
                self.models[key] = detector
            detector = self.models[key]
            return detect(detector, frame, options, tracking), detector.device

    def _protect(self, frame: np.ndarray, options: Options):
        rows = []
        try:
            with self._locks["privacy"]:
                if options.ocr != "off":
                    rows = self._get("ocr", Reader)(frame, options.ocr)
                if options.faces:
                    rows.extend(self._get("faces", FaceFilter)(frame))
            return mask(frame, rows), rows
        except PrivacyError:
            raise
        except Exception as exc:
            raise PrivacyError("隐私识别失败，已停止本帧输出。请检查 RapidOCR 与 OpenCV。") from exc

    def scan(
        self, frame: np.ndarray, options: Options, tracker: Tracker | None = None
    ) -> tuple[np.ndarray, Scan]:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise VisionError("需要 BGR 彩色图像。")
        h, w = frame.shape[:2]
        t0 = perf_counter()
        objects, device = self._objects(frame, options, tracker is not None)
        timings = {"detection": elapsed(t0)}
        if tracker is not None:
            start = perf_counter()
            objects = tracker.update(objects, frame.shape)
            timings["tracking"] = elapsed(start)
        start = perf_counter()
        safe, texts = self._protect(frame, options)
        timings["privacy"] = elapsed(start)
        associate(objects, texts)
        check_evidence(objects, texts)
        timings["perception"] = elapsed(t0)
        return safe, Scan(objects, texts, timings, w, h, device)

    def enrich(self, safe: np.ndarray, scan: Scan, options: Options) -> Result:
        start = perf_counter()
        for obj in scan.objects:
            x1, y1, x2, y2 = obj.box
            obj.color = color_hint(safe[y1:y2, x1:x2])
        if options.clip and scan.objects:
            candidates = [
                obj for obj in scan.objects if min(obj.box[2] - obj.box[0], obj.box[3] - obj.box[1]) >= 20
            ]
            candidates.sort(key=lambda obj: -obj.confidence)
            try:
                with self._locks["clip"]:
                    if candidates:
                        self._get("clip", ClipClassifier).classify(safe, candidates[: options.max_crops])
            except Exception as exc:
                scan.notes.append(f"CLIP 不可用（{type(exc).__name__}），未采纳细分类。")
            if len(candidates) > options.max_crops:
                scan.notes.append(f"仅对置信度最高的 {options.max_crops} 个候选框进行 CLIP 分析。")
        scan.timings["attributes"] = elapsed(start)
        check_evidence(scan.objects, scan.texts)
        start = perf_counter()
        if options.llm:
            with self._locks["llm"]:
                decision = decide(scan, True)
        else:
            decision = decide(scan, False)
        scan.timings["decision"] = elapsed(start)
        scan.timings["total"] = round(
            scan.timings["perception"] + scan.timings["attributes"] + scan.timings["decision"], 2
        )
        return Result(
            safe,
            {
                "version": __version__,
                "mode": "image",
                "created_at": datetime.now(UTC).isoformat(),
                "options": options.model_dump(),
                **scan.export(),
                "decision": decision,
            },
        )

    def image(self, frame: np.ndarray, options: Options) -> Result:
        safe, scan = self.scan(frame, options)
        return self.enrich(safe, scan, options)


class Sequence:
    """Frame-by-frame tracking and privacy, then CLIP/Qwen once on a representative frame."""

    def __init__(self, engine: Engine, options: Options, fps: float, mode: str = "video") -> None:
        self.engine, self.options, self.fps, self.mode = engine, options, fps, mode
        self.tracker = Tracker(options.confidence, fps)
        self.best: tuple[np.ndarray, Scan] | None = None
        self.best_index = 0
        self._quality = (-1, -1.0)
        self.timings: list[float] = []
        self.redactions = self.injections = 0
        self.kinds: Counter = Counter()
        self.peak = 0

    def step(self, frame: np.ndarray) -> tuple[np.ndarray, Scan]:
        safe, scan = self.engine.scan(frame, self.options, self.tracker)
        self.timings.append(scan.timings["perception"])
        self.peak = max(self.peak, len(scan.objects))
        self.redactions += sum(row.masked for row in scan.texts)
        self.injections += sum("指令风险" in row.kinds for row in scan.texts)
        self.kinds.update(k for row in scan.texts for k in row.kinds)
        quality = (
            sum(not obj.warnings for obj in scan.objects),
            sum(obj.confidence for obj in scan.objects),
        )
        if quality > self._quality:
            self._quality = quality
            self.best = (safe.copy(), copy.deepcopy(scan))
            self.best_index = self.tracker.frame
        return safe, scan

    def stats(self) -> dict:
        return {
            "frame": self.tracker.frame,
            "unique": len(self.tracker.history),
            "categories": self.tracker.counts(),
            "peak_active": self.peak,
            "source_fps": round(self.fps, 3),
            "redacted_regions": self.redactions,
            "injection_regions": self.injections,
            "kinds": dict(self.kinds),
            "processing_fps": round(1000 * len(self.timings) / max(0.001, sum(self.timings)), 2),
        }

    def finish(self) -> Result:
        if self.best is None:
            raise VisionError("未读到可用帧，无法生成报告。")
        result = self.engine.enrich(*self.best, self.options)
        result.report["mode"] = self.mode
        result.report["stream"] = {
            **self.stats(),
            "keyframe": self.best_index,
            "tracks": self.tracker.export(),
            "p50_ms": round(float(np.median(self.timings)), 2),
            "p95_ms": round(float(np.percentile(self.timings, 95)), 2),
            "total_perception_ms": round(float(sum(self.timings)), 2),
        }
        return result
