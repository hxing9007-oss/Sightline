"""Lazy model ownership, per-frame perception and per-job semantic analysis."""

from __future__ import annotations

import copy
import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter

import cv2
import numpy as np

from . import __version__
from .config import POLICY, Options, PrivacyError, VisionError
from .embedding import ClipClassifier, color_hint
from .events import EventDetector, summarize_events
from .fusion import fuse
from .privacy import FaceFilter, Reader, associate, mask
from .quality import assess, compare_views, enhance
from .reasoning import check_evidence, decide
from .runtime import ModelManager, fingerprint, resources
from .tracking import Tracker
from .types import Scan


def elapsed(start: float) -> float:
    return round(1000 * (perf_counter() - start), 2)


@dataclass(slots=True)
class Result:
    frame: np.ndarray  # already processed according to the requested privacy policy
    report: dict


class Engine(ModelManager):
    """Job-level perception, evidence and semantic decisions."""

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
        key = None
        if tracker is None and options.cache:
            key = ("scan", fingerprint(frame), options.model_dump_json())
            cached = self.cache.get(key)
            if cached is not None:
                cached.route["cache"] = "hit"
                cached.route["calls"] = {}
                safe = mask(frame, cached.texts)
                cached.timings = {"perception": elapsed(t0), "detection": 0.0, "privacy": 0.0}
                return safe, cached
        if tracker is None or tracker.frame % 12 == 0 or not hasattr(tracker, "last_quality"):
            quality = assess(frame)
            if tracker is not None:
                tracker.last_quality = quality
        else:
            quality = tracker.last_quality.copy()
            quality["sampled"] = True
        route = self.scheduler.plan(options, quality, tracker is not None, resources())
        timings = {"quality": elapsed(t0)}
        start = perf_counter()
        objects, device = self._objects(frame, options, tracker is not None)
        route["backend"] = getattr(self._local, "backend", options.backend)
        route["calls"]["yolo"] = 1
        notes = []
        if getattr(self._local, "fallback", ""):
            route["fallbacks"].append(self._local.fallback)
            notes.append(self._local.fallback)
        if options.task == "detect":
            notes.append("只检测目标，本次不执行文字脱敏。")
        if quality["flags"]:
            notes.append("画面质量提示 · " + "、".join(quality["flags"]))
        if route["adaptive"]:
            improved, ops = enhance(frame, quality)
            if ops:
                try:
                    candidate, _ = self._objects(improved, options, False)
                    route["calls"]["yolo"] += 1
                    comparison = compare_views(objects, candidate)
                    quality["comparison"] = {
                        **comparison,
                        "operations": ops,
                        "quality_after": assess(improved),
                        "before": [[o.label, o.confidence, o.box] for o in objects],
                        "after": [[o.label, o.confidence, o.box] for o in candidate],
                    }
                    if comparison["selected"] == "enhanced":
                        objects = candidate
                except (VisionError, MemoryError, RuntimeError):
                    notes.append("增强检测未完成，沿用原始图像证据。")
                finally:
                    del improved
        timings["detection"] = elapsed(start)
        if tracker is not None:
            start = perf_counter()
            objects = tracker.update(objects, frame.shape)
            timings["tracking"] = elapsed(start)
        start = perf_counter()
        effective = options.model_copy(update={"ocr": route["ocr"]})
        safe, texts = self._protect(frame, effective)
        route["calls"]["ocr"] = int(route["ocr"] != "off")
        timings["privacy"] = elapsed(start)
        associate(objects, texts)
        check_evidence(objects, texts)
        timings["perception"] = elapsed(t0)
        scan = Scan(objects, texts, timings, w, h, device, notes, quality, route)
        if key is not None and not route["fallbacks"]:
            self.cache.put(key, scan)
        return safe, scan

    def enrich(self, safe: np.ndarray, scan: Scan, options: Options) -> Result:
        start = perf_counter()
        route = scan.route
        key = None
        decision = None
        if not route:
            route = scan.route = self.scheduler.plan(options, scan.quality, False, resources())
        if options.cache and not route["tracking"]:
            key = (
                "enrich",
                fingerprint(safe),
                options.model_dump_json(),
                tuple((o.id, o.cls, o.box, o.confidence) for o in scan.objects),
                fingerprint(
                    np.frombuffer(json.dumps(scan.export()["texts"], sort_keys=True).encode(), np.uint8)
                ),
            )
            saved = self.cache.get(key)
            if saved:
                scan.objects, scan.texts, decision, scan.notes = saved
                safe = mask(safe, scan.texts)
                scan.route["enrichment_cache"] = "hit"
        if decision is None:
            has_redactions = any(t.masked for t in scan.texts)
            for obj in scan.objects:
                x1, y1, x2, y2 = obj.box
                obj.color = color_hint(safe[y1:y2, x1:x2], masked=has_redactions)
            if route["clip"] and scan.objects:
                candidates = self.scheduler.select_crops(scan)
                try:
                    with self._locks["clip"]:
                        if candidates:
                            self._get("clip", ClipClassifier).classify(
                                safe, candidates[: route["crop_limit"]]
                            )
                            route["calls"]["clip"] = 1
                except Exception as exc:
                    route["clip"] = False
                    route["fallbacks"].append("CLIP")
                    scan.notes.append(f"CLIP 不可用（{type(exc).__name__}），未采纳细分类。")
                if len(candidates) > route["crop_limit"]:
                    scan.notes.append(f"按复核需求与适用类别选择 {route['crop_limit']} 个区域初筛细分类。")
            fuse(self, safe, scan, options.model_copy(update={"ocr": route["ocr"]}))
            scan.timings["attributes"] = elapsed(start)
            start = perf_counter()
            if route["llm"]:
                with self._locks["llm"]:
                    decision = decide(scan, True)
            else:
                decision = decide(scan, False)
            route["calls"]["qwen"] = int(decision["status"] not in ("disabled", "no_evidence"))
            if decision["status"] in ("invalid", "unavailable", "timeout"):
                route["fallbacks"].append("Qwen2.5")
            scan.timings["decision"] = elapsed(start)
            if key is not None and not route["fallbacks"]:
                self.cache.put(key, (scan.objects, scan.texts, decision, scan.notes))
        else:
            scan.timings["attributes"] = elapsed(start)
            scan.timings["decision"] = 0.0
        scan.timings["total"] = round(
            sum(scan.timings[k] for k in ("perception", "attributes", "decision")), 2
        )
        result = Result(
            safe,
            {
                "version": __version__,
                "mode": "image",
                "created_at": datetime.now(UTC).isoformat(),
                "options": options.model_dump(mode="json"),
                **scan.export(),
                "decision": decision,
            },
        )
        if options.history and not route["tracking"]:
            from .library import save_image

            index_start = perf_counter()
            try:
                result.report["history"] = save_image(self, result)
            except Exception as exc:
                result.report["notes"].append(f"历史入库失败（{type(exc).__name__}），未保存未脱敏原图。")
            result.report["timings_ms"]["history"] = elapsed(index_start)
        measured = result.report["timings_ms"]
        measured["end_to_end"] = round(measured["total"] + measured.get("history", 0), 2)
        return result

    def image(self, frame: np.ndarray, options: Options) -> Result:
        safe, scan = self.scan(frame, options)
        return self.enrich(safe, scan, options)


class Sequence:
    """Frame-by-frame tracking and privacy, then CLIP/Qwen once on a representative frame."""

    def __init__(self, engine: Engine, options: Options, fps: float, mode: str = "video") -> None:
        self.engine, self.options, self.fps, self.mode = engine, options, fps, mode
        self.tracker = Tracker(options.confidence, fps, options.rules.lost_seconds)
        self.events = EventDetector(options.rules)
        self.started = None
        self.timestamp = 0.0
        self.collector = None
        if options.history:
            from .library import StreamCollector

            self.collector = StreamCollector()
        self.stable = {}
        self.hits = self.misses = 0
        self.best: tuple[np.ndarray, Scan] | None = None
        self.best_index = 0
        self._quality = (-1, -1.0)
        self.timings: list[float] = []
        self.redactions = self.injections = 0
        self.kinds: Counter = Counter()
        self.peak = 0

    def _stable_attributes(self, safe, scan):
        if not scan.route["clip"] or self.options.task != "fine":
            return
        candidates = []
        for obj in scan.objects:
            h = self.tracker.history[obj.track_id]
            if h.hits < self.options.rules.confirm or obj.warnings:
                continue
            x, y, r, b = obj.box
            thumb = cv2.resize(safe[y:b, x:r], (10, 10), interpolation=cv2.INTER_AREA)
            prior = self.stable.get(obj.id)
            if (
                self.options.cache
                and prior
                and prior[0] == obj.cls
                and self.timestamp - prior[1] < POLICY.requery_seconds
                and cv2.absdiff(thumb, prior[2]).mean() < 20
            ):
                obj.clip = prior[3]
                self.hits += 1
            elif len(candidates) < min(4, scan.route["crop_limit"]):
                candidates.append((obj, thumb))
        if candidates:
            with self.engine._locks["clip"]:
                try:
                    self.engine._get("clip", ClipClassifier).classify(safe, [obj for obj, _ in candidates])
                    for obj, thumb in candidates:
                        self.stable[obj.id] = (obj.cls, self.timestamp, thumb, obj.clip)
                        self.misses += 1
                    if len(self.stable) > 128:
                        self.stable.pop(next(iter(self.stable)))
                except Exception as exc:
                    scan.notes.append(f"轨迹细分不可用（{type(exc).__name__}）。")
        check_evidence(scan.objects, scan.texts)

    def step(self, frame: np.ndarray, timestamp: float | None = None) -> tuple[np.ndarray, Scan]:
        start = perf_counter()
        if self.started is None:
            self.started = start
        source_time = start - self.started if self.mode == "camera" else self.tracker.frame / self.fps
        self.timestamp = max(self.timestamp, source_time if timestamp is None else timestamp)
        safe, scan = self.engine.scan(frame, self.options, self.tracker)
        self._stable_attributes(safe, scan)
        allow_preview = scan.route["ocr"] != "off" and (self.mode != "camera" or self.options.history)
        self.events.step(
            scan.objects,
            frame.shape,
            self.tracker.frame,
            self.timestamp,
            safe if allow_preview else None,
            scan.texts,
        )
        if self.collector is not None:
            self.collector.observe(safe, scan, self.tracker, self.timestamp, bool(self.events.new))
        scan.timings["perception"] = elapsed(start)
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
            "time_s": round(self.timestamp, 3),
            "event_count": self.events.sequence,
            "recent_events": self.events.events[-3:],
            "attribute_cache": {"hits": self.hits, "classified": self.misses},
            "unique": len(self.tracker.history),
            "confirmed_unique": sum(
                h.hits >= self.options.rules.confirm for h in self.tracker.history.values()
            ),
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
        if not self.events.events:
            self.best[1].route["llm"] = False
        result = self.engine.enrich(*self.best, self.options)
        summary_start = perf_counter()
        with self.engine._locks["llm"]:
            summary = summarize_events(
                self.events.events, self.options.llm and self.options.task in ("auto", "organize")
            )
        measured = result.report["timings_ms"]
        measured["event_summary"] = elapsed(summary_start)
        result.report["route"]["calls"]["event_qwen"] = summary["calls"]
        result.report["mode"] = self.mode
        result.report["stream"] = {
            **self.stats(),
            "keyframe": self.best_index,
            "tracks": self.tracker.export(),
            "relinked": self.tracker.bridge.transitions[-256:],
            **self.events.export(),
            "event_summary": summary,
            "p50_ms": round(float(np.median(self.timings)), 2),
            "p95_ms": round(float(np.percentile(self.timings, 95)), 2),
            "total_perception_ms": round(float(sum(self.timings)), 2),
        }
        if self.collector is not None:
            index_start = perf_counter()
            try:
                result.report["history"] = self.collector.persist(self.engine, result, self.mode)
            except Exception as exc:
                result.report["notes"].append(
                    f"轨迹入库失败（{type(exc).__name__}），不会保存未检查的图片。"
                )
            measured["history"] = elapsed(index_start)
        measured["end_to_end"] = round(
            sum(self.timings)
            + measured["attributes"]
            + measured["decision"]
            + measured["event_summary"]
            + measured.get("history", 0),
            2,
        )
        return result
