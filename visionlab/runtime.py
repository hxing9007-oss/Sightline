"""Bounded model ownership and per-request routing for a single local workstation."""

from __future__ import annotations

import copy
import gc
import hashlib
import logging
import sys
import threading
from collections import OrderedDict
from contextlib import ExitStack
from time import monotonic

import cv2
import numpy as np
import psutil

from .config import ONNX_PATH, POLICY, Options, VisionError
from .detection import OnnxDetector, TorchDetector, automatic_device, detect

LOG = logging.getLogger("sightline.runtime")


def fingerprint(frame: np.ndarray):
    h = hashlib.blake2b(digest_size=24)
    h.update(str(frame.shape).encode())
    h.update(np.ascontiguousarray(frame))
    return h.digest()


class MetadataCache:
    """Exact-content reuse only. Raw frames and OCR strings are excluded."""

    def __init__(self, limit=POLICY.cache_items, ttl=POLICY.cache_seconds):
        self.data = OrderedDict()
        self.lock = threading.Lock()
        self.limit, self.ttl = limit, ttl
        self.hits = self.misses = 0

    def get(self, key):
        with self.lock:
            now = monotonic()
            rec = self.data.pop(key, None)
            if rec and now - rec[0] < self.ttl:
                self.hits += 1
                self.data[key] = rec
                return copy.deepcopy(rec[1])
            self.misses += 1
            return None

    def put(self, key, item):
        with self.lock:
            self.data[key] = (monotonic(), copy.deepcopy(item))
            self.data.move_to_end(key)
            while len(self.data) > self.limit:
                self.data.popitem(last=False)

    def clear(self):
        with self.lock:
            self.data.clear()

    def stats(self):
        with self.lock:
            return {"items": len(self.data), "hits": self.hits, "misses": self.misses, "ttl_s": self.ttl}


def resources():
    torch = sys.modules.get("torch")
    gpu_free = gpu_used = None
    if torch is not None:
        try:
            if torch.cuda.is_initialized():
                gpu_free = round(torch.cuda.mem_get_info()[0] / 2**20, 1)
                gpu_used = round(torch.cuda.memory_allocated() / 2**20, 1)
        except (RuntimeError, AttributeError, ValueError):
            pass
    return {
        "ram_free_mb": round(psutil.virtual_memory().available / 2**20),
        "rss_mb": round(psutil.Process().memory_info().rss / 2**20, 1),
        "gpu_free_mb": gpu_free,
        "gpu_allocated_mb": gpu_used,
    }


class Scheduler:
    @staticmethod
    def select_crops(scan):
        from .catalog import FINE

        route = scan.route
        eligible = []
        for obj in scan.objects:
            if min(obj.box[2] - obj.box[0], obj.box[3] - obj.box[1]) < 20:
                continue
            # High-confidence categories with no known subtypes rarely benefit
            # from another model, unless the task explicitly requests it.
            if (
                route["task"] == "auto"
                and obj.label not in FINE
                and obj.confidence >= 0.88
                and not obj.warnings
                and not scan.quality.get("flags")
            ):
                continue
            eligible.append(obj)
        ordered = sorted(
            eligible, key=lambda obj: (not bool(obj.warnings), obj.label not in FINE, -obj.confidence)
        )
        route["clip_candidates"] = len(ordered)
        route["clip_ids"] = [o.id for o in ordered[: route["crop_limit"]]]
        return ordered

    @staticmethod
    def plan(options: Options, quality: dict, tracking: bool, available: dict) -> dict:
        task = options.task
        low = available["ram_free_mb"] < POLICY.low_memory_mb
        # A user explicitly choosing detection opts out of OCR. History has a separate gate.
        ocr = "off" if task == "detect" else options.ocr
        clip = options.clip and task in ("auto", "fine", "organize")
        llm = options.llm and task in ("auto", "organize")
        return {
            "task": task,
            "ocr": ocr,
            "clip": clip,
            "llm": llm,
            "tracking": tracking,
            "adaptive": bool(
                options.adaptive and not tracking and task != "detect" and quality.get("flags")
            ),
            "reviews": min(options.reviews, 1 if low else POLICY.max_reviews) if task != "detect" else 0,
            "crop_limit": min(4, options.max_crops) if low else options.max_crops,
            "memory_limited": low,
            "fallbacks": [],
            "cache": "miss" if options.cache else "disabled",
            "calls": {},
        }


class ModelManager:
    def __init__(self):
        self.models = {}
        self._automatic = {}
        self._locks = {k: threading.RLock() for k in ("detector", "privacy", "clip", "llm")}
        self._local = threading.local()
        self.cache = MetadataCache()
        self.scheduler = Scheduler()
        cv2.setNumThreads(2)

    def _get(self, key, constructor, *args):
        if key not in self.models:
            self.models[key] = constructor(*args)
        return self.models[key]

    def status(self):
        return {"models": list(self.models), "cache": self.cache.stats(), "resources": resources()}

    def release(self, group="all"):
        groups = {"detector": ("torch/", "onnx/"), "privacy": ("ocr", "faces"), "clip": ("clip",)}
        if group not in (*groups, "all", "cache"):
            raise VisionError("请选择有效的模型组。")
        removed = []
        with ExitStack() as stack:
            for name, keys in groups.items():
                if group in ("all", name):
                    stack.enter_context(self._locks[name])
                    for key in tuple(self.models):
                        if key.startswith(keys):
                            removed.append(key)
                            del self.models[key]
                    if name == "detector":
                        self._automatic.clear()
            self.cache.clear()
        if removed:
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        return removed

    def _detector(self, backend, device):
        typ = TorchDetector if backend == "torch" else OnnxDetector
        if device == "auto":
            if backend not in self._automatic:
                self._automatic[backend] = automatic_device(backend)
            device = self._automatic[backend]
        if device == "cuda":
            free = resources()["gpu_free_mb"]
            if free is not None and free < POLICY.min_gpu_mb:
                self._local.fallback = "显存不足，切换 CPU"
                device = "cpu"
        key = f"{backend}/{device}"
        return self._get(key, typ, device)

    def _objects(self, frame, options, tracking):
        with self._locks["detector"]:
            self._local.fallback = ""
            choices = [(options.backend, options.device)]
            if options.device != "cpu":
                choices.append((options.backend, "cpu"))
            if options.backend == "torch" and ONNX_PATH.is_file():
                choices.append(("onnx", "cpu"))
            elif options.backend == "onnx":
                choices.append(("torch", "cpu"))
            last = None
            for index, (backend, device) in enumerate(choices):
                try:
                    detector = self._detector(backend, device)
                    found = detect(detector, frame, options, tracking)
                    if index:
                        self._local.fallback = f"首选后端不可用，已回退到 {backend} / {detector.device}"
                    self._local.backend = backend
                    return found, detector.device
                except (RuntimeError, VisionError, MemoryError, ImportError, OSError, ValueError) as exc:
                    LOG.warning(
                        "detector_fallback backend=%s device=%s reason=%s",
                        backend,
                        device,
                        type(exc).__name__,
                    )
                    last = exc
                    if device != "cpu":
                        self.models.pop(f"{backend}/cuda", None)
                        if device == "auto":
                            self._automatic[backend] = "cpu"
                except Exception as exc:
                    # ONNX Runtime exceptions vary across providers.
                    if not type(exc).__module__.startswith("onnxruntime"):
                        raise
                    last = exc
            raise VisionError("所有可用检测后端均失败，请运行 doctor。") from last

    def embed_images(self, patches):
        from .embedding import ClipClassifier

        with self._locks["clip"]:
            return self._get("clip", ClipClassifier).encode(patches)

    def embed_text(self, prompts):
        from .embedding import ClipText

        with self._locks["clip"]:
            return self._get("clip_text", ClipText).encode(prompts)
