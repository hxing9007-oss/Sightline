"""Opt-in history. Persist only allowlisted metadata, redacted previews and their vectors."""

from __future__ import annotations

import hashlib
from time import perf_counter

import numpy as np

from .config import POLICY, Options, VisionError
from .embedding import color_hint
from .media import decode_image, encode_jpeg
from .retrieval import Filters, Library, color_request, prompts

LIBRARY = Library()


def _signature(source, frame):
    h = hashlib.sha256(source.encode())
    h.update(str(frame.shape).encode())
    h.update(np.ascontiguousarray(frame))
    return h


def protected(engine, frame):
    # Always perform an independent privacy pass regardless of preview mode.
    opts = Options(ocr="all_text", faces=True, clip=False, llm=False, reviews=0)
    safe, rows = engine._protect(frame, opts)
    if any(not t.masked for t in rows):
        raise VisionError("脱敏检查未通过，取消入库。")
    return safe


def _persist(engine, source, signature, frames, library):
    rows = []
    chunks = []
    for index, time, frame, items in frames:
        safe = protected(engine, frame)
        still = encode_jpeg(safe, 86, 800)
        tags = sorted({label for _, label, _ in items if label})
        colors = []
        rows.append(
            {
                "colors": colors,
                "kind": "image" if source == "image" else "video",
                "frame": index,
                "seconds": round(time, 3),
                "tags": tags,
                "preview": still,
            }
        )
        patches = [safe]
        for target, label, box in items:
            x, y, right, bottom = box
            crop = safe[y:bottom, x:right]
            if min(crop.shape[:2]) < 12:
                continue
            color = color_hint(crop, masked=True)
            if color not in colors:
                colors.append(color)
            rows.append(
                {
                    "colors": [color],
                    "kind": "object",
                    "frame": index,
                    "seconds": round(time, 3),
                    "target": target,
                    "box": box,
                    "label": label,
                    "preview": encode_jpeg(crop, 90, 380),
                    "still": still,
                }
            )
            patches.append(crop)
        chunks.append(engine.embed_images(patches))
    if not rows:
        raise VisionError("缺少待保存的画面。")
    return library.store(source, signature.hexdigest(), rows, np.concatenate(chunks))


def save_image(engine, result, library=None):
    library = library or LIBRARY
    frame = result.frame
    items = [
        (obj["id"], obj["label"] if obj["verified"] else "", obj["box"]) for obj in result.report["objects"]
    ]
    return _persist(engine, "image", _signature("image", frame), [(0, 0.0, frame, items)], library)


class StreamCollector:
    """Bounded compressed keyframes in RAM. A track contributes at most one object embedding."""

    def __init__(self):
        self.frames = {}
        self.seen = {}
        self.signature = hashlib.sha256()
        self.last = -1e6
        self.previous_event = -1e6

    def observe(self, frame, scan, tracker, ts, event):
        self.signature.update(np.ascontiguousarray(frame[::12, ::12]))
        n = tracker.frame
        self.signature.update(str(frame.shape).encode())
        due = ts - self.last >= 2 or (event and ts - self.previous_event >= 0.45) or n == 1
        visible = []
        for obj in scan.objects:
            hits = tracker.history[obj.track_id].hits
            if hits < 2 or obj.confidence < POLICY.min_detector:
                continue
            x, y, r, b = obj.box
            score = obj.confidence * min(1.0, max(0.0, ((r - x) * (b - y)) ** 0.5 / 110))
            visible.append((obj.id, obj.label, obj.box, score))
            if obj.id not in self.seen and hits >= 3 and ts - self.last >= 0.25:
                due = True
        if not due:
            return
        if event:
            self.previous_event = ts
        self.last = ts
        data = encode_jpeg(frame, 94, 1600)
        self.frames[n] = (ts, data, frame.shape[:2], visible, event)
        # Preserve the first and latest sampled frames. Thin dense interior segments
        # so the time range does not freeze after the first twelve snapshots.
        if len(self.frames) > POLICY.video_samples:
            order = list(self.frames)

            def value(i):
                before = self.frames[order[i - 1]][0]
                at, _, _, objects, important = self.frames[order[i]]
                after = self.frames[order[i + 1]][0]
                return (at - before) * (after - at) * (1.5 if important else 1) * (1.1 if objects else 1)

            del self.frames[order[min(range(1, len(order) - 1), key=value)]]
        self.seen = {}
        for idx, (_, _, _, candidates, _) in self.frames.items():
            for key, label, box, score in candidates:
                if key not in self.seen or score > self.seen[key][0]:
                    self.seen[key] = (score, idx, label, box)

    def persist(self, engine, result, mode, library=None):
        library = library or LIBRARY
        self.signature.update(mode.encode())
        choices = sorted(self.seen.items(), key=lambda v: -v[1][0])[: POLICY.max_track_vectors]
        if not self.frames:
            raise VisionError("没有可索引的视频帧。")

        def frames():
            for n, (ts, data, (oh, ow), _, _) in self.frames.items():
                frame = decode_image(data)
                h, w = frame.shape[:2]
                targets = []
                for key, (_, best, label, box) in choices:
                    if best != n:
                        continue
                    scaled = [round(v * (h / oh if i % 2 else w / ow)) for i, v in enumerate(box)]
                    targets.append((key, label, scaled))
                yield n, ts, frame, targets

        result_meta = _persist(engine, mode, self.signature, frames(), library)
        result_meta.update(
            {
                "keyframes": len(self.frames),
                "indexed_tracks": result_meta["count"] - len(self.frames),
                "total_tracks": result.report["stream"]["unique"],
            }
        )
        return result_meta


def search(engine, filters: Filters, *, text="", image=None, entry=None, library=None):
    library = library or LIBRARY
    start = perf_counter()
    if sum((bool(text), image is not None, entry is not None)) > 1:
        raise VisionError("请只选择一种检索方式。")
    if text:
        color = color_request(text)
        if color and not filters.color and not filters.semantic_only:
            category = filters.category
            if not category:
                for token, label in (
                    ("水杯", "cup"),
                    ("杯子", "cup"),
                    ("马克杯", "cup"),
                    ("花瓶", "vase"),
                    ("手机", "cell phone"),
                    ("水瓶", "bottle"),
                    ("笔记本电脑", "laptop"),
                ):
                    if token in text:
                        category = label
                        break
            filters = filters.model_copy(update={"color": color, "category": category})
        query = engine.embed_text(prompts(text)).mean(axis=0)
    elif image is not None:
        query = engine.embed_images([image])[0]
    elif entry is not None:
        query = library.vector(entry)
    else:
        query = None
    encoded = perf_counter()
    preferred = ()
    if text and not filters.category and not filters.semantic_only:
        for terms, labels in (
            (
                ("电子设备", "数码设备", "electronic devices"),
                ("laptop", "cell phone", "mouse", "tv", "remote", "keyboard"),
            ),
            (("餐具", "tableware"), ("cup", "bowl", "fork", "knife", "spoon", "wine glass")),
            (("水果", "fruit"), ("apple", "banana", "orange")),
            (("车流", "traffic"), ("car", "bus", "truck", "motorcycle", "bicycle")),
        ):
            if any(phrase in text.casefold() for phrase in terms):
                preferred = labels
                break
    hits = library.search(query, filters, entry, preferred)
    return {
        "results": hits,
        "applied": filters.model_dump(mode="json"),
        "preferred": list(preferred),
        "stats": library.status(),
        "encoding_ms": round((encoded - start) * 1000, 2),
        "elapsed_ms": round((perf_counter() - start) * 1000, 2),
    }
