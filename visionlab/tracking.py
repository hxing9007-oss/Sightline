"""Independent ByteTrack sequences with lifetime ID counts and stable classes."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from itertools import count
from types import SimpleNamespace

import numpy as np

from .catalog import LABELS, NAMES
from .events import IdentityBridge
from .types import Object, fit_box


def _new_tracker(confidence: float, fps: float):
    # Keep imports lazy. An image-only ONNX session never needs torch or ByteTrack.
    from ultralytics.trackers.byte_tracker import BYTETracker, STrack

    # Ultralytics' default ID counter is global and is reset when a tracker starts.
    # Supply an allocator for this sequence via STrack.next_id instead.
    ids = count(1)

    class LocalTrack(STrack):
        @staticmethod
        def next_id() -> int:
            return next(ids)

    class LocalTracker(BYTETracker):
        def reset_id(self) -> None:
            nonlocal ids
            ids = count(1)

        def init_track(self, results, img=None):
            xywh = results.xywh
            return [
                LocalTrack(np.append(coords, idx), score, cls)
                for idx, (coords, score, cls) in enumerate(
                    zip(xywh, results.conf, results.cls, strict=True)
                )
            ]

    config = SimpleNamespace(
        track_high_thresh=confidence,
        track_low_thresh=0.1,
        new_track_thresh=confidence,
        track_buffer=30,
        match_thresh=0.8,
        fuse_score=True,
    )
    return LocalTracker(config, frame_rate=max(1, round(fps)))


@dataclass(slots=True)
class TrackHistory:
    first: int
    last: int
    hits: int = 0
    peak: float = 0
    votes: Counter = field(default_factory=Counter)

    trail: deque = field(default_factory=lambda: deque(maxlen=256))

    def update(self, frame: int, cls: int, score: float) -> None:
        self.hits += 1
        self.last = frame
        self.peak = max(score, self.peak)
        self.votes[cls] += score

    @property
    def cls(self) -> int:
        return self.votes.most_common(1)[0][0]


class Tracker:
    def __init__(self, confidence: float, fps: float, lost_seconds: float = 0.6) -> None:
        self.bridge = IdentityBridge(max(2, round(fps * lost_seconds)))
        self.engine = _new_tracker(confidence, fps)
        self.history: dict[int, TrackHistory] = {}
        self.frame = 0

    def update(self, detections: list[Object], shape: tuple[int, ...]) -> list[Object]:
        from ultralytics.engine.results import Boxes

        self.frame += 1
        rows = [[*d.box, d.confidence, d.cls] for d in detections]
        raw = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
        tracked = self.engine.update(Boxes(raw, shape[:2]))
        result = []
        for row in tracked:
            box = fit_box(row[:4], shape[1], shape[0])
            if box is None:
                continue
            track_id, score, cls = int(row[4]), round(float(row[5]), 5), int(row[6])
            result.append(Object(f"T{track_id}", cls, box, score, track_id=track_id))
        for obj in self.bridge.resolve(result, self.frame):
            history = self.history.setdefault(obj.track_id, TrackHistory(self.frame, self.frame))
            history.update(self.frame, obj.cls, obj.confidence)
            obj.cls = history.cls
            x, y, x2, y2 = obj.box
            history.trail.append([self.frame, round((x + x2) / 2, 1), round((y + y2) / 2, 1)])
        return result

    def counts(self) -> dict[str, int]:
        return dict(Counter(NAMES[LABELS[item.cls]] for item in self.history.values()).most_common())

    def export(self) -> list[dict]:
        return [
            {
                "id": f"T{k}",
                "class": LABELS[h.cls],
                "name": NAMES[LABELS[h.cls]],
                "first": h.first,
                "last": h.last,
                "hits": h.hits,
                "peak": h.peak,
                "trail": list(h.trail),
            }
            for k, h in self.history.items()
        ]
