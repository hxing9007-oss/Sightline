"""Time-aware ROI rules. Pending transitions survive jitter, not long absences."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .catalog import NAMES
from .config import EVENT_NAMES, POLICY, EventRules
from .media import jpeg_string
from .types import Object, overlap


class IdentityBridge:
    """Recover an unambiguous recent handoff only, never merge two visible tracks."""

    def __init__(self, max_gap: int):
        self.gap = max_gap
        self.mapping = {}
        self.recent = {}
        self.next_id = 1
        self.transitions = []

    def resolve(self, objects, frame):
        self.recent = {k: v for k, v in self.recent.items() if frame - v[0] <= self.gap}
        active = {o.track_id for o in objects}
        # Keep one-to-one ownership even if an old track id resurfaces.
        used = {self.mapping[k] for k in active if k in self.mapping}
        for obj in sorted(objects, key=lambda x: -x.confidence):
            raw = obj.track_id
            if raw not in self.mapping:
                options = sorted(
                    (
                        (overlap(obj.box, box), ident)
                        for ident, (_, box, cls) in self.recent.items()
                        if ident not in used and cls == obj.cls
                    ),
                    reverse=True,
                )
                if (
                    options
                    and options[0][0] >= 0.52
                    and (len(options) < 2 or options[0][0] - options[1][0] >= 0.15)
                ):
                    score, ident = options[0]
                    old = next((k for k, v in self.mapping.items() if v == ident), None)
                    if old is not None:
                        del self.mapping[old]
                    self.transitions.append(
                        {"frame": frame, "from": old, "to": raw, "id": f"T{ident}", "iou": round(score, 3)}
                    )
                else:
                    ident = self.next_id
                    self.next_id += 1
                self.mapping[raw] = ident
                used.add(ident)
            stable = self.mapping[raw]
            self.recent[stable] = (frame, obj.box, obj.cls)
            obj.evidence["tracker_id"] = raw
            obj.track_id = stable
            obj.id = obj.stable_id = f"T{stable}"
        return objects


@dataclass
class Zone:
    inside: bool = False
    pending: int = 0
    since: float = 0.0
    dwell: bool = False
    still: bool = False
    still_since: float = 0.0
    anchor: tuple = (0.0, 0.0)
    fired: dict = field(default_factory=dict)


@dataclass
class Presence:
    first: float
    last: float
    obj: Object
    hits: int = 1
    confirmed: bool = False
    missing: int = 0
    zones: dict = field(default_factory=dict)


@dataclass
class Quantity:
    value: int = 0
    candidate: int = 0
    first: float = 0.0
    frames: int = 0
    updated: float = -1e9


class EventDetector:
    def __init__(self, rules: EventRules):
        self.rules = rules
        self.tracks: dict[str, Presence] = {}
        self.regions = {r.id: np.array(r.points, np.float32) for r in rules.regions}
        self.counts: dict[tuple, Quantity] = {}
        self.events = []
        self.keyframes = {}
        self.totals = Counter()
        self.frame = 0
        self.now = 0.0
        self.new = []
        self.sequence = 0

    def emit(self, kind, obj=None, region=None, duration=0.0, **extra):
        if kind not in self.rules.enabled:
            return
        self.sequence += 1
        self.totals[kind] += 1
        label = extra.pop("label", obj.label if obj else None)
        key = f"E{self.sequence}"
        item = {
            "id": key,
            "type": kind,
            "name": EVENT_NAMES[kind],
            "label": label,
            "class_name": NAMES.get(label, "全部"),
            "target": obj.id if obj else None,
            "region": region,
            "frame": self.frame,
            "time_s": round(self.now, 3),
            "duration_s": round(max(0, duration), 3),
            "box": obj.box if obj else None,
            "confidence": obj.confidence if obj else None,
            "evidence": [obj.id] if obj else [],
            "keyframe": self.frame,
            **extra,
        }
        self.new.append(item)
        self.events.append(item)
        if len(self.events) > POLICY.event_limit:
            self.events.pop(0)

    def _fire(self, z, kind, obj, region, duration=0):
        if self.now - z.fired.get(kind, -1e9) >= self.rules.cooldown:
            z.fired[kind] = self.now
            self.emit(kind, obj, region, duration)

    def _zone(self, track, zone, region, position, inside):
        now = self.now
        r = self.rules
        if inside != zone.inside:
            zone.pending += 1
            if zone.pending >= r.confirm:
                zone.pending = 0
                zone.inside = inside
                if inside:
                    zone.since = zone.still_since = now
                    zone.anchor = position
                    zone.dwell = zone.still = False
                    if track.confirmed:
                        self._fire(zone, "enter", track.obj, region)
                elif track.confirmed:
                    self._fire(zone, "exit", track.obj, region, now - zone.since)
        else:
            zone.pending = 0
        if not (track.confirmed and zone.inside and inside):
            return
        if not zone.dwell and now - zone.since >= r.dwell_seconds:
            zone.dwell = True
            self._fire(zone, "dwell", track.obj, region, now - zone.since)
        dx = position[0] - zone.anchor[0]
        dy = position[1] - zone.anchor[1]
        if dx * dx + dy * dy > r.still_ratio**2:
            zone.anchor = position
            zone.still_since = now
            zone.still = False
        elif not zone.still and now - zone.still_since >= r.still_seconds:
            zone.still = True
            self._fire(zone, "stationary", track.obj, region, now - zone.still_since)

    def _quantities(self):
        counts = Counter()
        members = {}
        for key, track in self.tracks.items():
            if not track.confirmed:
                continue
            for region, z in track.zones.items():
                if z.inside:
                    k = (region, track.obj.label)
                    counts[k] += 1
                    members.setdefault(k, []).append(key)
        for k in sorted(set(counts) | set(self.counts)):
            state = self.counts.setdefault(k, Quantity())
            value = counts[k]
            if state.candidate != value:
                state.candidate = value
                state.first = self.now
                state.frames = 0
            state.frames += 1
            if (
                value != state.value
                and state.frames >= self.rules.confirm
                and self.now - state.first >= self.rules.count_window
                and self.now - state.updated >= self.rules.cooldown
            ):
                self.emit(
                    "count",
                    region=k[0],
                    label=k[1],
                    before=state.value,
                    after=value,
                    delta=value - state.value,
                    members=members.get(k, [])[:100],
                    evidence=members.get(k, [])[:100],
                    duration=self.now - state.first,
                )
                state.value, state.updated = value, self.now

    def step(self, objects, shape, frame, timestamp, safe=None, texts=()):
        self.frame = frame
        self.now = max(self.now, float(timestamp))
        self.new = []
        if not self.rules.enabled:
            return []
        height, width = shape[:2]
        visible = set()
        for obj in objects:
            if self.rules.categories and obj.label not in self.rules.categories:
                continue
            if obj.id in visible:
                continue
            visible.add(obj.id)
            t = self.tracks.get(obj.id)
            if not t:
                self.tracks[obj.id] = t = Presence(self.now, self.now, obj)
            else:
                t.hits = (t.hits + 1) if not t.missing or t.confirmed else 1
                t.last, t.obj, t.missing = self.now, obj, 0
            if not t.confirmed and t.hits >= self.rules.confirm:
                t.confirmed = True
                self.emit("appear", obj, duration=self.now - t.first)
            x, y, x2, y2 = obj.box
            pos = ((x + x2) / (2 * width), (y + y2) / (2 * height))
            for region, poly in self.regions.items():
                z = t.zones.setdefault(region, Zone())
                self._zone(t, z, region, pos, cv2.pointPolygonTest(poly, pos, False) >= 0)
        for key in list(self.tracks):
            if key in visible:
                continue
            t = self.tracks[key]
            t.missing += 1
            for z in t.zones.values():
                z.pending = 0
            if not t.confirmed:
                del self.tracks[key]
            elif self.now - t.last >= self.rules.lost_seconds and t.missing >= self.rules.confirm:
                self.emit(
                    "disappear",
                    t.obj,
                    duration=t.last - t.first,
                    last_seen_s=round(t.last, 3),
                    lost_s=round(self.now - t.last, 3),
                )
                del self.tracks[key]
        self._quantities()
        if self.new and safe is not None:
            from .privacy import mask

            # The JSON report may be archived. Mask even non-sensitive OCR rows in its previews.
            still = mask(safe, [replace(t, masked=True) for t in texts if not t.masked]) if texts else safe
            self.keyframes[str(frame)] = jpeg_string(still, 480, 77)
            if len(self.keyframes) > POLICY.event_images:
                self.keyframes.pop(next(iter(self.keyframes)))
        return self.new

    def export(self):
        return {
            "events": self.events,
            "event_totals": dict(self.totals),
            "keyframes": self.keyframes,
            "events_truncated": max(0, self.sequence - len(self.events)),
            "active_counts": [
                {"region": r, "label": label, "count": s.value}
                for (r, label), s in self.counts.items()
                if s.value
            ],
        }


def summarize_events(events, enabled, ask=None):
    """Constrain generation to event IDs, then render factual summaries deterministically."""
    from .reasoning import event_selection

    status = "disabled" if not enabled else "no_events"
    chosen = []
    seen = set()
    for event in sorted(
        events,
        key=lambda e: (e["type"] in ("dwell", "stationary", "exit", "disappear", "count"), e["time_s"]),
        reverse=True,
    ):
        marker = (event["type"], event["region"], event["label"])
        if marker not in seen:
            chosen.append(event)
            seen.add(marker)
        if len(chosen) >= 18:
            break
    original = {e["id"]: e for e in chosen}
    refs = list(original)[:5]
    if enabled and chosen:
        try:
            proposal = (ask or event_selection)(chosen)
            if not proposal or any(k not in original for k in proposal):
                raise ValueError("unknown evidence")
            refs = list(dict.fromkeys(proposal))[:5]
            status = "ok"
        except Exception:
            status = "fallback"

    def describe(e):
        obj = e["class_name"] + " " + (e["target"] or "")
        when = f"{e['time_s']:.2f} 秒"
        region = e["region"] or "画面"
        if e["type"] == "count":
            return f"{when}，{region} 内{obj.strip()}数量从 {e['before']} 变为 {e['after']}。"
        duration = f"（持续 {e['duration_s']:.1f} 秒）" if e["duration_s"] >= 0.1 else ""
        return f"{when}，{region} · {obj} {e['name']}{duration}。"

    return {
        "status": status,
        "ids": refs,
        "lines": [{"evidence": k, "text": describe(original[k])} for k in refs],
        "calls": int(enabled and bool(chosen)),
    }
