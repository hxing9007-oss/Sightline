"""Rules are exercised over exact timestamped paths as well as the bundled real video."""

from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from visionlab.config import EVENT_TYPES, POLICY, EventRules, Region
from visionlab.events import EventDetector, IdentityBridge, summarize_events
from visionlab.library import StreamCollector
from visionlab.types import Object, TextEvidence

SHAPE = (100, 100, 3)
CENTER = Region(points=((0.3, 0), (0.7, 0), (0.7, 1), (0.3, 1)))


def obj(x, track=1, cls=41):
    return Object(f"T{track}", cls, (x - 5, 35, x + 5, 65), 0.9, track)


def events():
    return EventDetector(
        EventRules(
            regions=(CENTER,),
            confirm=2,
            lost_seconds=0.24,
            dwell_seconds=0.25,
            still_seconds=0.25,
            count_window=0.09,
            cooldown=0.15,
        )
    )


def test_all_event_types_thresholds_and_duration():
    engine = events()
    for n, x in enumerate((10, 10, 40, 42, 42, 42, 42, 42, 80, 80, 80, None, None, None, None)):
        engine.step([] if x is None else [obj(x)], SHAPE, n + 1, n * 0.1)
    assert set(engine.totals) == set(EVENT_TYPES)
    assert engine.totals["appear"] == engine.totals["enter"] == engine.totals["exit"] == 1
    counts = [e for e in engine.events if e["type"] == "count"]
    assert [(e["before"], e["after"]) for e in counts] == [(0, 1), (1, 0)]
    assert counts[0]["members"] == counts[0]["evidence"] == ["T1"]
    early = next(e for e in engine.events if e["type"] == "appear")
    assert early["frame"] == 2 and early["time_s"] == 0.1
    late = next(e for e in engine.events if e["type"] == "disappear")
    assert late["lost_s"] >= 0.24 and late["last_seen_s"] == 1
    assert all(e["duration_s"] >= 0.25 for e in engine.events if e["type"] in ("dwell", "stationary"))
    assert engine.export()["active_counts"] == []


def test_single_hit_occlusion_jitter_and_time_regression():
    e = events()
    for n, x in enumerate((50, None, 45, 45, None, 44, 82, 41, 80, 42)):
        e.step([obj(x)] if x else [], SHAPE, n + 1, n / 12)
    assert e.totals["appear"] == 1 and e.totals["enter"] == 1
    assert e.totals["exit"] == e.totals["disappear"] == 0
    assert e.totals["count"] == 1
    e.step([obj(46)], SHAPE, 11, 0.01)
    assert e.now == 0.75


def test_event_throttle_count_window_and_gate_by_class():
    e = EventDetector(
        EventRules(
            regions=(CENTER,),
            enabled=("enter", "count"),
            categories=("cup",),
            confirm=1,
            cooldown=0.8,
            count_window=0.2,
        )
    )
    for n, x in enumerate((40, 82, 41, 81, 41, 41, 42, 43, 44)):
        e.step([obj(x), obj(42, 9, 0)], SHAPE, n + 1, n * 0.11)
    assert e.totals == {"enter": 1, "count": 1}
    assert e.events[-1]["after"] == 1
    assert all(r["label"] == "cup" for r in e.events)
    off = EventDetector(EventRules(enabled=()))
    assert off.step([obj(50)], SHAPE, 1, 1.0) == []


@pytest.mark.parametrize(
    "cfg",
    [
        {"regions": [{"points": [[0, 0], [0, 0], [1, 1]]}]},
        {"regions": [{"points": [[0, 0], [1.2, 0], [1, 1]]}]},
        {"regions": [{"points": [[0, 0], [0.1, 0.1], [1, 1]]}]},
        {"regions": [{}, {}]},
        {"regions": [{"id": "bad id"}]},
        {"enabled": ["not_event"]},
        {"categories": ["bad_type"]},
        {"confirm": 0},
        {"cooldown": -1},
        {"lost_seconds": float("nan")},
        {"still_ratio": 1},
    ],
)
def test_invalid_rules(cfg):
    with pytest.raises(ValidationError):
        EventRules.model_validate(cfg)


def test_multiple_zones_are_independent():
    e = EventDetector(EventRules(regions=(CENTER, Region(id="R2")), confirm=1))
    e.step([obj(10)], SHAPE, 1, 0)
    e.step([obj(55)], SHAPE, 2, 0.1)
    assert [(v["target"], v["region"]) for v in e.events if v["type"] == "enter"] == [
        ("T1", "R2"),
        ("T1", "R1"),
    ]


def test_relink_short_id_switch_but_never_merge_or_guess():
    b = IdentityBridge(3)
    one = b.resolve([obj(50, 14)], 1)[0]
    two = b.resolve([obj(51, 99)], 3)[0]
    assert one.id == two.id == "T1" and two.evidence["tracker_id"] == 99
    assert b.transitions[0]["from"] == 14
    both = b.resolve([obj(50, 14), obj(52, 99)], 4)
    assert len({o.id for o in both}) == 2
    maybe = b.resolve([obj(51, 120)], 5)[0]
    assert maybe.id not in {o.id for o in both}
    late = b.resolve([obj(51, 130)], 9)[0]
    assert late.id != maybe.id


def test_event_summary_no_frame_calls_and_unknown_refs_are_rejected():
    detector = events()
    invoked = []

    def select(rows):
        invoked.append(len(rows))
        return [rows[0]["id"], rows[0]["id"]]

    assert summarize_events([], True, select)["calls"] == 0
    for f in range(15):
        detector.step([obj(41)], SHAPE, f, f * 0.12)
    assert not invoked
    result = summarize_events(detector.events, True, select)
    assert len(invoked) == len(result["ids"]) == 1 and result["status"] == "ok"
    assert result["lines"][0]["evidence"] == result["ids"][0]
    fallback = summarize_events(detector.events, True, lambda rows: ["untrusted"])
    assert fallback["status"] == "fallback" and "untrusted" not in str(fallback)
    assert summarize_events(detector.events, False, select)["calls"] == 0


def test_limits_and_report_keyframes_hide_normal_words(monkeypatch):
    img = np.full(SHAPE, 220, np.uint8)
    seen = []

    def record(frame, *args):
        seen.append(tuple(frame[50, 50].tolist()))
        return "preview"

    monkeypatch.setattr("visionlab.events.jpeg_string", record)
    e = EventDetector(EventRules(enabled=("appear",), confirm=1, lost_seconds=0.1))
    rows = [TextEvidence("O1", (40, 40, 60, 60), 0.9, [], False)]
    for f in range(POLICY.event_limit + 4):
        e.step([obj(40, f + 1)], SHAPE, f, f, img, rows)
    assert len(e.events) == POLICY.event_limit and e.export()["events_truncated"] == 4
    assert len(e.keyframes) == POLICY.event_images
    assert all(s == (31, 27, 24) for s in seen)
    assert img.min() == 220 and not rows[0].masked


def test_temporal_thinning_unique_tracks_and_late_frames():
    stream = StreamCollector()
    frame = np.full(SHAPE, 123, np.uint8)
    tracker = SimpleNamespace(frame=0, history={i: SimpleNamespace(hits=5) for i in range(1, 4)})
    for n in range(80):
        tracker.frame = n + 1
        scan = SimpleNamespace(objects=[obj(30, 1), obj(42, 2 if n < 75 else 3)])
        stream.observe(frame, scan, tracker, n * 0.5, True)
    assert len(stream.frames) == POLICY.video_samples
    assert min(stream.frames) == 1 and max(stream.frames) == 80
    assert "T3" in stream.seen
    assert all(row[1] in stream.frames for row in stream.seen.values())
