"""Evidence calibration, routing, failures and image perturbations."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from visionlab import fusion, runtime
from visionlab.catalog import LABELS
from visionlab.config import POLICY, Options, PrivacyError, VisionError
from visionlab.embedding import ClipClassifier
from visionlab.pipeline import Engine
from visionlab.privacy import RawLine, Reader, associate, protect_lines
from visionlab.quality import assess, compare_views, enhance
from visionlab.reasoning import model_context
from visionlab.robustness import STRESS, degrade
from visionlab.runtime import MetadataCache, Scheduler
from visionlab.types import Object, Scan, Similarity


def random_image():
    return np.random.default_rng(43).integers(0, 255, (160, 240, 3), np.uint8)


def cup(score=0.91):
    return Object("D1", LABELS.index("cup"), (30, 20, 140, 140), score)


def clip(state="aligned"):
    name = "cup" if state == "aligned" else "bottle"
    return Similarity(name, name, 0.32, 0.045, 0.3, state, candidates=[{"label": name, "cosine": 0.32}])


def test_matched_calibration_bins_are_monotonic():
    assert fusion.TABLES["images"] >= 100
    assert len(set(fusion.TABLES["ids"])) == fusion.TABLES["images"]
    for k in ("detector", "clip_margin"):
        table = fusion.TABLES[k]
        assert sorted(table["reliability"]) == table["reliability"]
        assert all(0 <= v <= 1 for v in table["reliability"])
        assert fusion.reliability(k, 0) != fusion.reliability(k, 1)
        assert sum(n for _, n in table["hits_n"]) > 500
    assert fusion.reliability("detector", 0.52) != 0.52


def test_ocr_score_is_a_gate_not_comparable_to_yolo():
    obj = cup()
    obj.clip = clip()
    text = protect_lines([RawLine((40, 35, 130, 77), "coffee", 0.94)], "sensitive")
    associate([obj], text)
    e = fusion.evaluate(obj, text, {"quality_index": 1}, True)
    assert not e["reasons"] and e["weights"]["text"] > 0
    assert "RapidOCR" in e["sources"]
    text[0].masked = True
    hidden = fusion.evaluate(obj, text, {"quality_index": 0.25}, True)
    assert not hidden["ocr"] and not hidden["weights"]["text"]
    assert hidden["weights"]["clip"] < e["weights"]["clip"] and hidden["score"] < e["score"]


def test_true_contradiction_gets_no_claim():
    obj = cup()
    obj.clip = clip("conflict")
    evaluation = fusion.evaluate(obj, [], {}, True)
    assert "CLIP 类别不一致" in evaluation["reasons"]
    assert not model_context(Scan([obj], [], {}, 240, 160, "cpu"))["objects"]


@pytest.mark.parametrize(
    "task,models",
    [
        ("detect", (False, "off", False)),
        ("auto", (True, "sensitive", True)),
        ("text", (False, "sensitive", False)),
        ("fine", (True, "sensitive", False)),
        ("organize", (True, "sensitive", True)),
    ],
)
def test_scheduler_branches(task, models):
    opt = Options(task=task, reviews=2)
    plan = Scheduler.plan(opt, {"flags": ["光照不足"]}, False, {"ram_free_mb": 512})
    assert (plan["clip"], plan["ocr"], plan["llm"]) == models
    assert plan["reviews"] == (0 if task == "detect" else 1)
    assert plan["crop_limit"] == 4 and plan["memory_limited"]
    assert not Scheduler.plan(opt, {"flags": ["边缘模糊"]}, True, {"ram_free_mb": 4096})["adaptive"]


def test_confidence_changes_routing():
    scan = Scan([Object("D1", 0, (5, 5, 110, 130), 0.95)], [], {}, 240, 160, "cpu")
    scan.route = Scheduler.plan(Options(), {}, False, {"ram_free_mb": 2048})
    assert not Scheduler.select_crops(scan)
    scan.objects[0].confidence = 0.41
    assert Scheduler.select_crops(scan)[0].id == "D1"


@pytest.mark.parametrize(
    ("ram_free_mb", "budget"),
    [(POLICY.low_memory_mb, 2), (POLICY.low_memory_mb - 1, 1)],
)
def test_fusion_unknown_after_bounded_retry(monkeypatch, ram_free_mb, budget):
    # Exercise both sides of the resource gate independently of other desktop applications.
    monkeypatch.setattr("visionlab.pipeline.resources", lambda: {"ram_free_mb": ram_free_mb})
    engine = Engine()
    monkeypatch.setattr(
        engine, "_objects", lambda f, o, t: ([cup(0.39)], "cpu") if o.confidence > 0.15 else ([], "cpu")
    )
    opts = Options(task="fine", reviews=2, ocr="off", clip=False, adaptive=False, cache=False)
    frame = random_image()
    saved = frame.copy()
    r = engine.image(frame, opts).report
    evidence = r["objects"][0]["evidence"]
    assert r["route"]["reviews"] == budget
    assert r["route"]["memory_limited"] is (budget == 1)
    assert len(evidence["attempts"]) == budget
    assert evidence["final"]["status"] == "pending" and evidence["final"]["label"] is None
    assert evidence["initial"]["reasons"] and r["decision"]["facts"] == []
    assert all("bottle" in v["candidates"] and not v["accepted"] for v in evidence["attempts"])
    assert r["route"]["calls"]["yolo"] == budget + 1
    assert np.array_equal(saved, frame)


def test_expanded_candidate_family_controls_attribute(monkeypatch):
    model = ClipClassifier.__new__(ClipClassifier)
    from visionlab.catalog import FINE

    total = len(LABELS)
    model.ranges = {}
    for key, details in FINE.items():
        model.ranges[key] = slice(total, total + len(details))
        total += len(details)
    row = np.zeros(total, np.float32)
    row[LABELS.index("cup")] = 0.30
    row[model.ranges["bottle"].start] = 0.31
    row[model.ranges["cup"].start] = 0.25
    monkeypatch.setattr(model, "_scores", lambda frame, objects: row[None])
    o = cup()
    result = model.review(random_image(), o, ["bottle"])
    assert result[0]["label"] == "bottle" and result[0]["tested"] == len(FINE["bottle"])
    assert o.clip.state == "aligned"


def test_geometry_and_independent_cue_required_for_relabel(monkeypatch):
    engine = Engine()
    obj = cup(0.48)
    obj.clip = clip("conflict")
    opts = Options(ocr="off", reviews=1)
    other = LABELS.index("bottle")

    def detect(frame, opts, tracking):
        # The first review pads the object by 24 and zooms by 3.
        return [Object("D1", other, (72, 60, 402, 420), 0.91)], "cpu"

    monkeypatch.setattr(engine, "_objects", detect)

    def classify(frame, alt, candidates):
        alt.clip = clip()
        alt.clip.label = "bottle"
        return []

    engine.models["clip"] = SimpleNamespace(review=classify)
    scan = Scan([obj], [], {}, 240, 160, "cpu")
    scan.route = Scheduler.plan(opts, {}, False, {"ram_free_mb": 2048})
    fusion.fuse(engine, random_image(), scan, opts)
    assert obj.evidence["attempts"][0]["accepted"]
    assert obj.label == "bottle" and obj.evidence["initial"]["label"] == "cup"
    assert obj.evidence["attempts"][0]["redetection_iou"] > 0.95


def test_fallback_cpu_and_release(monkeypatch):
    class Detector:
        def __init__(self, device):
            if device == "cuda":
                raise RuntimeError("simulated GPU failure")
            self.device = device

    monkeypatch.setattr(runtime, "TorchDetector", Detector)
    monkeypatch.setattr(runtime, "detect", lambda *args: [cup()])
    e = Engine()
    result = e.image(random_image(), Options(backend="torch", device="cuda", task="detect"))
    assert result.report["route"]["fallbacks"] and result.report["device"] == "cpu"
    assert "torch/cpu" in e.status()["models"] and e.cache.stats()["items"] == 0
    assert e.release("detector") == ["torch/cpu"]
    with pytest.raises(VisionError):
        e.release("invalid")


def test_exact_metadata_cache_defensive_copy_and_expiry(monkeypatch):
    t = [0.0]
    monkeypatch.setattr(runtime, "monotonic", lambda: t[0])
    cache = MetadataCache(limit=2, ttl=10)
    source = [{"x": 1}]
    cache.put(1, source)
    source[0]["x"] = 4
    cache.get(1)[0]["x"] = 7
    assert cache.get(1)[0]["x"] == 1
    cache.put(2, [])
    cache.put(3, [])
    assert cache.get(1) is None
    t[0] = 10.5
    assert cache.get(2) is None


def test_image_cache_scoped_by_privacy_and_content(monkeypatch):
    e = Engine()
    calls = []

    def fake(*args):
        calls.append(1)
        return [cup()], "cpu"

    monkeypatch.setattr(e, "_objects", fake)
    frame = random_image()
    opts = Options(ocr="off", llm=False, clip=False, adaptive=False, reviews=0)
    a = e.image(frame, opts)
    a.report["objects"][0]["name"] = "changed"
    b = e.image(frame, opts)
    assert b.report["objects"][0]["name"] != "changed"
    assert b.report["route"]["enrichment_cache"] == "hit"
    assert len(calls) == 1
    frame[0, 0, 0] ^= 1
    e.image(frame, opts)
    e.models["ocr"] = lambda f, m: protect_lines([RawLine((40, 55, 74, 80), "Phone: 13800000000", 0.99)], m)
    c = e.image(frame, opts.model_copy(update={"ocr": "sensitive"}))
    assert len(calls) == 3 and c.report["counts"]["redacted"] == 1
    assert (c.frame[65, 60] == [31, 27, 24]).all() and "13800000000" not in str(e.cache.data)


def test_quality_and_raw_retention():
    img = np.full((320, 320, 3), 33, np.uint8)
    raw = img.copy()
    q = assess(img)
    assert set(q["flags"]) >= {"光照不足", "对比度低", "边缘模糊"}
    enhanced, ops = enhance(img, q)
    assert "亮度校正" in ops and enhanced.mean() > img.mean()
    assert np.array_equal(img, raw)
    assert compare_views([cup(0.92)], [])["selected"] == "original"
    assert compare_views([cup(0.42)], [cup(0.90)])["selected"] == "enhanced"
    assert assess(random_image())["noise"] > POLICY.max_noise


@pytest.mark.parametrize("kind", list(STRESS))
def test_distortion_levels_are_distinct_and_deterministic(kind):
    img = random_image()
    saved = img.copy()
    levels = [degrade(img, kind, strength, 42, [(0, (25, 10, 200, 110))]) for strength in STRESS[kind]]
    assert all(x.shape == img.shape and x.dtype == img.dtype for x in levels)
    assert len({x.tobytes() for x in levels}) == 3 and np.array_equal(img, saved)
    assert np.array_equal(levels[0], degrade(img, kind, STRESS[kind][0], 42, [(0, (25, 10, 200, 110))]))


def test_split_mail_fragment_masks_both_boxes():
    rows = protect_lines(
        [RawLine((10, 25, 68, 38), "邮箱：a@example", 0.94), RawLine((66, 25, 108, 38), ".invalid", 0.67)],
        "sensitive",
    )
    assert all(row.masked and "邮箱" in row.kinds for row in rows)


def test_small_text_rescan_and_privacy_fail_closed():
    def local_ocr(image, **kw):
        if kw["use_cls"]:
            return [[[(20, 10), (60, 10), (60, 23), (20, 23)], "姓名：测试", 0.96]], None
        return [[[(15, 80), (108, 80), (108, 105), (15, 105)], "Phone: 13800000000", 0.95]], None

    reader = Reader.__new__(Reader)
    reader.engine = local_ocr
    image = np.zeros((300, 300, 3), np.uint8)
    found = reader(image, "sensitive")
    assert len(found) == 2 and "小字复核" in found[-1].kinds and found[-1].masked
    assert found[-1].box[1] < 45 and found[0].id != found[1].id
    e = Engine()
    e.models["ocr"] = lambda *a: (_ for _ in ()).throw(cv2.error("do not echo"))
    with pytest.raises(PrivacyError, match="隐私识别失败"):
        e._protect(image, Options())
