"""Evidence fusion, abstention, and bounded, geometry-preserving second look."""

from __future__ import annotations

import copy
import json
from bisect import bisect_right
from dataclasses import asdict, replace
from time import perf_counter

import cv2

from .assets import CLIP, YOLO
from .catalog import LABELS, TERMS
from .config import PACKAGE, POLICY, Options, PrivacyError, VisionError
from .embedding import ClipClassifier
from .privacy import mask
from .quality import assess, enhance
from .types import Object, Scan, area, fit_box, intersection, overlap

# Semantically adjacent families provide extra subtype prompts when the original parent is disputed.
FAMILIES = (
    ("cup", "bottle", "bowl", "vase", "wine glass", "potted plant"),
    ("laptop", "keyboard", "tv", "cell phone", "mouse", "book", "remote"),
    ("handbag", "backpack", "suitcase"),
    ("car", "truck", "bus", "train"),
)


def _tables():
    try:
        source = json.loads((PACKAGE / "calibration.json").read_text(encoding="utf8"))
        if source["detector_sha"] == YOLO.digest and source["clip_sha"] == CLIP.digest:
            return source
    except (OSError, ValueError, KeyError):
        pass
    return {}


TABLES = _tables()


def reliability(key, value):
    if TABLES:
        rec = TABLES[key]
        return rec["reliability"][bisect_right(rec["edges"], value)]
    # Conservative tiers for custom installations without matched calibration data.
    if key == "detector":
        return (0.30, 0.50, 0.70, 0.87)[bisect_right((0.35, 0.50, 0.75), value)]
    return (0.3, 0.55, 0.76)[bisect_right((0.01, 0.035), value)]


def evaluate(obj: Object, texts, quality, expect_clip: bool):
    ref = {t.id: t for t in texts}
    terms = [ref[k] for k in obj.text if k in ref and not ref[k].masked and not ref[k].kinds]
    keywords = [{"id": t.id, "terms": t.terms, "score": t.score, "supports": t.supports} for t in terms]
    support = {label for row in terms for label in row.supports}
    ocr_agrees = obj.label in support
    conflict = bool(support and not ocr_agrees and obj.label in TERMS)
    rel = reliability("detector", obj.confidence)
    clip = obj.clip
    visual = 0.0
    align = False
    if clip and clip.score >= POLICY.clip_cosine:
        visual = reliability("clip_margin", clip.margin)
        align = clip.state == "aligned"
    # OCR confidence controls whether a recognized whitelist concept is admitted. It is
    # not treated as a probability that an object has that class.
    reliability_tier = max((1 if (t.score or 0) >= 0.9 else 0.55 for t in terms), default=0.0)
    q = quality.get("quality_index", 1.0)
    size = min(1.0, area(obj.box) / 2304)
    wd = 1.0 + 0.55 * size
    wc = (0.4 + 0.55 * q) * size if align or (clip and clip.state == "conflict") else 0
    wt = 0.5 * reliability_tier if ocr_agrees or conflict else 0.0
    support_score = (
        wd * rel + wc * (visual if align else 1.0 - visual) + wt * (0.92 if ocr_agrees else 0.08)
    ) / (wd + wc + wt)
    support_score *= 0.82 + 0.18 * q
    reasons = []
    if obj.confidence < POLICY.min_detector and not (align and visual >= 0.75 and support_score >= 0.64):
        reasons.append("检测置信度偏低")
    if area(obj.box) < POLICY.min_area:
        reasons.append("目标区域过小")
    if clip and clip.state == "conflict":
        reasons.append("CLIP 类别不一致")
    if conflict:
        reasons.append("文字线索与类别不一致")
    if support_score < POLICY.fusion_min:
        reasons.append("联合证据偏弱")
    if expect_clip and obj.confidence < 0.65 and not (align or ocr_agrees):
        reasons.append("缺少独立佐证")
    if q < 0.24 and not (align or ocr_agrees) and obj.confidence < 0.84:
        reasons.append("图像质量不足")
    obj.warnings = list(dict.fromkeys(reasons))
    return {
        "label": obj.label,
        "name": obj.name,
        "box": obj.box,
        "confidence": obj.confidence,
        "sources": ["YOLO11n"] + (["CLIP"] if obj.clip else []) + (["RapidOCR"] if terms else []),
        "clip": asdict(clip) if clip else None,
        "ocr": keywords,
        "reliability": {
            "detector": rel,
            "clip_margin": visual,
            "ocr_tier": reliability_tier,
            "quality": q,
            "calibration": TABLES.get("images", 0),
        },
        "weights": {"detector": round(wd, 3), "clip": round(wc, 3), "text": round(wt, 3)},
        "score": round(support_score, 4),
        "reasons": obj.warnings.copy(),
    }


def _local_review(engine, frame, scan, obj, options, attempt):
    h, w = frame.shape[:2]
    box = obj.box
    pad = max(12, int(max(box[2] - box[0], box[3] - box[1]) * (0.20 if attempt == 1 else 0.42)))
    left, top, right, bottom = fit_box(box, w, h, pad)
    roi = frame[top:bottom, left:right]
    factor = min(3.0, 640 / max(roi.shape[:2]))
    crop = cv2.resize(
        roi, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC if factor > 1 else cv2.INTER_AREA
    )
    patch, ops = enhance(crop, assess(crop), local=True)
    sx, sy = patch.shape[1] / (right - left), patch.shape[0] / (bottom - top)

    def project(b):
        return fit_box((b[0] / sx + left, b[1] / sy + top, b[2] / sx + left, b[3] / sy + top), w, h)

    local = options.model_copy(update={"confidence": 0.15, "reviews": 0, "adaptive": False})
    calls = scan.route["calls"]
    calls["yolo"] = calls.get("yolo", 0) + 1
    found, _ = engine._objects(patch, local, False)
    geo = [(overlap(project(o.box), box), o) for o in found if project(o.box)]
    geo = [(iou, o) for iou, o in geo if iou >= 0.4]
    geo.sort(key=lambda r: r[0] * r[1].confidence, reverse=True)
    chosen = geo[0][1] if geo else None
    trial = copy.deepcopy(obj)
    trial.evidence = {}
    if chosen:
        trial.cls = chosen.cls
        trial.confidence = chosen.confidence
    reasons = []
    if options.ocr != "off":
        # Re-read only the already protected crop. Never copy arbitrary recognized strings.
        calls["ocr"] = calls.get("ocr", 0) + 1
        patch, extra = engine._protect(patch, local.model_copy(update={"faces": False}))
        for row in extra:
            mapped = project(row.box)
            if not mapped or (
                not row.masked and intersection(mapped, obj.box) / max(1, area(mapped)) < POLICY.ocr_overlap
            ):
                continue
            if any(overlap(mapped, t.box) > 0.55 and t.masked == row.masked for t in scan.texts):
                continue
            if not row.masked and not row.terms:
                continue
            row = replace(row, id=f"O{1 + sum(t.id.startswith('O') for t in scan.texts)}", box=mapped)
            if row.masked:
                frame[top:bottom, left:right] = mask(frame, [row])[top:bottom, left:right]
            elif options.ocr == "all_text":
                continue
            else:
                row.owner = obj.id
                trial.text.append(row.id)
            scan.texts.append(row)
    trial.clip = None
    candidates = [obj.label] + [o.label for _, o in geo]
    if obj.clip:
        candidates.extend(c["label"] for c in obj.clip.candidates)
    candidates.extend(v for t in scan.texts if t.id in trial.text for v in t.supports)
    for family in FAMILIES:
        if obj.label in family or trial.label in family:
            candidates.extend(family)
    candidates = list(dict.fromkeys(v for v in candidates if v in LABELS))[:16]
    expanded = []
    if scan.route["clip"]:
        inner = fit_box(
            ((box[0] - left) * sx, (box[1] - top) * sy, (box[2] - left) * sx, (box[3] - top) * sy),
            patch.shape[1],
            patch.shape[0],
            pad=6 + attempt * 4,
        )
        if inner:
            alt = Object(obj.id, trial.cls, inner, trial.confidence)
            with engine._locks["clip"]:
                calls["clip"] = calls.get("clip", 0) + 1
                model = engine._get("clip", ClipClassifier)
                expanded = model.review(patch, alt, candidates)
            trial.clip = alt.clip
    evaluation = evaluate(trial, scan.texts, scan.quality, scan.route["clip"])
    strong_clip = bool(
        trial.clip and trial.clip.state == "aligned" and trial.clip.margin >= POLICY.review_clip_margin
    )
    if (
        expanded
        and expanded[0]["label"] != trial.label
        and trial.clip
        and trial.clip.detail_score is not None
        and expanded[0]["cosine"] >= trial.clip.detail_score + POLICY.fine_margin
    ):
        trial.clip.detail_supported = False
        evaluation["clip"]["detail_supported"] = False
        if not strong_clip:
            reasons.append("扩展细分类存在分歧")
    changed = trial.cls != obj.cls
    agreement = any(trial.label in text["supports"] for text in evaluation["ocr"])
    if changed and not (chosen and strong_clip and trial.confidence >= 0.65):
        reasons.append("替代类别没有独立证据")
    if not chosen:
        reasons.append("未重新定位原目标")
    elif geo[0][0] < (POLICY.review_relabel_iou if changed else POLICY.review_iou):
        reasons.append("复核框与原位置重叠不足")
    if not (strong_clip or agreement) and (
        obj.confidence < POLICY.min_detector
        or trial.confidence < POLICY.review_detector_only
        or not geo
        or geo[0][0] < POLICY.review_relabel_iou
    ):
        reasons.append("裁剪提分缺少独立佐证")
    if obj.confidence < POLICY.review_initial_floor and not (strong_clip and trial.confidence >= 0.75):
        reasons.append("原始检测过弱，保留待确认")
    if evaluation["score"] < POLICY.review_min:
        reasons.append("复核联合证据不足")
    if obj.clip and obj.clip.state == "conflict" and not (chosen and strong_clip):
        reasons.append("初始类别冲突未解除")
    trial.warnings = list(dict.fromkeys([*trial.warnings, *reasons]))
    evaluation["reasons"] = trial.warnings[:]
    for clip in (obj.clip, trial.clip):
        if clip:
            candidates.extend(v["label"] for v in clip.candidates)
    candidates.extend(v for t in evaluation["ocr"] for v in t["supports"])
    evaluation.update(
        {
            "attempt": attempt,
            "crop": [left, top, right, bottom],
            "operations": ops,
            "candidates": list(dict.fromkeys(v for v in candidates if v in LABELS))[:12],
            "redetection_iou": round(geo[0][0], 3) if geo else None,
            "redetected": bool(chosen),
            "redetection_box": project(chosen.box) if chosen else None,
            "expanded_subtypes": expanded,
        }
    )
    return trial, evaluation


def fuse(engine, frame, scan: Scan, options: Options):
    limit = min(scan.route["crop_limit"], POLICY.max_review_objects)
    reviewed = 0
    attempts = 0
    for obj in scan.objects:
        initial = evaluate(obj, scan.texts, scan.quality, scan.route["clip"])
        best = initial
        history = []
        if obj.warnings and scan.route["reviews"] and reviewed < limit:
            reviewed += 1
            for n in range(1, scan.route["reviews"] + 1):
                started = perf_counter()
                attempts += 1
                try:
                    trial, evaluation = _local_review(engine, frame, scan, obj, options, n)
                except PrivacyError:
                    raise
                except (VisionError, RuntimeError, ImportError, OSError, ValueError, MemoryError) as exc:
                    history.append({"attempt": n, "error": type(exc).__name__, "accepted": False})
                    scan.notes.append(f"{obj.id} 复核失败，保留待确认状态。")
                    break
                evaluation["ms"] = round(1000 * (perf_counter() - started), 2)
                accepted = not trial.warnings and evaluation["score"] >= POLICY.review_min
                evaluation["accepted"] = accepted
                history.append(evaluation)
                if accepted:
                    obj.cls, obj.confidence, obj.clip, obj.text = (
                        trial.cls,
                        trial.confidence,
                        trial.clip,
                        trial.text,
                    )
                    obj.warnings = []
                    best = evaluation
                    break
        obj.evidence = {
            **({"tracker_id": obj.evidence["tracker_id"]} if "tracker_id" in obj.evidence else {}),
            "initial": initial,
            "review_limited": bool(obj.warnings and not history and scan.route["reviews"]),
            "attempts": history,
            "final": {
                "status": "pending" if obj.warnings else "confirmed",
                "label": None if obj.warnings else obj.label,
                "name": "待确认" if obj.warnings else obj.name,
                "score": best["score"],
                "sources": best["sources"],
                "reasons": obj.warnings.copy(),
                "ocr": best["ocr"],
            },
        }
    scan.route["calls"]["reviews"] = attempts
    if not scan.objects:
        scan.notes.append("未获得可定位的目标，无法判断画面中物品是否存在。")
