"""Selective prediction on a held-out, fixed COCO slice. No training or score fitting."""

from __future__ import annotations

from collections import Counter

from .catalog import LABELS
from .config import Options, VisionError
from .evaluation import match, metrics, ratio, summarize_ms
from .fusion import TABLES
from .lab_data import coco_examples
from .types import Object


def run(engine, n, progress):
    opts = Options(
        task="auto",
        backend="onnx",
        device="cpu",
        confidence=0.35,
        ocr="sensitive",
        llm=False,
        adaptive=False,
        reviews=1,
        cache=False,
    )
    samples = []
    totals = {step: Counter() for step in ("detector", "initial", "reviewed")}
    reasons = Counter()
    latencies = []
    for i, item in enumerate(coco_examples(1100, n)):
        if i % 3 == 0:
            progress(i, n, "融合、复核与标注匹配")
        if item.id in TABLES.get("ids", ()):
            raise VisionError("评测集与校准集重叠，已中止。")
        report = engine.image(item.frame, opts).report
        if report["route"]["fallbacks"] or report["route"]["backend"] != "onnx":
            raise VisionError("评测过程中发生降级，已中止以保持同一配置。")
        latencies.append(report["timings_ms"]["total"])
        stages = {step: [] for step in totals}
        trials = []
        for obj in report["objects"]:
            evidence = obj["evidence"]
            first, final = evidence["initial"], evidence["final"]
            raw = Object(obj["id"], LABELS.index(first["label"]), first["box"], first["confidence"])
            stages["detector"].append(raw)
            if not first["reasons"]:
                stages["initial"].append(raw)
            if obj["verified"]:
                stages["reviewed"].append(Object(obj["id"], obj["cls"], obj["box"], obj["confidence"]))
            reasons.update(first["reasons"])
            trials.append(
                {
                    "id": obj["id"],
                    "initial": first["label"],
                    "initial_score": first["score"],
                    "attempts": [
                        {
                            k: step.get(k)
                            for k in (
                                "label",
                                "confidence",
                                "redetection_iou",
                                "reasons",
                                "score",
                                "accepted",
                                "error",
                            )
                        }
                        for step in evidence["attempts"]
                    ],
                    "reason": first["reasons"],
                    "reviewed": bool(evidence["attempts"]),
                    "final": final["label"],
                    "review_ms": sum(r.get("ms", 0) for r in evidence["attempts"]),
                }
            )
        row = {"id": item.id, "gt": len(item.labels), "trials": trials, "timings_ms": report["timings_ms"]}
        for step, boxes in stages.items():
            vals = match(boxes, item.labels, 0.5)
            row[step] = metrics(*vals)
            totals[step].update(dict(zip(("tp", "fp", "fn"), vals, strict=True)))
        samples.append(row)
    measured = {}
    count = sum(len(s["trials"]) for s in samples)
    for step, counts in totals.items():
        measured[step] = metrics(counts["tp"], counts["fp"], counts["fn"])
        measured[step].update(
            published=counts["tp"] + counts["fp"], coverage=ratio(counts["tp"] + counts["fp"], count)
        )
    trials = [x for s in samples for x in s["trials"]]
    reviewed = [t for t in trials if t["reviewed"]]
    accepted = [t for t in reviewed if t["final"]]
    return {
        "dataset": "COCO val2017 sorted offset 1100",
        "images": n,
        "options": opts.model_dump(mode="json"),
        "metric": "same proposals; class-aware score-greedy one-to-one IoU>=.50, exclude crowd GT; pending labels excluded from predictions, remain in GT denominator",
        "summary": measured,
        "calibration_images": TABLES.get("images", 0),
        "initial_reasons": dict(reasons),
        "reviewed": len(reviewed),
        "accepted": len(accepted),
        "relabeled": sum(t["initial"] != t["final"] for t in accepted),
        "recovered_tp": measured["reviewed"]["tp"] - measured["initial"]["tp"],
        "added_fp": measured["reviewed"]["fp"] - measured["initial"]["fp"],
        "total_ms": summarize_ms(latencies),
        "review_ms": summarize_ms([r["review_ms"] for r in reviewed]),
        "samples": samples,
    }
