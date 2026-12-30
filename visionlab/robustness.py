"""Real, paired evaluations across deterministic image degradations on annotated COCO."""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from time import perf_counter

import cv2
import numpy as np

from .catalog import LABELS
from .config import Options
from .detection import decode, letterbox
from .evaluation import match, metrics, ratio, summarize_ms
from .lab_data import aligned, coco_examples
from .quality import assess, compare_views, enhance

STRESS = {
    "blur": (1.0, 2.0, 3.5),
    "dark": (0.62, 0.36, 0.16),
    "noise": (8.0, 20.0, 38.0),
    "occlusion": (0.10, 0.24, 0.4),
    "compression": (54, 24, 7),
    "resolution": (0.65, 0.38, 0.18),
}


def degrade(frame, kind, strength, seed, labels):
    rng = np.random.default_rng(seed)
    h, w = frame.shape[:2]
    if kind == "clean":
        return frame.copy()
    if kind == "blur":
        return cv2.GaussianBlur(frame, (0, 0), strength)
    if kind == "dark":
        return cv2.convertScaleAbs(frame, alpha=strength)
    if kind == "noise":
        return np.clip(frame.astype(np.float32) + rng.normal(0, strength, frame.shape), 0, 255).astype(
            np.uint8
        )
    if kind == "compression":
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(strength)])
        if not ok:
            raise ValueError("jpeg encoding failed")
        return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    if kind == "resolution":
        small = cv2.resize(
            frame, (max(1, round(w * strength)), max(1, round(h * strength))), interpolation=cv2.INTER_AREA
        )
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if kind == "occlusion":
        out = frame.copy()
        for _, (x, y, r, b) in labels:
            width = max(1, round((r - x) * strength))
            mid = (x + r) // 2
            out[y:b, max(x, mid - width // 2) : min(r, mid - width // 2 + width)] = 114
        return out
    raise ValueError("unknown condition")


class DetectionMetrics:
    def __init__(self):
        self.images = []
        self.gt = []
        self.results = []
        self.tpfpfn = np.zeros(3, dtype=int)
        self.correct = self.matched = 0
        self.elapsed = []

    def add(self, sample, objects, ms):
        h, w = sample.frame.shape[:2]
        self.images.append({"id": sample.id, "height": h, "width": w})
        self.gt.extend(sample.annotations)
        self.cats = sample.cats
        for obj in objects:
            x, y, r, b = obj.box
            self.results.append(
                {
                    "image_id": sample.id,
                    "category_id": self.cats[obj.cls],
                    "score": obj.confidence,
                    "bbox": [x, y, r - x, b - y],
                }
            )
        visible = [o for o in objects if o.confidence >= 0.35]
        self.tpfpfn += match(visible, sample.labels)
        for obj, gt in aligned(visible, sample.labels):
            if gt is not None:
                self.matched += 1
                self.correct += int(obj.cls == gt)
        self.elapsed.append(ms)

    def report(self):
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        with redirect_stdout(io.StringIO()):
            truth = COCO()
            truth.dataset = {
                "images": self.images,
                "annotations": self.gt,
                "categories": [{"id": k, "name": name} for k, name in zip(self.cats, LABELS, strict=True)],
            }
            truth.createIndex()
            if self.results:
                pred = truth.loadRes(self.results)
            else:
                pred = COCO()
                pred.dataset = {**truth.dataset, "annotations": []}
                pred.createIndex()
            evaluation = COCOeval(truth, pred, "bbox")
            evaluation.evaluate()
            evaluation.accumulate()
            evaluation.summarize()
        return {
            **metrics(*self.tpfpfn.tolist()),
            "map": round(float(evaluation.stats[0]), 6),
            "ap50": round(float(evaluation.stats[1]), 6),
            "matched": self.matched,
            "correct": self.correct,
            "classification_accuracy": ratio(self.correct, self.matched),
            **summarize_ms(self.elapsed),
        }


def run(engine, n, progress):
    from .detection import automatic_device

    device = automatic_device("torch")
    opts = Options(
        backend="torch",
        device=device,
        confidence=0.35,
        iou=0.55,
        ocr="off",
        clip=False,
        llm=False,
        cache=False,
    )
    examples = list(coco_examples(0, n))
    # Warm up the selected detector once and reuse the same NMS for both arms.
    _, device = engine._objects(examples[0].frame, opts, False)
    device = device.split(":")[0]
    primary = getattr(engine._local, "backend", opts.backend)

    def predict(frame):
        with engine._locks["detector"]:
            net = engine._detector(primary, device if primary == opts.backend else "cpu")
            inp, ratio, pad = letterbox(frame)
            return decode(net.predict(inp), frame.shape, ratio, pad, 0.001, 0.55)

    conditions = [("clean", 0, 0)] + [
        (name, j + 1, k) for name, levels in STRESS.items() for j, k in enumerate(levels)
    ]
    trials = []
    for i, (kind, level, amount) in enumerate(conditions):
        progress(i, len(conditions), kind)
        original, adaptive = DetectionMetrics(), DetectionMetrics()
        cases = []
        for sample in examples:
            test = degrade(sample.frame, kind, amount, 42 + sample.id, sample.labels)
            started = perf_counter()
            before = predict(test)
            raw_ms = (perf_counter() - started) * 1000
            quality = assess(test)
            after = before
            selected = False
            ops = []
            if quality["flags"]:
                alt, ops = enhance(test, quality)
                if ops:
                    candidate = predict(alt)
                    decision = compare_views(
                        [o for o in before if o.confidence >= 0.35],
                        [o for o in candidate if o.confidence >= 0.35],
                    )
                    if decision["selected"] == "enhanced":
                        after = candidate
                        selected = True
            total_ms = (perf_counter() - started) * 1000
            original.add(sample, before, raw_ms)
            adaptive.add(sample, after, total_ms)
            cases.append(
                {
                    "id": sample.id,
                    "quality": quality,
                    "ops": ops,
                    "selected": selected,
                    "raw_ms": round(raw_ms, 2),
                    "adaptive_ms": round(total_ms, 2),
                }
            )
        row = {
            "condition": kind,
            "level": level,
            "value": amount,
            "raw": original.report(),
            "adaptive": adaptive.report(),
            "switched": sum(x["selected"] for x in cases),
            "samples": cases,
        }
        trials.append(row)
        print(
            kind,
            level,
            "mAP",
            row["raw"]["map"],
            row["adaptive"]["map"],
            "selected",
            row["switched"],
            flush=True,
        )
    return {
        "dataset": "COCO val2017 sorted IDs, first N",
        "images": n,
        "seed": 42,
        "backend": primary,
        "device": device,
        "map_confidence": 0.001,
        "pr_confidence": 0.35,
        "nms": 0.55,
        "match_iou": 0.5,
        "classification": "correct class among IoU>=0.5 geometric matches",
        "conditions": trials,
    }
