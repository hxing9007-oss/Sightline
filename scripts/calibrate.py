"""Measure source-specific reliability on a held-out COCO slice. No model training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visionlab.assets import CLIP, YOLO
from visionlab.catalog import LABELS
from visionlab.config import PACKAGE, Options
from visionlab.embedding import ClipClassifier
from visionlab.lab_data import aligned, coco_examples
from visionlab.pipeline import Engine


def table(edges, observations):
    """Laplace shrinkage toward a weak neutral prior followed by adjacent pooling."""
    bins = [[0, 0] for _ in range(len(edges) + 1)]
    for raw, correct in observations:
        cell = bins[int(np.searchsorted(edges, raw, side="right"))]
        cell[0] += int(correct)
        cell[1] += 1
    pools = []
    for i, (hits, n) in enumerate(bins):
        pools.append(([i], hits + 2, n + 4))
        while len(pools) > 1 and pools[-2][1] / pools[-2][2] > pools[-1][1] / pools[-1][2]:
            a, b = pools[-2:]
            pools[-2:] = [(a[0] + b[0], a[1] + b[1], a[2] + b[2])]
    return {
        "edges": edges,
        "hits_n": bins,
        "reliability": [round(k / n, 5) for group, k, n in pools for _ in group],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=240, choices=range(40, 501), metavar="40..500")
    args = parser.parse_args()
    engine = Engine()
    classifier = ClipClassifier()
    det, visual = [], []
    ids = []
    options = Options(backend="onnx", device="cpu", confidence=0.15, ocr="off", llm=False)
    for item in coco_examples(5000 - args.count, args.count):
        ids.append(item.id)
        objects, _ = engine._objects(item.frame, options, False)
        pairs = list(aligned(objects, item.labels))
        det.extend((obj.confidence, obj.cls == gt) for obj, gt in pairs)
        crops = [
            (o, gt)
            for o, gt in pairs
            if gt is not None and min(o.box[2] - o.box[0], o.box[3] - o.box[1]) >= 20
        ][:12]
        if crops:
            classifier.classify(item.frame, [o for o, _ in crops])
            for o, gt in crops:
                visual.append((o.clip.margin, o.clip.label == LABELS[gt]))
        if len(ids) % 20 == 0:
            print(len(ids), len(det), len(visual), flush=True)
    path = PACKAGE / "calibration.json"
    result = {
        "dataset": "COCO val2017",
        "method": "IoU >= 0.5, score-ordered, ignore crowd, four prior samples and adjacent pooling",
        "images": len(ids),
        "ids": ids,
        "detector_sha": YOLO.digest,
        "clip_sha": CLIP.digest,
        "detector": table([0.25, 0.35, 0.5, 0.65, 0.8, 0.9], det),
        "clip_margin": table([0.005, 0.01, 0.02, 0.035, 0.06], visual),
    }
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(result, indent=2), encoding="utf-8")
    pending.replace(path)
    print(result["detector"], result["clip_margin"])


if __name__ == "__main__":
    main()
