"""Read a deterministic subset directly from the same verified COCO zip files as eval_coco."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from zipfile import ZipFile

import cv2
import numpy as np

from .assets import COCO_ANNOTATIONS, COCO_IMAGES
from .config import VisionError
from .types import Box, fit_box, overlap


@dataclass
class Sample:
    id: int
    frame: np.ndarray
    labels: list[tuple[int, Box]]
    annotations: list[dict]
    cats: list[int]


def coco_examples(start: int, count: int):
    if not COCO_IMAGES.path.exists() or not COCO_ANNOTATIONS.path.exists():
        raise VisionError("缺少 COCO 2017 验证集，请运行 prepare --full-coco。")
    if start < 0 or count < 1 or start + count > 5000:
        raise VisionError("验证集范围无效。")
    with ZipFile(COCO_ANNOTATIONS.path) as source:
        info = json.loads(source.read("annotations/instances_val2017.json"))
    selected = sorted(row["id"] for row in info["images"])[start : start + count]
    ids = set(selected)
    cats = sorted(row["id"] for row in info["categories"])
    groups = defaultdict(list)
    for row in info["annotations"]:
        if row["image_id"] in ids:
            groups[row["image_id"]].append(
                {key: row[key] for key in ("id", "image_id", "category_id", "bbox", "iscrowd", "area")}
            )
    del info
    with ZipFile(COCO_IMAGES.path) as z:
        for key in selected:
            frame = cv2.imdecode(
                np.frombuffer(z.read(f"val2017/{key:012d}.jpg"), np.uint8),
                cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
            )
            if frame is None:
                raise VisionError("评测图片无法解码。")
            h, w = frame.shape[:2]
            labels = []
            for a in groups[key]:
                x, y, bw, bh = a["bbox"]
                box = fit_box((x, y, x + bw, y + bh), w, h)
                if box and not a["iscrowd"]:
                    labels.append((cats.index(a["category_id"]), box))
            yield Sample(key, frame, labels, groups[key], cats)


def aligned(predictions, actual, threshold=0.5):
    """Score-ordered geometric matching, deliberately independent of the predicted class."""
    remain = set(range(len(actual)))
    for obj in sorted(predictions, key=lambda p: -p.confidence):
        iou, index = max(((overlap(obj.box, actual[j][1]), j) for j in remain), default=(0, -1))
        label = None
        if index >= 0 and iou >= threshold:
            remain.remove(index)
            label = actual[index][0]
        yield obj, label
