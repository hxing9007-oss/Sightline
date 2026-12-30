"""Small, deliberately selected qualitative Chinese-search checks, kept separate from macro metrics."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

from .assets import COCO_ANNOTATIONS, COCO_IMAGES
from .catalog import LABELS
from .config import SAMPLES, Options
from .library import Filters, Library, save_image, search
from .media import decode_image
from .types import fit_box, overlap

CUP_IMAGES = (131138, 45472, 535253)


def check(engine, progress):
    if not COCO_IMAGES.path.is_file() or not COCO_ANNOTATIONS.path.is_file():
        return {"status": "missing_data"}
    with ZipFile(COCO_ANNOTATIONS.path) as z:
        info = json.loads(z.read("annotations/instances_val2017.json"))
    cats = sorted(r["id"] for r in info["categories"])
    cup = cats[LABELS.index("cup")]
    labels = [
        r
        for r in info["annotations"]
        if r["image_id"] in CUP_IMAGES and not r["iscrowd"] and r["category_id"] == cup
    ]
    del info
    opts = Options(backend="onnx", device="cpu", llm=False, cache=False, confidence=0.35)
    meta = {}
    example = {}
    queries = []
    with tempfile.TemporaryDirectory(prefix="sightline-query-") as d, ZipFile(COCO_IMAGES.path) as images:
        library = Library(Path(d))
        for i, key in enumerate((*CUP_IMAGES, "desk.jpg", "coffee.jpg")):
            progress(i, 5, "自然语言检索实图检查")
            raw = (
                images.read(f"val2017/{key:012d}.jpg")
                if isinstance(key, int)
                else (SAMPLES / key).read_bytes()
            )
            frame = decode_image(raw)
            h, w = frame.shape[:2]
            boxes = []
            for annotation in labels:
                if annotation["image_id"] == key:
                    x, y, width, height = annotation["bbox"]
                    box = fit_box((x, y, x + width, y + height), w, h)
                    if box:
                        boxes.append(box)
            result = engine.image(frame, opts)
            saved = save_image(engine, result, library)
            meta[saved["media_id"]] = str(key)
            example[str(key)] = {
                "gt_cup_boxes": boxes,
                "detected_cups": [
                    {
                        "id": obj["id"],
                        "box": obj["box"],
                        "confirmed": obj["verified"],
                        "hint": obj["color"],
                        "reasons": obj["warnings"],
                        "gt_iou": max((round(overlap(obj["box"], gt), 4) for gt in boxes), default=None),
                    }
                    for obj in result.report["objects"]
                    if obj["label"] == "cup" or obj["evidence"]["initial"]["label"] == "cup"
                ],
            }
        for text, kind, semantic_only in [
            ("红色水杯", "object", False),
            ("红色水杯", "image", False),
            ("桌面上的电子设备", "object", False),
            ("红色水杯", "object", True),
            ("红色水杯", "image", True),
        ]:
            response = search(
                engine,
                Filters(kind=kind, top_k=10 if kind == "object" else 5, semantic_only=semantic_only),
                text=text,
                library=library,
            )
            hits = []
            for r in response["results"]:
                src = meta[r["media_id"]]
                hit = {
                    "source": src,
                    "target": r["target"],
                    "label": r["label"],
                    "color": r["colors"],
                    "score": r["score"],
                }
                if r["box"] and text == "红色水杯":
                    hit["gt_iou"] = max(
                        (round(overlap(r["box"], gt), 4) for gt in example[src]["gt_cup_boxes"]),
                        default=None,
                    )
                hits.append(hit)
            queries.append(
                {
                    "query": text,
                    "kind": kind,
                    "hits": hits,
                    "filters": response["applied"],
                    "elapsed_ms": response["elapsed_ms"],
                    "preferred": response["preferred"],
                }
            )
        return {
            "status": "ok",
            "dataset": "Three COCO images selected for visible red cups plus two bundled photos. Diagnostic only, not a random benchmark. COCO supplies class, not color.",
            "options": opts.model_dump(mode="json"),
            "samples": example,
            "queries": queries,
            "stats": library.status(),
        }
