"""Official COCO 2017 validation in two resumable phases. See README for commands."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visionlab.config import ONNX_PATH, ROOT, YOLO_PATH, Options

DATA = ROOT / "data"
IMAGES = DATA / "val2017.zip"
ANNOTATIONS = DATA / "annotations_trainval2017.zip"
MEMBER = "annotations/instances_val2017.json"
CONFIDENCE, NMS_IOU = 0.001, 0.7
REPORTS = ROOT / "reports"


def config(args, count: int) -> dict:
    path = YOLO_PATH if args.backend == "torch" else ONNX_PATH
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {
        "dataset": "COCO val2017",
        "count": count,
        "imgsz": 640,
        "max_detections": 100,
        "threshold": CONFIDENCE,
        "nms_iou": NMS_IOU,
        "backend": args.backend,
        "device": args.device,
        "sha256": digest,
    }


def read_results(path: Path):
    records = {}
    if path.exists():
        with path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    row = json.loads(line)
                    records[row["id"]] = row
    return records


def infer(args, path, ids, classes):
    import cv2

    from visionlab.detection import OnnxDetector, TorchDetector, decode, letterbox

    cv2.setNumThreads(2)
    done = set(read_results(path))
    if done == set(ids):
        return
    opts = Options(backend=args.backend, device=args.device, iou=NMS_IOU)
    net = TorchDetector(opts.device) if opts.backend == "torch" else OnnxDetector(opts.device)
    print("Device", net.device, "remaining", len(ids) - len(done))
    net.predict(np.zeros((1, 3, 640, 640), np.float32))
    start = time.perf_counter()
    with ZipFile(IMAGES) as files, path.open("a", encoding="utf-8", buffering=1) as sink:
        for i, key in enumerate(ids):
            if key in done:
                continue
            raw = files.read(f"val2017/{key:012d}.jpg")
            frame = cv2.imdecode(
                np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
            )
            if frame is None:
                raise RuntimeError(f"Cannot decode {key}")
            t = time.perf_counter()
            batch, ratio, pad = letterbox(frame)
            output = net.predict(batch)
            boxes = decode(output, frame.shape, ratio, pad, CONFIDENCE, NMS_IOU)
            elapsed = (time.perf_counter() - t) * 1000
            det = []
            for box in boxes:
                x, y, x2, y2 = box.box
                det.append([classes[box.cls], x, y, x2 - x, y2 - y, box.confidence])
            sink.write(
                json.dumps({"id": key, "ms": round(elapsed, 3), "detections": det}, separators=(",", ":"))
                + "\n"
            )
            if i % 100 == 0:
                print(f"{i + 1}/{len(ids)}, elapsed {time.perf_counter() - start:.1f} s", flush=True)


def score(path, ids, source, settings):
    from importlib.metadata import version

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO()
    gt.dataset = source
    gt.createIndex()
    records = read_results(path)
    if set(records) != set(ids):
        raise RuntimeError("Incomplete results. Run the inference phase first.")
    latencies = [row["ms"] for row in records.values()]
    detections = [
        {"image_id": key, "category_id": cls, "bbox": [x, y, w, h], "score": conf}
        for key, row in records.items()
        for cls, x, y, w, h, conf in row["detections"]
    ]
    del records
    result = gt.loadRes(detections)
    evaluator = COCOeval(gt, result, "bbox")
    evaluator.params.imgIds = ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    metrics = dict(
        zip(
            [
                "map",
                "ap50",
                "ap75",
                "ap_small",
                "ap_medium",
                "ap_large",
                "ar1",
                "ar10",
                "ar100",
                "ar_small",
                "ar_medium",
                "ar_large",
            ],
            (round(float(x), 6) for x in evaluator.stats),
            strict=True,
        )
    )
    report = {
        **settings,
        "pycocotools": version("pycocotools"),
        "metrics": metrics,
        "latency_median_ms": round(float(np.median(latencies)), 3),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 3),
        "detections": len(detections),
        "mean_fps": round(1000 / float(np.mean(latencies)), 2),
    }
    REPORTS.mkdir(exist_ok=True)
    name = "coco2017" if len(ids) == 5000 else f"coco2017-{len(ids)}"
    dest = REPORTS / f"{name}-{settings['backend']}.json"
    temp = dest.with_suffix(".json.part")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(dest)
    print(dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["torch", "onnx"], default="torch")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--phase", choices=["infer", "score", "both"], default="both")
    args = parser.parse_args()
    if not 0 < args.limit <= 5000:
        parser.error("Choose 1 to 5000 images.")
    if args.device == "auto":
        from visionlab.detection import automatic_device

        args.device = automatic_device(args.backend)
    with ZipFile(ANNOTATIONS) as archive:
        source = json.loads(archive.read(MEMBER))
    ids = sorted(row["id"] for row in source["images"])[: args.limit]
    classes = sorted(row["id"] for row in source["categories"])
    settings = config(args, len(ids))
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    path = ROOT / ".work" / f"coco-{key}.jsonl"
    path.parent.mkdir(exist_ok=True, parents=True)
    if args.phase != "score":
        infer(args, path, ids, classes)
    if args.phase != "infer":
        score(path, ids, source, settings)


if __name__ == "__main__":
    main()
