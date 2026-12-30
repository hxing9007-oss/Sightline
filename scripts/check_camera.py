"""Opt-in hardware test. No raw pixels, object classes, tracks or audio are published."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visionlab.config import REPORT_DIR, EventRules, Options


def capture(index: int, count: int, api: str):
    import cv2
    import numpy as np

    from visionlab.pipeline import Engine, Sequence

    engine = Engine()
    rules = EventRules(confirm=3, still_seconds=1.2, dwell_seconds=1.5, lost_seconds=0.45, count_window=0.2)
    opts = Options(
        backend="onnx",
        device="cpu",
        task="detect",
        ocr="off",
        faces=False,
        clip=False,
        llm=False,
        cache=False,
        history=False,
        rules=rules,
    )
    # Warm up before the device opens. Don't run a language model on camera data.
    engine.scan(np.zeros((360, 640, 3), np.uint8), opts)
    Stream = Sequence(engine, opts, 25, "camera")
    cap = cv2.VideoCapture(index, getattr(cv2, "CAP_" + api))
    try:
        if not cap.isOpened():
            return {"status": "could_not_open", "api": api}
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        start = perf_counter()
        shape = None
        while Stream.tracker.frame < count and perf_counter() - start < 10:
            ok, pixels = cap.read()
            if not ok or pixels is None:
                break
            shape = list(pixels.shape[:2][::-1])
            Stream.step(pixels)
        elapsed = perf_counter() - start
    finally:
        cap.release()
    if not Stream.tracker.frame:
        return {"status": "no_frames", "api": api}
    result = Stream.finish().report["stream"]
    return {
        "status": "ok" if result["frame"] >= min(12, count) else "partial",
        "api": api,
        "resolution": shape,
        "requested": count,
        "elapsed_s": round(elapsed, 3),
        "end_to_end_fps": round(result["frame"] / max(0.001, elapsed), 2),
        "rules": rules.model_dump(mode="json"),
        **{
            k: result[k]
            for k in (
                "frame",
                "processing_fps",
                "p50_ms",
                "p95_ms",
                "unique",
                "event_count",
                "event_totals",
            )
        },
    }


def main():
    parser = argparse.ArgumentParser(description="仅本地读取摄像头并测试跟踪及事件，不保存画面。")
    parser.add_argument("--index", type=int, choices=range(10), default=0)
    parser.add_argument("--frames", type=int, choices=range(12, 151), default=48, metavar="12..150")
    parser.add_argument("--worker", choices=["DSHOW", "MSMF", "ANY"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        try:
            response = capture(args.index, args.frames, args.worker)
        except Exception as exc:
            response = {"status": "failed", "api": args.worker, "reason": type(exc).__name__}
        print(json.dumps(response))
        return 0
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "camera": args.index,
        "mode": "OpenCV + YOLO11n ONNX CPU + ByteTrack, no pixels stored or sent",
        "attempts": [],
    }
    for backend in ["DSHOW", "MSMF", "ANY"] if os.name == "nt" else ["ANY"]:
        print("检查摄像头", args.index, backend, flush=True)
        try:
            job = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--index",
                    str(args.index),
                    "--frames",
                    str(args.frames),
                    "--worker",
                    backend,
                ],
                timeout=60,
                capture_output=True,
                check=True,
            )
            info = json.loads(job.stdout.splitlines()[-1])
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, IndexError, ValueError) as exc:
            info = {"status": "failed", "api": backend, "reason": type(exc).__name__}
        report["attempts"].append(info)
        print(info, flush=True)
        if info["status"] in ("ok", "partial"):
            break
    report["status"] = report["attempts"][-1]["status"]
    REPORT_DIR.mkdir(exist_ok=True, parents=True)
    (REPORT_DIR / "camera.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
