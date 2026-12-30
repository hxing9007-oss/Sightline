"""Fixed, local experiment entry points. Inputs cannot choose file paths or commands."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import threading
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from time import perf_counter
from uuid import uuid4

from .assets import CLIP, YOLO
from .config import OLLAMA_MODEL, ONNX_PATH, PACKAGE, POLICY, REPORT_DIR, VisionError
from .runtime import resources

SUITES = ("robustness", "retrieval", "backend", "security", "scene", "integration", "fusion")
DEFAULTS = {
    "robustness": 32,
    "retrieval": 80,
    "backend": 16,
    "security": 28,
    "scene": 6,
    "integration": 1,
    "fusion": 24,
}
LOG = logging.getLogger("sightline.lab")


def evaluate(suite, engine, limit=None, progress=None, directory=REPORT_DIR):
    if suite not in SUITES:
        raise VisionError("未知评测。")
    if progress is None:

        def progress(i, total, stage):
            print(f"{i}/{total} {stage}", flush=True)

    n = DEFAULTS[suite] if limit is None else limit
    if not 1 <= n <= 160:
        raise VisionError("样本数量应为 1 到 160。")
    started = perf_counter()
    info = {
        "suite": suite,
        "created_at": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "packages": {
            p: version(p)
            for p in (
                "torch",
                "ultralytics",
                "onnxruntime",
                "rapidocr-onnxruntime",
                "clip-anytorch",
                "faiss-cpu",
                "jsonschema",
                "opencv-python",
                "pycocotools",
            )
        },
        "detector": YOLO.digest,
        "clip": CLIP.digest,
        "llm": OLLAMA_MODEL,
        "policy": asdict(POLICY),
        "calibration_sha256": hashlib.sha256((PACKAGE / "calibration.json").read_bytes()).hexdigest()
        if (PACKAGE / "calibration.json").is_file()
        else None,
        "onnx_sha256": hashlib.sha256(ONNX_PATH.read_bytes()).hexdigest() if ONNX_PATH.is_file() else None,
        "before": resources(),
    }
    if suite == "robustness":
        from .robustness import run
    elif suite == "fusion":
        from .fusion_lab import run
    elif suite == "security":
        from .security_lab import run
    elif suite == "scene":
        from .scene_lab import run
    elif suite == "retrieval":
        from .search_lab import run
    elif suite == "backend":
        from .benchmark_lab import run
    else:
        from .integration_lab import run
    result = run(engine, n, progress)
    data = {**info, "result": result, "seconds": round(perf_counter() - started, 3), "after": resources()}
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / (suite + ".json")
    pending = directory / (uuid4().hex + ".part")
    summary_file = directory / (uuid4().hex + ".part")
    try:
        pending.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
        if suite == "security":
            from .security_lab import markdown

            summary_file.write_text(markdown(data), encoding="utf8")
        pending.replace(path)
        if suite == "security":
            summary_file.replace(directory / "SECURITY.md")
    finally:
        pending.unlink(missing_ok=True)
        summary_file.unlink(missing_ok=True)
    progress(1, 1, "完成")
    return data


class Coordinator:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = {"status": "idle"}

    def launch(self, suite, engine, directory=REPORT_DIR, on_finish=None):
        if suite not in SUITES:
            raise VisionError("未知评测。")
        if not self.lock.acquire(blocking=False):
            raise VisionError("已有评测正在运行。")

        def progress(i, total, stage):
            self.state = {"suite": suite, "status": "running", "current": i, "total": total, "stage": stage}

        progress(0, 1, "正在加载")

        def background():
            try:
                evaluate(suite, engine, progress=progress, directory=directory)
                self.state = {"status": "done", "suite": suite}
            except Exception as exc:
                LOG.warning("evaluation_failed suite=%s reason=%s", suite, type(exc).__name__)
                self.state = {
                    "status": "failed",
                    "suite": suite,
                    "error": str(exc)
                    if isinstance(exc, VisionError)
                    else "评测失败，请检查模型、资源和评测数据。",
                }
            finally:
                self.lock.release()
                if on_finish is not None:
                    on_finish()

        threading.Thread(target=background, name="sightline-lab", daemon=True).start()
        return self.state
