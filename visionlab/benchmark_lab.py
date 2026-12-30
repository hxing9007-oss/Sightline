"""Measured, backend-paired detection latency, memory and prediction agreement."""

from __future__ import annotations

import threading
from time import perf_counter

import psutil

from .config import ONNX_PATH, Options, VisionError
from .detection import automatic_device
from .evaluation import match, metrics, summarize_ms
from .lab_data import coco_examples
from .runtime import resources
from .types import overlap


class PeakRSS:
    def __init__(self):
        self.p = psutil.Process()
        self.initial = self.peak = self.p.memory_info().rss
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)

    def _watch(self):
        while not self.stop.wait(0.02):
            self.peak = max(self.peak, self.p.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.p.memory_info().rss)


def agreement(before, after):
    pairs = []
    unused = set(range(len(after)))
    for left in before:
        score, i = max(
            ((overlap(left.box, after[j].box), j) for j in unused if after[j].cls == left.cls),
            default=(0.0, -1),
        )
        if score >= 0.5:
            pairs.append((score, abs(left.confidence - after[i].confidence)))
            unused.remove(i)
    return {
        "torch": len(before),
        "onnx": len(after),
        "pairs": len(pairs),
        "min_iou": round(min(v[0] for v in pairs), 6) if pairs else None,
        "max_delta": round(max(v[1] for v in pairs), 6) if pairs else None,
    }


def run(engine, n, progress):
    import torch

    if not ONNX_PATH.is_file():
        raise VisionError("请先导出 ONNX。")
    samples = list(coco_examples(200, n))
    configs = [("torch", "cpu"), ("onnx", "cpu")]
    if automatic_device("torch") == "cuda":
        configs.append(("torch", "cuda"))
    runs = []
    observations = {}
    for index, (backend, device) in enumerate(configs):
        progress(index, len(configs), backend + " / " + device)
        engine.release("detector")
        opts = Options(
            backend=backend,
            device=device,
            ocr="off",
            llm=False,
            clip=False,
            adaptive=False,
            cache=False,
            reviews=0,
            task="detect",
        )
        gpu = device == "cuda"
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        samples_ms = []
        results = {}
        tp = fp = fn = 0
        with PeakRSS() as memory:
            started = perf_counter()
            _, used = engine._objects(samples[0].frame, opts, False)
            cold = 1000 * (perf_counter() - started)
            if not used.startswith(device) or engine._local.backend != backend:
                runs.append(
                    {"backend": backend, "device": device, "error": "设备发生回退，未混入此后端的结果"}
                )
                continue
            for _ in range(2):
                engine._objects(samples[0].frame, opts, False)
            for repeat in range(3):
                for item in samples:
                    started = perf_counter()
                    boxes, used = engine._objects(item.frame, opts, False)
                    samples_ms.append(1000 * (perf_counter() - started))
                    if not used.startswith(device) or engine._local.backend != backend:
                        raise VisionError("评测中后端发生回退，请在资源充足时重试。")
                    if repeat == 0:
                        a, b, c = match(boxes, item.labels)
                        tp += a
                        fp += b
                        fn += c
                        results[item.id] = boxes
        observations[(backend, device)] = results
        runs.append(
            {
                "backend": backend,
                "device": device,
                "first_ms": round(cold, 2),
                **summarize_ms(samples_ms),
                "rss_baseline_mb": round(memory.initial / 2**20, 2),
                "rss_peak_mb": round(memory.peak / 2**20, 2),
                "torch_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 2) if gpu else None,
                "resources_after": resources(),
                **metrics(tp, fp, fn),
                "latencies_ms": [round(v, 2) for v in samples_ms],
            }
        )
        print({k: v for k, v in runs[-1].items() if k != "latencies_ms"}, flush=True)
    pairs = []
    if all((b, "cpu") in observations for b in ("torch", "onnx")):
        for item in samples:
            pairs.append(
                {
                    "id": item.id,
                    **agreement(
                        observations["torch", "cpu"][item.id], observations["onnx", "cpu"][item.id]
                    ),
                }
            )
    return {
        "dataset": "COCO val2017 sorted offset 200",
        "images": n,
        "ids": [s.id for s in samples],
        "warmup": 3,
        "repeats": 3,
        "confidence": 0.35,
        "nms": 0.55,
        "match_iou": 0.5,
        "runs": runs,
        "alignment": pairs,
        "memory": "20ms process RSS sampling including shared runtime and dataset, CUDA peak allocated by torch only",
    }
