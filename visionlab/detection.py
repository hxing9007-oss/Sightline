"""YOLO11n inference with identical resizing, score thresholds and NMS on both backends."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .assets import YOLO
from .catalog import LABELS
from .config import MAX_OBJECTS, ONNX_PATH, THREADS, Options, VisionError
from .types import Object, fit_box

SIZE = 640


def letterbox(frame: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
    h, w = frame.shape[:2]
    scale = SIZE / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (SIZE - nw) // 2, (SIZE - nh) // 2
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(
        resized,
        top,
        SIZE - nh - top,
        left,
        SIZE - nw - left,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    tensor = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor *= 1 / 255.0
    return tensor, scale, (left, top)


def decode(
    prediction: np.ndarray,
    shape: tuple[int, ...],
    scale: float,
    pad: tuple[int, int],
    threshold: float,
    iou: float,
) -> list[Object]:
    """Decode [1, 4 + 80, anchors] into original-image coordinates. NMS is class-aware."""
    if prediction.ndim != 3 or prediction.shape[:2] != (1, 4 + len(LABELS)):
        raise VisionError("模型输出维度不匹配，需要未内置 NMS 的 YOLO11n COCO 权重。")
    data = prediction[0].T
    labels = data[:, 4:].argmax(axis=1)
    scores = data[np.arange(len(data)), 4 + labels]
    selected = (scores >= threshold) & (scores <= 1.0) & np.isfinite(data[:, :4]).all(axis=1)
    if not selected.any():
        return []
    labels, scores = labels[selected], scores[selected]
    boxes = data[selected, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    keep = cv2.dnn.NMSBoxesBatched(
        boxes.tolist(), scores.tolist(), labels.tolist(), max(0, threshold - 1e-6), iou
    )
    result = []
    h, w = shape[:2]
    for i in np.asarray(keep).reshape(-1)[:MAX_OBJECTS]:
        x, y, bw, bh = boxes[i]
        x, y = (x - pad[0]) / scale, (y - pad[1]) / scale
        box = fit_box([x, y, x + bw / scale, y + bh / scale], w, h)
        if box is not None and box[2] - box[0] >= 2 and box[3] - box[1] >= 2:
            result.append(Object(f"D{len(result) + 1}", int(labels[i]), box, round(float(scores[i]), 5)))
    return result


def _torch_device(requested: str) -> str:
    import torch

    if requested != "cpu" and torch.cuda.is_available():
        return "cuda:0"
    if requested == "cuda":
        raise VisionError("当前虚拟环境没有可用的 CUDA，请切换到自动或 CPU。")
    return "cpu"


def automatic_device(backend: str) -> str:
    if backend == "torch":
        return _torch_device("auto").split(":")[0]
    import onnxruntime as ort

    return "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"


def _torch_net(device: str):
    import torch
    from ultralytics import YOLO as Network

    torch.set_num_threads(THREADS)
    source = Network(str(YOLO.require()), task="detect", verbose=False)
    if list(source.names.values()) != LABELS:
        raise VisionError("检测器类别与 COCO 词表不一致。")
    return source.model.to(device).float().eval().fuse(verbose=False)


class TorchDetector:
    def __init__(self, device: str) -> None:
        self.device = _torch_device(device)
        self.net = _torch_net(self.device)

    def predict(self, batch: np.ndarray) -> np.ndarray:
        import torch

        with torch.inference_mode():
            result = self.net(torch.from_numpy(batch).to(self.device))
            if isinstance(result, (tuple, list)):
                result = result[0]
            return result.detach().float().cpu().numpy()


class OnnxDetector:
    def __init__(self, device: str = "auto", path: Path = ONNX_PATH) -> None:
        import onnxruntime as ort

        if not path.is_file():
            raise VisionError("找不到 ONNX 模型，请先运行 python -m visionlab export。")
        if device == "cuda" and "CUDAExecutionProvider" not in ort.get_available_providers():
            raise VisionError("ONNX Runtime 没有 CUDA 提供程序，将尝试 CPU。")
        providers = ["CPUExecutionProvider"]
        if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = THREADS
        settings.inter_op_num_threads = 1
        settings.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        settings.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), sess_options=settings, providers=providers)
        self.device = "cuda:0" if self.session.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
        if device == "cuda" and self.device == "cpu":
            raise VisionError("ONNX Runtime 当前仅启用 CPU，请使用自动或 CPU 设备。")
        self.input = self.session.get_inputs()[0].name

    def predict(self, batch: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input: batch})[0]


def detect(detector, frame: np.ndarray, options: Options, tracking: bool = False) -> list[Object]:
    data, scale, pad = letterbox(frame)
    output = detector.predict(data)
    # ByteTrack's second pass needs detections below the threshold for new tracks.
    return decode(output, frame.shape, scale, pad, 0.10 if tracking else options.confidence, options.iou)


def export_onnx() -> dict:
    """Export into a temporary file and install only after numerical comparison."""
    import onnx
    import torch

    detector = TorchDetector("cpu")
    # The detect head normally returns raw feature maps as well as detections.
    head = detector.net.model[-1]
    head.export = True
    head.format = "onnx"
    head.dynamic = False
    data = np.random.default_rng(42).random((1, 3, SIZE, SIZE), dtype=np.float32)
    expected = detector.predict(data)
    with tempfile.TemporaryDirectory(dir=ONNX_PATH.parent) as tmp:
        path = Path(tmp) / ONNX_PATH.name
        with torch.no_grad():
            torch.onnx.export(
                detector.net,
                torch.from_numpy(data),
                str(path),
                input_names=["images"],
                output_names=["output0"],
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
        onnx.checker.check_model(str(path))
        ort = OnnxDetector("cpu", path)
        actual = ort.predict(data)
        if expected.shape != actual.shape or not np.isfinite(actual).all():
            raise VisionError("ONNX 导出结果与 PyTorch 形状不符或包含无效数值。")
        delta = np.abs(expected - actual)
        box_error, score_error = float(delta[:, :4].max()), float(delta[:, 4:].max())
        if box_error > 0.1 or score_error > 0.001:
            raise VisionError("ONNX 数值误差超限，未覆盖文件。")
        from .config import SAMPLES
        from .media import decode_image
        from .types import overlap

        samples = []
        for name in ("desk.jpg", "coffee.jpg", "street.jpg"):
            frame = decode_image((SAMPLES / name).read_bytes())
            batch, scale, padding = letterbox(frame)
            reference = detector.predict(batch)
            output = ort.predict(batch)
            if reference.shape != output.shape or not np.isfinite(output).all():
                raise VisionError("样例图片的 ONNX 输出无效，未覆盖文件。")
            errors = np.abs(reference - output)
            bbox = float(errors[:, :4].max())
            cls = float(errors[:, 4:].max())
            decoded = [decode(x, frame.shape, scale, padding, 0.35, 0.55) for x in (reference, output)]
            reference_boxes, pool = decoded
            if bbox > 0.1 or cls > 0.001 or len(pool) != len(reference_boxes):
                raise VisionError("实图预测误差或框数量不一致，未覆盖文件。")
            matched = []
            for obj in reference_boxes:
                iou, index = max(
                    (
                        (overlap(obj.box, other.box), i)
                        for i, other in enumerate(pool)
                        if obj.cls == other.cls
                    ),
                    default=(0, -1),
                )
                if index < 0 or iou < 0.95 or abs(pool[index].confidence - obj.confidence) > 0.001:
                    raise VisionError("实图预测类别、框或分数不一致，未覆盖文件。")
                pool.pop(index)
                matched.append(round(iou, 6))
            samples.append(
                {
                    "sample": name,
                    "matched": len(matched),
                    "min_iou": min(matched, default=None),
                    "max_box_error_px": round(bbox, 7),
                    "max_score_error": round(cls, 9),
                }
            )
        if not any(row["matched"] for row in samples):
            raise VisionError("实图验证未产生检测框，未覆盖文件。")
        del ort
        os.replace(path, ONNX_PATH)
    return {
        "file": ONNX_PATH.name,
        "shape": list(expected.shape),
        "opset": 17,
        "samples": samples,
        "check": {
            "confidence": 0.35,
            "nms": 0.55,
            "min_iou": 0.95,
            "box_atol_px": 0.1,
            "score_atol": 0.001,
        },
        "max_box_error_px": round(box_error, 7),
        "max_score_error": round(score_error, 9),
    }
