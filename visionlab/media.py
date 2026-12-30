"""Image decoding, annotated outputs and bounded in-memory web video uploads."""

from __future__ import annotations

import base64
import io
import math
from fractions import Fraction
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import IMAGE_MAX, PIXEL_MAX, VIDEO_MAX, VisionError
from .types import Object

MAX_FRAMES = 5400
MAX_VIDEO_PIXELS = 4_200_000
MAX_OUTPUT = 160 * 1024**2
# BGR, corresponding to the front end's object badges.
PALETTE = [(78, 208, 244), (172, 220, 38), (244, 143, 91), (250, 150, 192), (118, 140, 255), (250, 209, 47)]


def decode_image(payload: bytes) -> np.ndarray:
    if not payload or len(payload) > IMAGE_MAX:
        raise VisionError("图片为空或超过 20 MB。")
    try:
        with Image.open(io.BytesIO(payload), formats=["JPEG", "PNG", "WEBP", "BMP"]) as image:
            if image.width * image.height > PIXEL_MAX or min(image.size) < 32 or max(image.size) > 10000:
                raise VisionError("图片尺寸超出范围，请使用至少 32 像素、总像素不超过 2400 万的图片。")
            if getattr(image, "is_animated", False):
                raise VisionError("请使用静态图片或选择视频模式。")
            image = ImageOps.exif_transpose(image).convert("RGB")
            return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise VisionError("不能读取图片，请使用 JPEG、PNG、WebP 或 BMP。") from exc


def encode_jpeg(frame: np.ndarray, quality: int = 92, side: int = 0) -> bytes:
    if side and max(frame.shape[:2]) > side:
        scale = side / max(frame.shape[:2])
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise VisionError("图像编码失败。")
    return data.tobytes()


def jpeg_string(frame: np.ndarray, side: int = 2048, quality: int = 92) -> str:
    return base64.b64encode(encode_jpeg(frame, quality, side)).decode("ascii")


def annotate(frame: np.ndarray, objects: list[Object] | list[dict]) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    thickness = max(1, min(h, w) // 460)
    dense = len(objects) > 12
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(1.1, max(0.34, min(w, h) / 1300))
    for i, obj in enumerate(objects):
        item = obj if isinstance(obj, dict) else obj.export()
        x1, y1, x2, y2 = item["box"]
        tid = item["track_id"]
        color = PALETTE[((tid - 1) if tid else i) % len(PALETTE)]
        cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), color, thickness, cv2.LINE_AA)
        text = item["id"] if dense else f"{item['id']} {item['label']} {item['confidence']:.0%}"
        tw, th = cv2.getTextSize(text, font, scale, thickness)[0]
        tx, ty = min(x1, max(0, w - tw - 9)), y1 if y1 > th + 10 else y1 + th + 9
        ty = min(h, ty)
        cv2.rectangle(out, (tx, ty - th - 9), (tx + tw + 8, ty), color, -1)
        cv2.putText(out, text, (tx + 4, ty - 5), font, scale, (28, 28, 20), thickness, cv2.LINE_AA)
    return out


def valid_fps(value: float) -> float:
    return float(value) if math.isfinite(value) and 0.5 <= value <= 120 else 25.0


def _video_format(data: bytes) -> str:
    if data[4:8] == b"ftyp":
        return "mov"
    if data.startswith(b"RIFF") and data[8:12] == b"AVI ":
        return "avi"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "matroska"
    raise VisionError("无法识别视频容器，请使用 MP4、MOV、WebM、MKV 或 AVI。")


class UploadedVideo:
    """Open only selected containers from memory. Never let a client pass a path or stream URL."""

    def __init__(self, data: bytes) -> None:
        import av

        if not data or len(data) > VIDEO_MAX:
            raise VisionError("视频为空或超过 80 MB。")
        try:
            self.container = av.open(
                io.BytesIO(data),
                mode="r",
                format=_video_format(data),
                options={"enable_drefs": "0", "protocol_whitelist": "pipe"},
            )
            stream = self.container.streams.video[0]
            self.fps = valid_fps(float(stream.average_rate or 25))
            self.total = int(stream.frames or 0)
            self.pts_start = None
            self.time_s = 0.0
            self.next_index = 0
            self._validate(stream.width, stream.height)
            if self.total > MAX_FRAMES:
                raise VisionError(f"网页最多处理 {MAX_FRAMES} 帧，长视频请用命令行。")
            self.frames = self.container.decode(stream)
        except VisionError:
            self.close()
            raise
        except (OSError, ValueError, IndexError, av.error.FFmpegError) as exc:
            self.close()
            raise VisionError("视频无法解码，请确认文件含可读取的视频轨道。") from exc

    @staticmethod
    def _validate(w: int, h: int) -> None:
        if min(w, h) < 32 or w * h > MAX_VIDEO_PIXELS or max(w, h) > 4096:
            raise VisionError("网页视频分辨率超限，建议使用 1080p 以内的视频。")

    def read(self) -> np.ndarray | None:
        frame = next(self.frames, None)
        if frame is None:
            return None
        self._validate(frame.width, frame.height)
        if self.pts_start is None and frame.time is not None:
            self.pts_start = float(frame.time)
        self.time_s = max(
            self.time_s,
            float(frame.time) - self.pts_start if frame.time is not None else self.next_index / self.fps,
        )
        self.next_index += 1
        return frame.to_ndarray(format="bgr24")

    def close(self) -> None:
        if hasattr(self, "container"):
            self.container.close()


class CappedBuffer(io.BytesIO):
    def write(self, data) -> int:
        if self.tell() + len(data) > MAX_OUTPUT:
            raise VisionError("视频输出超过网页内存限额，请使用命令行处理。")
        return super().write(data)


class Recorder:
    """Encode an annotated H.264 video, intentionally excluding audio and source metadata."""

    def __init__(self, destination: Path | BinaryIO, fps: float, shape: tuple[int, ...]) -> None:
        import av

        h, w = shape[:2]
        self.width, self.height = w - w % 2, h - h % 2
        self.file = av.open(
            str(destination) if isinstance(destination, Path) else destination, mode="w", format="mp4"
        )
        self.stream = self.file.add_stream("libx264", rate=Fraction(valid_fps(fps)).limit_denominator(1001))
        self.stream.width, self.stream.height = self.width, self.height
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"crf": "21", "preset": "veryfast", "threads": "2"}
        self.closed = False

    def write(self, frame: np.ndarray) -> None:
        import av

        if (frame.shape[0] // 2 * 2, frame.shape[1] // 2 * 2) != (self.height, self.width):
            raise VisionError("视频中途变更了分辨率。")
        data = av.VideoFrame.from_ndarray(frame[: self.height, : self.width], format="bgr24")
        for packet in self.stream.encode(data):
            self.file.mux(packet)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            for packet in self.stream.encode(None):
                self.file.mux(packet)
        finally:
            self.file.close()
