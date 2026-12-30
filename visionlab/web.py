"""Loopback-only workbench. Uploads are processed in memory and are not served back as files."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
from contextlib import suppress
from time import perf_counter
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.concurrency import run_in_threadpool as run

from .config import (
    BENCH_REPORT,
    CLIP_PATH,
    ONNX_PATH,
    POLICY,
    SAMPLES,
    STATIC,
    VIDEO_MAX,
    YOLO_PATH,
    Options,
    VisionError,
)
from .media import (
    MAX_FRAMES,
    CappedBuffer,
    Recorder,
    UploadedVideo,
    annotate,
    decode_image,
    jpeg_string,
)
from .pipeline import Engine, Result, Sequence
from .reasoning import ollama_status
from .web_extra import register

IMAGES = {"desk": "desk.jpg", "coffee": "coffee.jpg", "privacy": "privacy.png"}
app = FastAPI(title="Sightline", docs_url=None, redoc_url=None, openapi_url=None)
engine = Engine()
slots = threading.BoundedSemaphore(POLICY.max_tasks)
LOG = logging.getLogger("sightline.web")


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["image", "video", "camera"]
    sample: Literal["desk", "coffee", "privacy", "street"] | None = None
    options: Options = Options()


def local(headers) -> bool:
    host = headers.get("host", "").lower()
    if not re.fullmatch(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::\d{1,5})?", host):
        return False
    origin = headers.get("origin")
    if origin:
        try:
            parsed = urlsplit(origin)
        except ValueError:
            return False
        if parsed.scheme not in ("http", "https") or parsed.netloc.lower() != host:
            return False
    return True


@app.middleware("http")
async def protect(request: Request, call_next):
    if not local(request.headers):
        return JSONResponse({"error": "仅允许本机同源访问"}, status_code=403)
    try:
        response = await call_next(request)
    except Exception as exc:
        # Do not log the request, query text, model output or OS exception message.
        LOG.error("local_request_failed reason=%s", type(exc).__name__)
        response = JSONResponse({"error": "本机服务处理失败，请检查模型与可用资源。"}, status_code=500)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self' ws://127.0.0.1:* ws://localhost:*; "
        "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    )
    response.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
    return response


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"app": "sightline-local", "ready": True}


@app.get("/api/status")
def status():
    return {
        "yolo": YOLO_PATH.is_file(),
        "onnx": ONNX_PATH.is_file(),
        "clip": CLIP_PATH.is_file(),
        "ollama": ollama_status(),
        "loaded": list(engine.models),
        "runtime": engine.status(),
    }


@app.get("/api/benchmark")
def benchmark():
    if BENCH_REPORT.is_file():
        data = json.loads(BENCH_REPORT.read_text(encoding="utf-8"))
        coco_runs = []
        for name in ("torch", "onnx"):
            coco = BENCH_REPORT.with_name(f"coco2017-{name}.json")
            if coco.is_file():
                coco_runs.append(json.loads(coco.read_text(encoding="utf-8")))
        if coco_runs:
            data["coco"] = coco_runs[0]
            data["coco_runs"] = coco_runs
        privacy = BENCH_REPORT.with_name("privacy-ocr.json")
        if privacy.is_file():
            data["privacy_ocr"] = json.loads(privacy.read_text(encoding="utf-8"))
        return JSONResponse(data)
    return JSONResponse({"error": "尚未运行基准测试"}, status_code=404)


@app.get("/api/demo")
def demo():
    # Only a fixed public example, never a previously uploaded job.
    path = SAMPLES / "desk.json"
    if not path.is_file():
        return JSONResponse({"error": "尚未生成演示报告"}, status_code=404)
    return FileResponse(path, media_type="application/json")


@app.get("/samples/{name}")
def sample(name: str):
    if name not in {*IMAGES.values(), "desk-view.jpg", "street.mp4", "street.jpg"}:
        return JSONResponse({"error": "无此样例"}, status_code=404)
    path = SAMPLES / name
    if not path.is_file():
        return JSONResponse({"error": "缺少样例"}, status_code=404)
    return FileResponse(path)


@app.post("/api/analyze")
async def analyze(request: Request):
    """Single-image API. The body is raw image bytes; options are a JSON header."""
    from .config import IMAGE_MAX

    if request.headers.get("content-type", "").split(";")[0] not in (
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/bmp",
        "application/octet-stream",
    ):
        return JSONResponse({"error": "需要原始图片字节"}, status_code=415)
    if not slots.acquire(blocking=False):
        return JSONResponse({"error": "服务正忙，请稍后重试。"}, status_code=429)
    try:
        options = Options.model_validate_json(request.headers.get("x-vision-options", "{}"))
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > IMAGE_MAX:
                return JSONResponse({"error": "图片超过 20 MB。"}, status_code=413)
            data.extend(chunk)
        result = await run(engine.image, await run(decode_image, bytes(data)), options)
        return await run(_packet, result)
    except ValidationError:
        return JSONResponse({"error": "分析参数无效。"}, status_code=422)
    except VisionError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception:
        return JSONResponse({"error": "推理失败，请运行 doctor 检查本地模型。"}, status_code=500)
    finally:
        slots.release()


def _packet(result: Result) -> dict:
    return {"type": "result", "report": result.report, "preview": jpeg_string(result.frame)}


async def _receive_file(ws: WebSocket) -> bytes:
    data = await asyncio.wait_for(ws.receive_bytes(), timeout=120)
    if not data or len(data) > VIDEO_MAX:
        raise VisionError("文件为空或过大。")
    return data


async def _image(ws: WebSocket, job: Job):
    if job.sample and job.sample not in IMAGES:
        raise VisionError("样例类型不匹配。")
    data = (SAMPLES / IMAGES[job.sample]).read_bytes() if job.sample else await _receive_file(ws)
    frame = await run(decode_image, data)
    safe, scan = await run(engine.scan, frame, job.options)
    await ws.send_json(
        {"type": "perception", "report": scan.export(), "preview": await run(jpeg_string, safe)}
    )
    result = await run(engine.enrich, safe, scan, job.options)
    await ws.send_json(await run(_packet, result))


async def _camera_input(ws: WebSocket):
    packet = await asyncio.wait_for(ws.receive(), timeout=90)
    if packet["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(1000)
    if packet.get("text") == "stop":
        return None
    data = packet.get("bytes", b"")
    if not data or len(data) > 4 * 1024**2:
        raise VisionError("摄像头帧无效。")
    return await run(decode_image, data)


async def _sequence(ws: WebSocket, job: Job):
    video, recorder, buffer = None, None, None
    try:
        if job.mode == "video":
            if job.sample not in (None, "street"):
                raise VisionError("样例类型不匹配。")
            data = (SAMPLES / "street.mp4").read_bytes() if job.sample else await _receive_file(ws)
            video = await run(UploadedVideo, data)
            del data
            buffer = CappedBuffer()
        elif job.sample:
            raise VisionError("摄像头模式不接受样例。")
        fps = video.fps if video else 25.0
        seq = await run(Sequence, engine, job.options, fps, job.mode)
        await ws.send_json({"type": "ready", "total": video.total if video else 0, "fps": fps})
        last = 0.0
        while True:
            frame = await run(video.read) if video else await _camera_input(ws)
            if frame is None:
                break
            if video and seq.tracker.frame >= MAX_FRAMES:
                raise VisionError("超出网页帧数限制，请使用命令行。")
            safe, scan = await run(seq.step, frame, video.time_s if video else None)
            if video:
                if recorder is None:
                    recorder = await run(Recorder, buffer, fps, frame.shape)
                await run(recorder.write, await run(annotate, safe, scan.objects))
            now = perf_counter()
            if not video or now - last > 0.08 or seq.tracker.frame == video.total:
                await ws.send_json(
                    {
                        "type": "frame",
                        "report": scan.export(),
                        "stats": seq.stats(),
                        "preview": await run(jpeg_string, safe, 1080, 82),
                    }
                )
                last = now
        if recorder:
            await run(recorder.close)
        await ws.send_json({"type": "summarizing", "stats": seq.stats()})
        result = await run(seq.finish)
        if buffer:
            await ws.send_bytes(buffer.getvalue())
        await ws.send_json(await run(_packet, result))
    finally:
        if video:
            video.close()
        if recorder:
            with suppress(Exception):
                await run(recorder.close)
        if buffer:
            buffer.close()


@app.websocket("/api/stream")
async def stream(ws: WebSocket):
    if not local(ws.headers):
        await ws.close(code=1008)
        return
    await ws.accept()
    if not slots.acquire(blocking=False):
        await ws.send_json({"type": "error", "message": "服务正忙，请稍后重试。"})
        await ws.close()
        return
    try:
        start = await asyncio.wait_for(ws.receive_text(), timeout=15)
        if len(start) > 16384:
            raise VisionError("参数过长。")
        job = Job.model_validate_json(start)
        if job.mode == "image":
            await _image(ws, job)
        else:
            await _sequence(ws, job)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        if isinstance(exc, VisionError):
            message = str(exc)
        elif isinstance(exc, (ValidationError, json.JSONDecodeError, KeyError)):
            message = "输入格式无效，请检查选择的文件和参数。"
        elif isinstance(exc, TimeoutError):
            message = "等待输入超时。"
        else:
            message = f"处理失败（{type(exc).__name__}），请运行 doctor 检查本地环境。"
        with suppress(Exception):
            await ws.send_json({"type": "error", "message": message})
    finally:
        slots.release()
        with suppress(Exception):
            await ws.close()


register(app, engine, slots)
app.mount("/static", StaticFiles(directory=STATIC, check_dir=False), name="static")
