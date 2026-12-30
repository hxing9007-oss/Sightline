"""Verify the running HTTP/WebSocket application using only its bundled public examples."""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from pathlib import Path

import av
import httpx
import numpy as np
from websockets.sync.client import connect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visionlab.config import EVENT_TYPES, ROOT, SAMPLES
from visionlab.integration_lab import test_rules
from visionlab.media import annotate, decode_image, encode_jpeg


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


def run_images(client: httpx.Client) -> dict[str, bytes]:
    outputs = {}
    for name, options in [
        ("privacy.png", {"backend": "onnx", "llm": False, "clip": False}),
        ("desk.jpg", {"confidence": 0.5}),
    ]:
        headers = {"Content-Type": "application/octet-stream", "X-Vision-Options": json.dumps(options)}
        response = client.post("/api/analyze", content=(SAMPLES / name).read_bytes(), headers=headers)
        response.raise_for_status()
        packet = response.json()
        report = packet["report"]
        preview = base64.b64decode(packet["preview"], validate=True)
        image = decode_image(preview)
        require(image.shape[:2] == (report["height"], report["width"]), "Unexpected demo image size")
        print(name, report["counts"], report["decision"]["status"], report["timings_ms"])
        if name == "privacy.png":
            kinds = {kind for row in report["texts"] if row["masked"] for kind in row["kinds"]}
            require({"姓名", "手机号", "邮箱", "地址", "指令风险"} <= kinds, "Missing redactions")
            for row in report["texts"]:
                if not row["masked"]:
                    continue
                x, y, x2, y2 = row["box"]
                patch = image[y:y2, x:x2].astype(float)
                require(np.mean(np.abs(patch - [31, 27, 24])) < 4, "Unexpected mask pixels")
            serialized = json_bytes(report).decode()
            for token in ["测试用户", "演示路", "example.invalid", "13800000000", "TEST_MARKER"]:
                require(token not in serialized, "A private field reached the report")
            outputs["privacy-redacted.jpg"] = preview
            outputs["privacy.json"] = json_bytes(report)
        else:
            require(not report["notes"], "The public sample needs its CLIP weights")
            labels = {obj["label"] for obj in report["objects"] if obj["verified"]}
            require({"cup", "laptop", "cell phone"} <= labels, "Lost expected desk objects")
            for item in report["decision"]["items"]:
                require(item["label"] in labels, "Unverified item in decision")
            outputs["desktop-annotated.jpg"] = encode_jpeg(annotate(image, report["objects"]), 95)
            outputs["desktop.json"] = json_bytes(report)
    return outputs


def run_video(url: str) -> dict[str, bytes]:
    options = {
        "backend": "onnx",
        "device": "cpu",
        "llm": True,
        "ocr": "sensitive",
        "rules": test_rules().model_dump(mode="json"),
    }
    with connect(url, max_size=170 * 1024**2, proxy=None, ping_timeout=120) as ws:
        ws.send(json.dumps({"mode": "video", "options": options}))
        ws.send((SAMPLES / "street.mp4").read_bytes())
        frames = []
        video = None
        while True:
            msg = ws.recv(timeout=300)
            if isinstance(msg, bytes):
                video = msg
                continue
            data = json.loads(msg)
            if data["type"] == "error":
                raise RuntimeError(data["message"])
            if data["type"] == "frame":
                frames.append(data["stats"]["frame"])
            if data["type"] == "result":
                report = data["report"]
                break
    stream = report["stream"]
    require(bool(video) and frames == sorted(set(frames)) and frames[-1] == 62, "Incomplete stream")
    require(stream["unique"] == len({track["id"] for track in stream["tracks"]}), "Track ID mismatch")
    require(not set(EVENT_TYPES) - set(stream["event_totals"]), "Missing event type")
    require(bool(stream["keyframes"]), "No protected keyframe")
    require(
        stream["event_summary"]["calls"] == 1 and stream["event_summary"]["status"] == "ok",
        "No live event summary",
    )
    with av.open(io.BytesIO(video)) as media:
        require(not media.streams.audio, "Unexpected audio")
        require(media.streams.video[0].codec_context.name == "h264", "Unexpected video codec")
        decoded = [(f.width, f.height) for f in media.decode(video=0)]
    require(len(decoded) == stream["frame"] == 62 and set(decoded) == {(640, 360)}, "Invalid video")
    print("Video verification", len(decoded), "frames", stream["unique"], "IDs", len(frames), "previews")
    return {"tracked.mp4": video, "tracking.json": json_bytes(report)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    host = f"127.0.0.1:{args.port}"
    with httpx.Client(base_url="http://" + host, timeout=300, trust_env=False) as client:
        require(client.get("/api/health").json()["app"] == "sightline-local", "Wrong application")
        outputs = run_images(client)
    outputs.update(run_video(f"ws://{host}/api/stream"))
    out = ROOT / "reports" / "examples"
    out.mkdir(exist_ok=True, parents=True)
    for name, data in outputs.items():
        (out / name).write_bytes(data)
    print(out)


if __name__ == "__main__":
    main()
