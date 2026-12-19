import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from visionlab import web
from visionlab.config import SAMPLES
from visionlab.media import UploadedVideo, encode_jpeg
from visionlab.types import Object

WS_URL = "ws://127.0.0.1:8765/api/stream"


@pytest.fixture
def client(monkeypatch):
    def objects(*_):
        return [Object("D1", 41, (0, 0, 90, 80), 0.93)], "cpu"

    monkeypatch.setattr(web.engine, "_objects", objects)
    with TestClient(web.app, base_url="http://127.0.0.1:8765") as api:
        yield api


def light():
    return {"llm": False, "clip": False, "ocr": "off"}


def test_loopback_only_and_static_asset_scope(client):
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["ready"]
    assert client.get("/samples/privacy.png").status_code == 200
    assert client.get("/samples/desk.json").status_code == 404
    assert client.get("/unrelated").status_code == 404
    assert client.get("/", headers={"host": "bad.example"}).status_code == 403
    assert client.get("/", headers={"origin": "https://other.example"}).status_code == 403
    assert client.get("/", headers={"origin": "http://127.0.0.1:5555"}).status_code == 403
    assert client.get("/").headers["cache-control"] == "no-store"
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(WS_URL, headers={"origin": "https://other.example"}),
    ):
        pass


def test_raw_image_and_malformed_input(client):
    data = encode_jpeg(np.zeros((100, 110, 3), np.uint8))
    hdr = {"content-type": "image/jpeg", "x-vision-options": json.dumps(light())}
    result = client.post("/api/analyze", content=data, headers=hdr)
    assert result.status_code == 200
    body = result.json()
    assert body["report"]["objects"][0]["name"] == "杯子"
    assert body["report"]["decision"]["status"] == "disabled" and body["preview"]
    assert client.post("/api/analyze", content=b"bad", headers=hdr).status_code == 400
    assert client.post("/api/analyze", json={}).status_code == 415
    for invalid in [
        {"path": "C:/private"},
        {"confidence": 0.0},
        {"ollama_url": "https://example.invalid"},
        {"backend": "bad"},
        {"confidence": float("nan")},
    ]:
        hdr["x-vision-options"] = json.dumps(invalid)
        assert client.post("/api/analyze", content=data, headers=hdr).status_code == 422


def test_metrics_combines_only_present_runs(client, tmp_path, monkeypatch):
    main = tmp_path / "benchmark.json"
    monkeypatch.setattr(web, "BENCH_REPORT", main)
    assert client.get("/api/benchmark").status_code == 404
    main.write_text('{"images": 8}', encoding="utf-8")
    assert client.get("/api/benchmark").json() == {"images": 8}
    for backend in ("torch", "onnx"):
        (tmp_path / f"coco2017-{backend}.json").write_text(json.dumps({"backend": backend}))
    (tmp_path / "privacy-ocr.json").write_text('{"images": 18}')
    result = client.get("/api/benchmark").json()
    assert [d["backend"] for d in result["coco_runs"]] == ["torch", "onnx"]
    assert result["coco"] == result["coco_runs"][0]
    assert result["privacy_ocr"]["images"] == 18


def test_ws_image_two_phases_and_error(client):
    with client.websocket_connect(WS_URL) as ws:
        ws.send_json({"mode": "image", "sample": "desk", "options": light()})
        msg = ws.receive_json()
        assert msg["type"] == "perception" and msg["preview"]
        assert ws.receive_json()["report"]["decision"]["items"][0]["id"] == "D1"
    with client.websocket_connect(WS_URL) as ws:
        ws.send_json({"mode": "camera", "sample": "../../private"})
        assert ws.receive_json()["type"] == "error"


def test_camera_protocol_with_synthetic_frames(client):
    jpeg = encode_jpeg(np.zeros((200, 320, 3), np.uint8))
    with client.websocket_connect(WS_URL) as ws:
        ws.send_json({"mode": "camera", "options": light()})
        assert ws.receive_json()["type"] == "ready"
        for index in range(4):
            ws.send_bytes(jpeg)
            data = ws.receive_json()
            assert data["type"] == "frame" and data["stats"]["frame"] == index + 1
            assert data["stats"]["unique"] == 1
        ws.send_text("stop")
        assert ws.receive_json()["type"] == "summarizing"
        final = ws.receive_json()
        assert final["report"]["stream"]["tracks"][0]["hits"] == 4


def test_uploaded_file_protocol_yields_playable_mp4(client):
    with client.websocket_connect(WS_URL) as ws:
        ws.send_json({"mode": "video", "options": light()})
        ws.send_bytes((SAMPLES / "street.mp4").read_bytes())
        assert ws.receive_json()["total"] == 62
        while (msg := ws.receive_json())["type"] != "summarizing":
            assert msg["type"] == "frame"
        assert msg["stats"]["frame"] == 62
        out = UploadedVideo(ws.receive_bytes())
        assert out.total == 62 and out.read().shape == (360, 640, 3)
        out.close()
        assert ws.receive_json()["report"]["stream"]["unique"] == 1


def test_privacy_engine_failure_does_not_return_preview(client, monkeypatch):
    def fail(*_):
        raise OSError("RAW_TEXT")

    monkeypatch.setitem(web.engine.models, "ocr", fail)
    data = encode_jpeg(np.zeros((96, 128, 3), np.uint8))
    resp = client.post("/api/analyze", content=data, headers={"content-type": "image/jpeg"})
    assert resp.status_code == 400 and "preview" not in resp.json()
    assert "RAW_TEXT" not in resp.text
