"""Real weights, real OCR, no network targets except the loopback Ollama daemon."""

import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from visionlab import web
from visionlab.config import SAMPLES, Options
from visionlab.media import UploadedVideo, decode_image, encode_jpeg
from visionlab.privacy import mask
from visionlab.reasoning import ollama_status
from visionlab.types import overlap


@pytest.fixture(scope="module")
def engine():
    return web.engine


@pytest.fixture(scope="module")
def desk():
    return decode_image((SAMPLES / "desk.jpg").read_bytes())


@pytest.mark.models
def test_two_backends_and_matched_boxes(engine, desk):
    a, _ = engine._objects(desk, Options(backend="torch", confidence=0.50), False)
    b, _ = engine._objects(desk, Options(backend="onnx", confidence=0.50), False)
    assert len(a) == len(b) > 0
    assert {obj.label for obj in a} >= {"laptop", "cup", "cell phone"}
    for one in a:
        comparable = [two for two in b if two.label == one.label and overlap(two.box, one.box) > 0.97]
        assert comparable and abs(one.confidence - comparable[0].confidence) < 0.002
    for backend in ("torch", "onnx"):
        device = engine._automatic[backend]
        original = engine.models[f"{backend}/{device}"]
        engine._objects(desk, Options(backend=backend, device=device), False)
        assert engine.models[f"{backend}/{device}"] is original
        assert f"{backend}/auto" not in engine.models


@pytest.mark.models
def test_private_card_end_to_end(engine):
    image = decode_image((SAMPLES / "privacy.png").read_bytes())
    result = engine.image(image, Options(backend="onnx", llm=False, clip=False))
    r = result.report
    assert r["counts"]["redacted"] >= 5
    kinds = {k for row in r["texts"] for k in row["kinds"]}
    assert {"地址", "手机号", "指令风险", "邮箱", "姓名"}.issubset(kinds)
    for row in r["texts"]:
        if row["masked"]:
            x1, y1, x2, y2 = row["box"]
            assert np.all(result.frame[y1:y2, x1:x2] == [31, 27, 24])
    serialized = json.dumps(r, ensure_ascii=False)
    for secret in ["13800000000", "example.invalid", "演示路", "测试用户", "TEST_MARKER"]:
        assert secret not in serialized
    all_safe, rows = engine._protect(image, Options(ocr="all_text"))
    assert rows and all(row.masked and not row.terms for row in rows)
    assert np.array_equal(all_safe, mask(image, rows))
    assert not np.array_equal(image, all_safe)


@pytest.mark.models
@pytest.mark.ollama
def test_real_vision_clip_ocr_and_qwen(engine, desk):
    assert ollama_status(timeout=4)["ready"]
    result = engine.image(desk, Options(confidence=0.5))
    data = result.report
    assert not data["notes"]
    items = {o["label"]: o for o in data["objects"]}
    assert items["cup"]["clip"]["state"] == "aligned"
    assert items["laptop"]["text"]
    assert data["decision"]["status"] == "ok"
    evidence = {(o["id"], o["label"]) for o in data["objects"] if o["verified"]}
    assert data["decision"]["audit"]["proposed_entities"] > 0
    assert data["decision"]["items"]
    for item in data["decision"]["items"]:
        assert (item["id"], item["label"]) in evidence


@pytest.mark.models
def test_camera_with_recorded_frames_and_real_detector():
    """Exercise the full camera protocol with a public clip, never open a physical camera."""
    source = UploadedVideo((SAMPLES / "street.mp4").read_bytes())
    try:
        with (
            TestClient(web.app, base_url="http://127.0.0.1:8765") as api,
            api.websocket_connect("ws://127.0.0.1:8765/api/stream") as ws,
        ):
            opts = Options(ocr="off", clip=False, llm=False)
            ws.send_json({"mode": "camera", "options": opts.model_dump()})
            assert ws.receive_json()["type"] == "ready"
            retained = None
            for i in range(1, 9):
                bgr = source.read()
                assert bgr is not None and cv2.mean(bgr)[0] > 0
                ws.send_bytes(encode_jpeg(bgr))
                packet = ws.receive_json()
                assert packet["type"] == "frame" and packet["stats"]["frame"] == i
                ids = {obj["track_id"] for obj in packet["report"]["objects"]}
                retained = ids if retained is None else retained & ids
            ws.send_text("stop")
            assert ws.receive_json()["type"] == "summarizing"
            report = ws.receive_json()["report"]
            assert report["mode"] == "camera" and report["stream"]["frame"] == 8
            assert len(retained) >= 2
            assert report["stream"]["unique"] == len(report["stream"]["tracks"])
    finally:
        source.close()
