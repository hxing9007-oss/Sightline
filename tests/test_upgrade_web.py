import json
import time
from threading import Event

import numpy as np
import pytest
from fastapi.testclient import TestClient

from visionlab import experiments, library, web, web_extra
from visionlab.config import SAMPLES, VisionError
from visionlab.media import encode_jpeg
from visionlab.retrieval import Library
from visionlab.types import Object

ROOT = "http://127.0.0.1:8765"


def test_unexpected_model_failure_does_not_expose_query(client, monkeypatch, caplog):
    def failed(*args):
        raise RuntimeError("private@example.invalid")

    monkeypatch.setattr(web.engine, "embed_text", failed)
    response = client.post("/api/search", json={"text": "红色水杯"})
    assert response.status_code == 500 and response.headers["cache-control"] == "no-store"
    assert "private@" not in response.text + caplog.text and "RuntimeError" in caplog.text
    assert client.get("/api/health").status_code == 200


def test_rule_editor_rejects_non_simple_polygons(client):
    # Unequal lobes can pass an area-only check.
    for points in (
        [[0, 0], [1, 0.8], [0, 1], [0.7, 0]],
        [[0, 0], [1, 0], [1, 1], [0.5, 0], [0, 1]],
    ):
        assert client.post("/api/rules", json={"regions": [{"points": points}]}).status_code == 422
    concave = [[0, 0], [1, 0], [1, 1], [0.5, 0.45], [0, 1]]
    assert client.post("/api/rules", json={"regions": [{"points": concave}]}).status_code == 200


@pytest.fixture
def client(monkeypatch, tmp_path):
    db = Library(tmp_path / "history")
    monkeypatch.setattr(library, "LIBRARY", db)
    monkeypatch.setattr(web_extra, "LATEST", tmp_path / "lab")
    monkeypatch.setattr(web_extra, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(web_extra, "jobs", experiments.Coordinator())

    def images(rows):
        return np.ones((len(rows), 512), np.float32)

    monkeypatch.setattr(web.engine, "embed_text", images)
    monkeypatch.setattr(web.engine, "embed_images", images)
    monkeypatch.setattr(web.engine, "_protect", lambda frame, options: (frame.copy(), []))
    monkeypatch.setattr(
        web.engine, "_objects", lambda *args: ([Object("D1", 41, (2, 3, 100, 110), 0.91)], "cpu")
    )
    with TestClient(web.app, base_url=ROOT) as local:
        yield local


def test_end_to_end_history_http(client):
    data = encode_jpeg(np.full((130, 140, 3), (0, 0, 255), np.uint8))
    assert client.get("/api/library").json()["stats"]["entries"] == 0
    options = {"task": "detect", "history": True, "cache": False}
    resp = client.post(
        "/api/analyze",
        content=data,
        headers={"Content-Type": "image/jpeg", "X-Vision-Options": json.dumps(options)},
    )
    assert resp.status_code == 200
    record = resp.json()["report"]["history"]
    assert len(record["ids"]) == 2 and record["count"] == 2
    entry = record["ids"][1]
    assert client.get(f"/api/library/{entry}/preview?still=true").content.startswith(b"\xff\xd8")
    assert client.get(f"/api/library/{entry}/preview").headers["cache-control"] == "no-store"
    hits = client.post(
        "/api/search", json={"text": "红色水杯", "filters": {"kind": "object", "top_k": 1}}
    ).json()
    assert hits["results"][0]["id"] == entry and hits["applied"]["color"] == "红色"
    hits = client.post(
        "/api/search/image", headers={"X-Vision-Filters": json.dumps({"color": "红色"})}, content=data
    ).json()
    assert len(hits["results"]) == 2
    assert len(client.post("/api/search", json={"entry": entry}).json()["results"]) == 1
    assert client.post("/api/library/rebuild").json()["entries"] == 2
    assert client.delete(f"/api/library/{entry}?group=true").json()["deleted"] == 2
    assert client.delete(f"/api/library/{entry}").json()["deleted"] == 0
    assert client.get(f"/api/library/{entry}/preview").status_code == 400


def test_input_constraints_no_reflection_and_origin(client):
    pii = "sample@example.invalid"
    for query in (
        {"text": pii},
        {"text": "cup", "entry": 4},
        {"filters": {"category": pii}},
        {"filters": {"source": "bad"}},
        {"filters": {"top_k": 1000}},
        {"data": pii},
    ):
        resp = client.post("/api/search", json=query)
        assert resp.status_code in (400, 422) and pii not in resp.text
    assert client.post("/api/search", content=b"{" * 9000).status_code == 400
    assert client.post("/api/search/image", content=b"not an image").status_code == 400
    assert (
        client.post("/api/rules", json={"regions": [{"points": [[0, 0], [1, 2], [3, 4]]}]}).status_code
        == 422
    )
    assert client.post("/api/rules", json={"confirm": 4}).json()["confirm"] == 4
    assert client.post("/api/experiments/camera").status_code == 400
    assert client.post("/api/experiments/notreal").status_code == 400
    assert client.get("/api/experiments/notreal").status_code == 400
    assert client.get("/api/experiments/backend").status_code == 404
    assert client.post("/api/models/release?group=no_such").status_code == 400
    assert client.post("/api/models/release?group=cache").status_code == 200
    assert client.delete("/api/library/1", headers={"Origin": "https://other.example"}).status_code == 403
    assert client.get("/api/library/notint/preview").status_code == 422


def test_workbench_exclusive_runner_and_report_file(client, monkeypatch):
    wait = Event()

    def evaluate(suite, engine, progress, directory):
        progress(1, 2, "simulated step")
        wait.wait(4)
        directory.mkdir(exist_ok=True)
        (directory / "backend.json").write_text('{"ok":true}', encoding="utf8")

    monkeypatch.setattr(experiments, "evaluate", evaluate)
    try:
        assert client.post("/api/experiments/backend").status_code == 200
        assert client.get("/api/experiments").json()["job"]["status"] == "running"
        assert client.post("/api/models/release").status_code == 400
        assert client.post("/api/experiments/backend").status_code == 400
        assert client.post("/api/search", json={}).status_code == 400
    finally:
        wait.set()
    for _ in range(50):
        current = client.get("/api/experiments").json()
        if current["job"]["status"] != "running":
            break
        time.sleep(0.02)
    assert current["job"]["status"] == "done" and "backend" in current["available"]
    assert client.get("/api/experiments/backend").json() == {"ok": True}
    assert client.post("/api/models/release?group=cache").status_code == 200


def test_workbench_sanitizes_failed_evaluation(client, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("sample@example.invalid")

    monkeypatch.setattr(experiments, "evaluate", broken)
    client.post("/api/experiments/robustness")
    for _ in range(50):
        response = client.get("/api/experiments")
        if response.json()["job"]["status"] == "failed":
            break
        time.sleep(0.02)
    assert response.json()["job"]["status"] == "failed"
    assert "sample@" not in response.text


def test_history_failure_preserves_analysis(client, monkeypatch):
    def reject(*a, **kw):
        raise VisionError("private detail")

    monkeypatch.setattr(library, "protected", reject)
    payload = {"history": True, "task": "detect", "cache": False}
    response = client.post(
        "/api/analyze",
        content=(SAMPLES / "desk.jpg").read_bytes(),
        headers={"Content-Type": "image/jpeg", "X-Vision-Options": json.dumps(payload)},
    )
    assert response.status_code == 200 and "private detail" not in response.text
    r = response.json()["report"]
    assert "history" not in r and r["counts"]["objects"] == 1
    assert client.get("/api/library").json()["stats"]["entries"] == 0
