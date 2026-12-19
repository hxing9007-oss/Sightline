"""Exercise real decoding, output files and CLI validation without opening a physical camera."""

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import cv2
import pytest

from visionlab import cli, server
from visionlab.config import SAMPLES
from visionlab.media import UploadedVideo
from visionlab.pipeline import Engine
from visionlab.types import Object

LIGHT = ["--no-clip", "--no-llm", "--ocr", "off"]


@pytest.fixture
def light_detector(monkeypatch):
    def objects(self, frame, options, tracking):
        return [Object("D1", 41, (15, 30, 175, 155), 0.92)], "cpu"

    monkeypatch.setattr(Engine, "_objects", objects)


def load(path: Path) -> dict:
    return json.loads((path / "report.json").read_text(encoding="utf-8"))


def test_cli_image_unicode_and_no_overwrite(light_detector, tmp_path):
    source = tmp_path / "桌 面.png"
    source.write_bytes((SAMPLES / "privacy.png").read_bytes())
    dest = tmp_path / "分析 结果"
    args = ["image", str(source), "--out", str(dest), *LIGHT]
    assert cli.main(args) == 0
    report = load(dest)
    assert report["decision"]["status"] == "disabled"
    assert report["counts"]["objects"] == 1 and report["texts"] == []
    assert (dest / "annotated.jpg").read_bytes() != (dest / "view.jpg").read_bytes()
    assert cli.main(args) == 1
    assert report == load(dest)


@pytest.mark.parametrize("mode", ["video", "camera", "camera_record"])
def test_cli_recording_and_frame_limits(light_detector, tmp_path, mode, monkeypatch):
    dest = tmp_path / mode
    source = SAMPLES / "street.mp4"
    opened = []
    if mode.startswith("camera"):
        factory = cv2.VideoCapture

        def fake_camera(index):
            opened.append(index)
            return factory(str(source))

        monkeypatch.setattr(cv2, "VideoCapture", fake_camera)
        args = ["camera", "--index", "7", "--no-preview"]
        if mode == "camera_record":
            args.append("--record")
    else:
        args = ["video", str(source)]
    assert cli.main([*args, *LIGHT, "--timeline", "--max-frames", "4", "--out", str(dest)]) == 0
    assert opened == ([] if mode == "video" else [7])
    report = load(dest)
    assert report["stream"]["unique"] == 1 and report["stream"]["frame"] == 4
    lines = (dest / "timeline.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row)["frame"] for row in lines] == [1, 2, 3, 4]
    video = dest / "tracked.mp4"
    if mode == "camera":
        assert not video.exists()
    else:
        recording = UploadedVideo(video.read_bytes())
        try:
            assert recording.total == 4
            assert all(recording.read() is not None for _ in range(4))
            assert recording.read() is None
        finally:
            recording.close()


@pytest.mark.parametrize(
    "args",
    [
        ["image", "missing.jpg"],
        ["video", "missing.mp4"],
        ["image", "ignored.jpg", "--confidence", "nan"],
        ["image", "ignored.jpg", "--max-crops", "1000"],
        ["camera", "--max-frames", "0", "--no-preview"],
    ],
)
def test_input_rejections_do_not_save_results(tmp_path, args):
    assert cli.main([*args, "--out", str(tmp_path)]) == 1
    assert not list(tmp_path.iterdir())


def test_invalid_port():
    assert cli.main(["serve", "--port", "0"]) == 1


def test_local_stop_signal_only_affects_its_instance(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "ROOT", tmp_path)
    monkeypatch.setattr(server, "online", lambda _: True)
    old = server.Control(8870)
    new = server.Control(8870)
    old.start()
    old.stop()
    assert old.requested()
    new.start()
    assert not new.requested()
    old.close()
    assert new.state.is_file()
    new.stop()
    assert new.requested()
    new.close()
    assert not new.state.exists() and not new.signal.exists()


def test_live_server_lifecycle_no_camera_or_weights(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "ROOT", tmp_path)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    ctrl = server.Control(port)
    env = dict(os.environ, SIGHTLINE_HOME=str(tmp_path))
    cmd = [sys.executable, "-m", "visionlab", "serve", "--port", str(port)]
    child = subprocess.Popen(cmd, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        until = time.monotonic() + 60
        while not ctrl.state.exists() and child.poll() is None and time.monotonic() < until:
            time.sleep(0.1)
        assert ctrl.state.exists() and server.online(ctrl.url)
        browser = []
        monkeypatch.setattr(server.webbrowser, "open", browser.append)
        assert cli.main(["serve", "--port", str(port), "--open"]) == 0
        assert browser == [ctrl.url]
        assert cli.main(["stop", "--port", str(port)]) == 0
        assert child.wait(timeout=20) == 0
        assert not ctrl.state.exists() and not ctrl.signal.exists()
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=15)
