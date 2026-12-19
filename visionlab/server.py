"""Loopback-only startup, browser handoff and graceful local shutdown."""

from __future__ import annotations

import asyncio
import webbrowser
from pathlib import Path
from uuid import uuid4

import httpx
import uvicorn

from .config import ROOT, VIDEO_MAX, VisionError


def address(port: int) -> str:
    if not 1024 <= port <= 65535:
        raise VisionError("请使用 1024–65535 范围内的端口。")
    return f"http://127.0.0.1:{port}"


def online(url: str) -> bool:
    try:
        with httpx.Client(timeout=1.5, trust_env=False) as client:
            status = client.get(url + "/api/health").raise_for_status().json()
        return status == {"app": "sightline-local", "ready": True}
    except (ValueError, httpx.HTTPError):
        return False


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="ascii")
    except (OSError, UnicodeError):
        return ""


class Control:
    """Local file signal scoped to one launch. There is no shutdown HTTP endpoint."""

    def __init__(self, port: int):
        self.url = address(port)
        self.state = ROOT / ".work" / f"sightline-{port}.running"
        self.signal = self.state.with_suffix(".stop")
        self.token = uuid4().hex

    def start(self):
        self.state.parent.mkdir(exist_ok=True, parents=True)
        self.state.write_text(self.token, encoding="ascii")

    def requested(self) -> bool:
        return self.signal.exists() and _read(self.signal) == self.token

    def close(self):
        if self.requested():
            self.signal.unlink(missing_ok=True)
        if _read(self.state) == self.token:
            self.state.unlink(missing_ok=True)

    def stop(self):
        token = _read(self.state)
        if len(token) != 32 or not online(self.url):
            print("当前项目在该端口没有正在运行的工作台。")
            return
        self.signal.write_text(token, encoding="ascii")
        print("已请求工作台结束服务。")


def serve(port: int, open_browser: bool):
    control = Control(port)
    if online(control.url):
        if open_browser:
            webbrowser.open(control.url)
        else:
            print("工作台已在运行", control.url)
        return

    class LocalServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started:
                control.start()
                if open_browser:
                    await asyncio.to_thread(webbrowser.open, control.url)

        async def on_tick(self, counter):
            if counter % 10 == 0 and control.requested():
                self.should_exit = True
            return await super().on_tick(counter)

    config = uvicorn.Config(
        "visionlab.web:app",
        host="127.0.0.1",
        port=port,
        ws="websockets-sansio",
        ws_max_size=VIDEO_MAX,
        ws_max_queue=2,
        access_log=False,
        proxy_headers=False,
    )
    try:
        LocalServer(config).run()
    finally:
        control.close()
