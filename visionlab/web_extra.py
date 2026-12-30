"""Same-origin workbench features. No user-controlled paths, prompts or model endpoints."""

from __future__ import annotations

from contextlib import contextmanager

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool as run

from . import library
from .catalog import LABELS, NAMES
from .config import IMAGE_MAX, POLICY, REPORT_DIR, EventRules, VisionError
from .experiments import DEFAULTS, SUITES, Coordinator
from .media import decode_image
from .retrieval import COLORS, Filters

jobs = Coordinator()
LATEST = REPORT_DIR / "workbench"
REPORTS = (*SUITES, "camera", "export")


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field("", max_length=180)
    entry: int | None = Field(None, gt=0, lt=2**63)
    filters: Filters = Filters()


async def body(request, limit):
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > limit:
            raise VisionError("请求过大，请减少输入内容。")
        data.extend(chunk)
    return bytes(data)


def report_file(suite):
    if suite not in REPORTS:
        raise VisionError("未知评测。")
    path = LATEST / (suite + ".json")
    if not path.is_file():
        path = REPORT_DIR / (suite + ".json")
    return path


def register(app, engine, slots):
    def reserve(n):
        for taken in range(n):
            if not slots.acquire(blocking=False):
                for _ in range(taken):
                    slots.release()
                raise VisionError("本机有其他任务正在运行，请稍后再试。")

        def release():
            for _ in range(n):
                slots.release()

        return release

    @contextmanager
    def using(n=1):
        release = reserve(n)
        try:
            yield
        finally:
            release()

    @app.exception_handler(RequestValidationError)
    @app.exception_handler(ValidationError)
    async def invalid(request, exc):
        return JSONResponse({"error": "参数无效，请检查检索条件或区域坐标。"}, 422)

    @app.exception_handler(VisionError)
    async def controlled(request, exc):
        return JSONResponse({"error": str(exc)}, 400)

    @app.get("/api/library")
    def status():
        return {
            "stats": library.LIBRARY.status(),
            "colors": list(COLORS),
            "categories": [{"label": k, "name": NAMES[k]} for k in LABELS],
        }

    @app.get("/api/library/{entry}/preview")
    def preview(entry: int, still: bool = False):
        if not 0 < entry < 2**63:
            raise VisionError("无效的记录。")
        return Response(library.LIBRARY.preview(entry, still), media_type="image/jpeg")

    @app.delete("/api/library/{entry}")
    def remove(entry: int, group: bool = False):
        if not 0 < entry < 2**63:
            raise VisionError("无效的记录。")
        with using():
            db = library.LIBRARY
            deleted = db.delete_entry(entry, group)
            return {"deleted": deleted, "stats": db.status()}

    @app.post("/api/library/rebuild")
    def rebuild():
        with using():
            return library.LIBRARY.rebuild()

    @app.post("/api/search")
    async def query(request: Request):
        q = Query.model_validate_json(await body(request, 8192))
        with using():
            return await run(library.search, engine, q.filters, text=q.text.strip(), entry=q.entry)

    @app.post("/api/search/image")
    async def query_image(request: Request):
        filters = Filters.model_validate_json(request.headers.get("x-vision-filters", "{}"))
        with using():
            pixels = await run(decode_image, await body(request, IMAGE_MAX))
            return await run(library.search, engine, filters, image=pixels)

    @app.post("/api/rules")
    async def validate_rules(request: Request):
        return EventRules.model_validate_json(await body(request, 14400)).model_dump(mode="json")

    @app.post("/api/models/release")
    def release(group: str = "all"):
        with using(POLICY.max_tasks):
            return {"removed": engine.release(group), "runtime": engine.status()}

    @app.get("/api/experiments")
    def state():
        return {
            "job": jobs.state,
            "available": [key for key in REPORTS if report_file(key).is_file()],
            "suites": DEFAULTS,
        }

    @app.get("/api/experiments/{suite}")
    def result(suite: str):
        path = report_file(suite)
        if not path.is_file():
            return JSONResponse({"error": "尚未生成此报告。"}, 404)
        return FileResponse(path, media_type="application/json")

    @app.post("/api/experiments/{suite}")
    def launch(suite: str):
        # Exclusive access during timing and model release. Only the public suites
        # are selectable. A browser cannot start a camera hardware test here.
        release = reserve(POLICY.max_tasks)
        try:
            return jobs.launch(suite, engine, LATEST, release)
        except BaseException:
            release()
            raise
