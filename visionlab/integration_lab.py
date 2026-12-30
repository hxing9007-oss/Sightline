"""Public, fixed inputs only. Exercise application paths without reading or changing user history."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import onnxruntime

from .config import EVENT_TYPES, SAMPLES, EventRules, Options, Region
from .library import Filters, Library, StreamCollector, save_image, search
from .media import UploadedVideo, decode_image
from .pipeline import Sequence
from .query_lab import check as check_queries
from .runtime import fingerprint


def test_rules():
    return EventRules(
        confirm=2,
        lost_seconds=0.18,
        dwell_seconds=0.35,
        still_seconds=0.30,
        still_ratio=0.025,
        cooldown=0.10,
        count_window=0.10,
        regions=tuple(
            Region(id=f"R{i + 1}", points=((x, 0), (x + 0.32, 0), (x + 0.32, 1), (x, 1)))
            for i, x in enumerate((0.14, 0.51))
        ),
    )


def compact(report):
    return {
        "device": report["device"],
        "counts": report["counts"],
        "quality": report["quality"],
        "route": report["route"],
        "timings_ms": report["timings_ms"],
        "decision_status": report["decision"]["status"],
        "audit": report["decision"]["audit"],
        "review_ids": report["decision"]["review_ids"],
        "objects": [{"id": r["id"], "evidence": r["evidence"]} for r in report["objects"]],
    }


def sample(name):
    return decode_image((SAMPLES / name).read_bytes())


def run(engine, n, progress):
    opts = Options(backend="onnx", device="cpu", reviews=2)
    progress(0, 9, "桌面物品、复核与本地建议")
    desk = sample("desk.jpg")
    sig = fingerprint(desk)
    primary = engine.image(desk, opts)
    repeat = engine.image(desk, opts)
    out = {
        "desk": compact(primary.report),
        "repeat": compact(repeat.report),
        "original_unchanged": sig == fingerprint(desk),
    }
    progress(1, 9, "单模型路由、提供程序回退")
    basic = Options(task="detect", backend="onnx", device="cuda", cache=False)
    out["detect"] = compact(engine.image(desk, basic).report)
    progress(2, 9, "敏感文字像素检查")
    privacy = engine.image(
        sample("privacy.png"), Options(task="text", backend="onnx", reviews=0, cache=False)
    )
    covered = []
    for row in privacy.report["texts"]:
        if row["masked"]:
            x, y, r, b = row["box"]
            covered.append(bool(np.all(privacy.frame[y:b, x:r] == [31, 27, 24])))
    out["privacy"] = {
        "counts": privacy.report["counts"],
        "masks_checked": len(covered),
        "opaque": sum(covered),
        "route": privacy.report["route"],
        "kinds": sorted({k for t in privacy.report["texts"] for k in t["kinds"]}),
    }
    progress(3, 9, "细分与模型冲突")
    fine = Options(task="fine", backend="onnx", confidence=0.25, ocr="off", reviews=2, cache=False)
    for image in ("coffee.jpg", "street.jpg"):
        out[image] = compact(engine.image(sample(image), fine).report)
    out["conflicts"] = []
    for key in ("desk", "coffee.jpg", "street.jpg"):
        for record in out[key]["objects"]:
            ev = record["evidence"]
            if any("不一致" in r for r in ev["initial"]["reasons"]):
                out["conflicts"].append(
                    {
                        "source": key,
                        "id": record["id"],
                        "rounds": len(ev["attempts"]),
                        "decision": ev["final"]["status"],
                    }
                )
    progress(4, 9, "视频跟踪、区域事件与关键帧")
    video = UploadedVideo((SAMPLES / "street.mp4").read_bytes())
    try:
        rules = test_rules()
        sequence = Sequence(engine, Options(backend="onnx", device="cpu", rules=rules), video.fps)
        fine_run = Sequence(engine, fine.model_copy(update={"cache": True, "rules": rules}), video.fps)
        collect = StreamCollector()
        while (frame := video.read()) is not None:
            safe, scan = sequence.step(frame, video.time_s)
            collect.observe(safe, scan, sequence.tracker, video.time_s, bool(sequence.events.new))
            if fine_run.tracker.frame < 12:
                fine_run.step(frame, video.time_s)
            if sequence.tracker.frame % 16 == 0:
                progress(4, 9, f"视频跟踪 · {sequence.tracker.frame} 帧")
    finally:
        video.close()
    progress(5, 9, "按事件汇总")
    result = sequence.finish()
    stream = result.report["stream"]
    out["video"] = {k: v for k, v in stream.items() if k not in ("keyframes", "tracks")}
    out["video"]["keyframes_saved"] = len(stream["keyframes"])
    out["video"]["rules"] = rules.model_dump(mode="json")
    out["video"]["track_points"] = sum(len(track["trail"]) for track in stream["tracks"])
    out["video"]["unobserved_event_types"] = sorted(set(EVENT_TYPES) - set(stream["event_totals"]))
    out["video"]["fine_first_frames"] = fine_run.stats()
    progress(6, 9, "临时索引、覆盖更新与关键帧定位")
    with tempfile.TemporaryDirectory(prefix="sightline-check-") as temp:
        db = Library(Path(temp))
        first = save_image(engine, primary, db)
        second = save_image(engine, primary, db)
        saved = collect.persist(engine, result, "video", db)
        db = Library(Path(temp))
        progress(7, 9, "语言与图像检索")
        queries = {
            "desk_text": search(
                engine, Filters(kind="object", top_k=3), text="桌面上的电子设备", library=db
            ),
            "red_cup": search(engine, Filters(top_k=3), text="红色水杯", library=db),
            "image": search(engine, Filters(kind="image", top_k=3), image=desk, library=db),
            "person": search(
                engine,
                Filters(kind="object", source="video", category="person", top_k=3),
                text="人群",
                library=db,
            ),
        }
        if second["count"] > 1:
            queries["similar"] = search(
                engine, Filters(kind="object", top_k=3), entry=second["ids"][1], library=db
            )
        objects = db.search(None, Filters(kind="object", source="video", top_k=100))
        query = queries["person"]["results"]
        out["library"] = {
            "updated": second["updated"] and first["media_id"] == second["media_id"],
            "stats": db.status(),
            "video": saved,
            "unique_track_ids": len({r["target"] for r in objects}),
            "tracks": len(objects),
            "keyframe_decodes": bool(query) and decode_image(db.preview(query[0]["id"], True)).size > 0,
            "queries": queries,
            "rebuild": db.rebuild(),
            "deleted": db.delete(second["media_id"], True) + db.delete(saved["media_id"], True),
            "after_deletion": db.status(),
        }
    out["chinese_examples"] = check_queries(
        engine, lambda i, total, msg: progress(8, 9, f"{msg} · {i + 1}/{total}")
    )
    progress(8, 9, "汇总检查")
    out["checks"] = {
        "original_unchanged": out["original_unchanged"],
        "cpu_fallback": out["detect"]["device"] == "cpu" and bool(out["detect"]["route"]["fallbacks"])
        if "CUDAExecutionProvider" not in onnxruntime.get_available_providers()
        else out["detect"]["device"] in ("cpu", "cuda"),
        "detect_only": not any(
            out["detect"]["route"]["calls"].get(k) for k in ("clip", "ocr", "qwen", "reviews")
        ),
        "image_cache": out["repeat"]["route"]["cache"] == "hit"
        and out["repeat"]["route"].get("enrichment_cache") == "hit",
        "track_cache": fine_run.hits > 0,
        "local_decision": primary.report["decision"]["status"] == "ok",
        "ocr_opaque": bool(covered) and all(covered),
        "conflict_review": any(r["rounds"] for r in out["conflicts"]),
        "all_event_types": not out["video"]["unobserved_event_types"],
        "event_llm": stream["event_summary"]["status"] == "ok",
        "track_dedup": len(objects) == out["library"]["unique_track_ids"] > 0,
        "video_hit": out["library"]["keyframe_decodes"],
        "index_clean": not out["library"]["after_deletion"]["entries"],
        "image_query": bool(queries["image"]["results"])
        and queries["image"]["results"][0]["media_id"] == second["media_id"],
        "similar": bool(queries.get("similar", {}).get("results"))
        and all(row["id"] != second["ids"][1] for row in queries["similar"]["results"]),
        "index_update": out["library"]["updated"]
        and out["library"]["rebuild"]["entries"] == out["library"]["stats"]["entries"],
    }
    if out["chinese_examples"]["status"] == "ok":
        objects, images, electronics = (
            q["hits"] for q in out["chinese_examples"]["queries"] if not q["filters"]["semantic_only"]
        )
        out["checks"].update(
            red_cup=any((r.get("gt_iou") or 0) >= 0.5 and "红色" in r["color"] for r in objects),
            red_scene=any(
                r["source"] in {o["source"] for o in objects if (o.get("gt_iou") or 0) >= 0.5}
                for r in images
            ),
            electronics=bool(electronics)
            and electronics[0]["label"] in {"laptop", "cell phone", "keyboard", "tv", "mouse"},
        )
    return out
