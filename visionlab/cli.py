"""CLI for local image, stream, setup and repeatable experiments."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from .config import BENCH_REPORT, IMAGE_MAX, ROOT, Options, VisionError


def _arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m visionlab", description="Sightline 多模型视觉感知工作台"
    )
    actions = parser.add_subparsers(dest="action", required=True)
    setup = actions.add_parser("prepare", help="校验、下载模型和可选评测数据")
    setup.add_argument("--dataset", action="store_true", help="同时准备 COCO8")
    setup.add_argument(
        "--full-coco", action="store_true", help="准备完整 COCO val2017 图片与标注（约 1 GB）"
    )
    setup.add_argument("--no-clip", action="store_true")
    actions.add_parser("doctor", help="检查虚拟环境、模型、CPU / GPU 及本地 Ollama")
    actions.add_parser("export", help="导出 ONNX 并验证数值一致性")
    web = actions.add_parser("serve", help="启动本地中文工作台")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--open", action="store_true", help="在默认浏览器打开")

    stop = actions.add_parser("stop", help="请求当前项目的本地工作台退出")
    stop.add_argument("--port", type=int, default=8765)

    for mode, description in [("image", "图片分析"), ("video", "视频跟踪"), ("camera", "摄像头跟踪")]:
        arg = actions.add_parser(mode, help=description)
        if mode == "camera":
            arg.add_argument("--index", type=int, default=0)
            arg.add_argument("--record", action="store_true", help="显式保存处理后的摄像头视频")
        else:
            arg.add_argument("source", type=Path)
        if mode != "image":
            arg.add_argument("--max-frames", type=int, help="处理指定帧数后停止")
            arg.add_argument("--preview", action=argparse.BooleanOptionalAction, default=mode == "camera")
            arg.add_argument("--timeline", action="store_true", help="额外输出逐帧目标表 JSONL")
        arg.add_argument("--out", type=Path, help="新建输出目录，默认 runs/日期-随机编号")
        arg.add_argument("--backend", choices=["torch", "onnx"], default="torch")
        arg.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        arg.add_argument("--confidence", type=float, default=0.35)
        arg.add_argument("--iou", type=float, default=0.55)
        arg.add_argument("--ocr", choices=["sensitive", "all_text", "off"], default="sensitive")
        arg.add_argument("--faces", action="store_true", help="额外遮挡检测到的正面人脸")
        arg.add_argument("--no-clip", action="store_true")
        arg.add_argument("--no-llm", action="store_true")
        arg.add_argument("--max-crops", type=int, default=12)
        arg.add_argument("--task", choices=("auto", "detect", "fine", "text", "organize"), default="auto")
        arg.add_argument("--reviews", type=int, default=1)
        arg.add_argument("--history", action="store_true", help="将额外脱敏的缩略图和向量保存至本机历史库")
        arg.add_argument("--no-cache", action="store_true")
        arg.add_argument("--no-adaptive", action="store_true")
        arg.add_argument("--rules", type=Path, help="视频区域与事件策略 JSON")

    bench = actions.add_parser("benchmark", help="检测、推理速度、隐私、幻觉和指令隔离评估")
    bench.add_argument("--dataset", type=Path, default=ROOT / "data" / "coco8")
    bench.add_argument("--split", choices=["train", "val", "all"], default="val")
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--no-llm", action="store_true")
    bench.add_argument("--out", type=Path, default=BENCH_REPORT)
    from .experiments import SUITES

    lab = actions.add_parser("evaluate", help="运行一个扩展实验或全部实验")
    lab.add_argument("suite", choices=(*SUITES, "all"))
    lab.add_argument("--limit", type=int)
    query = actions.add_parser("search", help="在已授权入库的记录中搜索")
    query.add_argument("text", nargs="?", default="")
    query.add_argument("--image", type=Path)
    query.add_argument("--entry", type=int)
    query.add_argument("--category", default="")
    query.add_argument("--color", default="")
    query.add_argument("--kind", choices=["all", "image", "object", "video"], default="all")
    query.add_argument("--source", choices=["all", "video", "image", "camera"], default="all")
    query.add_argument("--threshold", type=float, default=0.0)
    query.add_argument(
        "--semantic-only",
        action="store_true",
        help="按 CLIP 语义排序，保留手动筛选，关闭从文字自动提取的类别与颜色条件",
    )
    query.add_argument("--top-k", type=int, default=10)
    query.add_argument("--start")
    query.add_argument("--end")
    library = actions.add_parser("library", help="管理本机检索库")
    library.add_argument("operation", choices=("status", "rebuild", "delete", "delete-media"))
    library.add_argument("key", nargs="?")
    return parser


def doctor() -> int:
    from importlib.metadata import PackageNotFoundError, version

    from .assets import CLIP, YOLO
    from .config import ONNX_PATH
    from .reasoning import ollama_status

    print("Python", sys.version.split()[0], sys.executable)
    print("虚拟环境", "是" if sys.prefix != sys.base_prefix else "否")
    missing = 0
    for name in [
        "torch",
        "torchvision",
        "faiss-cpu",
        "jsonschema",
        "pycocotools",
        "psutil",
        "ultralytics",
        "lap",
        "opencv-python",
        "clip-anytorch",
        "rapidocr-onnxruntime",
        "onnxruntime",
        "onnx",
        "av",
        "fastapi",
        "uvicorn",
    ]:
        try:
            print(f"  {name:<25} {version(name)}")
        except PackageNotFoundError:
            print(name, "未安装")
            missing += 1
    try:
        import onnxruntime
        import torch

        print("PyTorch", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
        print("ONNX Runtime", ", ".join(onnxruntime.get_available_providers()))
    except (ImportError, OSError) as exc:
        print("无法加载推理库", type(exc).__name__)
        missing += 1
    for item in [YOLO, CLIP]:
        ok = item.verify()
        print(item.path.name, "校验通过" if ok else "缺少或校验失败")
        missing += int(not ok)
    print("ONNX", "就绪" if ONNX_PATH.exists() else "可运行 export 生成")
    service = ollama_status()
    print("Ollama", service["model"], "就绪" if service["ready"] else "暂不可用，将使用规则分析")
    return int(bool(missing))


def _options(args) -> Options:
    from pydantic import ValidationError

    try:
        return Options(
            backend=args.backend,
            device=args.device,
            confidence=args.confidence,
            iou=args.iou,
            clip=not args.no_clip,
            ocr=args.ocr,
            faces=args.faces,
            llm=not args.no_llm,
            max_crops=args.max_crops,
            task=args.task,
            cache=not args.no_cache,
            adaptive=not args.no_adaptive,
            history=args.history,
            reviews=args.reviews,
            rules=json.loads(args.rules.read_text(encoding="utf-8-sig")) if args.rules else {},
        )
    except (ValidationError, ValueError) as exc:
        raise VisionError("请检查阈值、复核次数、裁剪数和区域规则 JSON。") from exc


def _save(result, out: Path) -> None:
    from .media import annotate, encode_jpeg

    report = result.report
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "view.jpg").write_bytes(encode_jpeg(result.frame, 95))
    (out / "annotated.jpg").write_bytes(encode_jpeg(annotate(result.frame, report["objects"]), 95))
    print(report["decision"]["summary"], "分析模式", report["decision"]["status"])
    if report.get("stream"):
        s = report["stream"]
        print(f"共 {s['frame']} 帧，累计 {s['unique']} 个轨迹 ID，处理 {s['processing_fps']} FPS。")
    for note in report["notes"]:
        print("提示", note)
    print("输出目录", out.resolve())


def _sequence(args, out: Path, engine, options: Options):
    import cv2

    from .media import Recorder, annotate, valid_fps
    from .pipeline import Sequence

    camera = args.action == "camera"
    if args.max_frames is not None and args.max_frames <= 0:
        raise VisionError("--max-frames 须为正整数。")
    if not camera and not args.source.is_file():
        raise VisionError("找不到视频文件。")
    cap = cv2.VideoCapture(args.index if camera else str(args.source.resolve()))
    recorder = log = None
    name = "Sightline | Q / ESC to stop"
    try:
        if not cap.isOpened():
            raise VisionError("无法打开输入，请检查视频格式或摄像头权限、设备编号。")
        fps = valid_fps(cap.get(cv2.CAP_PROP_FPS))
        seq = Sequence(engine, options, fps, args.action)
        if args.timeline:
            log = (out / "timeline.jsonl").open("w", encoding="utf-8")
        while args.max_frames is None or seq.tracker.frame < args.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            source_time = None
            if not camera:
                stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if (
                    stamp >= 0
                    and (seq.tracker.frame == 0 or stamp > seq.timestamp)
                    and stamp < float("inf")
                ):
                    source_time = stamp
                else:
                    source_time = seq.timestamp + 1 / fps
            safe, scan = seq.step(frame, source_time)
            marked = annotate(safe, scan.objects)
            if not camera or args.record:
                if recorder is None:
                    recorder = Recorder(out / "tracked.mp4", fps, marked.shape)
                recorder.write(marked)
            if log:
                log.write(
                    json.dumps(
                        {
                            "frame": seq.tracker.frame,
                            "time_s": round(seq.timestamp, 4),
                            "events": seq.events.new,
                            **scan.export(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            if seq.tracker.frame % 30 == 0:
                print(
                    f"frame={seq.tracker.frame} ids={len(seq.tracker.history)} fps={seq.stats()['processing_fps']}"
                )
            if args.preview:
                cv2.imshow(name, marked)
                if (
                    cv2.waitKey(1) & 255 in (ord("q"), 27)
                    or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
                ):
                    break
    finally:
        cap.release()
        if args.preview:
            cv2.destroyAllWindows()
        if log:
            log.close()
        if recorder:
            recorder.close()
    print("正在分析代表帧…")
    return seq.finish()


def _run(args) -> None:
    from .media import decode_image
    from .pipeline import Engine

    options = _options(args)
    engine = Engine()
    out = args.out or ROOT / "runs" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6])
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise VisionError("输出目录非空，请指定新目录以免覆盖已有分析。")
    out.mkdir(exist_ok=True, parents=True)
    if options.ocr == "off" or options.task == "detect":
        print("注意：本次不进行文字识别或文字脱敏。")
    if args.action == "image":
        if not args.source.is_file() or args.source.stat().st_size > IMAGE_MAX:
            raise VisionError("图片不存在或超过 20 MB。")
        result = engine.image(decode_image(args.source.read_bytes()), options)
    else:
        result = _sequence(args, out, engine, options)
    _save(result, out)


def main(argv=None) -> int:
    args = _arguments().parse_args(argv)
    try:
        if args.action == "prepare":
            from .assets import prepare

            prepare(dataset=args.dataset, clip=not args.no_clip, full_coco=args.full_coco)
        elif args.action == "doctor":
            return doctor()
        elif args.action == "export":
            import hashlib
            from datetime import UTC
            from importlib.metadata import version

            from .config import ONNX_PATH, REPORT_DIR
            from .detection import export_onnx

            report = {
                "created_at": datetime.now(UTC).isoformat(),
                "result": export_onnx(),
                "sha256": hashlib.sha256(ONNX_PATH.read_bytes()).hexdigest(),
                "packages": {lib: version(lib) for lib in ("torch", "onnx", "onnxruntime")},
            }
            REPORT_DIR.mkdir(parents=True, exist_ok=True)
            (REPORT_DIR / "export.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
            )
            print(json.dumps(report["result"], ensure_ascii=False, indent=2))
        elif args.action == "benchmark":
            from .evaluation import benchmark

            benchmark(args.dataset, args.split, args.repeats, not args.no_llm, args.out)
        elif args.action == "evaluate":
            from .experiments import SUITES, evaluate
            from .pipeline import Engine

            engine = Engine()
            for name in SUITES if args.suite == "all" else (args.suite,):
                report = evaluate(name, engine, args.limit)
                print(name, report["seconds"], "秒，输出至 reports/upgrade/")
                engine.release()
        elif args.action == "library":
            from .library import LIBRARY

            if args.operation == "status":
                out = LIBRARY.status()
            elif args.operation == "rebuild":
                out = LIBRARY.rebuild()
            elif not args.key:
                raise VisionError("需要记录 ID 或媒体组 ID。")
            else:
                out = {"deleted": LIBRARY.delete(args.key, args.operation == "delete-media")}
            print(json.dumps(out, ensure_ascii=False))
        elif args.action == "search":
            from .library import Filters, search
            from .media import decode_image
            from .pipeline import Engine

            f = Filters.model_validate({k: v for k, v in vars(args).items() if k in Filters.model_fields})
            if args.image and (not args.image.is_file() or args.image.stat().st_size > IMAGE_MAX):
                raise VisionError("请检查查询图片文件。")
            image = decode_image(args.image.read_bytes()) if args.image else None
            print(
                json.dumps(
                    search(Engine(), f, text=args.text, image=image, entry=args.entry),
                    ensure_ascii=False,
                    indent=2,
                )
            )
        elif args.action == "serve":
            from .server import serve

            serve(args.port, args.open)
        elif args.action == "stop":
            from .server import Control

            Control(args.port).stop()
        else:
            _run(args)
        return 0
    except (VisionError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except ValueError:
        print("错误：请检查输入、检索条件和模型配置。", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
