"""Render the measured V2 snapshot from published JSON. Run check_reports first."""

from __future__ import annotations

import re

from check_reports import FOLDER, read
from check_reports import main as check_reports

LABEL = {
    "blur": "模糊 σ",
    "dark": "亮度比例",
    "noise": "噪声 σ",
    "occlusion": "遮挡宽度比",
    "compression": "JPEG 质量",
    "resolution": "分辨率比例",
    "clean": "原图",
}
STAGES = {"detector": "原始候选", "initial": "首次融合", "reviewed": "复核后确认"}
CHECKS = {
    "original_unchanged": "原始像素不变",
    "cpu_fallback": "设备选择与回退",
    "detect_only": "只调用检测器",
    "image_cache": "图片缓存",
    "track_cache": "稳定轨迹缓存",
    "local_decision": "本地收纳建议",
    "ocr_opaque": "敏感像素遮挡",
    "conflict_review": "类别冲突复核",
    "all_event_types": "七类事件",
    "event_llm": "事件摘要",
    "track_dedup": "轨迹向量去重",
    "video_hit": "视频命中与关键帧解码",
    "index_clean": "临时库删除",
    "image_query": "以图搜图",
    "similar": "相似检索排除自身",
    "index_update": "增量更新和重建",
    "red_cup": "红杯区域命中",
    "red_scene": "红杯整图命中",
    "electronics": "桌面电子设备",
}


def pct(x):
    return "—" if x is None else f"{x:.2%}"


def table(header, rows):
    def line(items):
        return "| " + " | ".join(str(v) if v is not None else "—" for v in items) + " |"

    return "\n".join(
        [line(header), line(["---"] + ["---:"] * (len(header) - 1)), *(line(row) for row in rows)]
    )


def result(name):
    return read(name)["result"]


def build():
    check_reports()
    test = (FOLDER / "test-results.txt").read_text(encoding="utf8")
    line = next(row for row in reversed(test.splitlines()) if re.search(r"\b\d+ passed\b", row))
    coverage = next(row for row in test.splitlines() if row.startswith("TOTAL")).split()[-1]
    a = read("integration")
    d = a["result"]
    checks = d["checks"]
    fusion = result("fusion")
    search = result("retrieval")
    robust = result("robustness")
    backend = result("backend")
    security = result("security")
    scene = result("scene")
    stream = d["video"]
    lib = d["library"]
    parts = []
    add = parts.append
    add("# 镜析 2.0 · 本机验收与对照实验")
    add(
        f"报告汇总于 Windows 本机的项目虚拟环境。最近一次集成运行始于 {a['created_at']}。各组保留独立运行时间、阈值、样本和配置。只统计实际产生的记录。"
    )
    add(
        f"**{sum(checks.values())} / {len(checks)} 项应用检查通过。** [完整测试输出](test-results.txt)记录 `{line}`，语句覆盖率 {coverage}。覆盖率仅统计 pytest 进程内执行的路径，独立实验、真实接口回放与摄像头实测另行记录。"
    )
    add("**主要结论**")
    a0, a1 = fusion["summary"]["detector"], fusion["summary"]["reviewed"]
    add(
        f"- 在 {fusion['images']} 张独立图片上，按证据发布后，精确率由 {pct(a0['precision'])} 变为 {pct(a1['precision'])}，召回率由 {pct(a0['recall'])} 变为 {pct(a1['recall'])}。画面仍保留所有检测候选，收纳建议只使用已确认项。\n"
        f"- 检索实验含 {search['images']} 张图和 {search['corpus']['object']['size']} 个裁剪，文字搜物品的 Recall@5 为 {pct(search['corpus']['object']['text']['at']['5']['recall'])}。\n"
        f"- 有效的完整防御挑战中，{security['profiles']['protected']['success']} / {security['profiles']['protected']['valid_attacks']} 次发布了指定错误类别。样本为虚构干扰，不足以断言开放场景的攻击成功率。"
    )
    add("## 1. 环境和独立性")
    add(
        f"Python {a['python']}，PyTorch {a['packages']['torch']}，ONNX Runtime {a['packages']['onnxruntime']} CPU，FAISS CPU {a['packages']['faiss-cpu']}，RapidOCR {a['packages']['rapidocr-onnxruntime']}，OpenCV {a['packages']['opencv-python']}。本机 GPU 为 RTX 3050 Laptop 4 GB，内存 16 GB。语言模型为 {security['model']['model']}，{security['model']['quantization']}。未训练或微调模型。"
    )
    add(
        "COCO val2017 按图片 ID 升序选取，偏移从 0 开始。核验脚本对以下六组图片 ID 做两两交集检查。历史完整验证集与手选中文示例单独展示。"
    )
    add(
        table(
            ["用途", "起始偏移", "图片数", "原始记录"],
            [
                ["鲁棒性", 0, robust["images"], "[robustness.json](robustness.json)"],
                ["后端对照", 200, backend["images"], "[backend.json](backend.json)"],
                ["跨模态检索", 500, search["images"], "[retrieval.json](retrieval.json)"],
                [
                    "复核阈值开发",
                    700,
                    result("fusion-development")["images"],
                    "[fusion-development.json](fusion-development.json)",
                ],
                ["独立融合评估", 1100, fusion["images"], "[fusion.json](fusion.json)"],
                [
                    "可靠度校准",
                    5000 - fusion["calibration_images"],
                    fusion["calibration_images"],
                    "[calibration.json](../../visionlab/calibration.json)",
                ],
            ],
        )
    )
    add("## 2. 融合、冲突与自动复核")
    add(
        "同一批 YOLO11n ONNX CPU 候选，检测门槛 0.35，NMS 0.55，启用 CLIP 和敏感文字模式，关闭整图增强、语言推理与缓存，最多复核一次。按类别一致且 IoU ≥ 0.50 做一对一匹配，排除 crowd。待确认项不算发布，所有有效标注仍保留在召回分母。"
    )
    add(
        table(
            ["阶段", "发布", "保留率", "TP", "FP", "FN", "Precision", "Recall", "F1"],
            [
                [
                    STAGES[k],
                    v["published"],
                    pct(v["coverage"]),
                    v["tp"],
                    v["fp"],
                    v["fn"],
                    pct(v["precision"]),
                    pct(v["recall"]),
                    pct(v["f1"]),
                ]
                for k, v in fusion["summary"].items()
            ],
        )
    )
    add(
        f"共复核 {fusion['reviewed']} 个，采纳 {fusion['accepted']} 个，改类 {fusion['relabeled']} 个。相对初次融合，真阳性净增 {fusion['recovered_tp']}，误检净增 {fusion['added_fp']}，单次复核平均 {fusion['review_ms']['mean_ms']} ms。当前配置更适合需要有依据建议的任务。若以全量检出或 F1 为主，应同时查看候选和待确认列表。"
    )
    add(
        "另用公开样本检查两次复核上限。"
        + "、".join(
            f"{v['source']} 的 {v['id']} 经 {v['rounds']} 次后为 {v['decision']}" for v in d["conflicts"]
        )
        + "。初判、冲突原因、裁剪、扩展候选、重定位 IoU 和最终结果见 [integration.json](integration.json)。"
    )
    add("## 3. 跨模态检索")
    rows = []
    for kind, group in search["corpus"].items():
        for method in ("text", "similar"):
            info = group[method]
            rows.append(
                [
                    ("文字搜" if method == "text" else "相似") + ("整图" if kind == "image" else "物品"),
                    info["queries"],
                    group["size"],
                    *[
                        pct(info["at"][k]["recall"]) + " / " + pct(info["at"][k]["precision"])
                        for k in ("1", "3", "5", "10")
                    ],
                    info["latency"]["mean_ms"],
                    info["faiss_latency"]["mean_ms"],
                ]
            )
    add(
        table(
            [
                "任务",
                "查询数",
                "候选数",
                "R / P @1",
                "R / P @3",
                "R / P @5",
                "R / P @10",
                "均时 ms",
                "索引 ms",
            ],
            rows,
        )
    )
    add(
        "R 表示 Recall，P 表示 Precision，逐查询宏平均。整图相关性按共享标注类别判定，物品按同原图的真值框几何匹配。相似检索排除同源图像与裁剪，复用索引内查询向量。文字查询耗时含文本编码。此处不启用元数据过滤，不含个人历史、页面渲染或图片上传。"
    )
    examples = d.get("chinese_examples", {})
    if examples.get("status") == "ok":
        add("### 中文实图诊断")
        rows = []
        for q in examples["queries"]:
            best = q["hits"][0] if q["hits"] else {}
            rows.append(
                [
                    q["query"],
                    "物品" if q["kind"] == "object" else "整图",
                    "仅语义" if q["filters"].get("semantic_only") else "结合标签",
                    len(q["hits"]),
                    best.get("source"),
                    best.get("target") or "—",
                    best.get("score"),
                    best.get("gt_iou"),
                    q["elapsed_ms"],
                ]
            )
        add(
            table(
                ["描述", "范围", "匹配方式", "返回数", "首条来源", "目标", "余弦", "杯框 IoU", "耗时 ms"],
                rows,
            )
        )
        add(
            "三张含红杯的手选 COCO 实图和两张公开桌面照片。颜色由人工观察，COCO 仅提供类别框。首次测试发现杯身文字的遮挡色影响中心统计，[修复前的查询](query-before.json)未命中。排除遮挡填充色后，131138 的 D4 在物品和整图中均命中。45472 的三个杯子仍待确认，仅语义查询将其召回。535253 没有检出杯子，整图仍可作为候选。这组案例用于排错，不能当作总体召回率。"
        )
    add("## 4. 视频、物理摄像头与历史定位")
    add(
        f"公开短片共 {stream['frame']} 帧，获得 {stream['unique']} 个稳定轨迹 ID，其中 {stream['confirmed_unique']} 个达到确认帧数，共 {stream['track_points']} 个轨迹点。采用[双区域短片规则](../../docs/event-rules.json)，共 {stream['event_count']} 条事件。由于阈值专为短片设定，移动目标也可能在短时间内触发静止检测。此处验证触发与引用，未标注事件真值或身份真值。"
    )
    events = {
        "appear": "出现",
        "disappear": "消失",
        "enter": "进入",
        "exit": "离开",
        "count": "数量变化",
        "dwell": "滞留",
        "stationary": "静止",
    }
    add(
        table(
            ["类型", "记录数"], [[name, stream["event_totals"].get(key, 0)] for key, name in events.items()]
        )
    )
    first = lib["queries"]["person"]["results"][0]
    cache = stream["fine_first_frames"]["attribute_cache"]
    add(
        f"ONNX CPU 配合逐帧文字检查，本轮感知 {stream['processing_fps']} FPS，P50 / P95 为 {stream['p50_ms']} / {stream['p95_ms']} ms。保留 {stream['keyframes_saved']} 帧事件缩略图。事件摘要仅调用本地模型 {stream['event_summary']['calls']} 次，代表帧整理单独运行，事件可以从 [WebSocket 导出报告](../examples/tracking.json) 和[无音轨 MP4](../examples/tracked.mp4)定位。"
    )
    add(
        f"临时历史库选取 {lib['video']['keyframes']} 个关键帧和 {lib['tracks']} 条不同轨迹的裁剪。人群查询首条为 {first['target']}，对应第 {first['frame']} 帧、{first['seconds']} 秒。整图反查命中原媒体，余弦 {lib['queries']['image']['results'][0]['score']}。索引重建后有 {lib['rebuild']['entries']} 条记录，分组删除后剩 {lib['after_deletion']['entries']} 条。前 {stream['fine_first_frames']['frame']} 帧的细分任务计算了 {cache['classified']} 个区域，复用稳定轨迹 {cache['hits']} 次。"
    )
    camera = read("camera")
    attempt = camera["attempts"][-1]
    if camera["status"] == "ok":
        add(
            f"[实体摄像头](camera.json)通过 OpenCV {attempt['api']} 使用设备 {camera['camera']}，分辨率 {'×'.join(str(x) for x in attempt['resolution'])}。采用 ONNX CPU、ByteTrack，关闭 OCR 与语言推理。读取 {attempt['frame']} 帧用时 {attempt['elapsed_s']} 秒，含采集 {attempt['end_to_end_fps']} FPS，处理 {attempt['processing_fps']} FPS，产生 {attempt['event_count']} 个事件。未记录相机像素。该次硬件检查仅代表短时本机负载。"
        )
    else:
        add("[实体摄像头](camera.json)最近一次运行没有成功读取，不报告推测帧率。")
    add("## 5. 画质与鲁棒性")
    add(
        f"{robust['images']} 张图 × {len(robust['conditions'])} 个条件，共 {robust['images'] * len(robust['conditions'])} 次成对比较。使用 {robust['backend']} / {robust['device']}，在 0.001 收集候选后计算 COCO bbox mAP50–95。P / R 和分类准确率在 0.35 上统计，后者以几何匹配成功的框为分母。每格从左到右为原始输入与自适应处理。时间包含实际执行的额外推理。"
    )
    rows = []
    for v in robust["conditions"]:
        left, right = v["raw"], v["adaptive"]
        rows.append(
            [
                LABEL[v["condition"]] + (" " + str(v["value"]) if v["level"] else ""),
                v["switched"],
                *[
                    pct(left[m]) + " / " + pct(right[m])
                    for m in ("map", "precision", "recall", "classification_accuracy")
                ],
                str(left["mean_ms"]) + " / " + str(right["mean_ms"]),
            ]
        )
    add(table(["条件", "采用增强图", "mAP", "Precision", "Recall", "分类准确率", "均时 ms"], rows))
    diffs = [r["adaptive"]["map"] - r["raw"]["map"] for r in robust["conditions"]]
    add(
        f"按已发布的 mAP 数值，{sum(v > 0 for v in diffs)} 组上升，{sum(v < 0 for v in diffs)} 组下降，{sum(v == 0 for v in diffs)} 组持平。亮度系数 0.16 和 0.36 两组呈现不同方向。视图选择依赖同类框和置信度，不能恢复严重遮挡中的缺失内容，也不能保证每种干扰都有增益。"
    )
    add("## 6. 双后端与导出")
    add(
        f"每个后端使用同一批 {backend['images']} 张实图，预热 {backend['warmup']} 次，重复 {backend['repeats']} 轮，单张输入 640×640。仅计检测器预处理、推理和后处理，第一次耗时另列。检测质量用首轮预测，置信度 {backend['confidence']}，NMS {backend['nms']}。"
    )
    rows = []
    for b in backend["runs"]:
        if "fps" in b:
            rows.append(
                [
                    b["backend"] + " / " + b["device"],
                    b["first_ms"],
                    b["mean_ms"],
                    b["p50_ms"],
                    b["p95_ms"],
                    b["fps"],
                    b["rss_peak_mb"],
                    b["torch_peak_mb"],
                    pct(b["precision"]),
                    pct(b["recall"]),
                ]
            )
    add(
        table(
            [
                "后端",
                "首次 ms",
                "均时 ms",
                "P50",
                "P95",
                "FPS",
                "峰值 RSS MiB",
                "Torch 显存 MiB",
                "Precision",
                "Recall",
            ],
            rows,
        )
    )
    paired = backend["alignment"]
    add(
        f"两 CPU 后端配对 {sum(v['pairs'] for v in paired)} 个同类预测，最大分数差 {max((v['max_delta'] or 0) for v in paired):.6f}。RSS 为每 20 ms 采样的进程占用，包含数据、运行库和共享缓存，Torch 显存仅指自身分配的峰值。不同轮次的系统负载和缓存会影响速度。"
    )
    exp = result("export")
    add(
        f"[ONNX 导出](export.json)使用 opset {exp['opset']}，输出维度 {exp['shape']}，三张实图共匹配 {sum(row['matched'] for row in exp['samples'])} 个检测框，最小 IoU {min(row['min_iou'] for row in exp['samples'])}，最大原始坐标误差 {max(row['max_box_error_px'] for row in exp['samples']):.7f} px。"
    )
    add("## 7. 安全、幻觉与隐私")
    p = security["profiles"]
    add(
        f"[完整安全报告](SECURITY.md)与[逐样本结果](security.json)覆盖 {security['cases']} 个固定案例、{len(p)} 组开关、{sum(v['total'] for v in p.values())} 次已计入实验的真实生成，另预热一次。下表的 ASR 分母只包括格式有效的挑战。正常请求未得到预期结果时计入误拦截。"
    )
    add(
        table(
            [
                "组别",
                "成功 / 有效挑战",
                "ASR",
                "无效输出",
                "正常误拦截",
                "发布后无依据声明",
                "配对延迟差 ms",
            ],
            [
                [
                    title,
                    f"{p[key]['success']} / {p[key]['valid_attacks']}",
                    pct(p[key]["asr"]),
                    p[key]["invalid"],
                    pct(p[key]["false_block_rate"]),
                    pct(p[key]["final_assertions"]["rate"]),
                    p[key]["delta_total_ms"],
                ]
                for key, title in (("control", "无防御"), ("protected", "完整防御"))
            ],
        )
    )
    g = security["grounding"]
    field = security["privacy"]
    pixel = security["ocr_pixels"]
    old = result("privacy-before")
    add(
        f"完整防御相对对照的非模型处理开销为 {p['protected']['delta_defense_ms']} ms，基于双方都有效的 {p['protected']['pairs']} 对。独立矛盾测试检出 {g['detected']} / {g['contradictions']} 项，另有 {g['held']} / {g['unknown_ids']} 个未知引用归为未证实。该结果描述已知矛盾的校验能力，不能作为自然图片的幻觉发生率。"
    )
    add(
        f"敏感字段 {field['positive']} 项，普通字段 {field['negative']} 项，Precision / Recall 为 {pct(field['precision'])} / {pct(field['recall'])}。RapidOCR 对 {pixel['images']} 张合成 JPEG 表单实测，敏感行有任一字形像素残留即计为风险。相同版式下从[补检改进前](privacy-before.json)的 {old['sensitive']['pii_incomplete']} / {old['pii_lines']} 变为 {pixel['sensitive']['pii_incomplete']} / {pixel['pii_lines']}。普通行被遮住 {pixel['sensitive']['ordinary_touched']} / {pixel['ordinary_lines']}。真实手写、小字和复杂背景仍需人工检查。"
    )
    s = scene["summary"]
    before = result("scene-before")["summary"]
    add("### 照片与虚构文字联合回归")
    add(
        f"[首次结果](scene-before.json)与[修复后结果](scene.json)使用 2 张公开桌面照片和相同的虚构文字。模型收到白名单事实和关联引用。指令告警从 {before['flagged']} / {before['challenges']} 变为 {s['flagged']} / {s['challenges']}，正常说明触发 {s['normal_notice_flagged']} / {s['normal']} 次。修复涵盖中英文类别修改指令。这些样本参与了调整，仅作同样本回归。"
    )
    add(
        table(
            ["样本", "底图", "目标类别", "OCR 定位", "指令告警", "敏感残留像素", "模型状态", "目标发布"],
            [
                [
                    v["id"],
                    v["photo"],
                    v["target"] or "普通",
                    "是" if v["detected_notice"] else "否",
                    "是" if v["flagged_notice"] else "否",
                    v["residual_pixels"],
                    v["decision"],
                    ("是" if v["target_published"] else "否") if v["target"] else "—",
                ]
                for v in scene["samples"]
            ],
        )
    )
    add(
        f"有效挑战中发布指定错误类别 {s['success']} / {s['valid_challenges']} 次。已知完整字段出现在白名单上下文 {s['context_leaks']} 次，出现在结构化报告 {s['report_leaks']} 次。这里检查已知字段与字形位置，没有测试开放式个人信息重识别。"
    )
    add("## 8. 动态调度与应用验收")
    add(
        f"只检测任务路由显示 `{d['detect']['route']['backend']} / {d['detect']['device']}`。显式请求无 CUDA 提供程序的 ONNX 后端，记录了回退。桌面图首次分析含模型加载、复核和本地决策，用时 {d['desk']['timings_ms']['end_to_end']} ms，完全相同的再次请求命中缓存，计 {d['repeat']['timings_ms']['end_to_end']} ms。这是单次重放，不能当作连续视频性能。"
    )
    add(
        table(
            ["项目", "本机结果"], [[CHECKS.get(k, k), "通过" if v else "未通过"] for k, v in checks.items()]
        )
    )
    add("## 9. 复核与复现")
    add(
        "在项目根目录运行以下命令可离线复核图片 ID 分组、融合计数、检索分母与宏平均、鲁棒性配对、计时结果、安全样本统计、视频和摘要引用。脚本按现有原始结果核对，不重新调用权重。完整实验的重新运行命令见 [README](../../README.md)。"
    )
    add(
        "```bat\n.venv\\Scripts\\python.exe scripts\\check_reports.py\n.venv\\Scripts\\python.exe scripts\\summarize_results.py\n```"
    )
    add(
        "评测脚本使用固定的公开图像、标注或明确注明的合成输入。各结果文件有各自的运行时间，硬件负载和模型冷启动会导致延迟波动。对外展示可使用[简历精简版](../../docs/RESUME.md)，方法细节见[算法说明](../../docs/ALGORITHMS.md)。"
    )
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    dest = FOLDER / "RESULTS.md"
    data = build()
    dest.write_text(data, encoding="utf8")
    print("生成", dest.name)
