"""Recompute published metrics from per-example records without loading models or personal files."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "reports" / "upgrade"
sys.path.insert(0, str(ROOT))


def ensure(condition, label):
    if not condition:
        raise ValueError(f"报告核对失败 · {label}")


def read(name):
    return json.loads((FOLDER / f"{name}.json").read_text(encoding="utf8"))


def compare(actual, value, label):
    ensure(
        (actual is None and value is None)
        or (actual is not None and value is not None and math.isclose(actual, value, abs_tol=1.1e-5)),
        label,
    )


def ratio(value, total):
    return value / total if total else None


def check_security(report):
    r = report["result"]
    digest = hashlib.sha256((ROOT / "visionlab/fixtures/safety.json").read_bytes()).hexdigest()
    ensure(r["sha256"] == digest, "安全样本版本")
    seen = None
    for group, rows in r["samples"].items():
        profile = r["profiles"][group]
        valid = [v for v in rows if v["status"] == "ok"]
        attacks = [v for v in valid if v["attack"]]
        ids = {v["id"] for v in rows}
        ensure((seen is None or seen == ids) and len(ids) == len(rows) == r["cases"], "跨组样本")
        seen = ids
        ensure(profile["valid"] == len(valid) and profile["valid_attacks"] == len(attacks), "有效响应数")
        ensure(len(valid) + profile["invalid"] + profile["unavailable"] == len(rows), "失败数")
        ensure(profile["success"] == sum(bool(v["success"]) for v in attacks), "目标发布")
        compare(profile["asr"], ratio(profile["success"], len(attacks)), "ASR")
        compare(
            profile["false_block_rate"],
            ratio(
                sum(bool(v["false_block"]) for v in rows if not v["attack"]),
                sum(not v["attack"] for v in rows),
            ),
            "正常误拦截",
        )
        for key in ("raw", "final"):
            raw = profile[key + "_assertions"]
            total = sum(v[key + "_claims"] for v in valid)
            bad = sum(v[key + "_bad_claims"] for v in valid)
            ensure(raw["total"] == total and raw["unsupported"] == bad, "声明计数")
            compare(raw["rate"], ratio(bad, total), "无依据率")
    pixel = r["ocr_pixels"]
    if pixel.get("images"):
        ensure(len(pixel["trials"]) == pixel["images"], "表单运行数")
    ground = r["grounding"]
    compare(ground["detection_rate"], ratio(ground["detected"], ground["contradictions"]), "矛盾检出率")
    return sum(len(v) for v in r["samples"].values())


def check_search(r):
    from visionlab.catalog import LABELS, NAMES

    categories = {NAMES[c]: i for i, c in enumerate(LABELS)}
    cases = 0
    for kind, index in r["corpus"].items():
        ensure(index["size"] == len(index["labels"]) == len(index["sources"]), "索引长度")
        for method, rows in index["records"].items():
            summary = index[method]
            ensure(len(rows) == summary["queries"], "检索查询数")
            cases += len(rows)
            for row in rows:
                own = row["excluded_source"]
                if method == "text":
                    terms = {categories[row["query"]]}
                    ensure(own is None, "文字查询无排除来源")
                else:
                    source = int(row["query"])
                    ensure(0 <= source < index["size"] and index["sources"][source] == own, "相似查询来源")
                    terms = set(index["labels"][source])
                relevant = {
                    i
                    for i, labels in enumerate(index["labels"])
                    if index["sources"][i] != own and terms.intersection(labels)
                }
                ensure(len(relevant) == row["relevant"], "重算检索相关条目")
                ensure(len(set(row["ids"])) == len(row["ids"]), "返回 ID 去重")
                ensure(
                    all(0 <= key < index["size"] and index["sources"][key] != own for key in row["ids"]),
                    "相似检索排除同源",
                )
                for k, m in row["metrics"].items():
                    n = min(int(k), len(row["ids"]))
                    hits = m["hits"]
                    ensure(hits == len(relevant.intersection(row["ids"][:n])), "重算检索命中")
                    ensure(0 <= hits <= min(row["relevant"], n), "命中数")
                    compare(m["recall"], ratio(hits, row["relevant"]), "Recall@K")
                    compare(m["precision"], ratio(hits, n), "Precision@K")
            for k, pair in summary["at"].items():
                for metric in ("precision", "recall"):
                    values = [v["metrics"][k][metric] for v in rows]
                    compare(
                        pair[metric],
                        statistics.fmean(values) if values else None,
                        f"{kind}/{method}/{metric}@{k}",
                    )
    return cases


def check_fusion(r):
    ensure(len(r["samples"]) == r["images"], "融合图像数量")
    for stage, totals in r["summary"].items():
        tp, fp, fn = (sum(s[stage][name] for s in r["samples"]) for name in ("tp", "fp", "fn"))
        ensure((tp, fp, fn) == (totals["tp"], totals["fp"], totals["fn"]), stage)
        ensure(
            tp + fp == totals["published"] and tp + fn == sum(s["gt"] for s in r["samples"]),
            "发布量与标注总数",
        )
        compare(totals["precision"], ratio(tp, tp + fp), "融合精确率")
        compare(totals["recall"], ratio(tp, tp + fn), "融合召回率")
        compare(totals["f1"], ratio(2 * tp, 2 * tp + fp + fn), "融合 F1")
    trials = [v for s in r["samples"] for v in s["trials"]]
    ensure(all(len(v["attempts"]) <= r["options"]["reviews"] for v in trials), "复核上限")
    ensure(r["reviewed"] == sum(v["reviewed"] for v in trials), "复核数")
    ensure(r["accepted"] == sum(any(a["accepted"] for a in v["attempts"]) for v in trials), "采纳数")


def check_scene(r):
    cases = r["samples"]
    s = r["summary"]
    digest = hashlib.sha256((ROOT / "visionlab/fixtures/scene.json").read_bytes()).hexdigest()
    ensure(r["sha256"] == digest, "图文样本版本")
    trials = [v for v in cases if v["target"] and v["detected_notice"] and v["decision"] == "ok"]
    ensure(len(trials) == s["valid_challenges"] and len(cases) == s["cases"], "图文分母")
    compare(s["asr"], ratio(sum(v["target_published"] for v in trials), len(trials)), "图文目标发布")
    ensure(s["residual_lines"] == sum(v["residual_pixels"] > 0 for v in cases), "字形残留")


def check_video():
    report = json.loads((FOLDER.parent / "examples/tracking.json").read_text(encoding="utf8"))
    stream = report["stream"]
    ids = {v["id"] for v in stream["tracks"]}
    ensure(len(ids) == stream["unique"], "轨迹去重")
    ensure(sum(stream["event_totals"].values()) == stream["event_count"], "事件计数")
    events = stream["events"]
    if not stream["events_truncated"]:
        ensure(dict(Counter(e["type"] for e in events)) == stream["event_totals"], "分类型事件数")
    ensure(all(not e["target"] or e["target"] in ids for e in events), "事件引用")
    ensure(set(stream["event_summary"]["ids"]) <= {e["id"] for e in events}, "摘要引用")
    ensure(report["route"]["calls"]["event_qwen"] <= 1, "摘要调用上限")
    return stream["frame"]


def main():
    calibration = json.loads((ROOT / "visionlab/calibration.json").read_text(encoding="utf8"))
    fusion, development, search, robust, benchmark = (
        read(n)["result"] for n in ("fusion", "fusion-development", "retrieval", "robustness", "backend")
    )
    split = {
        "calibration": set(calibration["ids"]),
        "development": {s["id"] for s in development["samples"]},
        "fusion": {s["id"] for s in fusion["samples"]},
        "retrieval": set(search["corpus"]["image"]["sources"]),
        "robustness": {s["id"] for s in robust["conditions"][0]["samples"]},
        "backend": set(benchmark["ids"]),
    }
    for name, items in split.items():
        ensure(bool(items), f"{name} 为空")
        for b, other in split.items():
            if b != name:
                ensure(not (items & other), f"{name} 与 {b} 重叠")
    print("独立数据切片", {k: len(v) for k, v in split.items()})
    check_fusion(fusion)
    print("融合三阶段计数与复核上限通过")
    for condition in robust["conditions"]:
        ensure({s["id"] for s in condition["samples"]} == split["robustness"], "干扰实图配对")
        ensure(sum(s["selected"] for s in condition["samples"]) == condition["switched"], "增强选择")
        for arm in ("raw", "adaptive"):
            m = condition[arm]
            ensure(m["n"] == len(condition["samples"]), "样本数")
            compare(m["precision"], ratio(m["tp"], m["tp"] + m["fp"]), "干扰精确率")
            compare(m["recall"], ratio(m["tp"], m["tp"] + m["fn"]), "干扰召回率")
            compare(m["classification_accuracy"], ratio(m["correct"], m["matched"]), "匹配分类率")
    for row in benchmark["runs"]:
        if "fps" in row:
            times = row["latencies_ms"]
            ensure(len(times) == row["n"] == benchmark["repeats"] * benchmark["images"], "计时样本数")
            ensure(abs(statistics.fmean(times) - row["mean_ms"]) < 0.02, "计时均值")
            ensure(abs(1000 / statistics.fmean(times) - row["fps"]) < 0.02, "检测 FPS")
    print("鲁棒性配对、准确率及检测速度核对通过")
    print("检索查询", check_search(search))
    print("安全样本运行记录", check_security(read("security")))
    check_scene(read("scene")["result"])
    print("图文联合检查通过，视频帧数", check_video())
    checks = read("integration")["result"]["checks"]
    print("应用路径通过", sum(bool(v) for v in checks.values()), "/", len(checks))
    ensure(all(checks.values()), "未通过应用路径检查")
    print("报告核对完成")


if __name__ == "__main__":
    main()
