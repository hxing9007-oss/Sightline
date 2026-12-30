"""Ground-truth retrieval, never count the query's own image in similarity results."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from .catalog import LABELS, NAMES
from .config import Options, VisionError
from .evaluation import ratio, summarize_ms
from .lab_data import aligned, coco_examples
from .retrieval import DIM, _faiss, normalize, prompts

K_VALUES = (1, 3, 5, 10)


def rank_metrics(relevance, ranks, ks=K_VALUES):
    if not relevance:
        return {}
    result = {}
    for k in ks:
        hits = sum(int(x in relevance) for x in ranks[:k])
        result[str(k)] = {
            "hits": hits,
            "recall": ratio(hits, len(relevance)),
            "precision": ratio(hits, min(k, len(ranks))),
        }
    return result


def _summary(records):
    out = {
        "queries": len(records),
        "latency": summarize_ms([r["query_ms"] for r in records]),
        "faiss_latency": summarize_ms([r["index_ms"] for r in records]),
        "at": {},
    }
    for k in K_VALUES:
        pairs = [r["metrics"][str(k)] for r in records]
        out["at"][str(k)] = {
            name: round(float(np.mean([p[name] for p in pairs])), 5) if pairs else None
            for name in ("recall", "precision")
        }
    return out


def run(engine, n, progress):
    labels = {"image": [], "object": []}
    sources = {"image": [], "object": []}
    vectors = {"image": [], "object": []}
    opts = Options(
        backend="onnx",
        device="cpu",
        confidence=0.35,
        task="detect",
        ocr="off",
        clip=False,
        llm=False,
        cache=False,
    )
    t0 = perf_counter()
    for i, s in enumerate(coco_examples(500, n)):
        if i % 5 == 0:
            progress(i, n + 1, "构建语料")
        found, _ = engine._objects(s.frame, opts, False)
        relevant = {gt for gt, _ in s.labels}
        regions = list(aligned(found, s.labels))[:12]
        crops = [s.frame]
        for o, gt in regions:
            x, y, r, b = o.box
            crops.append(s.frame[y:b, x:r])
            labels["object"].append({gt} if gt is not None else set())
            sources["object"].append(s.id)
        embeddings = engine.embed_images(crops)
        sources["image"].append(s.id)
        labels["image"].append(relevant)
        vectors["image"].append(embeddings[0])
        vectors["object"].extend(embeddings[1:])
    duration = perf_counter() - t0
    progress(n, n + 1, "检索与计算指标")
    output = {}
    for kind in ("image", "object"):
        if not vectors[kind]:
            raise VisionError("语料中没有可评测的目标，请增加样本数量。")
        idx = _faiss().IndexFlatIP(DIM)
        data = np.stack(vectors[kind]).astype(np.float32)
        idx.add(data)
        subset = labels[kind]
        ids = sources[kind]
        queries = []
        for label in sorted(set().union(*subset)):
            name = NAMES[LABELS[label]]
            t = perf_counter()
            vector = normalize(engine.embed_text(prompts(name)).mean(axis=0))
            encode = (perf_counter() - t) * 1000
            queries.append(("text", name, vector, {label}, None, encode))
        tested = set()
        for j, terms in enumerate(subset):
            if not terms or ids[j] in tested:
                continue
            queries.append(("similar", str(j), data[j], terms, ids[j], 0.0))
            tested.add(ids[j])
        by_method = {"text": [], "similar": []}
        skipped = 0
        for method, key, vector, terms, own, encode in queries:
            relevant = {i for i, tags in enumerate(subset) if terms & tags and own != ids[i]}
            if not relevant:
                skipped += 1
                continue
            t = perf_counter()
            _, ranks = idx.search(vector[None], len(data))
            ms = (perf_counter() - t) * 1000
            ranked = [int(i) for i in ranks[0] if own != ids[i]]
            by_method[method].append(
                {
                    "query": key,
                    "excluded_source": own,
                    "relevant": len(relevant),
                    "ids": ranked[:10],
                    "metrics": rank_metrics(relevant, ranked),
                    "query_ms": round(encode + ms, 4),
                    "index_ms": round(ms, 5),
                }
            )
        output[kind] = {
            "size": len(data),
            "sources": ids,
            "labels": [sorted(t) for t in subset],
            "no_cross_image_match": skipped,
            "text": _summary(by_method["text"]),
            "similar": _summary(by_method["similar"]),
            "records": by_method,
        }
        print(kind, "candidates", len(data), "R/P@5", output[kind]["text"]["at"]["5"], flush=True)
    return {
        "dataset": "COCO val2017 sorted offset 500",
        "images": n,
        "build_seconds": round(duration, 3),
        "metric": "macro; image relevance=shared category; object relevance=one-to-one geometry IoU>=.5 assigned GT category; similarity excludes all same-source entries; skip queries with zero positives",
        "index": "FAISS IndexFlatIP, L2-normalized 512D; no metadata prefilter; similarity uses stored query embeddings",
        "corpus": output,
    }
