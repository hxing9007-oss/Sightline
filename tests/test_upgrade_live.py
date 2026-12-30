"""Hardware-free live checks on real bundled photographs, inference engines and local FAISS."""

import json

import numpy as np
import pytest

from visionlab import web
from visionlab.config import SAMPLES, Options
from visionlab.library import Filters, Library, save_image, search
from visionlab.media import decode_image
from visionlab.runtime import fingerprint


@pytest.mark.models
def test_repeated_analysis_and_opt_in_retrieval(tmp_path):
    engine = web.engine
    desk = decode_image((SAMPLES / "desk.jpg").read_bytes())
    original = fingerprint(desk)
    opts = Options(backend="onnx", device="cpu", llm=False, reviews=1, confidence=0.50)
    result = engine.image(desk, opts)
    again = engine.image(desk, opts)
    assert fingerprint(desk) == original
    assert again.report["route"]["cache"] == again.report["route"]["enrichment_cache"] == "hit"
    assert np.array_equal(result.frame, again.frame)
    assert not again.report.get("history")
    db = Library(tmp_path / "library")
    saved = save_image(engine, result, db)
    assert saved["count"] > 1
    db = Library(tmp_path / "library")
    result = search(engine, Filters(kind="object", top_k=3), text="桌面上的电子设备", library=db)
    assert result["results"][0]["label"] in {"cell phone", "laptop"}
    hit = search(engine, Filters(kind="image"), image=desk, library=db)["results"][0]
    assert hit["media_id"] == saved["media_id"] and hit["score"] > 0.7
    src = saved["ids"][1]
    others = search(engine, Filters(kind="object"), entry=src, library=db)["results"]
    assert others and all(row["id"] != src for row in others)
    assert db.delete_entry(src, True) == saved["count"] and db.status()["entries"] == 0


@pytest.mark.models
def test_real_model_disagreement_preserves_uncertainty():
    frame = decode_image((SAMPLES / "coffee.jpg").read_bytes())
    opts = Options(task="fine", confidence=0.25, backend="onnx", ocr="off", reviews=2, cache=False)
    report = web.engine.image(frame, opts).report
    rows = [r for r in report["objects"] if "CLIP 类别不一致" in r["evidence"]["initial"]["reasons"]]
    assert rows and any(o["evidence"]["attempts"] for o in rows)
    for item in rows:
        ev = item["evidence"]
        assert len(ev["attempts"]) <= opts.reviews
        if not item["verified"]:
            assert ev["final"]["label"] is None and item["id"] in report["decision"]["review_ids"]
            assert all(f["id"] != item["id"] for f in report["decision"]["facts"])
    json.dumps(report, allow_nan=False)
