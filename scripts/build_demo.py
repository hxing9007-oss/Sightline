"""Build the public preview from a real analysis of the bundled, fixed image only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visionlab.config import SAMPLES, Options
from visionlab.media import UploadedVideo, decode_image, encode_jpeg
from visionlab.pipeline import Engine


def build(engine: Engine | None = None) -> None:
    engine = engine or Engine()
    opts = Options(confidence=0.50)
    frame = decode_image((SAMPLES / "desk.jpg").read_bytes())
    result = engine.image(frame, opts)
    if result.report["notes"] or not any(obj["clip"] for obj in result.report["objects"]):
        raise RuntimeError(result.report["notes"] or "CLIP returned no results.")
    print(
        "Preview", result.report["counts"], result.report["decision"]["status"], result.report["timings_ms"]
    )
    (SAMPLES / "desk-view.jpg").write_bytes(encode_jpeg(result.frame, 94))
    (SAMPLES / "desk.json").write_text(
        json.dumps(result.report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    video = UploadedVideo((SAMPLES / "street.mp4").read_bytes())
    try:
        (SAMPLES / "street.jpg").write_bytes(encode_jpeg(video.read()))
    finally:
        video.close()


if __name__ == "__main__":
    build()
