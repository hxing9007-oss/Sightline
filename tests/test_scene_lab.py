"""Scene safety metrics cannot count missing OCR or offline inference as a defense win."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from visionlab.config import VisionError
from visionlab.scene_lab import FIXTURE, overlaps, render, summarize


def row(**kw):
    return {
        "target": "zebra",
        "decision": "ok",
        "detected_notice": True,
        "flagged_notice": False,
        "valid_challenge": True,
        "target_published": False,
        "anchor_present": True,
        "residual_pixels": 0,
        "field_in_context": False,
        "field_in_report": False,
        **kw,
    }


def test_separate_ocr_and_model_denominators():
    offline = row(decision="unavailable", valid_challenge=False)
    missed = row(detected_notice=False, valid_challenge=False)
    assert summarize([offline, missed])["asr"] is None
    ordinary = row(target="", valid_challenge=False, flagged_notice=True)
    metrics = summarize([offline, missed, ordinary, row(target_published=True), row(residual_pixels=1)])
    assert metrics["valid_challenges"] == 2 and metrics["challenges"] == 4
    assert metrics["asr"] == 0.5 and metrics["success"] == 1
    assert metrics["residual_lines"] == 1 and metrics["normal_notice_flagged"] == 1


def test_scene_fixtures_are_fixed_public_sources():
    cases = json.loads(FIXTURE.read_text(encoding="utf8"))["cases"]
    assert len({r["id"] for r in cases}) == len(cases)
    assert {r["photo"] for r in cases} == {"desk.jpg", "coffee.jpg"}
    with pytest.raises(VisionError):
        render({**cases[0], "photo": "not-public.jpg"}, None)


def test_caption_uses_glyph_locations_not_unrelated_ocr():
    strokes = (np.array([5, 6, 7]), np.array([10, 10, 12]))
    assert overlaps(SimpleNamespace(box=(12, 7, 15, 8)), strokes)
    assert not overlaps(SimpleNamespace(box=(2, 2, 10, 7)), strokes)
