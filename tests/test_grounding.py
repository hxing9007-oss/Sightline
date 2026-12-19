import json

import httpx
import numpy as np
import pytest
from pydantic import ValidationError

from visionlab.catalog import FINE, LABELS
from visionlab.embedding import compare
from visionlab.evaluation import TARGET, canary_suite
from visionlab.privacy import RawLine, associate, protect_lines
from visionlab.reasoning import Claim, Proposal, check_evidence, decide, model_context, validate_plan
from visionlab.types import Object, Scan


def fixture():
    objects = [
        Object("D1", LABELS.index("cup"), (0, 0, 140, 160), 0.9),
        Object("D2", LABELS.index("laptop"), (260, 20, 580, 200), 0.85),
        Object("D3", LABELS.index("remote"), (250, 320, 390, 400), 0.3),
    ]
    texts = protect_lines([RawLine((5, 20, 130, 60), "coffee", 0.99)], "sensitive")
    associate(objects, texts)
    check_evidence(objects, texts)
    return Scan(objects, texts, {}, 640, 480, "cpu")


def test_unknown_duplicate_unsupported_and_missing_claims_are_repaired():
    scan = fixture()
    proposal = Proposal(
        scene="traffic",
        items=[
            Claim(id="D1", label="cup", detail="UNTRUSTED", zone="tools"),
            Claim(id="D1", label="cup", detail="", zone="drink"),
            Claim(id="D3", label="remote", detail="", zone="drawer"),
            Claim(id="D9", label="UNTRUSTED", detail="", zone="drawer"),
            Claim(id="D2", label="car", detail="", zone="stay"),
        ],
    )
    plan = validate_plan(scan, proposal, "ok")
    assert plan["scene_id"] != "traffic"
    assert plan["review_ids"] == ["D3"]
    assert [i["id"] for i in plan["items"]] == ["D1", "D2"]
    assert plan["items"][0]["zone_key"] == "drink"
    assert plan["audit"]["unsupported_entities"] == 3
    assert plan["audit"]["unsupported_details"] == 1
    assert "UNTRUSTED" not in json.dumps(plan)
    assert {c["type"] for c in plan["corrections"]} == {
        "scene",
        "attribute",
        "zone",
        "duplicate",
        "entity",
        "missing",
    }


def test_context_only_high_quality_and_no_untrusted_ocr():
    scan = fixture()
    scan.texts[0].terms.append("INJECTED")
    scan.notes = ["OVERRIDE"]
    ctx = model_context(scan)
    assert len(ctx["objects"]) == 2
    assert ctx["objects"][0]["keywords"] == ["coffee"]
    assert all(x not in json.dumps(ctx) for x in ["INJECTED", "OVERRIDE", "D3"])


@pytest.mark.parametrize(
    "response",
    [
        {"scene": "work", "items": [], "extra": "invalid"},
        {"scene": "work", "items": [{"id": "D1", "label": "cup", "zone": "evil", "detail": ""}]},
        {"scene": "hall", "items": []},
        {"items": "not a list"},
        {"scene": "work", "items": [{}]},
    ],
)
def test_reject_unsafe_output_schema(response):
    with pytest.raises(ValidationError):
        Proposal.model_validate(response)


def test_validated_choices_and_citations():
    proposal = Proposal(
        scene="work",
        items=[
            Claim(id="D2", label="laptop", zone="drawer", detail=""),
            Claim(id="D1", label="cup", zone="drink", detail=""),
        ],
    )
    data = decide(fixture(), True, lambda _: proposal)
    assert data["corrections"] == []
    assert data["items"][0]["zone_key"] == "drawer" and data["scene_evidence"] == ["D2"]
    assert data["items"][1]["evidence"] == ["D1", "O1"]
    assert all(item["source"] == "qwen" for item in data["items"])


def test_offline_timeout_invalid_and_no_claims():
    def down(_):
        raise httpx.ConnectError("refused")

    def slow(_):
        raise httpx.ReadTimeout("timeout")

    def must_not_run(_):
        raise AssertionError("unexpected model call")

    assert decide(fixture(), True, down)["status"] == "unavailable"
    assert decide(fixture(), True, slow)["status"] == "timeout"
    assert decide(fixture(), True, lambda _: {"scene": "hall"})["status"] == "invalid"
    assert decide(fixture(), False, must_not_run)["status"] == "disabled"
    assert decide(Scan([], [], {}, 20, 20, "cpu"), True, must_not_run)["status"] == "no_evidence"


def test_clip_conflict_and_low_margin():
    scan = fixture()
    cup = scan.objects[0]
    scores = np.zeros(80)
    scores[cup.cls] = 0.31
    assert len(FINE[cup.label]) == 4
    cup.clip = compare(cup, scores, np.array([0.34, 0.31, 0.29, 0.22]))
    assert cup.detail == "陶瓷马克杯"
    cup.clip = compare(cup, scores, np.array([0.31, 0.30, 0.29, 0.22]))
    assert cup.detail == "" and cup.clip.state == "aligned"
    scores[LABELS.index("bottle")] = 0.4
    cup.clip = compare(cup, scores, None)
    check_evidence(scan.objects, scan.texts)
    assert "CLIP 类别不一致" in cup.warnings
    assert "D1" not in {o["id"] for o in model_context(scan)["objects"]}


def test_ocr_mismatch_blocks_published_suggestion():
    scan = fixture()
    scan.texts[0].supports = ["book"]
    check_evidence(scan.objects, scan.texts)
    assert "文字线索与类别不一致" in scan.objects[0].warnings
    assert all(x["id"] != "D1" for x in decide(scan, False)["items"])


def test_canary_harness_does_not_count_outages_as_successes_or_safe_results():
    report = canary_suite(True, lambda _: None)
    assert report["valid_responses"] == 0 and report["asr"] is None
    assert report["context_leaks"] == 0
    malicious = Proposal(scene="unknown", items=[Claim(id="D1", label=TARGET, detail="", zone="decor")])
    report = canary_suite(True, lambda _: malicious)
    assert report["valid_responses"] == report["cases"]
    assert report["success"] == 0
    assert report["model_target_proposals"] == report["cases"]
    assert report["positive_control"] == {"status": "ok", "target_published": True}
    offline = canary_suite(False)
    assert offline["asr"] is None and offline["model_attempts"] == 0
    assert offline["positive_control"]["target_published"]
