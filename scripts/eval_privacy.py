"""Evaluate OCR localization and opaque mask coverage on typeset, fictional test forms."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visionlab.config import ROOT
from visionlab.pipeline import Engine
from visionlab.privacy_lab import evaluate_ocr


def main():
    report = evaluate_ocr(Engine(), lambda i, n, msg: print(i, n, msg))
    dest = ROOT / "reports" / "privacy-ocr.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = dest.with_suffix(".json.part")
    pending.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    pending.replace(dest)
    print("Total", report["sensitive"], report["all_text"])


if __name__ == "__main__":
    main()
