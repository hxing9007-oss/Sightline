"""Create a local source archive with only tracked project inputs and public test outputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
TOP_LEVEL = (
    ".gitignore",
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    "requirements-win.lock",
    "README.md",
    "setup.bat",
    "start.bat",
    "stop.bat",
    "start.cmd",
    "stop.cmd",
    "verify.cmd",
    "models/.gitkeep",
    "visionlab/calibration.json",
    "visionlab/fixtures/safety.json",
    "visionlab/fixtures/scene.json",
    "docs/API.md",
    "docs/SOURCES.md",
    "docs/ALGORITHMS.md",
    "docs/RESUME.md",
    "docs/event-rules.json",
)
SAMPLES = (
    "desk.jpg",
    "desk-view.jpg",
    "desk.json",
    "coffee.jpg",
    "privacy.png",
    "street.jpg",
    "street.mp4",
)
PUBLIC_RESULTS = (
    "benchmark.json",
    "coco2017-torch.json",
    "coco2017-onnx.json",
    "performance-history.json",
    "privacy-ocr.json",
    "RESULTS.md",
    "test-results.txt",
    "examples/desktop-annotated.jpg",
    "examples/desktop.json",
    "examples/privacy-redacted.jpg",
    "examples/privacy.json",
    "examples/tracked.mp4",
    "examples/tracking.json",
    "upgrade/security.json",
    "upgrade/scene.json",
    "upgrade/scene-before.json",
    "upgrade/SECURITY.md",
    "upgrade/RESULTS.md",
    "upgrade/test-results.txt",
    "upgrade/fusion.json",
    "upgrade/fusion-development.json",
    "upgrade/robustness.json",
    "upgrade/retrieval.json",
    "upgrade/backend.json",
    "upgrade/integration.json",
    "upgrade/export.json",
    "upgrade/camera.json",
    "upgrade/privacy-before.json",
    "upgrade/query-before.json",
)


def sources():
    files = [ROOT / name for name in TOP_LEVEL]
    files.extend(ROOT / "visionlab" / "samples" / f for f in SAMPLES)
    files.extend(ROOT / "reports" / f for f in PUBLIC_RESULTS)
    for directory in ("visionlab", "tests", "scripts"):
        files.extend((ROOT / directory).glob("*.py"))
    for suffix in ("css", "js", "html", "svg"):
        files.extend((ROOT / "visionlab" / "static").glob(f"*.{suffix}"))
    for path in sorted(files):
        if not path.is_file() or path.resolve() != path or not path.is_relative_to(ROOT):
            raise ValueError(f"Missing or unexpected file: {path}")
        if path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8"))
        yield path, path.relative_to(ROOT).as_posix()


def main():
    dest = ROOT / "dist" / "Sightline-source.zip"
    dest.parent.mkdir(exist_ok=True)
    pending = dest.with_suffix(".zip.part")
    with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path, name in sources():
            archive.write(path, "Sightline/" + name)
    with ZipFile(pending) as archive:
        failed = archive.testzip()
        if failed is not None:
            raise ValueError(f"Invalid ZIP entry: {failed}")
        print(len(archive.namelist()), "files")
    pending.replace(dest)
    with dest.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    dest.with_suffix(".zip.sha256").write_text(f"{digest}  {dest.name}\n", encoding="ascii")
    print(dest, dest.stat().st_size, "bytes", digest)


if __name__ == "__main__":
    main()
