"""Round-trip the distribution in an isolated temporary project without copying model weights."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from package_source import ROOT, sources


def verify_docs(project):
    files = [project / "README.md", *(project / "docs").glob("*.md"), *(project / "reports").rglob("*.md")]
    total = 0
    for page in files:
        for target in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf8")):
            if target.startswith(("http://", "https://", "#")):
                continue
            link = (page.parent / target.split("#", 1)[0]).resolve()
            if not link.is_relative_to(project) or not link.exists():
                raise ValueError(f"Missing link in {page.name}: {target}")
            total += 1
    print("Local document links", total)


def main():
    path = ROOT / "dist" / "Sightline-source.zip"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.with_suffix(".zip.sha256").read_text(encoding="ascii").split()[0] != digest:
        raise ValueError("Package SHA-256 mismatch")
    expected = {"Sightline/" + name: source for source, name in sources()}
    (ROOT / ".work").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="release-test-", dir=ROOT / ".work") as temp:
        with ZipFile(path) as z:
            if z.testzip() or len(z.namelist()) != len(expected) or set(z.namelist()) != set(expected):
                raise ValueError("Unexpected archive files")
            for name, source in expected.items():
                if z.read(name) != source.read_bytes():
                    raise ValueError("Source and package differ: " + name)
            z.extractall(temp)
        project = Path(temp) / "Sightline"
        verify_docs(project)
        env = dict(os.environ, SIGHTLINE_HOME=str(project), PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        env.pop("PYTHONPATH", None)
        for args in (["-m", "visionlab", "--help"], ["scripts/check_reports.py"], ["-m", "pytest", "-q"]):
            p = subprocess.run(
                [sys.executable, *args],
                cwd=project,
                env=env,
                text=True,
                encoding="utf8",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=360,
            )
            if p.returncode:
                print(p.stdout[-4500:])
                raise RuntimeError("Archive test failed")
            print(" ".join(args), p.stdout.strip().splitlines()[-1])
    print("Archive verified", len(expected), "files", digest)


if __name__ == "__main__":
    main()
