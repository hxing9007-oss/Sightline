"""Explicit, integrity-checked acquisition of public weights and test data."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from .config import CLIP_PATH, ROOT, YOLO_PATH, VisionError


@dataclass(frozen=True)
class Asset:
    path: Path
    url: str
    digest: str

    def verify(self, path: Path | None = None) -> bool:
        path = path or self.path
        if not path.is_file():
            return False
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == self.digest

    def require(self) -> Path:
        if not self.verify():
            raise VisionError(f"缺少或校验失败：{self.path.name}，请运行 python -m visionlab prepare。")
        return self.path

    def fetch(self) -> None:
        if self.verify():
            print("Verified", self.path.name)
            return
        if self.path.exists():
            raise VisionError(f"{self.path.name} 校验失败，请先移走现有文件。")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.path.parent) as tmp:
            partial = Path(tmp) / self.path.name
            print("Downloading", self.url)
            with urllib.request.urlopen(self.url, timeout=180) as stream, partial.open("wb") as file:
                shutil.copyfileobj(stream, file, 1024**2)
            if not self.verify(partial):
                raise VisionError(f"文件校验失败，未安装 {self.path.name}。")
            partial.replace(self.path)


YOLO = Asset(
    YOLO_PATH,
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
    "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
)
_CLIP_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
CLIP = Asset(
    CLIP_PATH, f"https://openaipublic.azureedge.net/clip/models/{_CLIP_SHA}/ViT-B-32.pt", _CLIP_SHA
)
COCO = Asset(
    ROOT / "data" / "coco8.zip",
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip",
    "54c67fe9ef88313e021ec0e92b73c200167bb0a86633e8df8658d832cca828c9",
)
COCO_IMAGES = Asset(
    ROOT / "data" / "val2017.zip",
    "https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip",
    "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05",
)
COCO_ANNOTATIONS = Asset(
    ROOT / "data" / "annotations_trainval2017.zip",
    "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268",
)


def prepare(*, dataset: bool, clip: bool, full_coco: bool = False) -> None:
    YOLO.fetch()
    if clip:
        CLIP.fetch()
    if dataset:
        COCO.fetch()
        target = COCO.path.parent / "coco8"
        with ZipFile(COCO.path) as archive:
            for member in archive.infolist():
                path = (COCO.path.parent / member.filename).resolve()
                if not path.is_relative_to(target.resolve()):
                    raise VisionError("数据集路径异常。")
                if not path.exists():
                    archive.extract(member, COCO.path.parent)
    if full_coco:
        COCO_IMAGES.fetch()
        COCO_ANNOTATIONS.fetch()
