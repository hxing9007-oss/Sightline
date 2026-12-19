"""Small, reusable CLIP text bank and batched image embeddings. No network access."""

from __future__ import annotations

import hashlib
import os
import pickle
import warnings
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from .assets import CLIP
from .catalog import FINE, LABELS, NAMES, PROMPTS
from .config import ROOT, THREADS
from .types import Object, Similarity

# Margins are differences of cosines. They are deliberately not reported as probabilities.
MIN_COS = 0.19
BASE_MARGIN = 0.010
CONFLICT_GAP = 0.035
FINE_MARGIN = 0.015


def color_hint(crop: np.ndarray) -> str:
    """Describe only the central patch, not a guaranteed property of the entire object."""
    small = cv2.resize(crop, (40, 40), interpolation=cv2.INTER_AREA)[8:32, 8:32]
    h, s, v = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    palette = ["红", "橙", "黄", "绿", "青", "蓝", "紫", "粉", "红", "黑", "白", "灰"]
    bins = np.digitize(h, [9, 20, 34, 81, 95, 126, 151, 170])
    bins[s < 45] = 11
    bins[(s < 40) & (v >= 208)] = 10
    bins[v < 50] = 9
    bins[bins == 8] = 0
    counts = np.bincount(bins.ravel(), minlength=len(palette))
    return palette[int(counts.argmax())] + "色" if counts.max() >= bins.size * 0.42 else "多色"


def compare(obj: Object, scores: np.ndarray, details: np.ndarray | None) -> Similarity:
    order = np.argsort(-scores)
    best = int(order[0])
    score, expected = float(scores[best]), float(scores[obj.cls])
    margin = float(score - scores[order[1]])
    state = "ambiguous"
    if best == obj.cls and score >= MIN_COS and margin >= BASE_MARGIN:
        state = "aligned"
    elif best != obj.cls and score >= MIN_COS and score - expected >= CONFLICT_GAP:
        state = "conflict"
    result = Similarity(
        LABELS[best],
        NAMES[LABELS[best]],
        round(score, 4),
        round(margin, 4),
        round(expected, 4),
        state,
    )
    if details is not None:
        ranks = np.argsort(-details)
        lead, runner = ranks[:2]
        result.detail = list(FINE[obj.label].values())[int(lead)]
        result.detail_score = round(float(details[lead]), 4)
        result.detail_margin = round(float(details[lead] - details[runner]), 4)
        result.detail_supported = (
            state == "aligned" and result.detail_score >= MIN_COS and result.detail_margin >= FINE_MARGIN
        )
    return result


class ClipClassifier:
    def __init__(self) -> None:
        import torch

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="pkg_resources is deprecated.*")
            import clip
        # Preserve scarce laptop VRAM for the detector and local Qwen.
        torch.set_num_threads(THREADS)
        phrases = [PROMPTS.get(label, label) for label in LABELS]
        self.ranges = {}
        for label, words in FINE.items():
            self.ranges[label] = slice(len(phrases), len(phrases) + len(words))
            phrases.extend(words.keys())
        # Only weights and the public vocabulary are cached. No image embeddings or user data.
        prompts = ["a photo of a " + phrase + "." for phrase in phrases]
        key = hashlib.sha256((CLIP.digest + "\n".join(prompts)).encode()).hexdigest()[:16]
        cache = ROOT / ".work" / f"clip-vit-b32-{key}.pt"
        if CLIP.path.is_file() and cache.is_file():
            from clip.clip import _transform
            from clip.model import VisionTransformer

            try:
                saved = torch.load(cache, weights_only=True, map_location="cpu", mmap=True)
                with torch.device("meta"):
                    visual = VisionTransformer(224, 32, 768, 12, 12, 512)
                visual.load_state_dict(saved["visual"], assign=True)
                if saved["texts"].shape != (512, len(prompts)) or not saved["texts"].isfinite().all():
                    raise ValueError("invalid text cache")
                self.visual = visual.eval()
                self.bank = saved["texts"]
                self.preprocess = _transform(224)
                return
            except (KeyError, ValueError, RuntimeError, OSError, EOFError, pickle.UnpicklingError):
                pass  # Rebuild a stale or partial cache from the pinned OpenAI weights.
        model, self.preprocess = clip.load(str(CLIP.require()), device="cpu", jit=False)
        model.eval()
        texts = clip.tokenize(prompts)
        with torch.inference_mode():
            features = torch.cat([model.encode_text(batch) for batch in texts.split(16)])
            self.bank = torch.nn.functional.normalize(features.float(), dim=1).T.contiguous()
        self.visual = model.visual
        del model
        tmp = cache.with_suffix("." + uuid4().hex + ".part")
        try:
            cache.parent.mkdir(exist_ok=True, parents=True)
            torch.save({"visual": self.visual.state_dict(), "texts": self.bank}, tmp)
            os.replace(tmp, cache)
        except (OSError, RuntimeError):
            tmp.unlink(missing_ok=True)

    def classify(self, frame: np.ndarray, objects: list[Object]) -> None:
        import torch

        if not objects:
            return
        crops = []
        for obj in objects:
            x1, y1, x2, y2 = obj.box
            patch = frame[y1:y2, x1:x2]
            # Fit the entire crop inside a square before CLIP's center crop.
            h, w = patch.shape[:2]
            if max(h, w) > 512:
                factor = 512 / max(h, w)
                patch = cv2.resize(
                    patch,
                    (max(1, round(w * factor)), max(1, round(h * factor))),
                    interpolation=cv2.INTER_AREA,
                )
                h, w = patch.shape[:2]
            side = max(h, w)
            top, left = (side - h) // 2, (side - w) // 2
            patch = cv2.copyMakeBorder(
                patch,
                top,
                side - h - top,
                left,
                side - w - left,
                cv2.BORDER_CONSTANT,
                value=(118, 118, 118),
            )
            crops.append(self.preprocess(Image.fromarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))))
        with torch.inference_mode():
            features = torch.cat([self.visual(b) for b in torch.stack(crops).split(8)])
            similarity = (torch.nn.functional.normalize(features.float(), dim=1) @ self.bank).numpy()
        for obj, row in zip(objects, similarity, strict=True):
            sub = row[self.ranges[obj.label]] if obj.label in self.ranges else None
            obj.clip = compare(obj, row[: len(LABELS)], sub)
