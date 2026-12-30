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
from .config import MASK_BGR, POLICY, ROOT, THREADS
from .types import Object, Similarity

# Margins are differences of cosines. They are deliberately not reported as probabilities.
MIN_COS = POLICY.clip_cosine
BASE_MARGIN = POLICY.clip_margin
CONFLICT_GAP = POLICY.conflict_gap
FINE_MARGIN = POLICY.fine_margin


def color_hint(crop: np.ndarray, *, masked: bool = False) -> str:
    """A visual hint. Ignore privacy fill and widen the sample if the center was hidden."""
    small = cv2.resize(crop, (40, 40), interpolation=cv2.INTER_AREA)[8:32, 8:32]
    visible = None
    if masked:
        # Nearest neighbors preserve fill pixels. Area filtering would blend them with the object.
        h0, w0 = crop.shape[:2]
        probe = cv2.resize(crop, (min(100, w0), min(100, h0)), interpolation=cv2.INTER_NEAREST)
        probe = probe[
            probe.shape[0] // 10 : probe.shape[0] - probe.shape[0] // 10,
            probe.shape[1] // 10 : probe.shape[1] - probe.shape[1] // 10,
        ]
        valid = cv2.inRange(probe, MASK_BGR, MASK_BGR) == 0
        if valid.mean() < 0.20:
            return "多色"
        if valid.mean() < 0.97:
            small, visible = probe, valid
    h, s, v = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    palette = ["红", "橙", "黄", "绿", "青", "蓝", "紫", "粉", "红", "黑", "白", "灰"]
    bins = np.digitize(h, [9, 20, 34, 81, 95, 126, 151, 170])
    bins[s < 45] = 11
    bins[(s < 40) & (v >= 208)] = 10
    bins[v < 50] = 9
    bins[bins == 8] = 0
    if visible is None:
        counts = np.bincount(bins.ravel(), minlength=len(palette))
    else:
        # Give more weight to chromatic pixels than to low-saturation background.
        weights = 0.5 + np.where(v < 50, 0, s) / 180.0
        counts = np.bincount(bins[visible], weights=weights[visible], minlength=len(palette))
    return palette[int(counts.argmax())] + "色" if counts.max() >= counts.sum() * 0.42 else "多色"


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
    result.candidates = [{"label": LABELS[int(i)], "cosine": round(float(scores[i]), 4)} for i in order[:5]]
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

    def encode(self, patches: list[np.ndarray]) -> np.ndarray:
        import torch

        if not patches:
            return np.empty((0, 512), np.float32)
        crops = []
        for patch in patches:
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
            return torch.nn.functional.normalize(features.float(), dim=1).numpy()

    def _scores(self, frame: np.ndarray, objects: list[Object]) -> np.ndarray:
        import torch

        patches = [frame[y:y2, x:x2] for x, y, x2, y2 in (obj.box for obj in objects)]
        features = self.encode(patches)
        with torch.inference_mode():
            return (torch.from_numpy(features) @ self.bank).numpy()

    def classify(self, frame: np.ndarray, objects: list[Object]) -> None:
        for obj, row in zip(objects, self._scores(frame, objects), strict=True):
            sub = row[self.ranges[obj.label]] if obj.label in self.ranges else None
            obj.clip = compare(obj, row[: len(LABELS)], sub)

    def review(self, frame: np.ndarray, obj: Object, alternatives: list[str]) -> list[dict]:
        """Re-score the enlarged ROI against fine prompts of several competing parents."""
        row = self._scores(frame, [obj])[0]
        obj.clip = compare(
            obj, row[: len(LABELS)], row[self.ranges[obj.label]] if obj.label in self.ranges else None
        )
        options = list(
            dict.fromkeys([obj.label, *alternatives, *(c["label"] for c in obj.clip.candidates)])
        )
        ranked = []
        for key in options[:16]:
            if key not in self.ranges:
                continue
            scores = row[self.ranges[key]]
            idx = int(np.argmax(scores))
            ranked.append(
                {
                    "label": key,
                    "detail": list(FINE[key].values())[idx],
                    "cosine": round(float(scores[idx]), 4),
                    "tested": len(scores),
                }
            )
        return sorted(ranked, key=lambda x: -x["cosine"])


class ClipText:
    """The text tower of the same local CLIP model. No network or second vision tower."""

    def __init__(self):
        import torch

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="pkg_resources is deprecated.*")
            import clip
            from clip.model import LayerNorm, Transformer
        torch.set_num_threads(THREADS)
        self.tokenize = clip.tokenize
        cache = ROOT / ".work" / f"clip-text-{CLIP.digest[:16]}.pt"
        state = None
        if cache.is_file() and CLIP.path.is_file():
            try:
                state = torch.load(cache, weights_only=True, map_location="cpu", mmap=True)
                if state["token_embedding.weight"].shape != (49408, 512):
                    state = None
            except (KeyError, RuntimeError, ValueError, OSError, EOFError, pickle.UnpicklingError):
                state = None
        if state is None:
            source = torch.jit.load(str(CLIP.require()), map_location="cpu").eval()
            state = {
                k: v.detach().float().contiguous()
                for k, v in source.state_dict().items()
                if k.startswith(("token_embedding.", "transformer.", "ln_final."))
                or k in ("positional_embedding", "text_projection")
            }
            del source
            tmp = cache.with_suffix("." + uuid4().hex + ".part")
            try:
                torch.save(state, tmp)
                os.replace(tmp, cache)
            except (RuntimeError, OSError):
                tmp.unlink(missing_ok=True)
        mask = torch.full((77, 77), float("-inf")).triu_(1)
        with torch.device("meta"):
            net = torch.nn.Module()
            net.token_embedding = torch.nn.Embedding(49408, 512)
            net.transformer = Transformer(512, 12, 8, mask)
            net.ln_final = LayerNorm(512)
            net.positional_embedding = torch.nn.Parameter(torch.empty(77, 512))
            net.text_projection = torch.nn.Parameter(torch.empty(512, 512))
        net.load_state_dict(state, assign=True)
        self.net = net.eval()

    def encode(self, prompts: list[str]) -> np.ndarray:
        import torch

        if not prompts:
            return np.empty((0, 512), np.float32)
        result = []
        net = self.net
        with torch.inference_mode():
            for tokens in self.tokenize(prompts, truncate=True).split(8):
                x = net.token_embedding(tokens) + net.positional_embedding
                x = net.transformer(x.transpose(0, 1)).transpose(0, 1)
                x = net.ln_final(x)[torch.arange(len(tokens)), tokens.argmax(-1)] @ net.text_projection
                result.append(torch.nn.functional.normalize(x.float(), dim=1))
        return torch.cat(result).numpy()
