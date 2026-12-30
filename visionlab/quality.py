"""Adaptive preprocessing never mutates the original or replaces the image used for privacy."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .config import POLICY
from .types import area, overlap


def assess(frame: np.ndarray) -> dict:
    h, w = frame.shape[:2]
    scale = min(1.0, 900 / max(h, w))
    sample = (
        cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
    )
    grey = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    brightness, contrast = cv2.meanStdDev(grey)
    mean, std = float(brightness.item()), float(contrast.item())
    # Robust high-frequency MAD. A separable second difference has L2 norm 6.
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    residual = cv2.filter2D(grey, cv2.CV_32F, kernel)
    noise = float(np.median(np.abs(residual))) / (6 * 0.67449)
    lap_var = float(cv2.Laplacian(grey, cv2.CV_32F).var())
    sharpness = max(0, lap_var - 20 * noise**2)
    flags = []
    if mean < POLICY.min_brightness:
        flags.append("光照不足")
    if mean > POLICY.max_brightness:
        flags.append("过曝风险")
    if std < POLICY.min_contrast:
        flags.append("对比度低")
    if sharpness < POLICY.min_sharpness:
        flags.append("边缘模糊")
    if noise > POLICY.max_noise:
        flags.append("噪声较高")
    if min(h, w) < 48:
        flags.append("分辨率偏低")
    # Independent penalties. This is a routing indicator, not a confidence probability.
    q = min(1.0, mean / 62, (255 - mean) / 44) * min(1.0, std / 28)
    q *= max(0.4, min(1.0, math.sqrt(sharpness / 52))) * min(1.0, 11 / max(noise, 1))
    return {
        "brightness": round(mean, 2),
        "contrast": round(std, 2),
        "noise": round(noise, 2),
        "laplacian_var": round(lap_var, 2),
        "sharpness": round(sharpness, 2),
        "quality_index": round(q, 3),
        "flags": flags,
    }


def enhance(frame: np.ndarray, quality: dict, local=False):
    flags = quality["flags"]
    out = frame.copy()
    operations = []
    if "噪声较高" in flags:
        out = cv2.bilateralFilter(out, 5, 42, 3)
        operations.append("双边去噪")
    if "光照不足" in flags or "过曝风险" in flags:
        mu = np.clip(quality["brightness"] / 255, 0.025, 0.975)
        gamma = float(np.clip(math.log(0.48) / math.log(mu), 0.42, 1.85))
        out = cv2.LUT(out, np.clip((np.arange(256) / 255.0) ** gamma * 255, 0, 255).astype(np.uint8))
        operations.append("亮度校正")
    if "对比度低" in flags or local:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(6, 6)).apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        operations.append("局部对比度")
    if "边缘模糊" in flags or (local and "噪声较高" not in flags):
        out = cv2.addWeighted(out, 1.45, cv2.GaussianBlur(out, (0, 0), 1.2), -0.45, 0)
        operations.append("反锐化掩模")
    return out, operations


def compare_views(original, alternative):
    """Prefer repeatable localized hypotheses and penalize new unsupported weak boxes."""

    def utility(items, reference):
        scores = []
        for o in items:
            if area(o.box) < 144:
                continue
            same = max((overlap(o.box, r.box) for r in reference if r.cls == o.cls), default=0)
            scores.append(o.confidence - 0.47 + 0.15 * same - (0.16 if same < 0.3 else 0))
        return round(sum(sorted(scores, reverse=True)[:12]) / max(1, math.sqrt(len(scores))), 4)

    a = utility(original, alternative)
    b = utility(alternative, original)
    # Do not erase a well-supported original detection simply to boost the average score.
    retained = all(
        any(o.cls == t.cls and overlap(o.box, t.box) > 0.4 for t in alternative)
        for o in original
        if o.confidence >= 0.78
    )
    choose = bool(alternative) and retained and b > a + 0.03
    return {
        "original_utility": a,
        "enhanced_utility": b,
        "retained_strong": retained,
        "original_boxes": len(original),
        "enhanced_boxes": len(alternative),
        "selected": "enhanced" if choose else "original",
    }
