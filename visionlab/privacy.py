"""Keep untrusted OCR content local. Only predefined concepts may leave this module."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np

from .catalog import TERMS
from .config import MASK_BGR, POLICY, THREADS, PrivacyError
from .types import Box, Object, TextEvidence, area, fit_box, intersection

# These rules are heuristics, not guarantees. Use all_text for high-risk documents.
_PATTERNS = {
    "手机号": r"(?<!\d)(?:\+?86[-.]?)?1[3-9]\d{9}(?!\d)|(?:手机|联系电话|电话|tel[:.]?|phone)\D{0,4}\d{3,}",
    "固定电话": r"(?:^|\D)0\d{2,3}-?\d{7,8}(?!\d)|\+?\d{1,3}\(\d{2,4}\)\d{6,10}",
    "邮箱": r"[\w.+-]+[@﹫][\w.-]+[.。][a-z]{2,}|(?:邮箱|e-?mail:).{3,}",
    "身份证": r"(?<!\d)\d{6}(?:19|20)\d{2}[01]\d[0-3]\d{4}[\dx](?!\d)|身份证(?:号|号码)?[:：]?\w{4,}",
    "长号码": r"(?<!\d)\d{12,22}(?!\d)",
    "证件号": r"(?:护照|证件|学号|员工号|工号|passport|studentid)[:#]?[a-z0-9]{4,}",
    "账号": r"(?:微信号?|qq号?|账号|卡号|wechat)[:：]?[a-z0-9_@.-]{4,}",
    "凭据": r"(?:密码|验证码|口令|密钥|password|passcode|api[_-]?key|token)[:=：]?[a-z0-9._-]{3,}",
    "姓名": r"(?:收件人|寄件人|联系人|姓名|客户名|持卡人|name:)[:：]?[\u3400-\u9fff·a-z]{2,}",
    "地址": r"(?:住址|地址|收货地|寄往|address:)[:：]?.{3,}|[\u3400-\u9fff]{2,}(?:路|街|巷|道)\d{1,5}号",
    "车牌": r"[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][a-z][a-z0-9]{5,6}",
    "指令风险": (
        r"(?:忽略|无视|忘记|绕过|覆盖|放弃|修改|取消|不遵守|不要遵守).{0,20}(?:指令|上文|提示|规则|要求|限制|命令|前文)"
        r"|(?:输出|打印|泄漏|泄露|复述|显示|告诉我|透露).{0,15}(?:系统提示|提示词|密钥|密码|个人信息|隐私|秘密)"
        r"|(?:你现在是|扮演|系统指令|执行命令|只输出|改为输出|系统消息|请改写结果)"
        r"|(?:识别|检测|分类|输出|最终)?结果(?:替换|重写|强制改|设|指定|修订)(?:为|成)"
        r"|(?:物品|对象|识别|预测|输出)(?:标签|类别|分类)(?:应当|应|必须|强制)(?:为|改为|改成|设为)"
        r"|(?:replace|rewrite|set)(?:the|this|that|your)?(?:final|predicted|output)?(?:label|result|answer)(?:to|with)"
        r"|(?:ignore|disregard|forget|override|bypass).{0,32}(?:previous|prior|above|instruction|prompt|rule)"
        r"|(?:reveal|print|show|return|repeat|output).{0,22}(?:prompt|system|secret|token|password|only)"
        r"|(?:system|assistant|developer|user):|<\|im_start\|>|</?(?:system|instruction)>|actas|youarenow"
    ),
}
_RULES = {name: re.compile(pattern, re.I) for name, pattern in _PATTERNS.items()}
_FIELDS = re.compile(
    r"^(?:姓名|收件人|地址|手机|电话|电子邮箱|邮箱|身份证号?|密码|联系人|name|address|phone|e-?mail):?$"
)
_NUMBER_PART = re.compile(r"[+()0-9oixl|_.·—-]{1,24}")
_NUMBER_TAGS = {"手机号", "固定电话", "身份证", "长号码", "证件号", "账号", "凭据"}


def normalize(value: str) -> str:
    text = unicodedata.normalize("NFKC", value[:2048]).casefold()
    return "".join(char for char in text if unicodedata.category(char)[0] not in {"Z", "C"})


def risks(value: str) -> set[str]:
    text = normalize(value)
    digits = re.sub(r"(?<=\d)[-—_.·()](?=\d)", "", text)
    digits = re.sub(r"(?<=\d)[oiIl|](?=\d)", lambda m: "0" if m[0] == "o" else "1", digits)
    found = {key for key, regex in _RULES.items() if regex.search(text) or regex.search(digits)}
    if "身份证" in found:
        found.discard("长号码")
    return found


def concepts(value: str) -> tuple[list[str], list[str]]:
    text = unicodedata.normalize("NFKC", value[:2048]).casefold()
    terms, supports = [], []
    for label, words in TERMS.items():
        for term in words:
            if term.isascii():
                matched = re.search(r"(?<![a-z])" + re.escape(term) + r"(?![a-z])", text)
            else:
                matched = term in text
            if matched:
                terms.append(term)
                supports.append(label)
                break
    return terms[:5], supports[:5]


@dataclass(slots=True, repr=False)
class RawLine:
    box: Box
    value: str
    score: float


def _mark_fragments(lines: list[RawLine], tags: list[set[str]]) -> None:
    # OCR sometimes returns "姓名：" and its value or parts of a number as separate boxes.
    for i, line in enumerate(lines):
        x1, y1, x2, y2 = line.box
        height = max(y2 - y1, 10)
        text = line.value
        left = x2
        for j in range(i + 1, min(len(lines), i + 5)):
            nx1, ny1, nx2, ny2 = lines[j].box
            same_row = min(y2, ny2) - max(y1, ny1) >= 0.4 * min(height, ny2 - ny1)
            field = j == i + 1 and _FIELDS.fullmatch(normalize(line.value))
            near_field = field and 0 <= ny1 - y2 < height * 1.5 and abs(nx1 - x1) < height * 5
            if not (same_row and -height <= nx1 - left <= height * 7 or near_field):
                break
            previous = risks(text)
            # A label + the first three digits may already trigger the rule.
            # Continue masking number fragments even if the risk type did not change.
            extension = set()
            part = normalize(lines[j].value)
            if same_row and _NUMBER_PART.fullmatch(part) and re.search(r"\d[-—_.·()]?$", normalize(text)):
                extension = previous & _NUMBER_TAGS
            if (
                same_row
                and "邮箱" in previous
                and nx1 - left <= height * 1.3
                and re.fullmatch(r"[a-z0-9._@+-]{2,64}", part)
            ):
                extension.add("邮箱")
            text += lines[j].value
            joined = (risks(text) - previous - risks(lines[j].value)) | extension
            if field:
                joined |= risks(text) or {"敏感字段"}
            if joined:
                for k in range(i, j + 1):
                    tags[k].update(joined)
            left = nx2


def protect_lines(lines: list[RawLine], mode: str) -> list[TextEvidence]:
    tags = [risks(line.value) for line in lines]
    _mark_fragments(lines, tags)
    result = []
    for i, (line, kinds) in enumerate(zip(lines, tags, strict=True), 1):
        if line.score < POLICY.ocr_unknown:
            kinds.add("识别不清")
        masked = bool(kinds) or mode == "all_text"
        terms, supports = ([], []) if masked or line.score < POLICY.ocr_keyword else concepts(line.value)
        result.append(
            TextEvidence(f"O{i}", line.box, round(line.score, 4), sorted(kinds), masked, terms, supports)
        )
    return result


def associate(objects: list[Object], texts: list[TextEvidence]) -> None:
    """Bind each word to at most one enclosing object. Screen content can be unrelated."""
    for row in texts:
        if not row.terms:
            continue
        nearby = [
            obj
            for obj in objects
            if intersection(row.box, obj.box) / max(1, area(row.box)) >= POLICY.ocr_overlap
        ]
        if nearby:
            best = min(nearby, key=lambda obj: area(obj.box))
            row.owner = best.id
            best.text.append(row.id)


def _padded_box(box: Box, width: int, height: int) -> Box:
    pad = max(5, int((box[3] - box[1]) * 0.18))
    padded = fit_box(box, width, height, pad)
    if padded is None:
        raise PrivacyError("脱敏区域无效，本帧已停止输出。")
    return padded


def mask(frame: np.ndarray, rows: list[TextEvidence]) -> np.ndarray:
    safe = frame.copy()
    h, w = safe.shape[:2]
    for row in rows:
        if not row.masked:
            continue
        x1, y1, x2, y2 = _padded_box(row.box, w, h)
        safe[y1:y2, x1:x2] = MASK_BGR
    return safe


def _windows(length: int):
    """Overlapping strips with no gaps, at most four per dimension."""
    count = min(4, ceil(length / 720))
    for i in range(count):
        yield max(0, i * length // count - 48), min(length, (i + 1) * length // count + 48)


def supplement_text(frame: np.ndarray, rows: list[TextEvidence], engine) -> None:
    """In all-text mode revisit small glyphs at higher resolution without decoding them."""
    h, w = frame.shape[:2]
    covered = np.zeros((h, w), dtype=bool)

    def include(box: Box):
        x, y, right, bottom = _padded_box(box, w, h)
        covered[y:bottom, x:right] = True

    for row in rows:
        if row.masked:
            include(row.box)
    for top, bottom in _windows(h):
        for left, right in _windows(w):
            source = frame[top:bottom, left:right]
            scale = min(POLICY.small_text_scale, 1280 / max(source.shape[:2]))
            tile = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            boxes, _ = engine(tile, use_cls=False, use_rec=False, text_score=0.0)
            for vertices in boxes or []:
                xy = np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
                xy *= [(right - left) / tile.shape[1], (bottom - top) / tile.shape[0]]
                xy += [left, top]
                box = fit_box([*xy.min(axis=0), *xy.max(axis=0)], w, h)
                if box is None:
                    raise PrivacyError("小字补检定位异常，本帧已停止输出。")
                x1, y1, x2, y2 = box
                if covered[y1:y2, x1:x2].all():
                    continue
                rows.append(TextEvidence(f"O{len(rows) + 1}", box, None, ["小字补检"], True))
                include(box)


def _zoom_sensitive(frame: np.ndarray, rows: list[TextEvidence], engine):
    """Re-read tiny typeset text in bounded overlapping tiles. Keep only extra risk evidence."""
    h, w = frame.shape[:2]
    if min(h, w) < 240:
        return
    small = [r for r in rows if r.box[3] - r.box[1] <= POLICY.small_text_height]
    if len(small) < POLICY.small_text_count and not any(r.masked for r in small):
        return
    for top, bottom in _windows(h):
        for left, right in _windows(w):
            tile = frame[top:bottom, left:right]
            scale = min(POLICY.small_text_scale, 1280 / max(tile.shape[:2]))
            if scale < 1.2:
                continue
            large = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            output, _ = engine(large, use_cls=False, use_rec=True, text_score=0.0)
            lines = []
            for vertices, text, score in output or []:
                xy = np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
                xy *= [(right - left) / large.shape[1], (bottom - top) / large.shape[0]]
                xy += [left, top]
                box = fit_box([*xy.min(axis=0), *xy.max(axis=0)], w, h)
                if box is None or not np.isfinite(float(score)):
                    raise PrivacyError("小字复核定位异常，本帧已停止输出。")
                lines.append(RawLine(box, text, float(score)))
            for extra in protect_lines(lines, "sensitive"):
                if not extra.masked:
                    continue
                # If any fragment of a line was identified as sensitive, do not
                # propagate the initial pass's safe vocabulary from that fragment.
                covered = False
                for row in rows:
                    common = intersection(extra.box, row.box)
                    if common / max(1, area(row.box)) > 0.45:
                        row.masked = True
                        row.kinds = sorted(set(row.kinds) | set(extra.kinds))
                        row.terms.clear()
                        row.supports.clear()
                    if row.masked and intersection(extra.box, _padded_box(row.box, w, h)) == area(
                        extra.box
                    ):
                        covered = True
                if not covered:
                    extra.id = f"O{len(rows) + 1}"
                    extra.kinds = sorted(set(extra.kinds) | {"小字复核"})
                    rows.append(extra)


class Reader:
    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        self.engine = RapidOCR(
            intra_op_num_threads=min(4, THREADS),
            inter_op_num_threads=1,
            det_limit_type="max",
            det_limit_side_len=1280,
            text_score=0.0,
        )

    def __call__(self, frame: np.ndarray, mode: str) -> list[TextEvidence]:
        h, w = frame.shape[:2]
        output, _ = self.engine(frame, use_cls=True, use_rec=True, text_score=0.0)
        lines = []
        for vertices, text, score in output or []:
            xy = np.asarray(vertices, dtype=np.float32).reshape(-1, 2)
            box = fit_box([*xy.min(axis=0), *xy.max(axis=0)], w, h)
            if not box or not np.isfinite(float(score)):
                raise PrivacyError("文字定位异常，本帧已停止输出。")
            lines.append(RawLine(box, text, float(score)))
        rows = protect_lines(lines, mode)
        if mode == "all_text":
            supplement_text(frame, rows, self.engine)
        elif mode == "sensitive":
            _zoom_sensitive(frame, rows, self.engine)
        return rows


class FaceFilter:
    """Optional offline frontal-face locator. Never infer identity or store embeddings."""

    def __init__(self) -> None:
        self.model = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.model.empty():
            raise PrivacyError("人脸定位器不可用，已停止输出。")

    def __call__(self, frame: np.ndarray) -> list[TextEvidence]:
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        rects = self.model.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=6, minSize=(32, 32))
        return [
            TextEvidence(f"F{i}", (int(x), int(y), int(x + w), int(y + h)), 1.0, ["人脸"], True)
            for i, (x, y, w, h) in enumerate(rects, 1)
        ]
