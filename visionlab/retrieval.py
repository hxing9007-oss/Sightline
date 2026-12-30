"""Local CLIP text prompts and a transactional SQLite source of truth for FAISS."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import unicodedata
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .catalog import FINE, LABELS, NAMES, PROMPTS, ZH
from .config import HISTORY, POLICY, VisionError
from .privacy import risks

DIM = 512
ALIASES = {
    "电子设备": "electronic devices, laptop, keyboard and cell phone",
    "数码设备": "electronic devices",
    "办公用品": "office supplies",
    "书籍": "books",
    "电脑": "laptop",
    "笔记本": "notebook",
    "水杯": "drinking cup",
    "茶杯": "teacup",
    "马克杯": "coffee mug",
    "水壶": "water bottle",
    "显示器": "computer monitor",
    "工作台": "desk",
    "桌面": "desk",
    "办公桌": "office desk",
    "桌子": "table",
    "行人": "pedestrian",
    "人群": "crowd of people",
    "街道": "street",
    "马路": "road",
    "车流": "traffic",
    "餐具": "tableware",
    "食物": "food",
    "水果": "fruit",
    "动物": "animal",
    "室内": "indoors",
    "户外": "outdoors",
    "手持": "hand held",
    "运动": "sports",
    "杯": "cup",
    "咖啡": "coffee",
    "饮料": "drink",
    "便携": "portable",
    "放在": "on",
    "旁边": "next to",
    "左侧": "on the left",
    "右侧": "on the right",
    "上的": "on",
    "上": "on",
    "红": "red",
    "黄": "yellow",
    "蓝": "blue",
    "绿": "green",
    "粉": "pink",
    "橙": "orange",
    "紫": "purple",
    "黑": "black",
    "白": "white",
    "灰": "gray",
    "透明": "transparent",
    "金属": "metal",
    "玻璃": "glass",
    "陶瓷": "ceramic",
    "塑料": "plastic",
    "木制": "wooden",
    "纸质": "paper",
    "银": "silver",
    "打开": "open",
    "合上": "closed",
    "小型": "small",
    "大型": "large",
    "汽车": "car",
    "自行车": "bicycle",
    "屏幕": "screen",
}
WORDS = {
    **{name: PROMPTS.get(label, label) for label, name in zip(LABELS, ZH, strict=True)},
    **{zh: en for d in FINE.values() for en, zh in d.items()},
    **ALIASES,
}
TOKEN = re.compile(
    "|".join(re.escape(k) for k in sorted(WORDS, key=len, reverse=True)) + r"|[a-z][a-z0-9-]*", re.I
)


def prompts(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text.strip()).casefold()
    if not text or len(text) > 180 or risks(text):
        raise VisionError("请使用不含隐私或指令的物品、颜色或场景描述。")
    if re.search(r"[\u3400-\u9fff]", text):
        tokens = [WORDS.get(t, t) for t in TOKEN.findall(text)]
        if not tokens:
            raise VisionError("没有识别出检索概念，请补充常见物品名称、颜色、场景或英文描述。")
        if "on" in tokens and 0 < tokens.index("on") < len(tokens) - 1:
            pos = tokens.index("on")
            tokens = tokens[pos + 1 :] + ["on a"] + tokens[:pos]
        text = " ".join(tokens)
    return [f"a photo of a {text}.", f"a close-up photograph of {text}."]


COLORS = {name + "色": ALIASES[name] for name in "红橙黄绿蓝紫粉黑白灰"}
COLORS["青色"] = "cyan"


def color_request(text):
    text = text.casefold()
    return next(
        (name for name, en in COLORS.items() if name in text or re.search(r"\b" + en + r"\b", text)), ""
    )


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    kind: Literal["all", "image", "object", "video"] = "all"
    category: str = Field("", max_length=32)
    color: str = Field("", max_length=12)
    top_k: int = Field(10, ge=1, le=100)
    threshold: float = Field(0.0, ge=-1, le=1)
    semantic_only: bool = False
    start: datetime | None = None
    end: datetime | None = None
    source: Literal["all", "image", "video", "camera"] = "all"

    @model_validator(mode="after")
    def check(self):
        if self.color and self.color not in COLORS:
            raise ValueError("颜色无效")
        aliases = {
            "水杯": "cup",
            "茶杯": "cup",
            "马克杯": "cup",
            "电脑": "laptop",
            "水瓶": "bottle",
            "行人": "person",
            "显示器": "tv",
        }
        self.category = aliases.get(self.category, self.category)
        if self.category in ZH:
            self.category = LABELS[ZH.index(self.category)]
        if self.category and self.category not in LABELS:
            raise ValueError("类别不在 COCO 词表中")
        for field in ("start", "end"):
            dt = getattr(self, field)
            if dt is not None:
                setattr(self, field, dt.astimezone(UTC))
        if self.start and self.end and self.start > self.end:
            raise ValueError("起止时间顺序不正确")
        return self


def normalize(v):
    a = np.asarray(v, dtype=np.float32).reshape(-1)
    if len(a) != DIM or not np.isfinite(a).all() or not 0 < np.linalg.norm(a) < 1e6:
        raise VisionError("向量无效，无法进行检索。")
    return np.ascontiguousarray(a / np.linalg.norm(a))


def _faiss():
    import faiss

    faiss.omp_set_num_threads(1)
    return faiss


class Library:
    """All mutations hold a SQLite write lease; a lost or stale accelerator is recoverable."""

    def __init__(self, root: Path = HISTORY):
        self.root = root
        self.db_path = root / "media.sqlite3"
        self.faiss_path = root / "vectors.faiss"
        self.lock = threading.RLock()
        self.index = None
        self.version = -1

    @contextmanager
    def _db(self):
        with self.lock:
            self.root.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.db_path, timeout=30)
            db.row_factory = sqlite3.Row
            try:
                db.executescript("""
                PRAGMA foreign_keys=ON;
                PRAGMA secure_delete=ON;
                CREATE TABLE IF NOT EXISTS media(
                    id TEXT PRIMARY KEY, source TEXT NOT NULL, created REAL NOT NULL,
                    signature TEXT UNIQUE NOT NULL);
                CREATE TABLE IF NOT EXISTS entries(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    media_id TEXT NOT NULL REFERENCES media(id) ON DELETE CASCADE,
                    kind TEXT NOT NULL, label TEXT NOT NULL, tags TEXT NOT NULL,
                    target TEXT NOT NULL, frame INTEGER NOT NULL, seconds REAL NOT NULL,
                    box TEXT NOT NULL, vector BLOB NOT NULL, preview BLOB NOT NULL, still BLOB);
                CREATE INDEX IF NOT EXISTS media_entries ON entries(media_id);
                CREATE INDEX IF NOT EXISTS by_kind ON entries(kind,label);
                CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY,generation INTEGER,digest TEXT);
                INSERT OR IGNORE INTO state VALUES (1,0,'');
                """)
                db.execute("BEGIN IMMEDIATE")
                if "colors" not in {r[1] for r in db.execute("PRAGMA table_info(entries)")}:
                    db.execute("ALTER TABLE entries ADD COLUMN colors TEXT NOT NULL DEFAULT '[]'")
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                self.index = None
                self.version = -1
                raise
            finally:
                db.close()

    def _save(self, db):
        data = _faiss().serialize_index(self.index).tobytes()
        tmp = self.root / (uuid4().hex + ".part")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, self.faiss_path)
        finally:
            tmp.unlink(missing_ok=True)
        self.version = db.execute("SELECT generation FROM state").fetchone()[0] + 1
        db.execute(
            "UPDATE state SET generation=?,digest=? WHERE id=1",
            (self.version, hashlib.sha256(data).hexdigest()),
        )

    def _ensure(self, db, force=False):
        gen, digest = db.execute("SELECT generation,digest FROM state").fetchone()
        if not force and self.index is not None and self.version == gen and self.faiss_path.is_file():
            return
        faiss = _faiss()
        count = db.execute("SELECT count(*) FROM entries").fetchone()[0]
        if (
            not force
            and digest
            and self.faiss_path.is_file()
            and self.faiss_path.stat().st_size <= count * (DIM * 4 + 32) + 512
        ):
            data = self.faiss_path.read_bytes()
            if hashlib.sha256(data).hexdigest() == digest:
                idx = faiss.deserialize_index(np.frombuffer(data, np.uint8))
                if idx.d == DIM and idx.ntotal == count:
                    self.index, self.version = idx, gen
                    return
        self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(DIM))
        cur = db.execute("SELECT id,vector FROM entries ORDER BY id")
        while batch := cur.fetchmany(512):
            vectors = np.stack([normalize(np.frombuffer(row[1], np.float32)) for row in batch])
            self.index.add_with_ids(vectors, np.array([row[0] for row in batch], np.int64))
        self._save(db)

    def status(self):
        if not self.db_path.exists():
            return {"entries": 0, "media": 0, "generation": 0}
        with self._db() as db:
            return {
                "entries": db.execute("SELECT count(*) FROM entries").fetchone()[0],
                "media": db.execute("SELECT count(*) FROM media").fetchone()[0],
                "generation": db.execute("SELECT generation FROM state").fetchone()[0],
            }

    def rebuild(self):
        with self._db() as db:
            self._ensure(db, True)
            return {"entries": self.index.ntotal, "generation": self.version}

    def store(self, source, signature, records, vectors, created=None):
        if source not in ("video", "image", "camera") or not records or len(records) != len(vectors):
            raise VisionError("索引数据无效。")
        if not re.fullmatch("[0-9a-f]{64}", signature):
            raise VisionError("输入标识无效。")
        vectors = np.stack([normalize(v) for v in vectors])
        with self._db() as db:
            self._ensure(db)
            existing = db.execute("SELECT id FROM media WHERE signature=?", (signature,)).fetchone()
            group = existing[0] if existing else uuid4().hex
            if existing:
                self._remove(db, "media_id", group)
            if self.index.ntotal + len(records) > POLICY.max_entries:
                raise VisionError("本机历史索引已达容量限制，请先删除不需要的记录。")
            db.execute(
                "INSERT INTO media VALUES(?,?,?,?)",
                (group, source, (created or datetime.now(UTC)).timestamp(), signature),
            )
            ids = []
            for row in records:
                if (
                    row["kind"] not in ("object", "video", "image")
                    or row.get("label", "") not in ("", *LABELS)
                    or set(row.get("tags", ())) - set(LABELS)
                    or any(c not in COLORS and c != "多色" for c in row.get("colors", ()))
                    or not re.fullmatch(r"(?:[DT]\d{1,9})?", row.get("target", ""))
                ):
                    raise VisionError("拒绝未识别的元数据。")
                cur = db.execute(
                    """INSERT INTO entries(media_id,kind,label,tags,target,frame,seconds,box,vector,preview,still,colors)
                  VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        group,
                        row["kind"],
                        row.get("label", ""),
                        json.dumps(row.get("tags", [])),
                        row.get("target", ""),
                        int(row.get("frame", 0)),
                        float(row.get("seconds", 0)),
                        json.dumps(row.get("box", [])),
                        vectors[len(ids)].tobytes(),
                        row["preview"],
                        row.get("still"),
                        json.dumps(row.get("colors", [])),
                    ),
                )
                ids.append(cur.lastrowid)
            self.index.add_with_ids(vectors, np.asarray(ids, dtype=np.int64))
            self._save(db)
        return {"media_id": group, "ids": ids, "count": len(ids), "updated": bool(existing)}

    def _remove(self, db, field, value):
        assert field in {"id", "media_id"}
        ids = [r[0] for r in db.execute(f"SELECT id FROM entries WHERE {field}=?", (value,))]
        if ids:
            self.index.remove_ids(np.asarray(ids, np.int64))
            db.execute(f"DELETE FROM entries WHERE {field}=?", (value,))
            db.execute("DELETE FROM media WHERE id NOT IN (SELECT media_id FROM entries)")
        return len(ids)

    def delete(self, value, group=False):
        with self._db() as db:
            self._ensure(db)
            n = self._remove(db, "media_id" if group else "id", value)
            if n:
                self._save(db)
            return n

    def delete_entry(self, entry, group=False):
        if not group:
            return self.delete(entry)
        with self._db() as db:
            self._ensure(db)
            row = db.execute("SELECT media_id FROM entries WHERE id=?", (entry,)).fetchone()
            if not row:
                return 0
            count = self._remove(db, "media_id", row[0])
            self._save(db)
            return count

    def _get(self, entry, field):
        assert field in ("vector", "preview", "still")
        with self._db() as db:
            row = db.execute(f"SELECT {field} FROM entries WHERE id=?", (entry,)).fetchone()
            if row is None or row[0] is None:
                raise VisionError("没有这条历史记录。")
            return row[0]

    def vector(self, entry):
        return np.frombuffer(self._get(entry, "vector"), np.float32).copy()

    def preview(self, entry, still=False):
        return self._get(entry, "still" if still else "preview")

    def search(self, vector=None, filters: Filters | None = None, exclude=None, preferred=()):
        f = filters or Filters()
        conditions = []
        params = []
        for field, op, val in [
            ("e.kind", "=", f.kind if f.kind != "all" else None),
            ("m.source", "=", f.source if f.source != "all" else None),
            ("m.created", ">=", f.start.timestamp() if f.start else None),
            ("m.created", "<=", f.end.timestamp() if f.end else None),
            ("e.id", "!=", exclude),
        ]:
            if val is not None:
                conditions.append(f"{field}{op}?")
                params.append(val)
        if f.color and f.category:
            # The color and category have to belong to a single crop in this frame.
            conditions.append("""(e.kind='object' OR EXISTS (
                SELECT 1 FROM entries crop, json_each(crop.colors) color
                WHERE crop.media_id=e.media_id AND crop.frame=e.frame AND crop.kind='object'
                AND crop.label=? AND color.value=?))""")
            params.extend((f.category, f.color))
        if f.color:
            conditions.append("EXISTS (SELECT 1 FROM json_each(e.colors) WHERE value=?)")
            params.append(f.color)
        if f.category:
            conditions.append("(e.label=? OR EXISTS (SELECT 1 FROM json_each(e.tags) WHERE value=?))")
            params.extend((f.category, f.category))
        sql = """SELECT e.id,e.media_id,e.kind,e.label,e.target,e.frame,e.seconds,e.box,m.source,m.created,
               e.still IS NOT NULL AS has_frame,e.tags,e.colors FROM entries e JOIN media m ON e.media_id=m.id"""
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        with self._db() as db:
            self._ensure(db)
            if not self.index.ntotal:
                return []
            if vector is None:
                candidates = [
                    (row, None)
                    for row in db.execute(sql + " ORDER BY m.created DESC,e.id LIMIT ?", (*params, f.top_k))
                ]
            else:
                scores, keys = self.index.search(normalize(vector)[None], self.index.ntotal)
                allowed = {r["id"]: r for r in db.execute(sql, params)}
                candidates = []
                for key, score in zip(keys[0], scores[0], strict=True):
                    if score < f.threshold:
                        break
                    if int(key) in allowed:
                        candidates.append((allowed[int(key)], round(float(score), 6)))
                        if len(candidates) >= f.top_k and not preferred:
                            break
                if preferred:
                    # Modest semantic tie break. Threshold and reported score remain raw cosine.
                    def order(pair):
                        row, score = pair
                        match = row["label"] in preferred or bool(
                            set(json.loads(row["tags"])) & set(preferred)
                        )
                        return score + (0.055 if match else 0)

                    candidates.sort(key=order, reverse=True)
                    candidates = candidates[: f.top_k]
            rows = []
            for src, score in candidates:
                row = dict(src)
                row["name"] = NAMES.get(
                    row["label"],
                    {"video": "视频关键帧", "object": "待确认物品", "image": "图片"}[row["kind"]],
                )
                row["score"] = score
                row["box"] = json.loads(row["box"])
                row["tags"] = json.loads(row["tags"])
                row["colors"] = json.loads(row["colors"])
                row["created"] = datetime.fromtimestamp(row["created"], UTC).isoformat()
                rows.append(row)
            return rows
