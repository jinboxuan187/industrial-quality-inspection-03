"""Local append-only review records. Separate automated evidence and operator statements."""

from __future__ import annotations
from typing import Literal
from contextlib import contextmanager
from pathlib import Path
import sqlite3, json, os, uuid, hashlib
from pydantic import Field
from algorithms.common import TMP, utc
from algorithms.fusion.schema import Model, Identifier


class Review(Model):
    reviewer: Identifier
    action: Literal["HOLD", "RETEST", "REJECT", "CONFIRM_OK"]
    note: str = Field(min_length=2, max_length=800)
    previous_sequence: int = Field(ge=0)


def serialize(obj):
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


class Ledger:
    def __init__(self, folder):
        self.root = Path(folder)
        self.root.mkdir(parents=True, exist_ok=True)
        self.file = self.root / "workflow.sqlite3"
        with self.session() as db:
            db.executescript(
                """CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, created TEXT NOT NULL, pairing TEXT NOT NULL, outcome TEXT NOT NULL, conflict INTEGER NOT NULL, review INTEGER NOT NULL, payload TEXT NOT NULL, digest TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS decisions (id TEXT NOT NULL REFERENCES events(id), n INTEGER NOT NULL, operator TEXT NOT NULL, action TEXT NOT NULL, note TEXT NOT NULL, created TEXT NOT NULL, PRIMARY KEY(id,n));
            CREATE TRIGGER IF NOT EXISTS no_edit BEFORE UPDATE ON decisions BEGIN SELECT RAISE(ABORT,'append only');END;
            CREATE TRIGGER IF NOT EXISTS no_remove BEFORE DELETE ON decisions BEGIN SELECT RAISE(ABORT,'append only');END;"""
            )

    @contextmanager
    def session(self):
        con = sqlite3.connect(self.file, timeout=10)
        con.row_factory = sqlite3.Row
        try:
            con.execute("PRAGMA foreign_keys=ON")
            with con:
                yield con
        finally:
            con.close()

    def save(self, payload):
        if "diagnosis" in payload:
            from algorithms.diagnosis.schema import Diagnosis

            verified = Diagnosis.model_validate(payload["diagnosis"])
            if verified.fusion_result.model_dump(mode="json") != payload["fusion_result"]:
                raise ValueError("检测与报告不对应")
        fusion = payload["fusion_result"]
        key = fusion["association"]["inspection_id"]
        text = serialize(payload)
        digest = hashlib.sha256(text.encode()).hexdigest()
        diag = payload.get("diagnosis") or {}
        with self.session() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT digest FROM events WHERE id=?", (key,)).fetchone()
            if old:
                if old["digest"] == digest:
                    return key
                raise ValueError("检测编号已有记录，复测必须使用新编号")
            db.execute(
                "INSERT INTO events VALUES(?,?,?,?,?,?,?,?)",
                (
                    key,
                    utc(),
                    fusion["pairing_type"],
                    diag.get("quality_level", fusion["quality_status"]),
                    int(fusion["conflict_detected"]),
                    int(diag.get("review_required", fusion["review_required"])),
                    text,
                    digest,
                ),
            )
        return key

    def get(self, key):
        with self.session() as db:
            event = db.execute("SELECT * FROM events WHERE id=?", (key,)).fetchone()
            if not event:
                raise KeyError("检测编号不存在")
            if hashlib.sha256(event["payload"].encode()).hexdigest() != event["digest"]:
                raise ValueError("检测证据校验失败")
            data = json.loads(event["payload"])
            data["evidence_digest"] = event["digest"]
            data["review_history"] = [
                dict(r) for r in db.execute("SELECT * FROM decisions WHERE id=? ORDER BY n", (key,))
            ]
            return data

    def list(self, conflicts=False, review=False, limit=100):
        with self.session() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT id,created,pairing,outcome,conflict,review,(SELECT count(*) FROM decisions d WHERE d.id=e.id) AS signed_entries FROM events e WHERE conflict>=? AND review>=? ORDER BY e.rowid DESC LIMIT ?",
                    (int(conflicts), int(review), min(200, max(1, limit))),
                )
            ]

    def append(self, key, entry):
        with self.session() as db:
            db.execute("BEGIN IMMEDIATE")
            event = db.execute("SELECT * FROM events WHERE id=?", (key,)).fetchone()
            if not event:
                raise KeyError("检测编号不存在")
            if hashlib.sha256(event["payload"].encode()).hexdigest() != event["digest"]:
                raise ValueError("原始证据校验失败，禁止复核入库")
            n = db.execute("SELECT COUNT(*) FROM decisions WHERE id=?", (key,)).fetchone()[0]
            if n != entry.previous_sequence:
                raise ValueError("复核已更新，请先刷新")
            if entry.action == "CONFIRM_OK" and (event["outcome"] != "OK" or event["review"]):
                raise ValueError("复核不能撤销异常或缺失证据，请重新检测")
            db.execute(
                "INSERT INTO decisions VALUES(?,?,?,?,?,?)",
                (key, n + 1, entry.reviewer, entry.action, entry.note, utc()),
            )
        return self.get(key)["review_history"]


ledger = Ledger(Path(os.getenv("QC_RUNTIME", str(TMP))) / "wo03")
