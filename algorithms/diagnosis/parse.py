"""Parse local WO01 native tables. Only the reviewed teaching extracts are indexed."""

from __future__ import annotations
from pathlib import Path
from xml.etree import ElementTree as ET
import zipfile, csv, re, sys, json
from algorithms.common import ROOT, sha, write, read, rows, CONFIG, RUNS

DOCS = ROOT / "knowledge_base/documents"
KB = ROOT / "knowledge_base"
CHUNKS = KB / "chunks.jsonl"


def table_rows(path):
    with zipfile.ZipFile(path) as z:
        info = z.getinfo("word/document.xml")
        if info.file_size > 20 * 1024**2:
            raise ValueError("文档过大")
        xml = ET.fromstring(z.read(info))
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    result = {}
    for i, t in enumerate(xml.find(ns + "body").findall(ns + "tbl"), 1):
        for j, row in enumerate(t.findall(ns + "tr"), 1):
            cells = [
                "".join(p.text or "" for p in cell.iter(ns + "t"))
                for cell in row.findall(ns + "tc")
            ]
            result[f"T{i}R{j}"] = " | ".join(cells)
    return result


def extract(folder):
    csv_path = folder / "acceptance.csv"
    doc = folder / "inspection-spec.docx"
    tables = table_rows(doc)
    with csv_path.open(encoding="utf-8-sig") as f:
        cases = {r["用例"]: " | ".join(r.values()) for r in csv.DictReader(f)}
    selected = [
        "T6R4",
        "T6R5",
        "T6R6",
        "T6R7",
        "T6R8",
        "T6R9",
        "T6R10",
        "T9R2",
        "T9R3",
        "T9R4",
        "T9R5",
        "T9R7",
        "T9R8",
        "T9R9",
        "T10R4",
        "T18R4",
        "T18R6",
    ]
    excerpts = {k: tables[k] for k in selected}
    if "尺寸超差" not in excerpts["T9R8"] or "装配" not in excerpts["T6R7"] or len(cases) != 12:
        raise ValueError("工单01文档版本或结构不匹配")
    write(
        DOCS / "wo01.json",
        dict(
            version="WO01 v1.1 教学公开版",
            scope="仅供示范，非客户签署标准",
            sources={
                doc.name: dict(sha256=sha(doc), rows=excerpts),
                csv_path.name: dict(sha256=sha(csv_path), rows=cases),
            },
        ),
    )


def build():
    wo = read(DOCS / "wo01.json")
    annotations = read(DOCS / "guide.json")
    result = []
    for name, ref in wo["sources"].items():
        for anchor, body in ref["rows"].items():
            if anchor not in annotations:
                continue
            title, tags, action = annotations[anchor]
            key = "WO01-" + anchor
            result.append(
                dict(
                    id=key,
                    title=title,
                    tags=tags,
                    body=body,
                    suggestion=action,
                    version=wo["version"],
                    scope=wo["scope"],
                    document=name,
                    location=anchor,
                    source_sha256=ref["sha256"],
                    locator="knowledge_base/documents/wo01.json",
                    product="水泵教学示例",
                    part="叶轮与整机",
                    limits_mm=[19.95, 20.05] if anchor == "TC-12" else None,
                )
            )
    for r in read(DOCS / "notes.json"):
        source = ROOT / r["locator"]
        assert source.exists()
        result.append(
            dict(
                **r,
                version="WO03-v2",
                scope="项目评测与方法边界",
                source_sha256=sha(source),
                document=source.name,
                product="工业质检",
                part=r["tags"][0],
                limits_mm=None,
            )
        )
    if len(set(r["id"] for r in result)) != len(result):
        raise ValueError("存在重复引用编号")
    write(CHUNKS, result)
    write(
        KB / "metadata.json",
        dict(
            version="kb-03.1",
            count=len(result),
            chunks_sha256=sha(CHUNKS),
            sources={p.name: sha(p) for p in sorted(DOCS.glob("*.json"))},
            scope="教学公开版及本项目实测记录。无已签署的客户规范。",
        ),
    )
    return result


if __name__ == "__main__":
    if len(sys.argv) > 1:
        extract(Path(sys.argv[1]))
    print(len(build()))
