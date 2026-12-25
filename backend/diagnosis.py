"""Integrated Quality Agent API. Inference accepts local files, never fetches external URLs."""

from __future__ import annotations
from typing import Optional, Literal
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, ConfigDict
from pathlib import Path
import json
from algorithms.common import ROOT, RUNS, CONFIG, WEIGHTS, read, utc, sha
from algorithms.fusion.registry import by_id, resolve, PRIVATE
from algorithms.fusion.schema import Identity, Identifier
from algorithms.diagnosis.schema import Diagnosis
from algorithms.diagnosis.report import render
from .shared import checked, inputs
from .ledger import ledger
from .vision import MeasureRequest

router = APIRouter(prefix="/api/wo03", tags=["03-4"])


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=2, max_length=240)
    mode: Literal["hybrid", "keyword", "dense"] = "hybrid"


@router.post("/knowledge/search")
def knowledge(q: Question):
    from algorithms.diagnosis.rag import answer

    with checked("knowledge"):
        return answer(q.query, q.mode)


@router.get("/knowledge/{key}")
def source(key: str):
    from algorithms.diagnosis.rag import corpus, grounded

    row = next((r for r in corpus()[0] if r["id"] == key), None)
    if not row:
        raise HTTPException(404, "没有已核实的出处")
    if not grounded(row):
        raise HTTPException(409, "依据已变化，需重新审核")
    return row


def save(payload):
    item = Diagnosis.model_validate(payload["diagnosis"])
    identifier = ledger.save(payload)
    return dict(
        inspection_id=identifier,
        quality_level=item.quality_level,
        review_required=item.review_required,
        report=f"/api/wo03/events/{identifier}/report",
        result=f"/api/wo03/events/{identifier}",
    )


@router.post("/demo/{scenario}")
def demo_run(scenario: Literal["conflict", "normal", "border", "oversize", "reject", "missing"]):
    with checked("demo"):
        from algorithms.diagnosis.demo import demo

        return save(demo(scenario))


@router.post("/inspect")
def inspect(
    identity: str = Form(...),
    visual: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
    measurement: Optional[UploadFile] = File(None),
    parameters: Optional[str] = Form(None),
    product_model: Optional[Identifier] = Form(None),
    note: str = Form("", max_length=800),
):
    from algorithms.diagnosis.workflow import run

    with checked("inspect"), inputs(visual=visual, audio=audio, measurement=measurement) as paths:
        ident = Identity.model_validate_json(identity).model_dump(mode="json")
        ident.update(pairing_type="synthetic")
        if not any(paths.values()):
            raise ValueError("请至少提交一个可检测文件")
        cfg = MeasureRequest.model_validate_json(parameters) if parameters else None
        return save(
            run(
                dict(
                    identity=ident,
                    **paths,
                    measure_config=cfg,
                    product_model=product_model,
                    comment=note,
                    domain="unverified",
                )
            )
        )


@router.post("/registered/{record_id}")
def registered(record_id: Identifier):
    from algorithms.diagnosis.workflow import run

    with checked("registered"):
        rec = by_id(PRIVATE, record_id)
        p = resolve(PRIVATE, "cases/" + record_id + "/measurement.json")
        if sha(p) != rec.measurement_config_sha256:
            raise ValueError("工位配置摘要校验失败")
        cfg = MeasureRequest.model_validate_json(p.read_bytes())
        if cfg.camera.kind != "calibrated" or cfg.camera.station != rec.measurement.station_id:
            raise ValueError("须使用经过标定的同一测量工位")
        fields = {
            "inspection_id",
            "product_id",
            "batch_id",
            "timestamp",
            "record_id",
            "pairing_type",
        }
        paths = {
            k: resolve(PRIVATE, getattr(rec, k).file) for k in ("visual", "measurement", "audio")
        }
        return save(
            run(
                dict(
                    identity=rec.model_dump(include=fields, mode="json"),
                    record=rec,
                    measure_config=cfg,
                    **paths,
                    domain="unverified",
                )
            )
        )


@router.get("/events/{key}/report", response_class=HTMLResponse)
def report(key: str):
    with checked("report"):
        try:
            data = ledger.get(key)
        except KeyError:
            raise HTTPException(404, "未找到检测报告") from None
        return HTMLResponse(
            render(data),
            headers={
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
            },
        )


@router.get("/events/{key}/json")
def export(key: str):
    try:
        data = ledger.get(key)
    except KeyError:
        raise HTTPException(404, "未找到检测记录") from None
    return JSONResponse(
        data,
        headers={
            "Cache-Control": "no-store",
            "Content-Disposition": 'attachment; filename="inspection.json"',
        },
    )


@router.get("/health")
def health():
    from algorithms.resources import status
    from algorithms.common import data_root

    available = {k: info["ready"] for k, info in status().items()}
    example = False
    try:
        from algorithms.common import rows

        ds = rows(RUNS / "D03/predictions.jsonl")
        au = rows(RUNS / "D04c/predictions.jsonl")
        chosen = [
            next(
                (
                    r
                    for r in au
                    if r["snr_db"] == 6
                    and r["label"] == a == r["prediction"]
                    and r["confidence"] > 0.97
                ),
                None,
            )
            for a in [0, 1]
        ]
        example = all((data_root("D03") / d["input"]).is_file() for d in [ds[0], ds[-1]]) and all(
            r and (ROOT / r["input"]).is_file() for r in chosen
        )
    except (FileNotFoundError, ValueError, IndexError, KeyError):
        pass
    return dict(
        version="2.0.0-rc.1",
        utc=utc(),
        local_resources=available,
        resource_check="file-presence-and-size",
        demo_inputs=example,
        live_demo=example
        and all(available[k] for k in ["casting", "pump", "fusion", "bge", "vlm"]),
        equipment_release=False,
        scope="verification",
    )
