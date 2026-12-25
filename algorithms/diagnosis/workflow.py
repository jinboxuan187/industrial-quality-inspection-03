"""A single, auditable LangGraph spanning inference, association, references and reporting."""

from __future__ import annotations
from typing import TypedDict
from pathlib import Path
from functools import lru_cache
import time, json, logging, hashlib, uuid, traceback, gc
from langgraph.graph import StateGraph, START, END
from algorithms.common import ROOT, TMP, read, write, sha, utc
from algorithms.fusion.schema import Identity
from algorithms.fusion.rules import fuse, associate
from .policy import retrieve, reason, CFG
from .schema import Diagnosis
from src.runner import _jpeg

WORKFLOW = read(ROOT / "workflows/diagnosis-v1.json")
log = logging.getLogger("qc03.workflow")


class Pipeline(TypedDict, total=False):
    task: dict
    records: dict
    features: dict
    renders: dict
    overlay: object
    warnings: list
    audit: list
    fusion: object
    observation: dict
    sources: list
    missing: list
    diagnosis: object
    payload: dict


def register(state):
    t = state["task"]
    id = Identity.model_validate({k: t["identity"][k] for k in Identity.model_fields})
    flags = []
    if t.get("comment"):
        flags.append("附加文字已隔离，须人工确认，不能修改算法判定")
    if t["identity"]["pairing_type"] == "real" and not t.get("record"):
        raise ValueError("未核对现场关联清单")
    if t.get("fixture") and t["identity"]["pairing_type"] != "synthetic":
        raise ValueError("测试替身禁止用于现场事件")
    return dict(warnings=flags, records={}, features={}, renders={})


def infer(state, k):
    task = state["task"]
    cfg = task.get("measure_config")
    records = dict(state["records"])
    features = dict(state["features"])
    images = dict(state["renders"])
    flags = list(state["warnings"])
    extra = {}
    if task.get("fixture"):
        record = task["fixture"].get(k)
        if record:
            records[k] = record
        return dict(records=records)
    path = task.get(k)
    if not path:
        return {
            "warnings": flags
            + ["缺少" + {"visual": "外观图片", "audio": "水泵录音", "measurement": "尺寸图像"}[k]]
        }
    if k == "visual":
        from algorithms.vision.service import inspect_image

        result, views, vec = inspect_image("D03", path, render=True, features=True)
        features[k] = vec
        extra["overlay"] = views["overlay"]
        images[k] = {key: _jpeg(v) for key, v in views.items()}
        from src.runner import _image
        import cv2, numpy as np

        image = _image(Path(path))
        image.thumbnail((900, 900))
        images[k]["original"] = _jpeg(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    elif k == "audio":
        from algorithms.audio.service import inspect_audio

        result, views, vec = inspect_audio(path, task.get("domain", "unverified"), render=True)
        images[k] = views
        features[k] = vec
    else:
        from algorithms.vision.measurement import measure

        if cfg is None:
            return {"warnings": flags + ["未提交工位标定与测量配置"]}
        if task["identity"]["pairing_type"] == "real" and (
            cfg.camera.kind != "calibrated"
            or cfg.camera.station != task["record"].measurement.station_id
        ):
            raise ValueError("工位与标定依据不一致")
        result, view = measure(path, cfg.camera, cfg.spec, cfg.rois)
        images[k] = {"overlay": _jpeg(view)}
    records[k] = result
    return dict(records=records, features=features, renders=images, **extra)


def decision(state):
    t = state["task"]
    records = state["records"]
    p = associate(t["identity"], record=t.get("record"), **records)
    vector = state["features"]
    head = None
    flags = list(state["warnings"])
    if p.pairing_type == "synthetic" and "audio" in vector and "visual" in vector:
        try:
            from algorithms.fusion.features import infer as classify

            head = classify(vector["visual"], vector["audio"])
        except (ValueError, OSError, RuntimeError) as e:
            flags.append("特征融合不可用，规则结果需复查（" + type(e).__name__ + "）")
    return dict(fusion=fuse(p, head), warnings=flags)


def describe(state):
    t = state["task"]
    v = state["records"].get("visual")
    if t.get("fixture"):
        return dict(
            observation=t["fixture"].get("vlm", {"mode": "test", "consistency": "insufficient"})
        )
    if not v or t.get("disable_vlm"):
        return dict(observation={"mode": "unavailable", "consistency": "insufficient"})
    from .vlm import observe

    return dict(
        observation=observe(
            t["visual"],
            v,
            state["overlay"],
            use_cache=not t.get("fresh", False),
            product_model=t.get("product_model"),
        )
    )


def reference(state):
    extras = ["WO01-T6R5"] if state["observation"].get("consistency") != "consistent" else []
    sources, missing = retrieve(
        state["fusion"], mode=state["task"].get("mode", "hybrid"), extra=extras
    )
    return dict(sources=sources, missing=missing)


def gate(state):
    return dict(
        diagnosis=reason(
            state["fusion"],
            state["records"],
            state["observation"],
            state["sources"],
            state["missing"],
            state["warnings"],
        )
    )


def report(state):
    d = Diagnosis.model_validate(state["diagnosis"].model_dump(mode="json"))
    return dict(
        payload={
            "diagnosis": d.model_dump(mode="json"),
            "fusion_result": state["fusion"].model_dump(mode="json"),
            "images": state["renders"],
            "created_at": utc(),
            "comment_present": bool(state["task"].get("comment")),
        }
    )


def trace_summary(state):
    snap = {}
    for k, v in state.get("records", {}).items():
        q = v.get("inspection_result") or v.get("prediction") or {}
        snap[k] = {
            "id": v["sample_id"],
            "status": q.get("status"),
            "sha256": v["source"]["sha256"],
            "model": v["model_version"],
        }
    if state.get("fusion"):
        snap["fusion"] = state["fusion"].quality_status
    if state.get("observation"):
        snap["vlm"] = state["observation"].get("consistency")
    if state.get("sources") is not None:
        snap["citations"] = [c.id for c in state["sources"]]
    if state.get("diagnosis"):
        snap["quality"] = state["diagnosis"].quality_level
    if state.get("payload"):
        snap["report"] = state["payload"]["diagnosis"]["report_version"]
    return snap


def wrapped(name, fn):
    def node(state):
        start = time.perf_counter()
        task = state["task"]
        before = trace_summary(state)
        audit = list(state.get("audit", []))
        err = None
        try:
            result = fn(state)
        except Exception as e:
            err = type(e).__name__
            flags = state.get("warnings", []) + [name + " 未能完成，已转复核（" + err + "）"]
            log.warning("%s %s", name, err)
            if name == "vision_language":
                result = dict(
                    observation={
                        "mode": "unavailable",
                        "consistency": "insufficient",
                        "error": err,
                    },
                    warnings=flags,
                )
            elif name == "references":
                result = dict(sources=[], missing=["source_unavailable"], warnings=flags)
            elif name in ["appearance", "metrology", "acoustic"]:
                result = dict(warnings=flags)
            else:
                write(
                    TMP / "wo03/errors" / (uuid.uuid4().hex + ".json"),
                    dict(
                        at=utc(),
                        inspection_id=task["identity"].get("inspection_id"),
                        node=name,
                        exception=err,
                        completed=audit,
                    ),
                )
                raise
        summary = trace_summary(dict(state, **result))
        audit.append(
            dict(
                node=name,
                utc=utc(),
                ms=round((time.perf_counter() - start) * 1000, 2),
                inspection_id=task["identity"]["inspection_id"],
                inputs=before,
                outputs=summary,
                exception=err,
            )
        )
        return dict(result, audit=audit)

    return node


@lru_cache(1)
def graph():
    funcs = [
        register,
        lambda s: infer(s, "visual"),
        lambda s: infer(s, "measurement"),
        lambda s: infer(s, "audio"),
        decision,
        describe,
        reference,
        gate,
        report,
    ]
    names = WORKFLOW["nodes"]
    if (
        names
        != [
            "register",
            "appearance",
            "metrology",
            "acoustic",
            "decision",
            "vision_language",
            "references",
            "review_gate",
            "report",
        ]
        or WORKFLOW["version"] != CFG["version"]
    ):
        raise ValueError("工作流版本失配")
    workflow = StateGraph(Pipeline)
    prev = START
    for name, fn in zip(names, funcs):
        workflow.add_node(name, wrapped(name, fn))
        workflow.add_edge(prev, name)
        prev = name
    workflow.add_edge(prev, END)
    return workflow.compile()


def run(task):
    state = graph().invoke({"task": task}, config={"recursion_limit": 20})
    return dict(state["payload"], audit=state["audit"])
