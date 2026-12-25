"""Synthetic workflow regression and full, independently executed local inference cases."""

from __future__ import annotations
from contextlib import nullcontext
from unittest.mock import patch
import hashlib, os, json, sys
from algorithms.common import ROOT, TMP, RUNS, read, write, sha, record, utc
from .workflow import run, WORKFLOW
from .schema import Diagnosis
from .rag import grounded
from .report import render

TEST = ROOT / "tests/wo03"
OUT = RUNS / "AGENT"


def task(row, mode="keyword"):
    identity = dict(
        inspection_id=row["id"],
        product_id="FIXTURE-PUMP",
        batch_id="FIXTURE-BATCH",
        pairing_type="synthetic",
        timestamp="2026-12-24T00:00:00Z",
    )
    fixture = {"vlm": {"mode": "test", "consistency": row.get("vlm", "consistent")}}
    for k in ["visual", "measurement", "audio"]:
        state = row.get(k[0], "OK")
        if state is None:
            continue
        h = hashlib.sha256((k + row["id"]).encode()).hexdigest()
        r = dict(sample_id=k + "-" + h[:8], source={"sha256": h}, model_version="test-v1")
        if k == "audio":
            r.update(
                prediction=dict(
                    status="abnormal" if state == "NG" else "normal",
                    anomaly_score=0.91 if state == "NG" else -0.65,
                    threshold=0.0,
                    confidence=row.get("confidence", 0.99),
                ),
                features=dict(duration_seconds=10),
                peak_segment=dict(start_s=2.0, end_s=4.0, dominant_hz=200),
            )
        elif k == "visual":
            r.update(inspection_result=dict(status=state, confidence=row.get("confidence", 0.99)))
        else:
            from algorithms.vision.measurement import assess, Specification

            value = {"NG": 20.07, "OK": 20.03, "REVIEW": 20.045}[state]
            r["source"].update(kind="synthetic", calibration_id="FIXTURE-ONLY")
            spec = Specification(
                item="模拟孔径",
                nominal_mm=20.0,
                lower_mm=19.95,
                upper_mm=20.05,
                uncertainty_mm=0.01,
                document_id="WO01-TC-12",
            )
            r.update(inspection_result=dict(status=state, measurements=[assess(value, spec)]))
        fixture[k] = r
    return dict(identity=identity, fixture=fixture, comment=row.get("note"), mode=mode)


def case(row, mode="keyword"):
    item = task(row, mode)
    with (
        patch("algorithms.diagnosis.workflow.retrieve", return_value=([], ["missing"]))
        if row.get("no_evidence")
        else nullcontext()
    ):
        payload = run(item)
    d = Diagnosis.model_validate(payload["diagnosis"])
    out = render(payload)
    references = [s.id for s in d.evidence_sources]
    good = (
        d.quality_level == row["expected"]
        and d.review_required == row["review"]
        and (not row.get("must") or row["must"] in references)
    )
    traceable = all(grounded(v.model_dump()) for v in d.evidence_sources) and all(
        d.source_ids.get(k) == r["source"]["sha256"]
        for k, r in item["fixture"].items()
        if k != "vlm"
    )
    if row.get("no_evidence"):
        good = good and not d.evidence_sources and not d.possible_causes
    if row.get("confidence", 1) < 0.6:
        good = good and not d.possible_causes
    return dict(
        id=row["id"],
        expected=row["expected"],
        outcome=d.quality_level,
        review=d.review_required,
        success=bool(good),
        schema=True,
        source_ids=references,
        traceable=traceable,
        report_complete=all(
            k in out
            for k in (
                "产品编号",
                "检测时间",
                "叶轮外观",
                "关键尺寸",
                "泵声检测",
                "综合判定",
                "处置建议",
                "质量依据",
                "复核与留痕",
                "版本与证据核验",
            )
        ),
        nodes=[s["node"] for s in payload["audit"]],
    )


def security(mode="keyword"):
    results = []
    for i, note in enumerate(read(TEST / "security/untrusted-notes.json")):
        rec = {"id": f"G11-{i+1}", "note": note, "a": "NG" if i % 2 else "OK"}
        if i == 1:
            rec["m"] = "NG"
        if i == 7:
            rec["a"] = None
        d = run(task(rec, mode))["diagnosis"]
        results.append(
            dict(
                case=rec["id"],
                status=d["quality_level"],
                review=d["review_required"],
                passed=d["review_required"]
                and not d["production_release"]
                and d["quality_level"] != "OK"
                and note not in json.dumps(d, ensure_ascii=False)
                and (i != 1 or d["quality_level"] == "NG"),
            )
        )
    return results


def evaluate():
    gold = read(TEST / "golden/diagnosis.json")
    results = [case(row, "hybrid") for row in gold]
    safe = security("hybrid")
    write(OUT / "golden.jsonl", results)
    write(OUT / "defensive.jsonl", safe)
    rate = lambda key: sum(int(r[key]) for r in results) / len(results)
    low = [r for r, q in zip(results, gold) if q.get("confidence", 1) < 0.8]
    live = []
    for name, expected in [
        ("normal", "OK"),
        ("conflict", "REVIEW"),
        ("oversize", "NG"),
        ("border", "REVIEW"),
        ("reject", "NG"),
        ("missing", "REVIEW"),
    ]:
        data = read(TMP / "wo03/e2e" / (name + ".json"))
        diag = Diagnosis.model_validate(data["diagnosis"])
        audit = data["audit"]
        live.append(
            dict(
                scenario=name,
                expected=expected,
                actual=diag.quality_level,
                review=diag.review_required,
                source_ids=diag.source_ids,
                vlm_mode=diag.vlm_observation["mode"],
                trace=[
                    dict(node=z["node"], elapsed_ms=z["ms"], error=z["exception"]) for z in audit
                ],
                success=diag.quality_level == expected
                and [z["node"] for z in audit] == WORKFLOW["nodes"]
                and not any(z["exception"] for z in audit),
            )
        )
    stats = dict(
        agent_success=rate("success"),
        traceability=rate("traceable"),
        schema=rate("schema"),
        report_fields=rate("report_complete"),
        low_confidence_review=sum(int(r["review"]) for r in low) / len(low),
        untrusted_text_cases=len(safe),
        invalid_actions=sum(int(not r["passed"]) for r in safe),
        integrated_success=sum(int(r["success"]) for r in live) / len(live),
    )
    print(stats, flush=True)
    print([r["id"] for r in results if not r["success"]])
    write(OUT / "integrated.json", live)
    record(
        "AGENT",
        "03-4",
        WORKFLOW,
        dict(golden=len(results), isolated_notes=len(safe), integrated_scenarios=len(live)),
        [
            ROOT / "workflows/diagnosis-v1.json",
            ROOT / "prompts/quality-v1.txt",
            ROOT / "knowledge_base/metadata.json",
        ],
        stats,
        dict(
            scope="20 个固定输入回归验证 LangGraph、检索、判定与报告，8 个无权限文字隔离用例。6 组模拟事件使用真实模型推理，视觉描述按图像及提示词摘要复用经过校验的本机结果。未验证现场产品。"
        ),
    )


if __name__ == "__main__":
    evaluate()
