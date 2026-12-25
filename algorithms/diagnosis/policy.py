"""Constrained diagnostic policy. Free text is untrusted context, never an executable command."""

from __future__ import annotations
from .schema import Diagnosis, Source, Hypothesis, Product
from .embed import CFG
from .rag import search, grounded
from algorithms.fusion.schema import FusionOutput
from algorithms.common import read, ROOT

TOPICS = {
    "WO01-TC-01": "三模态均合格的完整检测与记录",
    "WO01-TC-02": "已知外观缺陷如何处理与留证",
    "WO01-TC-04": "尺寸超差判定与隔离",
    "WO01-TC-05": "声学异常音频的泵声复检",
    "WO01-TC-06": "视觉声音判定不一致的模态冲突处置",
    "WO01-TC-11": "缺少必检项或产品标识不一致",
    "WO01-TC-12": "测量区间跨公差边界的孔径不确定度",
    "WO01-T6R4": "表面清洁去油与污渍伪缺陷",
    "WO01-T6R8": "规定负载转速录音工位声场",
    "WO01-T6R5": "外观工位成像光源和定位",
    "WO01-T6R6": "孔径测量标准件与量具",
    "WO01-T10R4": "叶轮铸件 Casting 图级标签和关注图的解释范围",
    "DOMAIN": "D05 新设备的跨域泛化限制",
    "LOW": "模型低置信度拦截和人工审核",
}


def topics(f):
    p = f.association
    ids = []
    if "DIMENSION_NG" in f.rules:
        ids += ["WO01-TC-04", "WO01-T6R6"]
    if f.conflict_detected:
        ids.append("WO01-TC-06")
    if "MISSING" in f.rules:
        ids.append("WO01-TC-11")
    if "LOW_CONFIDENCE" in f.rules or f.confidence_score is None:
        ids.append("LOW")
    if p.measurement and p.measurement.status == "REVIEW":
        ids.append("WO01-TC-12")
    if p.audio and p.audio.status == "NG":
        ids += ["WO01-TC-05", "WO01-T6R8"]
    if p.audio and p.audio.warning and "工况" in p.audio.warning:
        ids.append("DOMAIN")
    if p.visual and p.visual.status == "NG":
        ids += ["WO01-TC-02", "WO01-T10R4", "WO01-T6R4"]
    if f.quality_status == "OK":
        ids.append("WO01-TC-01")
    if f.quality_status == "REVIEW" and not ids:
        ids.append("WO01-TC-06")
    return list(dict.fromkeys(ids))


def retrieve(f, mode="hybrid", extra=None):
    results = []
    missing = []
    for scope in list(dict.fromkeys(topics(f) + (extra or []))):
        candidates = search(TOPICS[scope], mode=mode)
        match = next((r for r in candidates if r["id"] == scope), None)
        if match is None:
            missing.append(scope)
            continue
        results.append(Source.model_validate({k: match[k] for k in Source.model_fields}))
    return results, missing


def reason(f, records, vlm, sources, missing, flags=None):
    p = f.association
    reasons = list(flags or [])
    sources = [r for r in sources if grounded(r.model_dump())]
    ids = {h.id for h in sources}
    level = f.quality_status
    if not sources or missing or not set(topics(f)) <= ids:
        reasons.append("适用依据不足或出处校验失败")
    if f.review_required:
        reasons += f.reasons
    if f.confidence_score is None or f.confidence_score < CFG["force_review_below"]:
        reasons.append("证据不完整或综合置信度低于 0.60，强制复核")
    elif f.confidence_score < CFG["min_confidence"]:
        reasons.append("综合置信度未达到项目复核门槛")
    if vlm.get("consistency") == "conflict":
        reasons.append("视觉描述与分类器不一致")
    elif vlm.get("consistency") != "consistent":
        reasons.append("视觉辅助证据不足，需要核查原图")
    if p.pairing_type == "real":
        reasons.append("当前版本尚未完成客户现场放行验证")
    if reasons and level != "NG":
        level = "REVIEW"
    required = bool(reasons) or level == "REVIEW"
    suggestions = []
    possible = []
    if (
        not missing
        and sources
        and not flags
        and f.confidence_score is not None
        and f.confidence_score >= CFG["force_review_below"]
    ):
        if "WO01-T6R4" in ids:
            possible.append(
                Hypothesis(
                    hypothesis="表面污染可能干扰外观分类，需清洁后复验。",
                    evidence_ids=["WO01-T6R4"],
                )
            )
        if "WO01-T6R8" in ids:
            possible.append(
                Hypothesis(
                    hypothesis="采集时的转速、负载或声场差异有待排查，不能据此定位机械故障。",
                    evidence_ids=["WO01-T6R8"],
                )
            )
        if "WO01-T6R6" in ids:
            possible.append(
                Hypothesis(
                    hypothesis="需区分零件尺寸偏差与测量定位偏差，复核标准件与量具。",
                    evidence_ids=["WO01-T6R6"],
                )
            )
    if not sources or missing:
        suggestions.append("补充并审核对应检验依据，复查采集记录。")
    for r in sources:
        if r.id == "WO01-TC-01" and required:
            continue
        if r.suggestion not in suggestions:
            suggestions.append(r.suggestion)
    if required:
        suggestions.insert(0, "保留原始证据并交质量人员复核。")
    summary = {
        "OK": "本次三项检测均满足示范判定条件。",
        "NG": "存在明确不合格项，保留拒收结论。",
        "REVIEW": "当前证据不足以确认合格，需要复核。",
    }[level]
    if p.pairing_type == "synthetic":
        summary += " 图像、尺寸和录音为模拟关联。"
    data = {k: [records[k]] if records.get(k) else [] for k in ["visual", "audio", "measurement"]}
    versions = {k: v[0]["model_version"] for k, v in data.items() if v}
    versions.update(
        fusion=f.policy_version,
        workflow=CFG["version"],
        knowledge=CFG["kb_version"],
        vlm=vlm.get("model", "unavailable"),
    )
    return Diagnosis(
        inspection_id=p.inspection_id,
        timestamp=p.timestamp,
        product_info=Product(
            product_id=p.product_id, batch_id=p.batch_id, pairing_type=p.pairing_type
        ),
        inspection_summary=summary,
        quality_level=level,
        visual_findings=data["visual"],
        measurement_findings=data["measurement"],
        audio_findings=data["audio"],
        fusion_result=f,
        possible_causes=possible,
        evidence_sources=sources,
        confidence_score=f.confidence_score,
        handling_suggestion=" ".join(suggestions) or "补充适用的质量依据。",
        review_required=required,
        review_reasons=list(dict.fromkeys(reasons)),
        vlm_observation=vlm,
        source_ids={k: v[0]["source"]["sha256"] for k, v in data.items() if v},
        versions=versions,
        report_version=CFG["report_version"],
    )
