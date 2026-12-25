"""Typed, evidence-bound output. No algorithm estimate can authorize production release."""

from __future__ import annotations
from typing import Optional, Literal
from algorithms.fusion.schema import CFG as FUSION_CFG
import math
from pydantic import Field, model_validator, AwareDatetime
from algorithms.fusion.schema import Model, Identifier, Score, Digest, FusionOutput


def same(a, b):
    return all(type(v) in (int, float) and math.isfinite(v) for v in [a, b]) and math.isclose(
        a, b, abs_tol=1e-8, rel_tol=1e-8
    )


def check_measurement(body):
    from algorithms.vision.measurement import Specification, assess

    measurements = body.get("measurements")
    if (
        not isinstance(measurements, list)
        or len(measurements) != 1
        or not isinstance(measurements[0], dict)
    ):
        raise ValueError("缺少测量行或存在未定义的多项结果")
    row = measurements[0]
    spec = Specification.model_validate({k: row[k] for k in Specification.model_fields if k in row})
    value = row.get("measured_mm")
    if not same(value, value):
        raise ValueError("测量值缺失或非法")
    derived = assess(value, spec)
    interval = row.get("interval_mm")
    if (
        not isinstance(interval, list)
        or len(interval) != 2
        or not all(same(x, y) for x, y in zip(interval, derived["interval_mm"]))
    ):
        raise ValueError("测量区间与数值失配")
    for k in ["absolute_error_mm", "relative_error", "deviation_from_nominal_mm"]:
        if derived[k] is None:
            if row.get(k) is not None:
                raise ValueError("无标准件真值时不可填入实物误差")
        elif not same(row.get(k), derived[k]):
            raise ValueError("标准件误差或标称偏差不符")
    geometry = row.get("geometry")
    status = derived["status"]
    if geometry is not None:
        if (
            not isinstance(geometry, list)
            or len(geometry) not in [1, 2]
            or not all(isinstance(c, dict) for c in geometry)
        ):
            raise ValueError("不支持的测量几何")
        for g in geometry:
            center = g.get("center_mm")
            r = g.get("radius_mm")
            residual = g.get("residual_rms_mm")
            if (
                not isinstance(center, list)
                or len(center) != 2
                or not all(same(x, x) for x in center)
                or not same(r, r)
                or r <= 0
                or not same(residual, residual)
                or residual < 0
            ):
                raise ValueError("无效的几何测量数据")
            if residual > spec.uncertainty_mm:
                status = "REVIEW"
        diameter = len(geometry) == 1
        if row.get("method") != ("diameter" if diameter else "center_distance"):
            raise ValueError("测量方法不符")
        expected = (
            2 * geometry[0]["radius_mm"]
            if diameter
            else math.dist(*[g["center_mm"] for g in geometry])
        )
        if not same(value, expected):
            raise ValueError("几何与测量值不符")
    if status != row.get("status") or status != body["status"]:
        raise ValueError("公差判定不一致")


class Product(Model):
    product_id: Identifier
    batch_id: Identifier
    product_type: Literal["industrial_pump"] = "industrial_pump"
    pairing_type: Literal["real", "synthetic"]


class Source(Model):
    id: str
    document: str
    location: str
    locator: str
    title: str
    version: str
    source_sha256: Digest
    body: str
    suggestion: str
    scope: str
    method: Literal["hybrid", "keyword", "dense"]


class Hypothesis(Model):
    hypothesis: str
    evidence_ids: list[str] = Field(min_length=1)
    confirmed: Literal[False] = False


class Diagnosis(Model):
    inspection_id: Identifier
    timestamp: AwareDatetime
    product_info: Product
    inspection_summary: str = Field(min_length=1)
    quality_level: Literal["OK", "NG", "REVIEW"]
    visual_findings: list[dict]
    measurement_findings: list[dict]
    audio_findings: list[dict]
    fusion_result: FusionOutput
    possible_causes: list[Hypothesis]
    evidence_sources: list[Source]
    confidence_score: Optional[Score]
    handling_suggestion: str = Field(min_length=1)
    review_required: bool
    review_reasons: list[str]
    vlm_observation: dict
    source_ids: dict[str, str]
    versions: dict[str, str]
    report_version: str
    production_release: Literal[False] = False

    @model_validator(mode="after")
    def check(self):
        f = self.fusion_result
        p = f.association
        if (
            self.inspection_id,
            self.product_info.product_id,
            self.product_info.batch_id,
            self.product_info.pairing_type,
            self.timestamp,
        ) != (p.inspection_id, p.product_id, p.batch_id, p.pairing_type, p.timestamp):
            raise ValueError("报告身份与检测不一致")
        if f.pairing_type != p.pairing_type:
            raise ValueError("融合与原始记录的配对来源不一致")
        if (
            p.visual
            and p.audio
            and p.visual.confidence is not None
            and p.audio.confidence is not None
        ):
            expected_score = round(
                FUSION_CFG["visual_weight"] * p.visual.confidence
                + FUSION_CFG["audio_weight"] * p.audio.confidence,
                8,
            )
            if not same(f.confidence_score, expected_score):
                raise ValueError("综合分与原始分类置信度不一致")
        elif f.confidence_score is not None:
            raise ValueError("缺失模态或置信度时不能推断综合分")
        conflict = bool(p.visual and p.audio and {p.visual.status, p.audio.status} == {"OK", "NG"})
        if f.conflict_detected != conflict:
            raise ValueError("融合冲突标记不一致")
        if (p.measurement and p.measurement.status == "NG") and f.quality_status != "NG":
            raise ValueError("尺寸超差未保留拒收")
        if self.confidence_score != f.confidence_score:
            raise ValueError("综合分必须来自融合输出")
        if self.quality_level == "OK" and (
            f.quality_status != "OK"
            or self.review_required
            or not self.evidence_sources
            or not all([self.audio_findings, self.visual_findings, self.measurement_findings])
        ):
            raise ValueError("证据不足，不允许 OK")
        if f.quality_status == "NG" and self.quality_level != "NG":
            raise ValueError("不能清除规则拒收")
        if (
            f.conflict_detected
            or f.review_required
            or self.quality_level == "REVIEW"
            or self.confidence_score is None
            or self.confidence_score < FUSION_CFG["min_confidence"]
            or not self.evidence_sources
        ) and not self.review_required:
            raise ValueError("应触发复核")
        if f.quality_status != "NG" and self.quality_level == "NG":
            raise ValueError("缺少确定性拒收依据")
        if self.review_required != bool(self.review_reasons):
            raise ValueError("复核标记或原因缺失")
        if self.quality_level == "OK" and (
            p.pairing_type == "real" or self.vlm_observation.get("consistency") != "consistent"
        ):
            raise ValueError("现场或视觉冲突须复核")
        if self.vlm_observation.get("mode") in ["live", "cached"] and self.vlm_observation.get(
            "source_sha256"
        ) != self.source_ids.get("visual"):
            raise ValueError("视觉辅助证据来源不一致")
        if self.versions.get("fusion") != f.policy_version:
            raise ValueError("规则版本不一致")
        if set(self.source_ids) != {
            k for k in ["visual", "measurement", "audio"] if getattr(p, k) is not None
        }:
            raise ValueError("来源列表与输入模态不一致")
        ids = {v.id for v in self.evidence_sources}
        if len(ids) != len(self.evidence_sources):
            raise ValueError("引用重复")
        if any(not set(c.evidence_ids) <= ids for c in self.possible_causes):
            raise ValueError("原因缺少出处")
        for k, items in [
            ("visual", self.visual_findings),
            ("audio", self.audio_findings),
            ("measurement", self.measurement_findings),
        ]:
            e = getattr(p, k)
            if e is not None:
                if (
                    len(items) != 1
                    or items[0].get("sample_id") != e.result_id
                    or self.source_ids.get(k) != e.sha256
                    or items[0].get("source", {}).get("sha256") != e.sha256
                    or items[0].get("model_version") != e.model_version
                ):
                    raise ValueError("模态证据不一致")
                item = items[0]
                body = item.get("prediction" if k == "audio" else "inspection_result", {})
                expected = {"normal": "OK", "abnormal": "NG"}.get(
                    body.get("status"), body.get("status")
                )
                if self.versions.get(k) != e.model_version or body.get("threshold") != e.threshold:
                    raise ValueError("模型版本或阈值不一致")
                if k == "measurement":
                    check_measurement(body)
                if k == "visual" and "ng_probability" in body:
                    prob = body.get("ng_probability")
                    cut = body.get("threshold")
                    if (
                        not same(prob, prob)
                        or not 0 <= prob <= 1
                        or not same(cut, cut)
                        or not 0 <= cut <= 1
                        or (prob >= cut) != (expected == "NG")
                        or not same(body.get("confidence"), prob if expected == "NG" else 1 - prob)
                    ):
                        raise ValueError("铸件模型输出不一致")
                if k == "audio" and "segments" in item:
                    segments = item.get("segments")
                    if (
                        not isinstance(segments, list)
                        or not segments
                        or any(
                            not isinstance(q, dict)
                            or not same(q.get("anomaly_score"), q.get("anomaly_score"))
                            for q in segments
                        )
                    ):
                        raise ValueError("缺失音频片段")
                    if max(segments, key=lambda q: q["anomaly_score"]) != item.get("peak_segment"):
                        raise ValueError("峰值片段不一致")
                    if not math.isclose(
                        sum(q["anomaly_score"] for q in segments) / len(segments),
                        e.abnormal_score,
                        rel_tol=1e-5,
                        abs_tol=1e-6,
                    ):
                        raise ValueError("分段与文件分数不一致")
                    prob = body.get("calibrated_abnormal_probability")
                    if (
                        not same(prob, prob)
                        or not 0 <= prob <= 1
                        or not same(e.confidence, prob if expected == "NG" else 1 - prob)
                    ):
                        raise ValueError("录音置信度与标签不一致")
                if (
                    expected != e.status
                    or body.get("confidence") != e.confidence
                    or body.get("anomaly_score") != e.abnormal_score
                ):
                    raise ValueError("模态判定或分值失配")
            elif items:
                raise ValueError("不得补全缺失的模态")
        return self
