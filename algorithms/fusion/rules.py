"""Deterministic precedence implements WO01 TC04/06/11 and WO03-3 M02 through M10."""

from .schema import Association, Evidence, FusionOutput, CFG
from .registry import PRIVATE, verify


def associate(identity, visual=None, measurement=None, audio=None, record=None):
    def evidence(data, k):
        if data is None:
            return None
        q = {
            field: identity[field]
            for field in ("batch_id", "product_id", "inspection_id", "timestamp")
        }
        if record is not None:
            q["timestamp"] = getattr(record, k).timestamp
        inner = data["prediction"] if k == "audio" else data["inspection_result"]
        s = inner["status"]
        warnings = data.get("review_reasons", [])
        return Evidence(
            **q,
            result_id=data["sample_id"],
            model_version=data["model_version"],
            sha256=data["source"]["sha256"],
            status={"normal": "OK", "abnormal": "NG"}.get(s, s),
            confidence=inner.get("confidence"),
            abnormal_score=inner.get("anomaly_score"),
            threshold=inner.get("threshold"),
            warning="、".join(warnings) or None,
        )

    return Association(
        **identity,
        visual=evidence(visual, "visual"),
        audio=evidence(audio, "audio"),
        measurement=evidence(measurement, "measurement"),
    )


def fuse(pair: Association, feature=None, root=PRIVATE):
    verify(pair, root)
    v, m, a = pair.visual, pair.measurement, pair.audio
    reasons = []
    rules = []

    def mark(code, text):
        rules.append(code)
        reasons.append(text)

    conf = None
    if v and a and v.confidence is not None and a.confidence is not None:
        if abs(CFG["visual_weight"] + CFG["audio_weight"] - 1) > 1e-9:
            raise ValueError("权重和必须为 1")
        conf = round(CFG["visual_weight"] * v.confidence + CFG["audio_weight"] * a.confidence, 8)
    conflict = bool(v and a and {v.status, a.status} == {"NG", "OK"})
    for obs, k in [(v, "外观"), (m, "尺寸"), (a, "声音")]:
        if not obs:
            mark("MISSING", f"缺少{k}检测证据")
            continue
        if obs.status == "REVIEW":
            mark("INDETERMINATE", f"{k}判定存在不确定性")
        if obs.warning:
            mark("WARNING", f"{k}证据存在采集或适用范围限制")
        if k != "尺寸" and (obs.confidence is None or obs.confidence < CFG["min_confidence"]):
            mark("LOW_CONFIDENCE", f"{k}置信度不足")
    if conflict:
        mark("CONFLICT", "外观和声音判定不一致，需复核原始证据")
    if m and m.status == "NG":
        status = "NG"
        mark("DIMENSION_NG", "关键尺寸测量区间位于公差带外")
    elif (
        v
        and v.status == "NG"
        and (v.confidence or 0) >= CFG["confirmed_visual_ng"]
        and not v.warning
    ):
        status = "NG"
        mark("VISUAL_NG", "外观达到项目拒收阈值，保留不合格判定")
    elif reasons:
        status = "REVIEW"
    elif v.status == a.status == "NG":
        status = "NG"
        mark("JOINT_NG", "外观与声音均异常")
    elif v.status == a.status == m.status == "OK":
        status = "OK"
        mark("ALL_OK", "三项均在本次演示规则的允许范围内")
    else:
        status = "REVIEW"
        mark("UNRESOLVED", "需要工程人员确认")
    review = any(
        k in rules
        for k in ("MISSING", "INDETERMINATE", "WARNING", "LOW_CONFIDENCE", "CONFLICT", "UNRESOLVED")
    )
    if feature:
        if feature.get("training_pairs") == "synthetic" and pair.pairing_type == "real":
            raise ValueError("模拟模型不能用于真实产品判定")
        if status == "OK" and feature.get("status") == "NG":
            status = "REVIEW"
            review = True
            mark("FEATURE_DISAGREEMENT", "特征融合与单项判定不一致")
    return FusionOutput(
        quality_status=status,
        policy_version=CFG["policy_version"],
        review_required=review or status == "REVIEW",
        conflict_detected=conflict,
        reasons=reasons,
        rules=rules,
        confidence_score=conf,
        pairing_type=pair.pairing_type,
        association=pair,
        feature_model=feature,
    )
