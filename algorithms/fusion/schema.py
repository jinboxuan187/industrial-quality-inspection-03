from __future__ import annotations
from typing import Optional, Literal, Annotated
from pydantic import BaseModel, ConfigDict, Field, model_validator, AwareDatetime
from algorithms.common import CONFIG, read

CFG = read(CONFIG / "fusion.json")
Identifier = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_.\-\u4e00-\u9fff]{1,80}$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Score = Annotated[float, Field(ge=0, le=1)]


class Model(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, protected_namespaces=(), str_strip_whitespace=True
    )


class Identity(Model):
    inspection_id: Identifier
    product_id: Identifier
    batch_id: Identifier
    timestamp: AwareDatetime


class Evidence(Identity):
    result_id: Identifier
    model_version: Identifier
    sha256: Digest
    status: Literal["OK", "NG", "REVIEW"]
    confidence: Optional[Score] = None
    abnormal_score: Optional[float] = None
    threshold: Optional[float] = None
    warning: Optional[str] = Field(default=None, max_length=180)


class Association(Identity):
    schema_version: Literal["3.1.0"] = "3.1.0"
    pairing_type: Literal["synthetic", "real"]
    record_id: Optional[Identifier] = None
    visual: Optional[Evidence] = None
    measurement: Optional[Evidence] = None
    audio: Optional[Evidence] = None

    @model_validator(mode="after")
    def trace(self):
        if self.pairing_type == "real" and not self.record_id:
            raise ValueError("真实配对需要现场关联清单编号")
        if self.pairing_type == "synthetic" and self.record_id:
            raise ValueError("模拟配对不能引用真实关联记录")
        items = [q for q in (self.visual, self.measurement, self.audio) if q is not None]
        if not items:
            raise ValueError("没有任何检测结果")
        if len({q.result_id for q in items}) != len(items):
            raise ValueError("各模态结果编号必须唯一")
        times = [q.timestamp for q in items] + [self.timestamp]
        if (max(times) - min(times)).total_seconds() > CFG["max_span_seconds"]:
            raise ValueError("采集时间超出关联窗口")
        for q in items:
            if (q.inspection_id, q.product_id, q.batch_id) != (
                self.inspection_id,
                self.product_id,
                self.batch_id,
            ):
                raise ValueError("事件、产品或批次不一致，禁止融合")
        if self.audio and self.audio.status != "REVIEW":
            a = self.audio
            if (
                a.abnormal_score is None
                or a.threshold is None
                or (a.abnormal_score >= a.threshold) != (a.status == "NG")
            ):
                raise ValueError("声学异常分、阈值和判定不一致")
        return self


class FusionOutput(Model):
    quality_status: Literal["OK", "NG", "REVIEW"]
    policy_version: str
    conflict_detected: bool
    review_required: bool
    reasons: list[str]
    rules: list[str]
    confidence_score: Optional[Score]
    equipment_release: Literal[False] = False
    pairing_type: Literal["real", "synthetic"]
    association: Association
    feature_model: Optional[dict] = None
