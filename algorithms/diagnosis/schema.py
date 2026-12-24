"""Typed, evidence-bound output. No algorithm estimate can authorize production release."""
from __future__ import annotations
from typing import Optional,Literal
from pydantic import Field,model_validator,AwareDatetime
from algorithms.fusion.schema import Model,Identifier,Score,Digest,FusionOutput
class Product(Model):
    product_id:Identifier
    batch_id:Identifier
    product_type:Literal['industrial_pump']='industrial_pump'
    pairing_type:Literal['real','synthetic']
class Source(Model):
    id:str
    document:str
    location:str
    locator:str
    title:str
    version:str
    source_sha256:Digest
    body:str
    suggestion:str
    scope:str
    method:Literal['hybrid','keyword','dense']
class Hypothesis(Model):
    hypothesis:str
    evidence_ids:list[str]=Field(min_length=1)
    confirmed:Literal[False]=False
class Diagnosis(Model):
    inspection_id:Identifier
    timestamp:AwareDatetime
    product_info:Product
    inspection_summary:str=Field(min_length=1)
    quality_level:Literal['OK','NG','REVIEW']
    visual_findings:list[dict]
    measurement_findings:list[dict]
    audio_findings:list[dict]
    fusion_result:FusionOutput
    possible_causes:list[Hypothesis]
    evidence_sources:list[Source]
    confidence_score:Optional[Score]
    handling_suggestion:str=Field(min_length=1)
    review_required:bool
    review_reasons:list[str]
    vlm_observation:dict
    source_ids:dict[str,str]
    versions:dict[str,str]
    report_version:str
    production_release:Literal[False]=False
    @model_validator(mode='after')
    def check(self):
        f=self.fusion_result;p=f.association
        if (self.inspection_id,self.product_info.product_id,self.product_info.batch_id,self.product_info.pairing_type,self.timestamp)!=(p.inspection_id,p.product_id,p.batch_id,p.pairing_type,p.timestamp):raise ValueError('报告身份与检测不一致')
        if self.confidence_score!=f.confidence_score:raise ValueError('综合分必须来自融合输出')
        if self.quality_level=='OK' and (f.quality_status!='OK' or self.review_required or not self.evidence_sources or not all([self.audio_findings,self.visual_findings,self.measurement_findings])):raise ValueError('证据不足，不允许 OK')
        if f.quality_status=='NG' and self.quality_level!='NG':raise ValueError('不能清除规则拒收')
        if (f.conflict_detected or f.review_required or self.quality_level=='REVIEW' or self.confidence_score is None or self.confidence_score<.8 or not self.evidence_sources) and not self.review_required:raise ValueError('应触发复核')
        ids={v.id for v in self.evidence_sources}
        if any(not set(c.evidence_ids)<=ids for c in self.possible_causes):raise ValueError('原因缺少出处')
        for k,items in [('visual',self.visual_findings),('audio',self.audio_findings),('measurement',self.measurement_findings)]:
            e=getattr(p,k)
            if e is not None:
                if len(items)!=1 or items[0].get('sample_id')!=e.result_id or self.source_ids.get(k)!=e.sha256 or items[0].get('source',{}).get('sha256')!=e.sha256 or items[0].get('model_version')!=e.model_version:raise ValueError('模态证据不一致')
                item=items[0];body=item.get('prediction' if k=='audio' else 'inspection_result',{});expected={'normal':'OK','abnormal':'NG'}.get(body.get('status'),body.get('status'))
                if expected!=e.status or body.get('confidence')!=e.confidence or body.get('anomaly_score')!=e.abnormal_score:raise ValueError('模态判定或分值失配')
            elif items:raise ValueError('不得补全缺失的模态')
        return self
