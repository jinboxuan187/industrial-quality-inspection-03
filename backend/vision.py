"""Vision routes provide boxes, attention, heatmap or geometry in separate fields."""
from typing import Literal,Optional
import json
from fastapi import APIRouter,File,Form,UploadFile
from pydantic import BaseModel,Field,ConfigDict
from algorithms.vision.measurement import Camera,Specification,measure
from .shared import inputs,checked
from src.runner import _jpeg
router=APIRouter(prefix='/api/wo03',tags=['03-1'])

class Defect(BaseModel):
    class_name:str
    class_id:int=Field(ge=0,le=5)
    confidence:float=Field(ge=0,le=1)
    bbox:tuple[float,float,float,float]
class Finding(BaseModel):
    model_config=ConfigDict(extra='allow',allow_inf_nan=False)
    status:Literal['OK','NG','REVIEW']
    defects:list[Defect]
    anomaly_score:Optional[float]
    measurements:list[dict]
    confidence:Optional[float]=Field(default=None,ge=0,le=1)
class Visual(BaseModel):
    model_config=ConfigDict(extra='allow',protected_namespaces=())
    sample_id:str
    dataset_id:Literal['D01','D02','D03','DIM']
    task_type:Literal['visual_inspection','dimensional_measurement']
    model_version:str
    source:dict
    created_at:str
    inspection_result:Finding
    images:dict[str,str]

@router.post('/vision',response_model=Visual)
def vision(dataset:Literal['D01','D02','D03']=Form(...),image:UploadFile=File(...),template:Optional[UploadFile]=File(None)):
    with checked('vision'),inputs(image=image,template=template) as paths:
        from algorithms.vision.service import inspect_image
        data,views,_=inspect_image(dataset,paths['image'],paths['template'])
        return Visual(**data,images={k:_jpeg(v) for k,v in views.items()})

class MeasureRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    camera:Camera
    spec:Specification
    rois:list[tuple[float,float,float]]=Field(min_length=1,max_length=2)

@router.post('/measurement',response_model=Visual)
def dimension(image:UploadFile=File(...),parameters:str=Form(...)):
    with checked('measurement'),inputs(image=image) as paths:
        cfg=MeasureRequest.model_validate_json(parameters)
        data,view=measure(paths['image'],cfg.camera,cfg.spec,cfg.rois)
        return Visual(**data,images={'overlay':_jpeg(view)})

