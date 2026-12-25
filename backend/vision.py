"""Vision routes provide boxes, attention, heatmap or geometry in separate fields."""

from typing import Literal, Optional
import subprocess
from fastapi import APIRouter, File, Form, UploadFile
from pydantic import BaseModel, Field, ConfigDict
from algorithms.vision.measurement import Camera, Specification, measure
from .shared import inputs, checked
from src.runner import _jpeg
from algorithms.fusion.schema import Identifier

router = APIRouter(prefix="/api/wo03", tags=["03-1"])


class Defect(BaseModel):
    class_name: str
    class_id: int = Field(ge=0, le=5)
    confidence: float = Field(ge=0, le=1)
    bbox: tuple[float, float, float, float]


class Finding(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)
    status: Literal["OK", "NG", "REVIEW"]
    defects: list[Defect]
    anomaly_score: Optional[float]
    measurements: list[dict]
    confidence: Optional[float] = Field(default=None, ge=0, le=1)


class Visual(BaseModel):
    model_config = ConfigDict(extra="allow", protected_namespaces=())
    sample_id: str
    dataset_id: Literal["D01", "D02", "D03", "DIM"]
    task_type: Literal["visual_inspection", "dimensional_measurement"]
    model_version: str
    source: dict
    created_at: str
    inspection_result: Finding
    images: dict[str, str]


@router.post("/vision", response_model=Visual)
def vision(
    dataset: Literal["D01", "D02", "D03"] = Form(...),
    image: UploadFile = File(...),
    template: Optional[UploadFile] = File(None),
    product_model: Optional[Identifier] = Form(None),
    with_description: bool = Form(False),
):
    with checked("vision"), inputs(image=image, template=template) as paths:
        from algorithms.vision.service import inspect_image

        data, views, _ = inspect_image(dataset, paths["image"], paths["template"])
        if dataset == "D02" and data["inspection_result"]["status"] == "NG":
            data.update(
                review_required=True,
                review_reasons=["未知异常须核对原图和热力图，不自动归为已知缺陷。"],
            )
        if with_description:
            from algorithms.diagnosis.vlm import observe

            try:
                obs = observe(
                    paths["image"], data, views.get("overlay"), product_model=product_model
                )
            except (
                ValueError,
                FileNotFoundError,
                OSError,
                RuntimeError,
                subprocess.TimeoutExpired,
            ) as exc:
                obs = {
                    "mode": "unavailable",
                    "consistency": "insufficient",
                    "error": type(exc).__name__,
                }
            data["vlm_observation"] = obs
            data["review_required"] = obs.get("consistency") != "consistent" or (
                dataset == "D02" and data["inspection_result"]["status"] == "NG"
            )
            data["review_reasons"] = (
                ["视觉理解与分类有分歧、证据不足或发现未知异常，须人工核查"]
                if data["review_required"]
                else []
            )
        return Visual(**data, images={k: _jpeg(v) for k, v in views.items()})


class MeasureRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    camera: Camera
    spec: Specification
    rois: list[tuple[float, float, float]] = Field(min_length=1, max_length=2)

    def require_station(self, station_id):
        if (
            self.camera.kind != "calibrated"
            or self.camera.station != station_id
            or self.camera.calibration_id == "NUMERIC-ONLY-03"
            or self.spec.document_id == "WO01-TC-12-DEMO"
        ):
            raise ValueError("需使用同工位的正式标定和规格，演示配置不可用于现场记录")


@router.post("/measurement", response_model=Visual)
def dimension(image: UploadFile = File(...), parameters: str = Form(...)):
    with checked("measurement"), inputs(image=image) as paths:
        cfg = MeasureRequest.model_validate_json(parameters)
        data, view = measure(paths["image"], cfg.camera, cfg.spec, cfg.rois)
        return Visual(**data, images={"overlay": _jpeg(view)})
