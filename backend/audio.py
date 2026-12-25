from fastapi import APIRouter, File, Form, UploadFile
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal
from .shared import checked, inputs

router = APIRouter(prefix="/api/wo03", tags=["03-2"])


class Prediction(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    status: Literal["normal", "abnormal"]
    anomaly_score: float
    threshold: float
    confidence: float = Field(ge=0, le=1)
    calibrated_abnormal_probability: float = Field(ge=0, le=1)


class Audio(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), allow_inf_nan=False)
    sample_id: str
    dataset_id: str
    task_type: Literal["audio_anomaly_detection"]
    model_version: str
    source: dict
    created_at: str
    prediction: Prediction
    features: dict
    segments: list[dict]
    peak_segment: dict
    review_reasons: list[str]
    review_required: bool
    inference_time_ms: float
    images: dict[str, str]


@router.post("/audio", response_model=Audio)
def audio(
    audio: UploadFile = File(...), domain: Literal["D04", "D05", "unverified"] = Form("unverified")
):
    with checked("audio"), inputs(audio=audio) as paths:
        from algorithms.audio.service import inspect_audio

        data, images, _ = inspect_audio(paths["audio"], domain)
        return Audio(**data, images=images)
