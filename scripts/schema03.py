"""Export the data contracts for this code revision."""

from algorithms.common import ROOT, write
from backend.vision import Visual, MeasureRequest
from backend.audio import Audio
from backend.ledger import Review
from algorithms.fusion.schema import Association, FusionOutput, Identity
from algorithms.fusion.registry import RealRecord
from algorithms.diagnosis.schema import Diagnosis
from scripts.verify_station import Series

if __name__ == "__main__":
    for model in [
        Visual,
        MeasureRequest,
        Audio,
        Association,
        FusionOutput,
        RealRecord,
        Diagnosis,
        Review,
        Identity,
        Series,
    ]:
        write(ROOT / "schemas/wo03" / (model.__name__ + ".json"), model.model_json_schema())
