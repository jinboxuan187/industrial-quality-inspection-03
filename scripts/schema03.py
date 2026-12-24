from pathlib import Path
from algorithms.common import ROOT,write
from backend.vision import Visual,MeasureRequest
for model in [Visual,MeasureRequest]:write(ROOT/'schemas/wo03'/(model.__name__+'.json'),model.model_json_schema())
from backend.audio import Audio
write(ROOT/'schemas/wo03/Audio.json',Audio.model_json_schema())
