"""Same FastAPI process as the WO02 review console."""
from src.mvp import app
from backend import vision
app.include_router(vision.router)
app.title='工业质检 · 多模态工作台'
app.version='2.0.0-rc.1'
from backend import audio
app.include_router(audio.router)
from backend import fusion
app.include_router(fusion.router)
from backend import diagnosis
app.include_router(diagnosis.router)
