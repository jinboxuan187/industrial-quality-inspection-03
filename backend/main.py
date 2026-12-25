"""Serve the WO03 dashboard first. Preserve the earlier MVP where it is installed."""

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from algorithms.common import ROOT
from backend import vision, audio, fusion, diagnosis

app = FastAPI(title="工业质检 · 多模态工作台", version="2.0.0-rc.1")
for module in (vision, audio, fusion, diagnosis):
    app.include_router(module.router)


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/wo03/", status_code=307)


app.mount("/wo03", StaticFiles(directory=str(ROOT / "frontend"), html=True), name="wo03")
if (ROOT / "src/mvp.py").is_file() and (ROOT / "web/index.html").is_file():
    from src.mvp import app as legacy

    app.mount("/", legacy, name="wo02")
