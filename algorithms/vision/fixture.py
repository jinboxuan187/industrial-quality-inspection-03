"""Analytic circular edge fixture for deterministic software checks, not a calibration certificate."""

from __future__ import annotations
import numpy as np, cv2
from pathlib import Path
from algorithms.vision.measurement import Camera, Specification
from algorithms.common import write, ROOT


def sample(path, mm=20.030):
    # A numerical target with known geometry and smooth anti-aliased edges; no industrial ground truth.
    scale = 0.04
    cx, cy = 511.35, 383.81
    yy, xx = np.ogrid[:768, :1024]
    d = np.hypot(xx - cx, yy - cy)
    edge = np.clip(0.5 + d - mm / (2 * scale), 0, 1)
    g = cv2.GaussianBlur(np.uint8(31 + edge * 181), (5, 5), 0.8)
    ok, data = cv2.imencode(".png", g)
    if not ok:
        raise ValueError("数值测试靶生成失败")
    Path(path).write_bytes(data.tobytes())
    return definition()


def definition():
    cam = Camera(
        calibration_id="NUMERIC-ONLY-03",
        station="DEMO-S20",
        image_size=(1024, 768),
        K=[[1100, 0, 512], [0, 1100, 384], [0, 0, 1]],
        dist=[0, 0, 0, 0, 0],
        rectified_to_mm=[[0.04, 0, 0], [0, 0.04, 0], [0, 0, 1]],
        reprojection_rms_px=0,
        kind="synthetic",
    )
    spec = Specification(
        item="模拟孔径",
        nominal_mm=20.0,
        lower_mm=19.95,
        upper_mm=20.05,
        uncertainty_mm=0.010,
        document_id="WO01-TC-12-DEMO",
    )
    return dict(
        camera=cam.model_dump(mode="json"),
        spec=spec.model_dump(mode="json"),
        rois=[[511, 384, 250]],
    )


if __name__ == "__main__":
    write(ROOT / "configs/wo03/measurement.example.json", definition())
