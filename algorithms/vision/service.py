"""Real-time D01-D03 inference. This module never consults test labels or predictions."""

from __future__ import annotations
import time, hashlib
from pathlib import Path
import cv2, numpy as np, torch
from algorithms.common import ROOT, WEIGHTS, RUNS, CONFIG, sha, read, utc
from src.runner import _image, _pcb_overlay, _heat_overlay
from . import pcb, anomaly, casting


def inspect_image(ds, path, template=None, render=True, features=False):
    start = time.perf_counter()
    p = Path(path)
    key = sha(p)
    cfg = read(CONFIG / (ds + ".json")) if ds in {"D01", "D02", "D03"} else None
    if not cfg:
        raise ValueError("视觉任务仅支持 D01、D02、D03")
    raw = _image(p, pcb=ds == "D01")
    images = {}
    vec = None
    from algorithms.resources import require

    require({"D01": "pcb", "D02": "screw", "D03": "casting"}[ds])
    result = {
        "status": None,
        "confidence": None,
        "defects": [],
        "anomaly_score": None,
        "measurements": [],
    }
    source = {"sha256": key, "input_name": p.name}
    meta = {}
    if ds == "D01":
        if not template:
            raise ValueError("需要同板配准的无缺陷模板，分辨率 640 × 640")
        ref = _image(Path(template), pcb=True)
        source["template_sha256"] = sha(template)
        threshold = pcb.PAR["confidence"]
        pred = pcb.predict([(raw, ref)])[0]
        boxes = [d for d in pred if d["confidence"] >= threshold]
        score = max((d["confidence"] for d in pred), default=0.0)
        result.update(
            status="NG" if boxes else "OK",
            threshold=threshold,
            defects=[
                dict(
                    class_name=d["class_name"],
                    class_id=d["class_id"],
                    confidence=d["confidence"],
                    bbox=d["box"],
                )
                for d in boxes
            ],
            peak_box_score=score,
        )
        meta["interpretation"] = "按检测框得分阈值判断，未检出时不生成虚构合格概率。"
        if render:
            images["overlay"] = _pcb_overlay(raw, boxes)
    elif ds == "D02":
        score, thr, heat = anomaly.single(p)
        iy, ix = np.unravel_index(heat.argmax(), heat.shape)
        result.update(
            status="NG" if score >= thr else "OK",
            threshold=thr,
            anomaly_score=score,
            peak_xy=[int((ix + 0.5) * raw.width / 224), int((iy + 0.5) * raw.height / 224)],
        )
        meta["interpretation"] = (
            "仅针对 MVTec screw。热图表示特征偏离程度，分数是近邻距离，无概率含义。"
        )
        if render:
            images["overlay"] = _heat_overlay(raw, heat)
            images["heatmap"] = cv2.applyColorMap(
                np.uint8(np.clip(heat / thr * 230, 0, 255)), cv2.COLORMAP_TURBO
            )
    else:
        x = torch.from_numpy(casting.gray(p)[None, None])
        pred, vec = casting.infer_batch(x, features)
        ng = float(pred[0])
        threshold = read(RUNS / "D03/selection.json")["threshold"]
        label = int(ng >= threshold)
        result.update(
            status="NG" if label else "OK",
            confidence=ng if label else 1 - ng,
            ng_probability=ng,
            threshold=threshold,
        )
        meta["interpretation"] = (
            "仅有图级 OK/NG 标签。Grad-CAM 显示模型关注区域，不是缺陷框或真实分割掩码。"
        )
        if render:
            cam = casting.explain(x, label)
            images["overlay"] = _heat_overlay(raw, cam)
            images["attention"] = cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_TURBO)
    data = dict(
        sample_id=ds + "-" + key[:16],
        dataset_id=ds,
        task_type="visual_inspection",
        model_version=cfg["model_version"],
        source=source,
        inspection_result=result,
        metadata=meta,
        created_at=utc(),
        inference_time_ms=round(1000 * (time.perf_counter() - start), 2),
    )
    return data, images, None if vec is None else vec[0]
