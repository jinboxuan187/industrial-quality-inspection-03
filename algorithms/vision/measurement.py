"""Planar metrology. All tolerances are user-provided. Missing evidence stays unverified."""

from __future__ import annotations
import math, cv2, numpy as np
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator
from algorithms.common import sha, utc, write


class Specification(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    item: str = Field(min_length=1, max_length=80)
    nominal_mm: float = Field(gt=0)
    lower_mm: float = Field(ge=0)
    upper_mm: float = Field(gt=0)
    uncertainty_mm: float = Field(ge=0)
    reference_mm: Optional[float] = Field(default=None, gt=0)
    document_id: str = Field(min_length=1, max_length=120)

    @model_validator(mode="after")
    def limits(self):
        if (
            not self.lower_mm <= self.nominal_mm <= self.upper_mm
            or self.upper_mm <= self.lower_mm
        ):
            raise ValueError("标称尺寸及公差带无效")
        return self


class Camera(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    calibration_id: str = Field(min_length=1, max_length=100)
    station: str = Field(min_length=1, max_length=80)
    image_size: tuple[int, int]
    K: list[list[float]]
    dist: list[float]
    rectified_to_mm: list[list[float]]
    reprojection_rms_px: float = Field(ge=0, le=0.5)
    kind: str = Field(pattern="^(synthetic|calibrated)$")

    @model_validator(mode="after")
    def check(self):
        k = np.asarray(self.K)
        h = np.asarray(self.rectified_to_mm)
        if (
            min(self.image_size) < 32
            or k.shape != (3, 3)
            or h.shape != (3, 3)
            or np.linalg.cond(h) > 1e10
            or np.linalg.cond(k) > 1e10
            or len(self.dist) not in (4, 5, 8, 12, 14)
            or min(k[0, 0], k[1, 1]) <= 0
        ):
            raise ValueError("标定矩阵无效")
        return self


def gray(path):
    from src.runner import _image

    return np.asarray(_image(Path(path)).convert("L"))


def calibrate(files, plane, cols, rows, pitch, station, identifier):
    if len(files) < 6 or min(cols, rows) < 3 or pitch <= 0 or not math.isfinite(pitch):
        raise ValueError("需至少六张不同角度棋盘格照片和实际格距")
    if len({sha(f) for f in files}) != len(files):
        raise ValueError("标定照片重复")
    obj = np.zeros((rows * cols, 3), np.float32)
    obj[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2) * pitch
    size = gray(plane).shape[::-1]

    def corners(path):
        g = gray(path)
        if g.shape[::-1] != size:
            raise ValueError("标定分辨率不一致")
        ok, uv = cv2.findChessboardCornersSB(
            g, (cols, rows), flags=cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if not ok:
            raise ValueError("棋盘角点不完整")
        return uv

    uvs = [corners(f) for f in files]
    err, K, d, _, _ = cv2.calibrateCamera([obj] * len(files), uvs, size, None, None)
    uv = cv2.undistortPoints(corners(plane), K, d, P=K).reshape(-1, 2)
    H, _ = cv2.findHomography(uv, obj[:, :2])
    if H is None or not np.isfinite(H).all() or np.linalg.cond(H)>1e10:
        raise ValueError("平面映射不可逆，请检查角点分布和标定姿态")
    reproj = cv2.perspectiveTransform(obj[None, :, :2].copy(), np.linalg.inv(H))[0]
    rms = float(np.sqrt(np.mean(np.sum((uv - reproj) ** 2, axis=1))))
    if not np.isfinite([err, rms]).all() or rms > 0.5 or err > 0.5:
        raise ValueError("重投影误差过大，须重新标定")
    return Camera(
        calibration_id=identifier,
        station=station,
        image_size=size,
        K=K.tolist(),
        dist=d.ravel().tolist(),
        rectified_to_mm=H.tolist(),
        reprojection_rms_px=max(err, rms),
        kind="calibrated",
    )


def assess(value, spec):
    if not np.isfinite(value) or value <= 0:
        raise ValueError("尺寸无效")
    a, b = value - spec.uncertainty_mm, value + spec.uncertainty_mm
    lo, hi = spec.lower_mm, spec.upper_mm
    eps = 1e-9
    status = (
        "OK"
        if a >= lo - eps and b <= hi + eps
        else ("NG" if b < lo - eps or a > hi + eps else "REVIEW")
    )
    e = None if spec.reference_mm is None else abs(value - spec.reference_mm)
    return dict(
        **spec.model_dump(),
        measured_mm=float(value),
        interval_mm=[float(a), float(b)],
        status=status,
        absolute_error_mm=e,
        relative_error=None if e is None else e / spec.reference_mm,
        deviation_from_nominal_mm=value - spec.nominal_mm,
    )


def rectify(path, camera):
    im = gray(path)
    if im.shape[::-1] != camera.image_size:
        raise ValueError("图像分辨率与标定不一致")
    return cv2.undistort(im, np.asarray(camera.K), np.asarray(camera.dist))


def locate(g, seed):
    # Seed is an approximate center and radius on the rectified plane. Find the actual edge.
    x, y, r = map(float, seed)
    height, width = g.shape
    if (
        not np.isfinite(seed).all()
        or r < 8
        or r * 1.28 + 2 > min(x, y, width - x, height - y)
    ):
        raise ValueError("圆形 ROI 超界或太小")
    th = np.arange(360) * np.pi / 180
    directions = np.stack([np.cos(th), np.sin(th)], 1)
    samples = np.arange(0.75 * r, 1.25 * r + 0.01, 0.25)
    if len(samples) > 8000:
        raise ValueError("圆形 ROI 过大")
    xy = ([x, y] + directions[:, None] * samples[None, :, None]).astype("f")
    flat = cv2.GaussianBlur(g, (5, 5), 1.0)
    sig = cv2.remap(flat.astype("f"), xy[:, :, 0], xy[:, :, 1], cv2.INTER_LINEAR)
    grad = np.abs(np.gradient(sig, 0.25, axis=1))
    i = np.arange(len(th))
    j = grad[:, 2:-2].argmax(1) + 2
    left, peak, right = [grad[i, j + k] for k in [-1, 0, 1]]
    d = 0.5 * (left - right) / np.minimum(left + right - 2 * peak, -1e-6)
    valid = (peak >= 6) & (j > 2) & (j < grad.shape[1] - 3)
    rr = samples[j] + np.clip(d, -0.5, 0.5) * 0.25
    if valid.sum() < 300:
        raise ValueError("可用边缘不足，禁止输出尺寸")
    return ([x, y] + directions * rr[:, None])[valid].astype("f")


def circle(uv, camera):
    xy = cv2.perspectiveTransform(uv[None].copy(), np.asarray(camera.rectified_to_mm))[
        0
    ].astype(float)

    def fit(q):
        a = np.column_stack([2 * q, np.ones(len(q))])
        b = np.sum(q * q, axis=1)
        v, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
        if rank < 3:
            raise ValueError("圆拟合退化")
        radius2 = v[2] + v[:2] @ v[:2]
        if radius2 <= 0:
            raise ValueError("拟合半径无效")
        return v[:2], math.sqrt(radius2)

    c, r = fit(xy)
    e = np.abs(np.linalg.norm(xy - c, axis=1) - r)
    ok = e < max(np.median(e) * 3, 0.001)
    if ok.mean() < 0.85:
        raise ValueError("边缘离群点过多")
    c, r = fit(xy[ok])
    res = np.linalg.norm(xy[ok] - c, axis=1) - r
    sd = float(np.sqrt(np.mean(res**2)))
    if sd > r * 0.01:
        raise ValueError("边缘不符合圆形测量条件")
    return c, r, sd


def measure(path, camera, spec, rois):
    if len(rois) not in (1, 2):
        raise ValueError("一个圆测直径，两个圆测中心距")
    g = rectify(path, camera)
    view = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    info = []
    for seed in rois:
        edges = locate(g, seed)
        center, r, sd = circle(edges, camera)
        info.append(
            dict(
                center_mm=center.tolist(),
                radius_mm=r,
                residual_rms_mm=sd,
                edge_points=len(edges),
            )
        )
        for x, y in np.round(edges).astype(int):
            cv2.circle(view, (x, y), 1, (81, 224, 143), -1)
    value = (
        2 * info[0]["radius_mm"]
        if len(info) == 1
        else float(np.linalg.norm(np.subtract(*[c["center_mm"] for c in info])))
    )
    row = assess(value, spec)
    row.update(
        method="diameter" if len(info) == 1 else "center_distance", geometry=info
    )
    if max(c["residual_rms_mm"] for c in info) > spec.uncertainty_mm:
        row.update(status="REVIEW", warning="拟合残差超过申报不确定度")
    src = sha(path)
    return (
        dict(
            sample_id="DIM-" + src[:16],
            dataset_id="DIM",
            task_type="dimensional_measurement",
            model_version="plane-subpixel-v2",
            created_at=utc(),
            source={
                "sha256": src,
                "calibration_id": camera.calibration_id,
                "station": camera.station,
                "kind": camera.kind,
                "reprojection_rms_px": camera.reprojection_rms_px,
            },
            inspection_result={
                "status": row["status"],
                "measurements": [row],
                "defects": [],
                "anomaly_score": None,
            },
        ),
        view,
    )


def repeat(values, ref):
    x = np.asarray(values, float)
    if x.ndim!=1 or len(x) < 2 or (x<=0).any() or not np.isfinite(x).all() or not np.isfinite(ref) or ref <= 0:
        raise ValueError("重复性验证至少需要两次独立有效读数和计量真值")
    return dict(
        n=len(x),
        mean_mm=float(np.mean(x)),
        mae_mm=float(np.abs(x - ref).mean()),
        sd_mm=float(np.std(x, ddof=1)),
        max_abs_mm=float(np.abs(x - ref).max()),
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="棋盘格内参及固定测量平面标定，格距使用 mm"
    )
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--plane", required=True)
    ap.add_argument("--grid", nargs=2, type=int, required=True)
    ap.add_argument("--pitch", type=float, required=True)
    ap.add_argument("--station", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cam = calibrate(
        args.images, args.plane, *args.grid, args.pitch, args.station, args.id
    )
    write(args.out, cam.model_dump())
    print(cam.model_dump_json())

