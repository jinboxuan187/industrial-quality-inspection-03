"""Compare stereo distances against independent real Zeiss CMM verification positions.

Kraszewski et al., Mendeley Data V2, DOI 10.17632/wf2gfcsxch.2.
All fitting is restricted to CmmCalibrationData.csv. The verifier never supplies
machine XYZ values to the triangulation routine. Units: mm and pixels.
"""

from __future__ import annotations
import csv, itertools
import numpy as np, cv2
from scipy.interpolate import RegularGridInterpolator
from algorithms.common import *

BASE = ROOT / "datasets/metrology/zeiss/CMM_calibration"
OUT = RUNS / "CMM"


def read_points(p, n):
    with p.open(encoding="utf-8-sig") as f:
        raw = list(csv.DictReader(f, delimiter=";"))
    serials = sorted(set(r["CameraSerial"] for r in raw))
    assert len(serials) == 2 and len(raw) == n * 2
    by_cam = []
    ids = []
    for cam in serials:
        part = sorted(
            [r for r in raw if r["CameraSerial"] == cam], key=lambda r: int(r["Lp"])
        )
        ids.append([int(r["Lp"]) for r in part])
        by_cam.append(
            np.array(
                [[float(r[k]) for k in ["X", "Y", "Z", "u", "v"]] for r in part], float
            )
        )
    a, b = by_cam
    if (
        ids[0] != ids[1]
        or len(set(ids[0])) != n
        or not np.allclose(a[:, :3], b[:, :3], rtol=0, atol=1e-4)
    ):
        raise ValueError("双相机时间点或物理坐标不匹配")
    return serials, a[:, :3], (a[:, 3:].copy(), b[:, 3:].copy())


def fit_camera(xyz, uv):
    # DLT on the non-planar XYZ grid supplies an initial camera matrix for OpenCV.
    pts = np.column_stack([xyz, np.ones(len(xyz))])
    zeros = np.zeros_like(pts)
    a = np.vstack(
        [
            np.hstack([pts, zeros, -uv[:, 0:1] * pts]),
            np.hstack([zeros, pts, -uv[:, 1:2] * pts]),
        ]
    )
    P = np.linalg.svd(a, full_matrices=False)[2][-1].reshape(3, 4)
    if np.linalg.det(P[:, :3]) < 0:
        P = -P
    K = cv2.decomposeProjectionMatrix(P)[0]
    K /= K[2, 2]
    K[0, 1] = 0
    err, K, d, rs, ts = cv2.calibrateCamera(
        [xyz.astype("float32")],
        [uv.astype("float32")],
        (2560, 2048),
        K,
        np.zeros(5),
        flags=cv2.CALIB_USE_INTRINSIC_GUESS,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-10),
    )
    return dict(
        K=K.tolist(),
        dist=d.ravel().tolist(),
        extrinsic=np.hstack([cv2.Rodrigues(rs[0])[0], ts[0]]).tolist(),
        reprojection_rms_px=float(err),
    )


def reconstruct(cameras, observed):
    undist = [
        cv2.undistortPoints(uv[:, None], np.array(cam["K"]), np.array(cam["dist"]))
        .reshape(-1, 2)
        .T.copy()
        for cam, uv in zip(cameras, observed)
    ]
    hom = cv2.triangulatePoints(
        *(np.array(cam["extrinsic"]) for cam in cameras), *undist
    )
    if np.any(np.abs(hom[3]) < 1e-12):
        raise ValueError("双目视差不足")
    return (hom[:3] / hom[3]).T


def grid_index(xyz, k):
    axes = [np.linspace(col.min(), col.max(), k) for col in xyz.T]
    indices = tuple(
        abs(col[:, None] - a[None]).argmin(1) for col, a in zip(xyz.T, axes)
    )
    idx = np.zeros((k,) * 3, int)
    idx[indices] = np.arange(len(xyz))
    if len(np.unique(idx)) != k**3:
        raise ValueError("CMM grid incomplete")
    return axes, idx


def valid_pairs(pix):
    return np.logical_and.reduce(
        [
            np.isfinite(p).all(1) & (p > 0).all(1) & (p < [2560, 2048]).all(1)
            for p in pix
        ]
    )


def fit_grid(points, pix):
    # Only paired, finite, on-sensor calibration positions contribute to the fit.
    ok = valid_pairs(pix)
    if ok.mean() < 0.99:
        raise ValueError("双目标定有效率低于 99%")
    models = [fit_camera(points[ok], p[ok]) for p in pix]
    if max(m["reprojection_rms_px"] for m in models) > 0.3:
        raise ValueError("重投影残差过大，拒绝标定")
    axes, idx = grid_index(points, 15)
    error = np.zeros_like(points)
    error[ok] = points[ok] - reconstruct(models, [p[ok] for p in pix])
    # A missing grid correction is estimated by local interpolation, never from verification truth.
    if not np.all(ok):
        from scipy.spatial import cKDTree

        _, neighbors = cKDTree(points[ok]).query(points[~ok], k=6)
        error[~ok] = np.median(error[ok][neighbors], axis=1)
    return (
        models,
        RegularGridInterpolator(axes, error[idx], bounds_error=False, fill_value=None),
        np.flatnonzero(~ok).tolist(),
    )


def bench():
    details = []
    segments = []
    instruments = []
    series = {}
    hashes = {}
    for folder in ("set1", "set2", "set3"):
        tr = BASE / folder / "CmmCalibrationData.csv"
        ve = BASE / folder / "CmmCalibrationVer.csv"
        hashes[folder] = {"fit": sha(tr), "verification": sha(ve)}
        cams, points, pix = read_points(tr, 3375)
        models, resid, rejected = fit_grid(points, pix)
        test_cams, truth, observed = read_points(ve, 343)
        assert test_cams == cams
        if not valid_pairs(observed).all():
            raise ValueError("验证观测越界，请重新采集")
        raw = reconstruct(models, observed)
        corrected = raw + resid(raw)
        # The GT grid identifies adjacent pairs only after reconstruction. Compare every edge.
        _, order = grid_index(truth, 7)
        errors = []
        before = []
        for axis in range(3):
            q = np.moveaxis(order, axis, 0)
            pairs = zip(q[:-1].ravel(), q[1:].ravel())
            for i, (a, b) in enumerate(pairs):
                ref = float(np.linalg.norm(truth[a] - truth[b]))
                value = float(np.linalg.norm(corrected[a] - corrected[b]))
                plain = float(np.linalg.norm(raw[a] - raw[b]))
                e = value - ref
                errors.append(e)
                before.append(plain - ref)
                key = "XYZ"[axis] + f"-{i:03}"
                series.setdefault(key, []).append(e)
                segments.append(
                    dict(
                        set=folder,
                        segment=key,
                        start=int(a) + 1,
                        end=int(b) + 1,
                        cmm_reference_mm=ref,
                        raw_mm=plain,
                        measured_mm=value,
                        absolute_error_mm=abs(e),
                        relative_error=abs(e) / ref,
                    )
                )
        details.append(
            dict(
                set=folder,
                serials=cams,
                fit_positions=len(points) - len(rejected),
                excluded_fit_indices_zero_based=rejected,
                verification_positions=len(truth),
                segments=len(errors),
                raw_mae_mm=float(np.mean(np.abs(before))),
                mae_mm=float(np.mean(np.abs(errors))),
                max_abs_mm=float(np.max(np.abs(errors))),
                p95_abs_mm=float(np.percentile(np.abs(errors), 95)),
                point_3d_mae_mm=float(np.linalg.norm(corrected - truth, axis=1).mean()),
            )
        )
        instruments.append(dict(set=folder, cameras=dict(zip(cams, models))))
        print(details[-1], flush=True)
    assert len(segments) == 2646
    write(OUT / "segments.jsonl", segments)
    write(OUT / "cameras.json", instruments)
    stats = dict(
        segment_count=len(segments),
        mae_mm=float(np.mean([r["absolute_error_mm"] for r in segments])),
        max_abs_mm=max(r["absolute_error_mm"] for r in segments),
        p95_mm=float(np.percentile([r["absolute_error_mm"] for r in segments], 95)),
        between_setup_rms_sd_mm=float(
            np.sqrt(np.mean(np.var(list(series.values()), axis=1, ddof=1)))
        ),
        max_reprojection_rms_px=max(
            c["reprojection_rms_px"] for m in instruments for c in m["cameras"].values()
        ),
    )
    record(
        "CMM",
        "03-1",
        {
            "dataset": "Zeiss CMM / 10.17632/wf2gfcsxch.2",
            "method": "DLT + Brown distortion + binocular triangulation + calibration residual grid",
            "units": "mm",
        },
        dict(
            available_fit_positions=10125,
            train_positions=sum(x["fit_positions"] for x in details),
            verification_positions=1029,
        ),
        [OUT / "cameras.json"],
        stats,
        dict(
            datasets=hashes,
            sets=details,
            scope="独立时段采集的双目亚像素观测与三坐标测量机对照。跨布置离散度不等同于同一工位的重复性。未验证用户水泵尺寸。",
        ),
    )
    print(stats, flush=True)


if __name__ == "__main__":
    bench()
