"""Calibrate with physical 3-D dot plate coordinates and reserve the two check marks."""

from __future__ import annotations
from algorithms.common import ROOT, RUNS, record, sha, write
import cv2, numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

BASE = ROOT / "datasets/metrology/zeiss/dots"
OUT = RUNS / "PLATE"


def centers(g):
    if g is None or g.ndim != 2:
        raise ValueError("需要灰度标定照片")
    bw = cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 41, 35
    )
    pts = []
    for c in cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        area = cv2.contourArea(c)
        if len(c) < 8 or not 14 < area < 1200:
            continue
        (x, y), (a, b), angle = cv2.fitEllipse(c)
        if (
            min(a, b) <= 0
            or a / b < 0.48
            or not 0.76 < area / (np.pi / 4 * a * b) < 1.2
        ):
            continue
        # Subpixel centroid from original intensities inside an isolated local support.
        k = int(np.ceil(b * 0.68))
        u, v = round(x), round(y)
        t = g[v - k : v + k + 1, u - k : u + k + 1]
        if t.shape != (2 * k + 1, 2 * k + 1):
            continue
        y0, x0 = np.mgrid[-k : k + 1, -k : k + 1]
        dark = np.maximum(
            0, np.median(t[x0 * x0 + y0 * y0 >= k * k]) - t.astype(float) - 3
        )
        dark[x0 * x0 + y0 * y0 > k * k] = 0
        if dark.sum() > 0:
            pts.append(
                [
                    u + (dark * x0).sum() / dark.sum(),
                    v + (dark * y0).sum() / dark.sum(),
                    a * b,
                ]
            )
    if len(pts) < 1225:
        raise ValueError("点阵缺失")
    pts = np.asarray(pts)
    xy = pts[:, :2]
    dist = cKDTree(xy).query(xy, k=3)[0][:, -1]
    lb = DBSCAN(eps=np.median(dist) * 1.64, min_samples=3).fit_predict(xy)
    if not np.any(lb >= 0):
        raise ValueError("无法定位标定板")
    q = pts[lb == np.bincount(lb[lb >= 0]).argmax()]
    if len(q) != 1225:
        raise ValueError(f"完整点阵需要 1225 个点，本次识别 {len(q)} 个")
    hull = cv2.convexHull(q[:, :2].copy().astype("f"))
    quad = cv2.approxPolyDP(hull, cv2.arcLength(hull, True) * 0.009, True).reshape(
        -1, 2
    )
    if len(quad) != 4:
        raise ValueError("外轮廓不闭合")
    H = cv2.getPerspectiveTransform(
        quad, np.float32([[0, 0], [34, 0], [34, 34], [0, 34]])
    )
    uv = cv2.perspectiveTransform(q[None, :, :2].copy(), H)[0]
    j = np.rint(uv).astype(int)
    if j.min() < 0 or j.max() > 34 or len(np.unique(j, axis=0)) != 1225:
        raise ValueError("点阵无法逐点配准")
    grid = np.zeros((35, 35, 3))
    grid[j[:, 1], j[:, 0]] = q
    # The 3 enlarged asymmetric circles are 5050, 5053 and 5250 in TargetPattern.lst.
    for a in [grid, grid[:, ::-1]]:
        for r in range(4):
            b = np.rot90(a, r)
            a0 = b[17, 17, 2]
            roi = b[13:22, 13:22, 2]
            med = np.median(roi)
            if min(a0, b[17, 20, 2], b[19, 17, 2]) > 1.6 * med:
                return b[:, :, :2].copy().reshape(-1, 2)
    raise ValueError("方向标记不全")


def evaluate():
    pattern = np.loadtxt(BASE / "TargetPattern.lst")
    xyz = pattern[:, 1:].copy().astype("f")
    hold = np.isin(pattern[:, 0], [5050, 5053])
    use = ~hold
    frames = {}
    rejected = {}
    sources = {}
    for f in sorted(BASE.glob("cam5_*.png")):
        key = int(f.stem.split("_")[-1])
        sources[f.name] = sha(f)
        try:
            frames[key] = centers(
                cv2.imdecode(np.fromfile(f, dtype=np.uint8), 0)
            ).astype("f")
        except ValueError as e:
            rejected[f.name] = str(e)
    fit = [k for k in frames if k <= 5]
    test = [k for k in frames if k > 5]
    print("fit", fit, "held-out", test, "rejected", rejected, flush=True)
    if len(fit) < 4 or len(test) < 2:
        raise ValueError("独立有效照片不足")
    uv = [frames[k][use].copy() for k in fit]
    X = [xyz[use].copy() for _ in fit]
    K = cv2.initCameraMatrix2D(
        [np.column_stack((x[:, :2], np.zeros(len(x), "f"))) for x in X],
        uv,
        (2560, 2048),
    )
    err, K, dist, rv, tv = cv2.calibrateCamera(
        X,
        uv,
        (2560, 2048),
        K,
        None,
        flags=cv2.CALIB_USE_INTRINSIC_GUESS,
        criteria=(3, 80, 1e-9),
    )
    if err > 0.5:
        raise ValueError(f"重投影误差过大 {err}")
    items = []
    ref = float(np.linalg.norm(xyz[hold][0] - xyz[hold][1]))
    for k in test:
        pts = frames[k]
        ok, r, t = cv2.solvePnP(xyz[use], pts[use], K, dist)
        if not ok:
            raise ValueError("外参求解失败")
        R = cv2.Rodrigues(r)[0]
        H = np.column_stack([R[:, :2], t])
        p = cv2.undistortPoints(pts[hold, None, :], K, dist)
        xy = cv2.perspectiveTransform(p, np.linalg.inv(H)).reshape(2, 2)
        length = float(np.linalg.norm(xy[0] - xy[1]))
        items.append(
            dict(
                image=f"cam5_{k}.png",
                measured_mm=length,
                reference_mm=ref,
                absolute_error_mm=abs(length - ref),
                relative_error=abs(length - ref) / ref,
                observed_px=pts[hold].tolist(),
            )
        )
    write(
        OUT / "intrinsics.json",
        dict(
            K=K.tolist(),
            distortion=dist.tolist(),
            image_size=[2560, 2048],
            reference_ids=[5050, 5053],
        ),
    )
    stats = dict(
        reprojection_rms_px=err,
        reference_mm=ref,
        MAE_mm=float(np.mean([r["absolute_error_mm"] for r in items])),
        between_pose_sd_mm=float(np.std([r["measured_mm"] for r in items], ddof=1)),
    )
    record(
        "PLATE",
        "03-1",
        dict(
            dataset="Zeiss dot plate set1 Kamera1 / 10.17632/wf2gfcsxch.2",
            model_version="35x35-subpixel-v1",
            excluded_from_fit=[5050, 5053],
        ),
        dict(fit_images=fit, test_images=test, rejected_images=rejected),
        [OUT / "intrinsics.json"],
        stats,
        dict(
            measurements=items,
            sha256=sources,
            pattern_sha256=sha(BASE / "TargetPattern.lst"),
            scope="同一标定板不同姿态的留出点距验证。两点不参与内外参拟合，不代表固定工装重复性。",
        ),
    )
    print(stats)


if __name__ == "__main__":
    evaluate()
