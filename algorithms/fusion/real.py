"""Import only technician-verified, synchronized event bundles. No synthetic model on real data."""

import json
from .registry import catalog, PRIVATE, resolve
from .schema import CFG
from .rules import associate, fuse
from algorithms.common import sha, write, TMP
from algorithms.audio.metrics import metrics
from algorithms.vision.measurement import measure
from algorithms.vision.service import inspect_image
from algorithms.audio.service import inspect_audio
from backend.vision import MeasureRequest
from .features import fit, margins
import numpy as np


def evaluate_records(root=PRIVATE):
    events, invalid = catalog(root)
    if invalid:
        raise ValueError("关联清单中有隔离记录，先处理来源冲突")
    verified = [q for q in events if q.split and q.ground_truth]
    train = [q for q in verified if q.split == "train"]
    test = [q for q in verified if q.split == "test"]
    if len(train) < CFG["projection_size"] + 1 or any(
        {q.ground_truth for q in data} != {"OK", "NG"} for data in [train, test]
    ):
        return dict(
            status="insufficient",
            real_event_count=len(events),
            train=len(train),
            test=len(test),
            metrics=None,
        )

    def extract(items):
        vs = []
        aud = []
        y = []
        decisions = []
        for q in items:
            cfg = resolve(root, "cases/" + q.record_id + "/measurement.json")
            if sha(cfg) != q.measurement_config_sha256:
                raise ValueError("标定文件摘要不一致")
            params = MeasureRequest.model_validate_json(cfg.read_bytes())
            if (
                params.camera.kind != "calibrated"
                or params.camera.station != q.measurement.station_id
            ):
                raise ValueError("标定和工位不匹配")
            vi, _, v = inspect_image(
                "D03", resolve(root, q.visual.file), render=False, features=True
            )
            au, _, a = inspect_audio(resolve(root, q.audio.file), "unverified", render=False)
            dim, _ = measure(
                resolve(root, q.measurement.file), params.camera, params.spec, params.rois
            )
            ident = q.model_dump(
                include={
                    "product_id",
                    "inspection_id",
                    "batch_id",
                    "timestamp",
                    "record_id",
                    "pairing_type",
                }
            )
            dec = fuse(associate(ident, vi, dim, au, q), root=root)
            decisions.append(dec.model_dump(mode="json"))
            vs.append(v)
            aud.append(a)
            y.append(int(q.ground_truth == "NG"))
        return np.asarray(vs), np.asarray(aud), np.asarray(y), decisions

    v, a, y, _ = extract(train)
    params = fit(v, a, y)
    v, a, y, decisions = extract(test)
    scores = margins(v, a, params)
    results = {k: metrics(y, x, CFG["feature_threshold"]) for k, x in scores.items()}
    return dict(
        status="evaluated",
        pairing_type="real",
        train=len(train),
        test=len(test),
        metrics=results,
        trace=decisions,
        notes="人工授权后用于同测试集效果比较。未接入自动放行，现场声学工况默认未验证。",
    )


if __name__ == "__main__":
    result = evaluate_records()
    write(TMP / "real-fusion.local.json", result)
    print(result["status"])
