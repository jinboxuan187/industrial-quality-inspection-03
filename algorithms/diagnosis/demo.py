"""Traceable same-process demo. Each run performs real local inference on independently sourced inputs."""

from __future__ import annotations
import uuid, os
from algorithms.common import ROOT, TMP, RUNS, rows, read, write, data_root, utc, sha
from algorithms.vision.fixture import sample
from backend.vision import MeasureRequest
from pathlib import Path
from tempfile import TemporaryDirectory

SCENARIOS = {
    "conflict": (0, 1, 20.03),
    "normal": (0, 0, 20.03),
    "oversize": (0, 0, 20.070),
    "border": (0, 0, 20.045),
    "reject": (1, 1, 20.03),
    "missing": (0, None, 20.03),
}


def task_from_demo(key, folder, ident=None):
    v, a, mm = SCENARIOS[key]
    part = rows(RUNS / "D03/predictions.jsonl")
    vi = part[0] if v else part[-1]
    assert vi["label"] == v
    candidates = rows(RUNS / "D04c/predictions.jsonl")
    au = next(
        (
            r
            for r in candidates
            if r["snr_db"] == 6 and r["label"] == a == r["prediction"] and r["confidence"] > 0.97
        ),
        None,
    )
    if a is not None and (au is None or sha(ROOT / au["input"]) != au["sha256"]):
        raise ValueError("演示录音与已评测版本不一致")
    if (
        sha(data_root("D03") / vi["input"])
        != read(RUNS / "VLM" / ("0.json" if v else "1.json"))["vlm"]["source_sha256"]
    ):
        raise ValueError("演示铸件与已评测版本不一致")
    d = Path(folder) / "simulated_gauge.png"
    spec = MeasureRequest.model_validate(sample(d, mm))
    code = ident or "DEMO-" + uuid.uuid4().hex[:12].upper()
    return dict(
        identity=dict(
            inspection_id=code,
            batch_id="WO03-DEMO",
            product_id="SIM-PUMP-" + key.upper(),
            pairing_type="synthetic",
            timestamp=utc(),
        ),
        visual=data_root("D03") / vi["input"],
        measurement=d,
        measure_config=spec,
        audio=ROOT / au["input"] if au else None,
        domain="D04",
    )


def demo(key, identifier=None):
    from .workflow import run

    with TemporaryDirectory(dir=TMP) as folder:
        return run(task_from_demo(key, folder, identifier))


if __name__ == "__main__":
    from algorithms.common import revision

    for name in SCENARIOS:
        payload = demo(name, "QC03-" + name.upper())
        d = payload["diagnosis"]
        print(
            name,
            d["quality_level"],
            d["review_reasons"],
            d["vlm_observation"]["mode"],
            [s["id"] for s in d["evidence_sources"]],
            flush=True,
        )
        write(TMP / "wo03/e2e" / (name + ".json"), payload)
