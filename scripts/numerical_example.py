"""Create three labelled numeric bore targets for software checks, independent of trained weights."""

from pathlib import Path
import argparse
from algorithms.vision.fixture import sample
from algorithms.vision.measurement import measure
from algorithms.common import write, TMP
from backend.vision import MeasureRequest

DEFINITIONS = {"nominal": (20.030, "OK"), "border": (20.045, "REVIEW"), "outside": (20.070, "NG")}


def build(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    result = []
    for key, (mm, expected) in DEFINITIONS.items():
        target = folder / ("synthetic-" + key + ".png")
        cfg = MeasureRequest.model_validate(sample(target, mm))
        data, _ = measure(target, cfg.camera, cfg.spec, cfg.rois)
        row = data["inspection_result"]["measurements"][0]
        if row["status"] != expected:
            raise ValueError("Unexpected numerical target status")
        result.append(
            dict(
                input=target.name,
                kind="synthetic",
                constructed_mm=mm,
                measured_mm=row["measured_mm"],
                status=row["status"],
                production_release=False,
            )
        )
    write(folder / "measurement.example.json", cfg.model_dump(mode="json"))
    write(folder / "expected.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=TMP / "numerical-example")
    args = parser.parse_args()
    for r in build(args.out):
        print(r["input"], r["measured_mm"], r["status"])
