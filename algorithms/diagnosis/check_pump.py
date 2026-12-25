"""Run both pump case images through the local VLM with their exact CV overlays."""

from algorithms.diagnosis.vlm import observe
from algorithms.vision.service import inspect_image
from algorithms.common import RUNS, rows, data_root, write, revision
from algorithms.vision import casting
import torch, gc


def run():
    images = rows(RUNS / "D03/predictions.jsonl")
    for i, row in enumerate([images[0], images[-1]]):
        path = data_root("D03") / row["input"]
        v, views, _ = inspect_image("D03", path)
        casting.ensemble.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
        data = observe(path, v, views["overlay"], use_cache=False)
        print(row["case_id"], data["mode"], data["consistency"], flush=True)
        write(
            RUNS / "VLM" / (str(i) + ".json"),
            dict(
                case=row["case_id"],
                git=revision(),
                model_status=v["inspection_result"]["status"],
                vlm=data,
            ),
        )


if __name__ == "__main__":
    run()
