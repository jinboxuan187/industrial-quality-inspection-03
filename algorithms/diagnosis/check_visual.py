"""Check the auxiliary visual model on real local samples, with no embedded media."""

from pathlib import Path
from algorithms.common import read, rows, write, ROOT, RUNS, sha, data_root, revision, utc
from algorithms.diagnosis.vlm import observe
from algorithms.vision.service import inspect_image
from algorithms.vision import anomaly, casting, pcb
import torch, gc


def evaluate():
    for dataset in ["D01", "D02"]:
        rows_in = rows(RUNS / dataset / "predictions.jsonl")
        rec = (
            rows_in[0]
            if dataset == "D01"
            else next(x for x in rows_in if x["label"] == 1 and x["prediction"] == 1)
        )
        folder = data_root(dataset)
        folder = folder / "screw" if dataset == "D02" else folder
        path = folder / rec["input"]
        template = folder / rec["template"] if rec.get("template") else None
        record, images, _ = inspect_image(dataset, path, template)
        pcb.detect_model.cache_clear()
        anomaly.network.cache_clear()
        anomaly.memory.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
        observation = observe(path, record, images["overlay"], product_model="BENCH-" + dataset)
        result = dict(
            work_order="03-4",
            case=rec["case_id"],
            dataset=dataset,
            git=revision(),
            run=utc(),
            model_status=record["inspection_result"]["status"],
            vlm=observation,
            role="辅助观察，不能替代检测或作为实物合格依据。",
        )
        write(RUNS / "VLM" / (dataset + ".json"), result)
        print(
            dataset,
            observation["mode"],
            observation["consistency"],
            observation["observation"],
            flush=True,
        )


if __name__ == "__main__":
    evaluate()
