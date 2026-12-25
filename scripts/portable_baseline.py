"""Project the original image-level predictions onto portable scoring fields, without input paths."""

from algorithms.common import ROOT, RUNS, rows, write


def compact():
    for key, score in [("D02", "patchcore_image_score"), ("D03", "ng_probability")]:
        baseline = rows(ROOT / "experiments" / key.lower() / "predictions.jsonl")
        compact_rows = [
            {name: r[name] for name in ["case_id", "ground_truth", "prediction", score]}
            for r in baseline
        ]
        current = rows(RUNS / key / "predictions.jsonl")
        if len(compact_rows) != len(current) or {
            (r["case_id"], r["ground_truth"]) for r in compact_rows
        } != {(r["case_id"], r["label"]) for r in current}:
            raise ValueError("Baseline test data differs from current experiment")
        write(RUNS / "BASELINE" / (key + ".jsonl"), compact_rows)


if __name__ == "__main__":
    compact()
