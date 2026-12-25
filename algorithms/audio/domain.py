"""D05 stays completely external. No threshold tuning on any section or domain."""

from .evaluate import predict_rows, compare, mistakes
from .features import *
from algorithms.common import write, record


def evaluate():
    data = rows(ROOT / "experiments/d05/predictions.jsonl")
    assert len(data) == len({r["source_sha256"] for r in data}) == 120
    assert not {r["source_sha256"] for r in data} & {
        r["source_sha256"] for g in inventory() for r in g
    }
    items = predict_rows(data)
    result = {}
    section = {}
    for domain in ("source", "target"):
        sample = [r for r in items if r["domain"] == domain]
        result[domain] = compare(sample)
        section[domain] = {
            k: compare([r for r in sample if r["section"] == k])["anomaly_score"]
            for k in sorted({r["section"] for r in sample})
        }
        print(domain, result[domain]["anomaly_score"], flush=True)
    out = RUNS / "D05"
    write(out / "predictions.jsonl", items)
    write(out / "badcases.jsonl", mistakes(items))
    record(
        "D05",
        "03-2",
        dict(**CFG, evaluation_dataset="MIMII DUE pump / 10.5281/zenodo.4740355"),
        dict(train="D04 only", source_test=60, target_test=60),
        [WEIGHT],
        compare(items)["anomaly_score"],
        dict(
            domains=result,
            by_section=section,
            scope="跨设备工况外测，未参与训练、校准或阈值选择。不能据此放行新设备。",
        ),
    )


if __name__ == "__main__":
    evaluate()
