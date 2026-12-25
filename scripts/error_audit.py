"""Reconcile net and gross changes on the same sources. Only Python's standard library is needed."""

from __future__ import annotations
import argparse
from collections import Counter
from algorithms.common import RUNS, rows, read, write, sha

TARGET = RUNS / "tests/error-audit.json"


def compare(items):
    counts = Counter()
    fixed, introduced = [], []
    for key, label, previous, current in items:
        if not all(x in (0, 1) for x in (label, previous, current)):
            raise ValueError("标签无效")
        counts["actual_ng" if label else "actual_ok"] += 1
        if previous != label:
            counts["old_fn" if label else "old_fp"] += 1
        if current != label:
            counts["new_fn" if label else "new_fp"] += 1
        if previous != current:
            (fixed if current == label else introduced).append(key)
    if not items or len(set(r[0] for r in items)) != len(items):
        raise ValueError("缺少唯一的配对编号")
    fields = "actual_ng actual_ok old_fn old_fp new_fn new_fp".split()
    return dict(
        n=len(items),
        **{k: counts[k] for k in fields},
        fixed=len(fixed),
        introduced=len(introduced),
        fixed_ids=sorted(fixed),
        introduced_ids=sorted(introduced),
    )


def run():
    hashes = {}

    def load(file):
        hashes[file] = sha(RUNS / file)
        return rows(RUNS / file)

    changes = {}
    for ds in ["D02", "D03"]:
        former = load("BASELINE/" + ds + ".jsonl")
        current = load(ds + "/predictions.jsonl")
        base = {r["case_id"]: r for r in former}
        if len(base) != len(former) or {(r["case_id"], r["label"]) for r in current} != {
            (r["case_id"], r["ground_truth"]) for r in former
        }:
            raise ValueError("测试样本或标签不一致")
        changes[ds] = compare(
            [
                (r["case_id"], r["label"], base[r["case_id"]]["prediction"], r["prediction"])
                for r in current
            ]
        )
    audio = load("D04c/predictions.jsonl")
    changes["D04+6dB"] = compare(
        [
            (r["case_id"], r["label"], int(r["baseline"] >= 0.5), r["prediction"])
            for r in audio
            if r["snr_db"] == 6
        ]
    )
    grouped = {}
    for r in audio:
        src = r["source"]
        if src not in grouped:
            grouped[src] = {}
        if r["snr_db"] in grouped[src]:
            raise ValueError("重复噪声条件")
        grouped[src][r["snr_db"]] = r
    by_label = {"OK": Counter(), "NG": Counter()}
    for v in grouped.values():
        if set(v) != {6, 0, -6} or len({r["label"] for r in v.values()}) != 1:
            raise ValueError("原声或标签不一致")
        y = v[6]["label"]
        pattern = "".join(str(v[s]["prediction"]) for s in [6, 0, -6])
        by_label["NG" if y else "OK"][pattern] += 1
    screw = {}
    for r in rows(RUNS / "D02/predictions.jsonl"):
        cat = r["input"].split("/")[1]
        group = screw.setdefault(cat, {"n": 0, "errors": 0, "peaks_in_mask": 0})
        group["n"] += 1
        group["errors"] += int(r["prediction"] != r["label"])
        group["peaks_in_mask"] += int(bool(r.get("peak_inside_mask")))
    return dict(
        scope="仅比较同一批已记录样本。噪声三个位置依次为 +6、0、−6 dB，1 代表预测异常。",
        sha256=hashes,
        paired=changes,
        noise_patterns={k: dict(sorted(v.items())) for k, v in by_label.items()},
        screw=screw,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    data = run()
    if a.write:
        write(TARGET, data)
    elif read(TARGET) != data:
        raise ValueError("比对结论与存档不符")
    for name, c in data["paired"].items():
        print(name, {k: v for k, v in c.items() if not isinstance(v, list)})
    print("SNR", data["noise_patterns"])
    print("screw", data["screw"])
