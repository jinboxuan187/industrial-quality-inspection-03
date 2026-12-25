"""Sensitivity analysis: quarantine the 410 training-side candidates without changing the holdout."""

from __future__ import annotations
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from algorithms.common import ROOT, RUNS, WEIGHTS, read, rows, write, data_root, record, sha
from algorithms.vision import casting, train_casting, score_casting

OUT = RUNS / "D03q"
MODEL = WEIGHTS / "sensitivity"


def split_without_candidates():
    split = casting.partition()
    pairs = read(ROOT / "datasets/D03/near_pairs.json")
    quarantine = {r["train"] for r in pairs}
    held = {r["input"] for r in split["test"]}
    if len(quarantine) != 410 or not all(r["test"] in held and r["distance"] <= 2 for r in pairs):
        raise ValueError("相似候选清单数量或来源不一致")
    audit = {}
    for key in ["train", "validation"]:
        audit[key] = [r for r in split[key] if r["input"] in quarantine]
        split[key] = [r for r in split[key] if r["input"] not in quarantine]
        split["excluded"].extend(audit[key])
    if (len(audit["train"]), len(audit["validation"]), len(held)) != (358, 52, 715):
        raise ValueError("隔离影响了原始测试集或数量不一致")
    return split


def input_hashes():
    root = data_root("D03")
    ref = rows(RUNS / "D03/partitions.jsonl")

    def check(q):
        img = root / q["input"]
        digest = sha(img)
        if hashlib.sha256(casting.gray(img).tobytes()).hexdigest() != q["sha256"]:
            raise ValueError("灰度像素摘要与划分不一致")
        return digest

    with ThreadPoolExecutor(5) as pool:
        hashes = list(pool.map(check, ref))
    write(
        RUNS / "D03/file-hashes.json",
        dict(
            count=len(ref),
            unique=len(set(hashes)),
            file_sha256=sorted(set(hashes)),
            source=sha(RUNS / "D03/partitions.jsonl"),
        ),
    )
    print("verified file and pixel digests", len(ref), len(set(hashes)), flush=True)


def train():
    MODEL.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    with (
        patch.object(train_casting, "partition", split_without_candidates),
        patch.object(train_casting, "WEIGHTS", MODEL),
        patch.object(train_casting, "RUNS", OUT.parent / "D03q" / "training"),
    ):
        train_casting.train()


def test():
    split = split_without_candidates()
    original = rows(RUNS / "D03/predictions.jsonl")
    if [x["input"] for x in original] != [r["input"] for r in split["test"]]:
        raise ValueError("留出集不一致")
    rows_test = split["test"]
    X, Y = casting.load_data(rows_test)
    threshold = casting.CFG["threshold"]
    casting.ensemble.cache_clear()
    with patch.object(casting, "WEIGHTS", MODEL):
        scores = np.concatenate([casting.infer_batch(b)[0] for b in X.split(16)])
    casting.ensemble.cache_clear()
    detail = [
        dict(
            case_id=Path(q["input"]).stem,
            label=q["label"],
            ng_probability=float(p),
            prediction=int(p >= threshold),
        )
        for q, p in zip(rows_test, scores)
    ]
    write(OUT / "predictions.jsonl", detail)
    stat = score_casting.metrics(Y.numpy(), scores, threshold)
    pairs = read(ROOT / "datasets/D03/near_pairs.json")
    labels = {q["input"]: q["label"] for grp in split.values() for q in grp}
    fit = read(OUT / "training/D03/fit.json")
    model_paths = [MODEL / (n + "-casting.pt") for n in casting.CFG["architectures"]]
    if any(
        fit["models"][n]["weight"] != sha(p)
        for n, p in zip(casting.CFG["architectures"], model_paths)
    ):
        raise ValueError("补充实验权重不符")
    record(
        "D03q",
        "03-1",
        dict(
            **casting.CFG,
            protocol="Fixed WO03 configuration, threshold 0.5. Quarantine all WO02 pHash candidates on training side only.",
        ),
        fit["splits"],
        model_paths,
        stat,
        dict(
            original_test=sha(RUNS / "D03/predictions.jsonl"),
            candidate_manifest=sha(ROOT / "datasets/D03/near_pairs.json"),
            potential_pairs=len(pairs),
            unique_affected_test=len({r["test"] for r in pairs}),
            label_conflicts=sum(labels[p["train"]] != labels[p["test"]] for p in pairs),
            scope="观察主实验后进行的敏感性补验，隔离 358 个训练与 52 个验证候选。保持同样的 715 张测试图和 0.5 阈值，不替换主实验、模型及融合结果。仍需人工核对样本来源。",
        ),
    )
    print("sensitivity", stat, flush=True)


if __name__ == "__main__":
    input_hashes()
    train()
    test()
