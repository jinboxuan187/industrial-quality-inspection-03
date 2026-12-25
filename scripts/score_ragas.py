"""Local-only, LLM-free Ragas verification of frozen retrieval rankings."""

from __future__ import annotations
import argparse
import asyncio
import os
from importlib.metadata import version
from statistics import fmean

os.environ["RAGAS_DO_NOT_TRACK"] = "true"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
from algorithms.common import RUNS, ROOT, read, rows, sha, write, revision, utc

OUT = RUNS / "RAG/ids-ragas.json"
INPUT = RUNS / "RAG/queries.jsonl"
REF = ROOT / "tests/wo03/golden/retrieval.json"


async def evaluate():
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import IDBasedContextRecall, IDBasedContextPrecision

    recall = IDBasedContextRecall()
    precision = IDBasedContextPrecision()
    reference = read(REF)
    results = rows(INPUT)
    if len(results) != 3 * len(reference) or len(reference) != 26:
        raise ValueError("unexpected RAG sample counts")
    stats = {}
    for method in ["keyword", "dense", "hybrid"]:
        sample = [r for r in results if r["method"] == method]
        if [(r["query"], r["gold"]) for r in sample] != [(q, gold) for q, gold, _ in reference]:
            raise ValueError("reference mismatch")
        scores = []
        for i, r in enumerate(sample):
            gold = r["gold"]
            got = r["got"]
            if not got or len(got) > 4 or len(set(got)) != len(got) or not gold:
                raise ValueError("unexpected ranking")
            item = SingleTurnSample(reference_context_ids=gold, retrieved_context_ids=got)
            hits = len(set(gold) & set(got))
            rec = float(await recall.single_turn_ascore(item))
            pre = float(await precision.single_turn_ascore(item))
            if abs(rec - hits / len(set(gold))) > 1e-8 or abs(pre - hits / len(got)) > 1e-8:
                raise ValueError("metric discrepancy")
            scores.append(
                dict(index=i + 1, recall=rec, precision=pre, hit_at_1=int(got[0] in gold))
            )
        stats[method] = dict(
            n=len(scores),
            mean={k: fmean(r[k] for r in scores) for k in ["recall", "precision", "hit_at_1"]},
            by_question=scores,
        )
    return dict(
        subtask="03-4",
        work_order="03",
        experiment_id="RAGAS-ID-v1",
        ragas=version("ragas"),
        input_sha256=sha(INPUT),
        reference_sha256=sha(REF),
        methods=stats,
        scope="Ragas IDBasedContextRecall / IDBasedContextPrecision on project top-4 source IDs, with separately computed hit@1. No LLM judge, no human review.",
        human_review="pending",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = asyncio.run(evaluate())
    if args.write:
        write(OUT, dict(data, git=revision(), utc=utc()))
    else:
        stored = read(OUT)
        if {k: stored[k] for k in data} != data:
            raise ValueError("Ragas summary changed")
    for name, group in data["methods"].items():
        print(name, group["n"], group["mean"])
