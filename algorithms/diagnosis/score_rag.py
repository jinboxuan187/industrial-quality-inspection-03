"""Extractive retrieval evaluation. Custom automatic proxies; no claim of human adjudication."""

from .rag import *
from algorithms.common import record, write, RUNS, sha
from .embed import INDEX, ENC


def evaluate():
    source = ROOT / "tests/wo03/golden/retrieval.json"
    queries = read(source)
    results = []
    stats = {}
    for method in ["keyword", "dense", "hybrid"]:
        batch = []
        for q, gold, terms in queries:
            a = answer(q, mode=method)
            hits = a["citations"]
            got = [h["id"] for h in hits]
            top = hits[0] if hits else None
            batch.append(
                dict(
                    query=q,
                    gold=gold,
                    method=method,
                    got=got,
                    answer=a["answer"],
                    context_recall=len(set(gold) & set(got)) / len(gold),
                    faithful=int(bool(top and grounded(top) and top["body"] == a["answer"])),
                    relevant=int(
                        bool(
                            top
                            and top["id"] in gold
                            and any(t in a["answer"] + a["suggestion"] for t in terms)
                        )
                    ),
                    traceable=int(bool(top and all(grounded(h) for h in hits))),
                )
            )
        stats[method] = {
            k: float(np.mean([r[k] for r in batch]))
            for k in ("context_recall", "faithful", "relevant", "traceable")
        }
        results.extend(batch)
        print(method, stats[method], [r["query"] for r in batch if not r["relevant"]])
    write(RUNS / "RAG/queries.jsonl", results)
    record(
        "RAG",
        "03-4",
        CFG,
        dict(index=29, queries=len(queries), gold_sha256=sha(source)),
        [INDEX, ENC / "model.safetensors"],
        stats["hybrid"],
        dict(
            comparison=stats,
            scope="项目内 26 个检索回归题，自定义自动评测。忠实度核对首条摘录及原文，召回按每题 top4 来源，相关性要求首条来源命中且含预设词。未作外部盲审或人工签核。",
        ),
    )


if __name__ == "__main__":
    evaluate()
