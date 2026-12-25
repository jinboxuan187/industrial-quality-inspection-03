"""BM25 over Chinese bigrams and terms plus normalized BGE vectors, fused by RRF."""

from __future__ import annotations
import math, re, numpy as np
from collections import Counter
from functools import lru_cache
from .embed import CFG, documents, content, validate, embed
from .parse import CHUNKS, KB
from algorithms.common import sha, ROOT, read


def tokens(text):
    result = []
    for word in re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*|[\u4e00-\u9fff]+", text.lower()):
        if word[0].isascii():
            result.append(word)
        else:
            result.extend(word[i : i + 2] for i in range(len(word) - 1))
    return result


@lru_cache(1)
def corpus():
    docs = documents()
    counts = [Counter(tokens(content(d))) for d in docs]
    lengths = np.array([sum(row.values()) for row in counts])
    df = Counter(w for c in counts for w in c)
    return docs, counts, lengths, df


def sparse(query):
    docs, counts, dl, df = corpus()
    avg = dl.mean()
    k = CFG["bm25_k1"]
    b = CFG["bm25_b"]
    scores = np.zeros(len(docs))
    for word in set(tokens(query)):
        tf = np.array([c.get(word, 0) for c in counts])
        idf = math.log(1 + (len(docs) - df[word] + 0.5) / (df[word] + 0.5))
        scores += idf * tf * (k + 1) / (tf + k * (1 - b + b * dl / avg))
    return scores


@lru_cache(1)
def vectors():
    from algorithms.resources import require

    require("bge")
    return validate(corpus()[0])


@lru_cache(256)
def dense(query):
    return vectors() @ embed([query], True)[0]


def rank(score):
    order = np.argsort(-score, kind="stable")
    ranks = np.empty(len(order), int)
    ranks[order] = np.arange(1, len(score) + 1)
    return ranks


def grounded(item):
    expected = next((d for d in corpus()[0] if d["id"] == item.get("id")), None)
    if not expected or any(
        item.get(k) != expected[k]
        for k in (
            "locator",
            "title",
            "body",
            "document",
            "location",
            "suggestion",
            "source_sha256",
            "version",
            "scope",
        )
    ):
        return False
    p = ROOT / expected["locator"]
    if not p.is_file():
        return False
    if item["id"].startswith("WO01-"):
        source = read(p)["sources"].get(item["document"], {})
        return (
            source.get("sha256") == item["source_sha256"]
            and source.get("rows", {}).get(item["location"]) == item["body"]
        )
    return sha(p) == item["source_sha256"]


def search(query, k=None, mode="hybrid"):
    q = query.strip()
    k = min(k or CFG["top_k"], 8)
    docs = corpus()[0]
    s = sparse(q)
    if (
        not q
        or len(q) > 240
        or s.max() < CFG["lexical_min"]
        or re.search(
            r"(?:iso|gb(?:\s*/\s*t)?|astm|din|asme|api|iec|jb/t|en)\s*[-a-z]*\s*\d|客户.{0,8}(标准|公差|图纸)|正式.{0,5}(公差|标准|图纸)|国标|国家标准|行业标准|企业标准|国际标准",
            q,
            re.I,
        )
    ):
        return []
    d = dense(q) if mode != "keyword" else None
    r = CFG["rrf_k"]
    value = (
        s
        if mode == "keyword"
        else (
            d
            if mode == "dense"
            else CFG["sparse_weight"] / (r + rank(s)) + CFG["dense_weight"] / (r + rank(d))
        )
    )
    result = []
    for i in np.argsort(-value, kind="stable"):
        row = docs[i]
        if s[i] <= 0 and mode != "dense":
            continue
        if not grounded(row):
            continue
        result.append(
            dict(
                row,
                cosine=None if d is None else round(float(d[i]), 6),
                bm25=round(float(s[i]), 5),
                rank_score=round(float(value[i]), 8),
                method=mode,
            )
        )
        if len(result) == k:
            break
    return result


def answer(query, mode="hybrid"):
    hits = search(query, mode=mode)
    if not hits:
        return dict(
            status="insufficient",
            answer="资料不足。请提供适用于本产品的已批准规范或采集证据。",
            citations=[],
        )
    h = hits[0]
    return dict(status="reference", answer=h["body"], suggestion=h["suggestion"], citations=hits)
