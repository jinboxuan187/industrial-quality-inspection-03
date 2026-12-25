"""Local BGE embedding and versioned vector matrix. Never downloads at request time."""

from __future__ import annotations
import sys, os
from functools import lru_cache
import numpy as np
from algorithms.common import WEIGHTS, ROOT, CONFIG, read, sha, write, RUNS, TMP, rows
from .parse import CHUNKS, KB

CFG = read(CONFIG / "diagnosis.json")
ENC = WEIGHTS / CFG["model"]
INDEX = WEIGHTS / CFG["index"]
OUT = RUNS / "RAG"


@lru_cache(1)
def encoder():
    if not (ENC / "model.safetensors").is_file():
        raise FileNotFoundError("需本地 BGE 模型")
    if (TMP / "encoder/transformers").exists():
        sys.path.insert(0, str(TMP / "encoder"))
    from transformers import AutoModel, AutoTokenizer

    return (
        AutoTokenizer.from_pretrained(ENC, local_files_only=True),
        AutoModel.from_pretrained(ENC, local_files_only=True, use_safetensors=True).eval(),
    )


def embed(texts, query=False):
    import torch

    tokenizer, model = encoder()
    prefix = "为这个句子生成表示以用于检索相关文章：" if query else ""
    with torch.inference_mode():
        data = tokenizer(
            [prefix + t for t in texts],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        vectors = model(**data).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(vectors, dim=1).numpy()


def content(chunk):
    return " ".join([chunk["title"], *chunk["tags"], chunk["body"], chunk["suggestion"]])


def documents():
    meta = read(KB / "metadata.json")
    if sha(CHUNKS) != meta["chunks_sha256"] or meta["version"] != CFG["kb_version"]:
        raise ValueError("知识库版本或摘要失配")
    for k, v in meta["sources"].items():
        if sha(KB / "documents" / k) != v:
            raise ValueError("知识源已变更，需要重建索引")
    return rows(CHUNKS)


def build():
    chunks = documents()
    vectors = embed([content(d) for d in chunks])
    np.savez_compressed(INDEX, vectors=vectors, ids=np.array([r["id"] for r in chunks]))
    write(
        OUT / "index.json",
        dict(
            encoder=CFG["model"],
            model_sha256=sha(ENC / "model.safetensors"),
            tokenizer_sha256=sha(ENC / "tokenizer.json"),
            version=CFG["kb_version"],
            chunks_sha256=sha(CHUNKS),
            index_sha256=sha(INDEX),
            shape=list(vectors.shape),
            pooling="L2-normalized CLS",
            search="exact cosine + BM25 + weighted reciprocal rank fusion",
        ),
    )
    print(vectors.shape)


def validate(chunks):
    ref = read(OUT / "index.json")
    if any(
        sha(p) != ref[k]
        for p, k in [
            (CHUNKS, "chunks_sha256"),
            (INDEX, "index_sha256"),
            (ENC / "model.safetensors", "model_sha256"),
            (ENC / "tokenizer.json", "tokenizer_sha256"),
        ]
    ):
        raise ValueError("向量索引与模型或知识文件不匹配")
    with np.load(INDEX, allow_pickle=False) as d:
        if d["ids"].tolist() != [r["id"] for r in chunks]:
            raise ValueError("索引顺序错误")
        return d["vectors"]


if __name__ == "__main__":
    build()
