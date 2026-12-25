"""Train-only PCA and a logistic head over true intermediate visual and acoustic features."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.special import expit
from algorithms.common import ROOT, WEIGHTS, RUNS, sha, read, write, record, rows, data_root
from .pairing import MANIFEST
from .schema import CFG

MODEL = WEIGHTS / "feature-fusion.npz"
OUT = RUNS / "FUSION"


def transform(x, name, params):
    z = (x - params[name + "_mean"]) @ params[name + "_components"].T
    return z / params[name + "_scale"]


def project(x, name, params):
    from sklearn.decomposition import PCA

    model = PCA(n_components=CFG["projection_size"], svd_solver="full").fit(x)
    params[name + "_mean"] = model.mean_
    params[name + "_components"] = model.components_
    # Scale branches equally, not each component separately, to preserve dominant factors.
    params[name + "_scale"] = np.array(
        [max(float(np.sqrt(np.sum(model.explained_variance_))), 1e-7)]
    )
    return transform(x, name, params)


def fit(v, a, y):
    from sklearn.linear_model import LogisticRegression

    params = {}
    h = project(v, "vision", params)
    g = project(a, "audio", params)
    for key, x in [("vision", h), ("audio", g), ("joint", np.column_stack([h, g]))]:
        model = LogisticRegression(
            C=CFG["regularization"], class_weight="balanced", max_iter=1500
        ).fit(x, y)
        params[key + "_coef"] = model.coef_[0]
        params[key + "_bias"] = model.intercept_
    return params


def margins(v, a, params):
    h = transform(v, "vision", params)
    g = transform(a, "audio", params)
    return {
        key: expit(x @ params[key + "_coef"] + params[key + "_bias"])
        for key, x in [("vision", h), ("audio", g), ("joint", np.column_stack([h, g]))]
    }


@lru_cache(1)
def weights():
    with np.load(MODEL, allow_pickle=False) as z:
        return dict(z)


def infer(v, a):
    from algorithms.resources import require

    require("fusion")
    scores = margins(v[None], a[None], weights())
    prob = float(scores["joint"][0])
    cut = CFG["feature_threshold"]
    return dict(
        model_version=CFG["feature_model"],
        training_pairs="synthetic",
        ng_score=prob,
        threshold=cut,
        status="NG" if prob >= cut else "OK",
        usage="仅模拟联调。可增加复核，不能推翻不合格或审核要求。",
    )


def extract(samples):
    from algorithms.vision import casting
    from algorithms.audio.service import inspect_audio
    import torch

    seen = []
    acoustics = []
    visual = []
    sv = []
    sa = []
    for i in range(0, len(samples), 8):
        subset = samples[i : i + 8]
        imgs = []
        for r in subset:
            p = data_root("D03") / r["image"]
            a = ROOT / r["audio"]
            if sha(p) != r["image_sha256"] or sha(a) != r["audio_sha256"]:
                raise ValueError("原始输入已变化")
            imgs.append(casting.gray(p))
            result, _, emb = inspect_audio(a, "D04", False)
            acoustics.append(emb)
            sa.append(result["prediction"]["anomaly_score"])
        score, rep = casting.infer_batch(torch.from_numpy(np.stack(imgs)[:, None]), True)
        sv.extend(score.tolist())
        visual.extend(rep)
        seen.extend(q["inspection_id"] for q in subset)
    assert seen == [r["inspection_id"] for r in samples]
    return np.vstack(visual), np.vstack(acoustics), np.array(sv), np.array(sa)


def train():
    records = rows(MANIFEST)
    train = [q for q in records if q["split"] == "train"]
    test = [q for q in records if q["split"] == "test"]
    assert set(q["pairing_type"] for q in records) == {"synthetic"}
    for k in ["image_sha256", "audio_sha256", "audio_source", "product_id"]:
        assert not {r[k] for r in train} & {r[k] for r in test}
    v, a, _, _ = extract(train)
    params = fit(v, a, np.array([r["target"] for r in train]))
    np.savez_compressed(MODEL, **params)
    write(
        OUT / "fit.json",
        dict(
            pairing_type="synthetic",
            manifest_sha256=sha(MANIFEST),
            version=CFG["feature_model"],
            train_n=len(train),
            vision_features=v.shape[1],
            audio_features=a.shape[1],
            projected_per_branch=CFG["projection_size"],
            sha256=sha(MODEL),
            labels="OR of simulated appearance and acoustic scenarios only. No metrology in learned head.",
        ),
    )
    print("fit", v.shape, a.shape, flush=True)


if __name__ == "__main__":
    train()
