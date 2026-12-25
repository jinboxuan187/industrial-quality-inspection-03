from .features import *
from algorithms.audio.metrics import metrics
from algorithms.audio.service import calibration
from algorithms.fusion.rules import fuse
from algorithms.fusion.schema import Association, Evidence
from scipy.special import expit
from collections import Counter


def evaluate():
    samples = [q for q in rows(MANIFEST) if q["split"] == "test"]
    info = read(OUT / "fit.json")
    assert sha(MANIFEST) == info["manifest_sha256"] and sha(MODEL) == info["sha256"]
    v, a, sv, sa = extract(samples)
    values = margins(v, a, weights())
    av = calibration()["params"]
    cut = av["threshold"]
    p = expit(sa * av["coef"] + av["bias"])
    c = CFG["feature_threshold"]
    pred = []
    target = [r["target"] for r in samples]
    comparisons = {k: metrics(target, x, c) for k, x in values.items()}
    comparisons.update(
        native_visual=metrics(target, sv, 0.5),
        native_audio=metrics(target, sa, cut),
        logical_or=metrics(target, np.logical_or(sv >= 0.5, sa >= cut).astype(float), 0.5),
    )
    for i, r in enumerate(samples):
        ident = {k: r[k] for k in ["inspection_id", "product_id", "batch_id"]}
        ident["timestamp"] = "2026-12-24T00:00:00Z"
        vi = Evidence(
            **ident,
            result_id="VIS-" + r["image_sha256"][:16],
            model_version=read(ROOT / "configs/wo03/D03.json")["model_version"],
            sha256=r["image_sha256"],
            status="NG" if sv[i] >= 0.5 else "OK",
            confidence=max(sv[i], 1 - sv[i]),
        )
        au = Evidence(
            **ident,
            result_id="AUD-" + r["audio_sha256"][:16],
            model_version=calibration()["model_version"],
            sha256=r["audio_sha256"],
            status="NG" if sa[i] >= cut else "OK",
            confidence=p[i] if sa[i] >= cut else 1 - p[i],
            abnormal_score=sa[i],
            threshold=cut,
        )
        # Explicitly synthetic neutral measurement fixture for isolating the two branches.
        dim = Evidence(
            **ident,
            result_id="DIM-NEUTRAL",
            model_version="synthetic-neutral",
            sha256=sha(ROOT / "configs/wo03/fusion.json"),
            status="OK",
        )
        pair = Association(**ident, pairing_type="synthetic", visual=vi, audio=au, measurement=dim)
        result = fuse(pair)
        pred.append(
            dict(
                inspection_id=r["inspection_id"],
                pairing_type="synthetic",
                target=r["target"],
                scenario=r["scenario"],
                native_visual=float(sv[i]),
                native_audio=float(sa[i]),
                **{k: float(x[i]) for k, x in values.items()},
                decision=result.quality_status,
                rules=result.rules,
                conflict=result.conflict_detected,
                requires_review=result.review_required,
            )
        )
    write(OUT / "predictions.jsonl", pred)
    write(
        OUT / "badcases.jsonl",
        [r for r in pred if r["target"] != int(r["joint"] >= c) or r["conflict"]],
    )
    accepted = [r for r in pred if not r["requires_review"]]
    stats = {
        "count": len(pred),
        "association_rate": sum(
            bool(r["image_sha256"] and r["audio_sha256"] and r["inspection_id"]) for r in samples
        )
        / len(samples),
        "same_pairs": comparisons,
        "decisions": dict(Counter(r["decision"] for r in pred)),
        "conflicts": sum(r["conflict"] for r in pred),
        "review_flags": sum(r["requires_review"] for r in pred),
        "auto_fraction": len(accepted) / len(pred),
        "auto_accuracy": (
            sum(r["target"] == int(r["decision"] == "NG") for r in accepted) / len(accepted)
            if accepted
            else None
        ),
    }
    record(
        "FUSION",
        "03-3",
        CFG,
        dict(train=80, test=128, real=0, scenarios="2×2", pairing_type="synthetic"),
        [MODEL, MANIFEST],
        stats,
        dict(
            pairing_type="synthetic",
            real_effect=None,
            scope="按两种单项标签的逻辑或构造联调目标。仅规则测试用模拟合格尺寸和统一时间。三态规则审核率单列。不得报告成真实产品准确率。",
        ),
    )
    print(stats["decisions"], {k: round(v["F1"], 4) for k, v in comparisons.items()}, flush=True)


if __name__ == "__main__":
    evaluate()
