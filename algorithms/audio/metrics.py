"""Metric definitions mirror WO02 average precision and positive-class recall."""

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    precision_recall_curve,
)
from .features import CFG


def metrics(labels, values, threshold):
    y = np.asarray(labels, dtype=int)
    s = np.asarray(values, dtype=float)
    p = (s >= threshold).astype(int)
    if len(y) != len(s) or not np.isfinite(s).all() or set(y) != {0, 1}:
        raise ValueError("评测需要有效二分类分数")
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel().tolist()
    return dict(
        n=len(y),
        positive=int(y.sum()),
        threshold=float(threshold),
        AUROC=float(roc_auc_score(y, s)),
        AUPRC=float(average_precision_score(y, s)),
        F1=float(f1_score(y, p, zero_division=0)),
        Recall=float(recall_score(y, p, zero_division=0)),
        Precision=float(precision_score(y, p, zero_division=0)),
        FPR=fp / (fp + tn),
        FNR=fn / (fn + tp),
        confusion_matrix_tn_fp_fn_tp=[tn, fp, fn, tp],
    )


def choose(y, s):
    s = np.asarray(s)
    y = np.asarray(y)
    v = np.unique(s)
    thresholds = np.r_[v[0] - 1e-6, (v[:-1] + v[1:]) * 0.5, v[-1] + 1e-6]
    pred = s[:, None] >= thresholds
    loss = ((~pred) & (y[:, None] == 1)).sum(0) * CFG["false_negative_cost"] + (
        pred & (y[:, None] == 0)
    ).sum(0)
    opt = np.flatnonzero(loss == loss.min())
    i = opt[len(opt) // 2]
    return float(thresholds[i]), int(loss[i])


def curves(y, s):
    f, t, _ = roc_curve(y, s)
    p, r, _ = precision_recall_curve(y, s)
    return dict(
        roc=list(map(list, zip(f.tolist(), t.tolist()))),
        pr=list(map(list, zip(r.tolist(), p.tolist()))),
    )
