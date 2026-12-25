"""Train on 80 source recordings and their paired stress conditions. Never load test signals."""

from __future__ import annotations
import random, numpy as np, torch
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from .models import PumpCNN, NormalAE, score, ae_input
from .features import CFG, load, check_source, inventory, featurize, OUT, WEIGHT
from .metrics import metrics, choose
from algorithms.common import write, sha, utc, revision


def extract(records):
    features = [featurize(load(check_source(r))[0]) for r in records]
    return (
        np.stack([a[0] for a in features]),
        np.stack([a[1] for a in features]),
        np.array([r["label"] for r in records]),
    )


def augment(batch):
    batch = batch.clone()
    if torch.rand(()).item() < 0.65:
        lo = random.randrange(batch.shape[1] - 6)
        batch[:, lo : lo + 6] = 0
    if torch.rand(()).item() < 0.65:
        lo = random.randrange(batch.shape[2] - 12)
        batch[:, :, lo : lo + 12] = 0
    return batch


def fit(M, V, Y, seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = torch.from_numpy(np.concatenate(M))
    v = torch.from_numpy(np.concatenate(V))
    y = torch.tensor(np.repeat(Y, M.shape[1])).float()
    mu = m.mean((0, 2), keepdim=True)
    sd = m.std((0, 2), keepdim=True).clamp_min(1.0)
    vmu = v.mean(0)
    vsd = v.std(0).clamp_min(0.001)
    z = (v - vmu) / vsd
    m = (m - mu) / sd
    svm = SVC(C=CFG["svm_C"], kernel="rbf", gamma="scale")
    svm.fit(z.numpy(), y.numpy())
    svc_scale = max(float(np.median(abs(svm.decision_function(z.numpy())))), 0.01)
    net = PumpCNN().to(device)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=CFG["learning_rate"], weight_decay=CFG["regularization"]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CFG["epochs"])
    hist = []
    train = m.to(device)
    lab = y.to(device)
    for epoch in range(CFG["epochs"]):
        net.train()
        loss_sum = 0
        for idx in torch.randperm(len(m)).split(CFG["batch"]):
            optimizer.zero_grad()
            logit, _ = net(augment(train[idx]))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, lab[idx])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(idx)
        hist.append(loss_sum / len(m))
        sched.step()
    net.cpu().eval()
    with torch.no_grad():
        scale = max(float(net(m)[0].abs().median()), 0.01)
    a = ae_input(m[y == 0])
    amu = a.mean(0)
    asd = a.std(0).clamp_min(0.01)
    a = (a - amu) / asd
    ae = NormalAE()
    opt = torch.optim.AdamW(ae.parameters(), lr=0.003)
    ae_hist = []
    for epoch in range(CFG["ae_epochs"]):
        opt.zero_grad()
        loss = (ae(a) - a).square().mean()
        loss.backward()
        opt.step()
        ae_hist.append(float(loss.item()))
    state = dict(
        m_mean=mu,
        m_sd=sd,
        v_mean=vmu,
        v_sd=vsd,
        a_mean=amu,
        a_sd=asd,
        cnn=net.state_dict(),
        ae=ae.state_dict(),
        cnn_scale=scale,
        svc_scale=svc_scale,
        support=torch.from_numpy(svm.support_vectors_.astype("f")),
        dual=torch.from_numpy(svm.dual_coef_[0].astype("f")),
        gamma=float(svm._gamma),
        intercept=float(svm.intercept_[0]),
    )
    return state, dict(
        cnn_loss=hist, normal_ae_mse=ae_hist, fit_segments=len(y), ae_normal_segments=len(a)
    )


def train():
    start = utc()
    base, aug, _, _ = inventory()
    allrows = base + aug
    n = len(base)
    M, V, Y = extract(allrows)
    oof = np.full((len(Y), 3), np.nan)
    history = []
    strata = [r["machine_id"] + str(r["label"]) for r in base]
    fold_id = np.full(len(Y), -1, int)
    torch.set_num_threads(3)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    for fold, (tr, va) in enumerate(
        StratifiedKFold(CFG["folds"], shuffle=True, random_state=CFG["seed"]).split(
            np.arange(n), strata
        )
    ):
        tr = np.r_[tr, tr + n]
        va = np.r_[va, va + n]
        assert not {allrows[i]["source_path"] for i in tr} & {allrows[i]["source_path"] for i in va}
        state, h = fit(M[tr], V[tr], Y[tr], CFG["seed"] + fold)
        fold_id[va] = fold
        raw, _ = score(state, np.concatenate(M[va]), np.concatenate(V[va]))
        oof[va] = raw.reshape(len(va), -1, 3).mean(1)
        history.append(h)
        print("CV fold", fold, "loss", h["cnn_loss"][-1], flush=True)
    assert np.isfinite(oof).all() and np.all(fold_id >= 0)
    choices = []
    for w in CFG["cnn_weights"]:
        s = w * oof[:, 0] + (1 - w) * oof[:, 1]
        t, cost = choose(Y, s)
        choices.append(dict(cnn_weight=w, cost=cost, **metrics(Y, s, t)))
    winner = min(
        choices, key=lambda v: (v["cost"], -v["AUROC"], -v["AUPRC"], abs(v["cnn_weight"] - 0.5))
    )
    w = winner["cnn_weight"]
    s = w * oof[:, 0] + (1 - w) * oof[:, 1]
    cal = LogisticRegression(C=1.0).fit(s[:, None], Y)
    params = dict(
        cnn_weight=w,
        coef=float(cal.coef_[0, 0]),
        bias=float(cal.intercept_[0]),
        threshold=winner["threshold"],
        cnn_cut=choose(Y, oof[:, 0])[0],
        svc_cut=choose(Y, oof[:, 1])[0],
        ae_cut=choose(Y, oof[:, 2])[0],
    )
    assert params["coef"] > 0
    write(
        OUT / "oof.jsonl",
        [
            dict(
                id=r["case_id"],
                source=r["source_path"],
                label=int(Y[i]),
                fold=int(fold_id[i]),
                snr_db=r["snr_db"],
                cnn=float(oof[i, 0]),
                svm=float(oof[i, 1]),
                normal_ae=float(oof[i, 2]),
                margin=float(s[i]),
            )
            for i, r in enumerate(allrows)
        ],
    )
    state, h = fit(M, V, Y, CFG["seed"] + CFG["folds"])
    state["params"] = params
    torch.save(state, WEIGHT)
    write(
        OUT / "fit.json",
        dict(
            started=start,
            finished=utc(),
            git=revision(),
            config=CFG,
            weight=sha(WEIGHT),
            candidates=choices,
            validation=winner,
            params=params,
            history=history,
            refit=h,
            originals=n,
            scope="四折按同源录音隔离，参数来自训练侧折外预测。测试及 D05 未参与选择。",
        ),
    )
    print(params, flush=True)


if __name__ == "__main__":
    train()
