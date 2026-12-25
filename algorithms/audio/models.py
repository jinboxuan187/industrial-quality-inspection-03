"""Segment operator and deterministic inference for both the CNN and normal-only AE."""

import numpy as np, torch
from torch import nn
from functools import lru_cache
from scipy.special import expit
from .features import CFG, WEIGHT


class PumpCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(96, 96, 5, padding=2, bias=False),
            nn.BatchNorm1d(96),
            nn.SiLU(),
            nn.AvgPool1d(2),
            nn.Conv1d(96, 64, 5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.AvgPool1d(2),
            nn.Conv1d(64, 48, 3, padding=1, bias=False),
            nn.BatchNorm1d(48),
            nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Linear(96, 32), nn.SiLU(), nn.Dropout(0.15), nn.Linear(32, 1))

    def forward(self, m):
        z = self.net(m)
        h = torch.cat([z.mean(2), z.std(2, unbiased=False)], 1)
        return self.head(h).squeeze(1), h


class NormalAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(192, 48),
            nn.SiLU(),
            nn.Linear(48, 12),
            nn.SiLU(),
            nn.Linear(12, 48),
            nn.SiLU(),
            nn.Linear(48, 192),
        )

    def forward(self, x):
        return self.layers(x)


def ae_input(m):
    return torch.cat([m.mean(-1), m.std(-1, unbiased=False)], -1)


def networks(state):
    net = PumpCNN()
    ae = NormalAE()
    net.load_state_dict(state["cnn"])
    ae.load_state_dict(state["ae"])
    return net.eval(), ae.eval()


@torch.inference_mode()
def score(state, mel, vectors, modules=None):
    net, ae = modules or networks(state)
    m = (torch.from_numpy(mel) - state["m_mean"]) / state["m_sd"]
    z = (torch.from_numpy(vectors) - state["v_mean"]) / state["v_sd"]
    pred, latent = net(m)
    a = (ae_input(m) - state["a_mean"]) / state["a_sd"]
    ae_errors = (a - ae(a)).square().mean(1)
    # Export SVC as plain tensors. No deserialization of estimator objects is required.
    d = torch.cdist(z, state["support"]).square()
    sv = torch.exp(-state["gamma"] * d) @ state["dual"] + state["intercept"]
    return (
        np.column_stack(
            [pred.numpy() / state["cnn_scale"], sv.numpy() / state["svc_scale"], ae_errors.numpy()]
        ),
        latent.numpy(),
    )


@lru_cache(1)
def pretrained():
    state = torch.load(WEIGHT, map_location="cpu", weights_only=True)
    return state, networks(state)


def classify(raw, params):
    w = params["cnn_weight"]
    margin = raw[:, 0] * w + raw[:, 1] * (1 - w)
    s = float(margin.mean())
    cut = params["threshold"]
    abnormal = s >= cut
    prob = float(expit(params["coef"] * s + params["bias"]))
    confidence = prob if abnormal else 1 - prob
    return (
        dict(
            status="abnormal" if abnormal else "normal",
            anomaly_score=s,
            threshold=cut,
            confidence=confidence,
            calibrated_abnormal_probability=prob,
        ),
        margin,
    )
