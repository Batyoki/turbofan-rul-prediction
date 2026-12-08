"""Small 1D-CNN for RUL regression on (window, channels) sensor sequences."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn


torch.set_num_threads(1)  # this net is small: one thread was fastest (≈3 s/epoch vs 5 s with 8)


def device():
    return torch.device("cpu")  # model is tiny; CPU avoids MPS nondeterminism


class CNN1D(nn.Module):
    def __init__(self, n_channels: int, window: int = 30, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, hidden, 5, padding=2), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(hidden * window, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):  # x: (batch, window, channels)
        return self.net(x.transpose(1, 2)).squeeze(-1)


def train_cnn(net, Xtr, ytr, Xva, yva, epochs=40, lr=1e-3, batch=256, patience=8):
    dev = device()
    net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    best, best_state, bad, hist = np.inf, None, 0, {"val_rmse": []}
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), batch):
            b = perm[i : i + batch]
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(Xtr_t[b].to(dev)), ytr_t[b].to(dev))
            loss.backward()
            opt.step()
        val = float(np.sqrt(np.mean((predict_cnn(net, Xva) - yva) ** 2)))
        hist["val_rmse"].append(val)
        sched.step(val)
        if val < best - 1e-3:
            best, best_state, bad = val, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    hist["best_val_rmse"] = best
    hist["epochs_run"] = ep + 1
    return net, hist


@torch.no_grad()
def predict_cnn(net, X, batch=4096):
    net.eval()
    dev = device()
    out = [net(torch.from_numpy(X[i : i + batch]).to(dev)).cpu().numpy() for i in range(0, len(X), batch)]
    return np.concatenate(out)
