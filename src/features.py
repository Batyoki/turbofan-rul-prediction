"""Loading, RUL targets, normalisation and rolling-window features for C-MAPSS.

Rolling features are computed in a fully vectorised way with
numpy.lib.stride_tricks.sliding_window_view; `rolling_features_naive` is the
straightforward per-row loop kept only for benchmarking and as a correctness
reference.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

OP_COLS = ["op1", "op2", "op3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
COLS = ["unit", "cycle"] + OP_COLS + SENSOR_COLS

WINDOW = 30
RUL_CAP = 125
STATS = ("mean", "std", "slope", "range")


# --------------------------------------------------------------------------- io
def read_cmapss(path: str | Path) -> pd.DataFrame:
    """Read a C-MAPSS whitespace .txt file or a CSV with the same 26 columns."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]
        if not set(COLS).issubset(df.columns):
            # headerless CSV
            df = pd.read_csv(path, header=None).iloc[:, :26]
            df.columns = COLS
    else:
        df = pd.read_csv(path, sep=r"\s+", header=None).iloc[:, :26]
        df.columns = COLS
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df.sort_values(["unit", "cycle"]).reset_index(drop=True)


def load_subset(fd: str = "FD001"):
    train = read_cmapss(RAW / f"train_{fd}.txt")
    test = read_cmapss(RAW / f"test_{fd}.txt")
    rul = pd.read_csv(RAW / f"RUL_{fd}.txt", header=None).iloc[:, 0].to_numpy()
    test_rul = pd.DataFrame({"unit": np.arange(1, len(rul) + 1), "true_rul": rul})
    return train, test, test_rul


# ---------------------------------------------------------------------- targets
def add_rul(df: pd.DataFrame, cap: int | None = RUL_CAP) -> pd.DataFrame:
    """RUL = last cycle - current cycle, optionally capped (piecewise-linear target)."""
    df = df.copy()
    last = df.groupby("unit")["cycle"].transform("max")
    df["rul_true"] = last - df["cycle"]
    df["rul"] = df["rul_true"].clip(upper=cap) if cap else df["rul_true"]
    return df


# ------------------------------------------------------------------ preprocessing
def useful_sensors(train: pd.DataFrame, min_unique: int = 3) -> list[str]:
    """Sensors that actually vary in the training data.

    Counts distinct values rather than relative std: s8 and s13 (~2388 rpm)
    move by only ~0.003% yet carry degradation signal, while s1, s5, s10,
    s16, s18, s19 are constant and s6 flips between two values.
    """
    return [c for c in SENSOR_COLS if train[c].nunique() >= min_unique]


class Normaliser:
    """Z-score per sensor; per operating condition when there are several.

    FD001/FD003 have one operating condition; FD002/FD004 have six, which are
    found by rounding the three operating settings.
    """

    def __init__(self, sensors: list[str]):
        self.sensors = sensors
        self.stats: dict = {}

    @staticmethod
    def condition(df: pd.DataFrame) -> pd.Series:
        r = df[OP_COLS].round({"op1": 0, "op2": 2, "op3": 0})
        return r.astype(str).agg("|".join, axis=1)

    def fit(self, df: pd.DataFrame) -> "Normaliser":
        cond = self.condition(df)
        for key, g in df.groupby(cond):
            self.stats[key] = (g[self.sensors].mean(), g[self.sensors].std().replace(0, 1))
        self.global_ = (df[self.sensors].mean(), df[self.sensors].std().replace(0, 1))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        cond = self.condition(df)
        out = df[self.sensors].astype(float).copy()
        for key in cond.unique():
            mu, sd = self.stats.get(key, self.global_)
            m = cond == key
            out.loc[m] = (df.loc[m, self.sensors] - mu) / sd
        df[self.sensors] = out
        return df


# ---------------------------------------------------------------------- features
def _padded_windows(x: np.ndarray, w: int) -> np.ndarray:
    """(n, c) -> (n, w, c) trailing windows; the first rows are edge-padded."""
    pad = np.repeat(x[:1], w - 1, axis=0)
    xp = np.concatenate([pad, x], axis=0)
    # sliding_window_view puts the window axis last: (n, c, w)
    return sliding_window_view(xp, w, axis=0).transpose(0, 2, 1)


def rolling_features(df: pd.DataFrame, sensors: list[str], w: int = WINDOW) -> pd.DataFrame:
    """Vectorised trailing-window mean, std, slope and range per sensor."""
    t = np.arange(w, dtype=float)
    tc = (t - t.mean()) / ((t - t.mean()) ** 2).sum()  # least-squares slope weights
    blocks = []
    for _, g in df.groupby("unit", sort=False):
        x = g[sensors].to_numpy(dtype=float)
        win = _padded_windows(x, w)  # (n, w, c)
        mean = win.mean(axis=1)
        std = win.std(axis=1)
        slope = np.einsum("nwc,w->nc", win, tc)
        rng = win.max(axis=1) - win.min(axis=1)
        blocks.append(np.concatenate([mean, std, slope, rng], axis=1))
    names = [f"{s}_{stat}" for stat in STATS for s in sensors]
    feats = pd.DataFrame(np.vstack(blocks), columns=names, index=df.index)
    return pd.concat([df[["unit", "cycle"]], feats], axis=1)


def rolling_features_naive(df: pd.DataFrame, sensors: list[str], w: int = WINDOW) -> pd.DataFrame:
    """Reference implementation: Python loop over every row and sensor."""
    rows = []
    t = np.arange(w, dtype=float)
    for _, g in df.groupby("unit", sort=False):
        x = g[sensors].to_numpy(dtype=float)
        for i in range(len(x)):
            lo = i - w + 1
            if lo < 0:
                win = np.vstack([np.repeat(x[:1], -lo, axis=0), x[: i + 1]])
            else:
                win = x[lo : i + 1]
            row = []
            for stat in STATS:
                for j in range(len(sensors)):
                    col = win[:, j]
                    if stat == "mean":
                        row.append(col.mean())
                    elif stat == "std":
                        row.append(col.std())
                    elif stat == "slope":
                        row.append(np.polyfit(t, col, 1)[0])
                    else:
                        row.append(col.max() - col.min())
            rows.append(row)
    names = [f"{s}_{stat}" for stat in STATS for s in sensors]
    feats = pd.DataFrame(rows, columns=names, index=df.index)
    return pd.concat([df[["unit", "cycle"]], feats], axis=1)


def feature_matrix(df_norm: pd.DataFrame, sensors: list[str], w: int = WINDOW) -> pd.DataFrame:
    """Rolling features plus the current (normalised) sensor values and cycle."""
    f = rolling_features(df_norm, sensors, w)
    f[[f"{s}_now" for s in sensors]] = df_norm[sensors].to_numpy()
    return f


def last_cycle(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("unit", sort=False).tail(1)


def sequence_windows(df_norm: pd.DataFrame, sensors: list[str], w: int = WINDOW, last_only=False):
    """(n, w, c) windows for the sequence model, one per row (or per engine)."""
    xs, idx = [], []
    for _, g in df_norm.groupby("unit", sort=False):
        win = _padded_windows(g[sensors].to_numpy(dtype=np.float32), w)
        if last_only:
            win, gi = win[-1:], g.index[-1:]
        else:
            gi = g.index
        xs.append(win)
        idx.append(np.asarray(gi))
    return np.concatenate(xs).astype(np.float32), np.concatenate(idx)


# ----------------------------------------------------------------------- metrics
def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def nasa_score(y, p) -> float:
    """PHM08 asymmetric score: late predictions (d > 0) are penalised more."""
    d = np.asarray(p, dtype=float) - np.asarray(y, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))
