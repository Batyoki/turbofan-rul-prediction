"""Train and evaluate RUL models on C-MAPSS.

    python src/train.py               # FD001
    python src/train.py --fd FD002    # six operating conditions

Writes models/ (used by predict_rul.py and the desktop tool) and results/<FD>/
(metrics.json, metrics.md, plots).
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from features import (RUL_CAP, ROOT, WINDOW, Normaliser, add_rul, feature_matrix, last_cycle,
                      load_subset, nasa_score, rmse, rolling_features, rolling_features_naive,
                      sequence_windows, useful_sensors)
from models import CNN1D, predict_cnn, train_cnn

ALERT_RUL = 30
SEED = 42


def tree_models():
    return {
        "linear": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5,
                                               n_jobs=-1, random_state=SEED),
        "xgboost": XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=5, subsample=0.8,
                                colsample_bytree=0.7, min_child_weight=5, n_jobs=-1, random_state=SEED),
    }


def alert_stats(true_rul, pred_rul, thr=ALERT_RUL):
    y, p = np.asarray(true_rul) < thr, np.asarray(pred_rul) < thr
    return {"precision": float(precision_score(y, p, zero_division=0)),
            "recall": float(recall_score(y, p, zero_division=0)),
            "n_positive": int(y.sum()), "n": int(len(y))}


def benchmark_features(df_norm, sensors, units=20, repeats=3):
    sub = df_norm[df_norm["unit"] <= units]
    t0 = time.perf_counter()
    slow = rolling_features_naive(sub, sensors)
    t_naive = time.perf_counter() - t0
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fast = rolling_features(sub, sensors)
        ts.append(time.perf_counter() - t0)
    t_fast = min(ts)
    max_err = float(np.abs(slow.iloc[:, 2:].to_numpy() - fast.iloc[:, 2:].to_numpy()).max())
    return {"rows": int(len(sub)), "sensors": len(sensors), "naive_s": round(t_naive, 3),
            "vectorised_s": round(t_fast, 4), "speedup": round(t_naive / t_fast, 1),
            "max_abs_diff": max_err}


def plot_sensors(train, sensors, path):
    fig, axes = plt.subplots(4, 6, figsize=(18, 10))
    for ax, s in zip(axes.flat, [f"s{i}" for i in range(1, 22)]):
        for u in range(1, 6):
            g = train[train.unit == u]
            ax.plot(g.cycle, g[s], lw=0.8)
        ax.set_title(s + ("" if s in sensors else " (dropped)"), fontsize=9)
    for ax in list(axes.flat)[21:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(fd="FD001", epochs=80):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    out = ROOT / "results" / fd
    mdir = ROOT / "models"
    out.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)

    train, test, test_rul = load_subset(fd)
    sensors = useful_sensors(train)
    print(f"{fd}: {train.unit.nunique()} train engines, {test.unit.nunique()} test engines, "
          f"{len(sensors)}/21 useful sensors: {sensors}")
    plot_sensors(train, sensors, out / "sensors_5_engines.png")

    train = add_rul(train)
    norm = Normaliser(sensors).fit(train)
    tr_n, te_n = norm.transform(train), norm.transform(test)

    bench = benchmark_features(tr_n, sensors)
    print("feature benchmark:", bench)

    Xtr_df = feature_matrix(tr_n, sensors)
    feat_cols = [c for c in Xtr_df.columns if c not in ("unit", "cycle")]
    Xtr, ytr, groups = Xtr_df[feat_cols].to_numpy(), train["rul"].to_numpy(), train["unit"].to_numpy()
    Xte_df = last_cycle(feature_matrix(te_n, sensors))
    Xte = Xte_df[feat_cols].to_numpy()
    yte = np.minimum(test_rul.set_index("unit").loc[Xte_df.unit, "true_rul"].to_numpy(), RUL_CAP)

    # tree baselines: engine-wise 5-fold CV, then refit on all training engines
    gkf = GroupKFold(n_splits=5)
    results, oof = {}, {}
    for name, model in tree_models().items():
        pred = np.zeros_like(ytr, dtype=float)
        for tr_idx, va_idx in gkf.split(Xtr, ytr, groups):
            m = type(model)(**model.get_params()).fit(Xtr[tr_idx], ytr[tr_idx])
            pred[va_idx] = m.predict(Xtr[va_idx])
        oof[name] = np.clip(pred, 0, None)
        model.fit(Xtr, ytr)
        p = np.clip(model.predict(Xte), 0, None)
        results[name] = {"cv_rmse": rmse(ytr, oof[name]), "test_rmse": rmse(yte, p),
                         "test_score": nasa_score(yte, p), "_pred": p}
        print(f"{name:14s} CV RMSE {results[name]['cv_rmse']:.2f}  test RMSE "
              f"{results[name]['test_rmse']:.2f}  score {results[name]['test_score']:.0f}")
        if name in ("xgboost", "random_forest"):
            joblib.dump(model, mdir / f"{fd}_{name}.joblib")

    # 1D-CNN on raw normalised windows; 20% of engines held out for early stopping
    rng = np.random.default_rng(SEED)
    units = train.unit.unique()
    val_units = set(rng.choice(units, size=len(units) // 5, replace=False))
    Xs, idx = sequence_windows(tr_n, sensors)
    ys = train.loc[idx, "rul"].to_numpy(np.float32)
    is_val = train.loc[idx, "unit"].isin(val_units).to_numpy()
    Xs_te, _ = sequence_windows(te_n, sensors, last_only=True)

    # the target is scaled to [0, 1] for training (RUL / cap): unscaled MSE on 0-125
    # made early stopping trigger too soon (single-seed test RMSE 17.7 -> 14.8)
    preds_cnn, histories = [], []
    for k in range(3):  # small seed ensemble
        torch.manual_seed(SEED + k)
        net = CNN1D(n_channels=len(sensors), window=WINDOW)
        net, hist = train_cnn(net, Xs[~is_val], ys[~is_val] / RUL_CAP, Xs[is_val], ys[is_val] / RUL_CAP,
                              epochs=epochs, patience=12)
        histories.append(hist)
        preds_cnn.append(predict_cnn(net, Xs_te) * RUL_CAP)
        torch.save(net.state_dict(), mdir / f"{fd}_cnn_seed{k}.pt")
    p_cnn = np.clip(np.mean(preds_cnn, axis=0), 0, None)
    results["cnn_1d"] = {"cv_rmse": float(np.mean([h["best_val_rmse"] for h in histories])) * RUL_CAP,
                         "test_rmse": rmse(yte, p_cnn), "test_score": nasa_score(yte, p_cnn),
                         "_pred": p_cnn}
    print(f"{'cnn_1d':14s} val RMSE {results['cnn_1d']['cv_rmse']:.2f}  test RMSE "
          f"{results['cnn_1d']['test_rmse']:.2f}  score {results['cnn_1d']['test_score']:.0f}")

    # alert rule: flag predicted RUL < 30
    alerts = {
        "xgboost_oof_all_train_cycles": alert_stats(train["rul_true"], oof["xgboost"]),
        "xgboost_test_last_cycle": alert_stats(yte, results["xgboost"]["_pred"]),
        "cnn_test_last_cycle": alert_stats(yte, p_cnn),
    }
    print("alerts:", json.dumps(alerts, indent=1))

    # health indicator: first principal component of the useful sensors
    pca = PCA(n_components=1).fit(tr_n[sensors])
    hi = pca.transform(tr_n[sensors])[:, 0]
    sign = -1.0 if np.corrcoef(hi, train["rul_true"])[0, 1] < 0 else 1.0
    hi = sign * hi  # oriented so HI falls as the engine degrades
    hi_corr = float(np.corrcoef(hi, train["rul_true"])[0, 1])
    fig, ax = plt.subplots(figsize=(8, 4))
    for u in range(1, 11):
        m = (train.unit == u).to_numpy()
        ax.plot(train.loc[m, "rul_true"], hi[m], lw=0.8)
    ax.invert_xaxis()
    ax.set_xlabel("true RUL (cycles)")
    ax.set_ylabel("health indicator (PC1)")
    ax.set_title(f"PCA health indicator, 10 engines (corr with RUL {hi_corr:+.2f})")
    fig.tight_layout()
    fig.savefig(out / "health_indicator.png", dpi=110)
    plt.close(fig)
    joblib.dump({"pca": pca, "sign": sign}, mdir / f"{fd}_health_pca.joblib")

    # predicted vs true on the test set
    order = np.argsort(yte)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(yte[order], "k-", lw=2, label="true RUL (capped 125)")
    ax.plot(results["xgboost"]["_pred"][order], ".", label="XGBoost")
    ax.plot(p_cnn[order], ".", label="1D-CNN")
    ax.axhline(ALERT_RUL, color="r", ls="--", lw=0.8, label="alert threshold")
    ax.set_xlabel("test engine (sorted by true RUL)")
    ax.set_ylabel("RUL (cycles)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "test_predictions.png", dpi=110)
    plt.close(fig)

    # bundle for predict_rul.py / desktop tool
    joblib.dump({"fd": fd, "sensors": sensors, "normaliser": norm, "feature_cols": feat_cols,
                 "window": WINDOW, "rul_cap": RUL_CAP, "alert_rul": ALERT_RUL},
                mdir / f"{fd}_meta.joblib")

    clean = {k: {kk: round(vv, 3) for kk, vv in v.items() if not kk.startswith("_")}
             for k, v in results.items()}
    metrics = {"subset": fd, "sensors": sensors, "models": clean, "alerts": alerts,
               "health_indicator_corr_with_rul": round(hi_corr, 3), "feature_benchmark": bench}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    lines = [f"# Results — {fd}", "",
             "Test RMSE is on the last cycle of each test engine, true RUL capped at 125. "
             "CV RMSE is engine-wise 5-fold GroupKFold (trees) or a 20% held-out engine split (CNN).", "",
             "| Model | CV RMSE | Test RMSE | NASA score |", "|---|---|---|---|"]
    for k, v in clean.items():
        lines.append(f"| {k} | {v['cv_rmse']:.2f} | {v['test_rmse']:.2f} | {v['test_score']:.0f} |")
    lines += ["", f"Alert rule (predicted RUL < {ALERT_RUL}):", "",
              "| Where | Precision | Recall | Positives / N |", "|---|---|---|---|"]
    for k, v in alerts.items():
        lines.append(f"| {k} | {v['precision']:.2f} | {v['recall']:.2f} | {v['n_positive']} / {v['n']} |")
    lines += ["", f"Feature extraction on {bench['rows']} rows × {bench['sensors']} sensors: "
              f"naive loop {bench['naive_s']} s, vectorised {bench['vectorised_s']} s "
              f"(**{bench['speedup']}×**, max abs diff {bench['max_abs_diff']:.1e}).", "",
              f"PCA health indicator correlation with true RUL: {hi_corr:+.2f}."]
    (out / "metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fd", default="FD001")
    ap.add_argument("--epochs", type=int, default=80)
    a = ap.parse_args()
    main(a.fd, a.epochs)
