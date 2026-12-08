"""Score a CSV / C-MAPSS .txt of sensor logs and write a per-engine RUL table and plot.

    python src/predict_rul.py data/raw/test_FD001.txt --out results/predictions
    python src/predict_rul.py my_logs.csv --model random_forest

Input: columns unit, cycle, op1..op3, s1..s21 (a header row is optional for CSV).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import ROOT, feature_matrix, read_cmapss

MODELS = ROOT / "models"


def load_bundle(fd="FD001", model="xgboost", model_dir: Path = MODELS):
    meta = joblib.load(model_dir / f"{fd}_meta.joblib")
    meta["model"] = joblib.load(model_dir / f"{fd}_{model}.joblib")
    hp = model_dir / f"{fd}_health_pca.joblib"
    meta["health"] = joblib.load(hp) if hp.exists() else None
    return meta


def status(rul, alert):
    return np.where(rul < alert, "ALERT", np.where(rul < 2 * alert, "WATCH", "OK"))


def score(df: pd.DataFrame, bundle: dict):
    """Return (per-row predictions, per-engine summary)."""
    sensors = bundle["sensors"]
    df_n = bundle["normaliser"].transform(df)
    X = feature_matrix(df_n, sensors, bundle["window"])
    rows = df[["unit", "cycle"]].copy()
    rows["pred_rul"] = np.clip(bundle["model"].predict(X[bundle["feature_cols"]].to_numpy()), 0, bundle["rul_cap"])
    if bundle["health"] is not None:
        rows["health_index"] = bundle["health"]["sign"] * bundle["health"]["pca"].transform(df_n[sensors])[:, 0]
    last = rows.groupby("unit").tail(1).set_index("unit")
    summary = pd.DataFrame({
        "unit": last.index,
        "cycles_observed": last["cycle"].to_numpy(),
        "predicted_rul": last["pred_rul"].astype(float).round(1).to_numpy(),
    })
    if "health_index" in last:
        summary["health_index"] = last["health_index"].round(3).to_numpy()
    summary["status"] = status(summary["predicted_rul"].to_numpy(), bundle["alert_rul"])
    return rows, summary.sort_values("predicted_rul").reset_index(drop=True)


def plot(rows, summary, alert, path=None, max_engines=8):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.2, 1]})
    worst = summary["unit"].head(max_engines)
    for u in worst:
        g = rows[rows.unit == u]
        a1.plot(g.cycle, g.pred_rul, lw=1, label=f"engine {u}")
    a1.axhline(alert, color="r", ls="--", lw=0.8)
    a1.set_xlabel("cycle")
    a1.set_ylabel("predicted RUL")
    a1.set_title(f"RUL trajectory — {len(worst)} engines closest to failure")
    a1.legend(fontsize=7, ncol=2)
    colors = summary["status"].map({"ALERT": "#d62728", "WATCH": "#ff7f0e", "OK": "#2ca02c"})
    a2.bar(range(len(summary)), summary["predicted_rul"], color=colors)
    a2.axhline(alert, color="r", ls="--", lw=0.8)
    a2.set_xlabel("engines (sorted)")
    a2.set_ylabel("predicted RUL at last cycle")
    a2.set_title("Fleet status: red ALERT, orange WATCH, green OK")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--fd", default="FD001")
    ap.add_argument("--model", default="xgboost", choices=["xgboost", "random_forest"])
    ap.add_argument("--out", default=str(ROOT / "results" / "predictions"))
    a = ap.parse_args()

    bundle = load_bundle(a.fd, a.model)
    df = read_cmapss(a.input)
    rows, summary = score(df, bundle)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "rul_per_engine.csv", index=False)
    rows.to_csv(out / "rul_per_cycle.csv", index=False)
    plot(rows, summary, bundle["alert_rul"], out / "rul_report.png")
    print(summary.head(15).to_string(index=False))
    print(f"\n{(summary.status == 'ALERT').sum()} ALERT, {(summary.status == 'WATCH').sum()} WATCH, "
          f"{(summary.status == 'OK').sum()} OK  ->  {out}")


if __name__ == "__main__":
    main()
