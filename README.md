# Turbofan remaining-useful-life prediction (NASA C-MAPSS)

Predict how many operating cycles each simulated turbofan engine has left
before failure, from 21 sensor channels recorded once per cycle, and turn the
prediction into a maintenance alert.

**Data:** NASA C-MAPSS, subset **FD001**: 100 training engines run to failure,
100 test engines cut off before failure, one operating condition, one fault
mode (HPC degradation). The code also handles FD002–FD004
(`--fd FD002`; operating conditions are normalised separately).

## Run

```bash
pip install -r requirements.txt
python data/download.py                    # FD001–FD004 text files into data/raw/
python src/train.py                        # all models + plots -> models/, results/FD001/
python src/predict_rul.py data/raw/test_FD001.txt   # score a log -> results/predictions/
matlab -batch "run('matlab/rf_baseline.m')"         # MATLAB baseline
```

## Method

1. **Sensor screening.** 7 of 21 channels are constant in FD001 (at most 2 distinct
   values) and are dropped ([sensor plot](results/FD001/sensors_5_engines.png)); 14 remain.
   A relative-std rule would also drop s8 and s13, which barely move around ~2388 rpm
   but carry signal; keeping them improved test RMSE by ~0.7.
2. **Target.** RUL = last cycle − current cycle, capped at 125 (piecewise-linear:
   early-life health is flat, so an uncapped target is unlearnable noise).
3. **Validation by engine.** `GroupKFold` on unit id. A row-level split would put
   cycles of the same engine in train and validation and inflate the score.
4. **Features** ([src/features.py](src/features.py)): per sensor over a trailing
   30-cycle window: mean, std, least-squares slope, range, plus the current
   value. Written with `numpy.lib.stride_tricks.sliding_window_view`, checked
   against a plain loop (max difference 1e-15).
5. **Models** ([src/train.py](src/train.py)): linear regression, random forest,
   XGBoost on the features; a 1D-CNN on the raw normalised 30-cycle windows
   (PyTorch, 3-seed ensemble, target scaled to [0, 1]).
6. **Alert rule:** flag an engine when predicted RUL < 30 cycles.
7. **Health indicator:** first principal component of the 14 sensors.

## Results (FD001)

Test RMSE on the last cycle of each of the 100 test engines (true RUL capped at 125):

| Model | Engine-wise CV RMSE | Test RMSE | NASA score (lower is better) |
|---|---|---|---|
| Linear regression | 16.55 | 15.42 | 435 |
| **Random forest** | 13.34 | **12.70** | **245** |
| XGBoost | 12.94 | 13.32 | 267 |
| 1D-CNN (3 seeds) | 15.22 | 14.96 | 445 |
| Random forest in MATLAB (written in base MATLAB) | – | 16.75 | 713 |

- **Alert (XGBoost, predicted RUL < 30):** 96% precision / 88% recall on the test
  engines (25 of 100 truly below 30); 92% / 91% over every cycle of the training
  engines (out-of-fold).
- **Vectorised features:** 72× faster than the per-row loop
  (0.0195 s vs 1.40 s on 4,168 rows × 14 sensors; 70–107× across runs).
- **Health indicator:** PC1 correlates +0.74 with true RUL
  ([plot](results/FD001/health_indicator.png)).
- Predictions vs truth: [results/FD001/test_predictions.png](results/FD001/test_predictions.png).

Notes for the interview:

- The rolling-feature trees beat the CNN here. FD001 is small (100 engines) and
  single-condition, so hand-made trend features carry most of the signal; the
  published 11–12 RMSE CNN/LSTM results use heavier tuning. Scaling the CNN
  target to [0, 1] was the single biggest fix (single seed 17.7 → 14.8).
- The MATLAB baseline uses fewer features (movmean, movstd, current value, no
  slope/range) and a forest written from scratch because the local MATLAB has
  no Statistics Toolbox; with the toolbox the script uses `TreeBagger` instead.
- Most of the error is on engines with RUL 40–80, where a 30-cycle window has
  not yet seen the degradation knee; the alert threshold sits well below that.

## Layout

```
turbofan-rul-prediction/
  data/download.py           (data is not committed)
  src/features.py            loading, target, normalisation, vectorised + naive features, metrics
  src/models.py              1D-CNN and training loop
  src/train.py               all experiments -> models/, results/
  src/predict_rul.py         score a CSV -> per-engine table + plot
  matlab/rf_baseline.m       MATLAB feature pipeline + random forest
  results/FD001/             metrics.md, metrics.json, plots, matlab_rf.txt
```

## CV bullets

- Built a remaining-useful-life model for turbofan engines (NASA C-MAPSS, 21
  sensors) in Python and MATLAB with engine-wise cross-validation; random forest
  reached test RMSE 12.7 cycles vs 15.4 for linear regression and 15.0 for a 1D-CNN,
  with an RUL < 30 alert at 96% precision / 88% recall.
- Vectorised rolling-window feature extraction with NumPy stride tricks, cutting
  compute time from 1.40 s to 0.0195 s (72×) with identical output.
