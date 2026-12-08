# Results — FD001

Test RMSE is on the last cycle of each test engine, true RUL capped at 125. CV RMSE is engine-wise 5-fold GroupKFold (trees) or a 20% held-out engine split (CNN).

| Model | CV RMSE | Test RMSE | NASA score |
|---|---|---|---|
| linear | 16.55 | 15.42 | 435 |
| random_forest | 13.34 | 12.70 | 245 |
| xgboost | 12.94 | 13.32 | 267 |
| cnn_1d | 15.22 | 14.96 | 445 |

Alert rule (predicted RUL < 30):

| Where | Precision | Recall | Positives / N |
|---|---|---|---|
| xgboost_oof_all_train_cycles | 0.92 | 0.91 | 3000 / 20631 |
| xgboost_test_last_cycle | 0.96 | 0.88 | 25 / 100 |
| cnn_test_last_cycle | 0.95 | 0.80 | 25 / 100 |

Feature extraction on 4168 rows × 14 sensors: naive loop 1.395 s, vectorised 0.0195 s (**71.5×**, max abs diff 1.3e-15).

PCA health indicator correlation with true RUL: +0.74.
