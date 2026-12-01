# Spatial Error Model (SEM)

**Project:** Atlanta Urban Heat Analysis  
**Script:** `sem_model.py`  
**Target:** Mean land surface temperature (LST)

## 1. Model Overview

I trained SEM to predict Atlanta neighborhood LST while accounting for spatial dependence in the errors.

The model uses the following structure:

- `y = Xβ + u`
- `u = λWu + ε`

`y` = log LST; `X` = features; `β` = coefficients; `W` = spatial weights; `λ` = spatial error dependence.

## 2. Data and Training Process

| Parameter | Setting |
|---|---|
| Training and validation observations | 965 |
| Holdout observations | 275 |
| Target | `log_lst_mean_c` |
| Estimator | `spreg.ML_Error` (maximum likelihood, LU method) |
| Cross-validation | 5-fold GroupKFold by NPU |
| Feature scaling | StandardScaler, fitted on training data only |
| Spatial weights | Row-standardized K-nearest neighbors, grouped by scene date |
| Selection metric | Lowest average validation MAE in Celsius |

I used the existing data splits, grouped folds by NPU, and built spatial weights separately by scene date.

Features: four developed land categories, forest coverage, tree canopy and impervious surfaces per square meter, and scene date indicators. The second feature group added area.

Predictions used known training residuals, not validation or test temperatures. I converted log predictions to Celsius using `exp(predicted_log_lst)`.

## 3. Hyperparameter Tuning

I extended k = 3, 5, 8, 12 to include 15, 20, 25 because MAE was still decreasing. Total: 14 configurations, 70 cross-validation fits.

| k | Feature group | MAE (°C) | RMSE (°C) | R² | Mean lambda |
|---:|---|---:|---:|---:|---:|
| 3 | land_cover_only | 1.5328 | 2.3125 | 0.8380 | 0.7979 |
| 3 | land_cover_plus_area | 1.5407 | 2.3219 | 0.8366 | 0.7974 |
| 5 | land_cover_only | 1.4023 | 2.0882 | 0.8709 | 0.8340 |
| 5 | land_cover_plus_area | 1.4122 | 2.0984 | 0.8696 | 0.8335 |
| 8 | land_cover_only | 1.3644 | 2.0367 | 0.8766 | 0.8558 |
| 8 | land_cover_plus_area | 1.3843 | 2.0542 | 0.8747 | 0.8552 |
| 12 | land_cover_only | 1.3384 | 1.9795 | 0.8831 | 0.8814 |
| 12 | land_cover_plus_area | 1.3601 | 1.9977 | 0.8814 | 0.8810 |
| 15 | land_cover_only | 1.3515 | 1.9893 | 0.8817 | 0.8894 |
| 15 | land_cover_plus_area | 1.3674 | 2.0013 | 0.8806 | 0.8893 |
| 20 | land_cover_only | 1.3594 | 1.9766 | 0.8833 | 0.9032 |
| 20 | land_cover_plus_area | 1.3682 | 1.9808 | 0.8831 | 0.9033 |
| 25 | land_cover_only | 1.4046 | 2.0210 | 0.8782 | 0.9155 |
| 25 | land_cover_plus_area | 1.4145 | 2.0260 | 0.8780 | 0.9154 |

Selected k = 12 without area for the lowest MAE. k = 20 had slightly better RMSE and R². Adding area increased MAE at every k.

```text
Validation MAE (°C) — shorter is better
Each block ≈ 0.05°C

 3  Cover        ███████████████████████████████ 1.5328
 3  Cover + area ███████████████████████████████ 1.5407
 5  Cover        ████████████████████████████ 1.4023
 5  Cover + area ████████████████████████████ 1.4122
 8  Cover        ███████████████████████████ 1.3644
 8  Cover + area ████████████████████████████ 1.3843
12  Cover        ███████████████████████████ 1.3384
12  Cover + area ███████████████████████████ 1.3601
15  Cover        ███████████████████████████ 1.3515
15  Cover + area ███████████████████████████ 1.3674
20  Cover        ███████████████████████████ 1.3594
20  Cover + area ███████████████████████████ 1.3682
25  Cover        ████████████████████████████ 1.4046
25  Cover + area ████████████████████████████ 1.4145
```

## 4. Baseline vs. Tuned Model

| Metric | Baseline (k = 5, with area) | Tuned (k = 12, without area) |
|---|---:|---:|
| Validation MAE (°C) | 1.4122 | 1.3384 |
| Validation RMSE (°C) | 2.0984 | 1.9795 |
| Validation R² | 0.8696 | 0.8831 |

Percentage reduction = `(baseline error - tuned error) / baseline error × 100`.

- MAE reduction: `(1.412211 - 1.338378) / 1.412211 × 100 = 5.23%`
- RMSE reduction: `(2.098422 - 1.979490) / 2.098422 × 100 = 5.67%`
- R² increase: `(0.883121 - 0.869592) × 100 = 1.35 percentage points`

## 5. Final Holdout Evaluation

I retrained the selected model on 965 observations and tested it on 275.

| Metric | Result |
|---|---:|
| MAE (°C) | 1.2753 |
| RMSE (°C) | 1.7667 |
| R² | 0.9119 |
| Mean residual (°C) | 0.3417 |
| Final lambda | 0.8915 |

### Metric Calculations

Let `y` represent actual Celsius temperatures, `ŷ` predicted Celsius temperatures, `ȳ` the mean actual temperature, and `n` the number of observations.

- MAE = `Σ|y - ŷ| / n`
- RMSE = `sqrt(Σ(y - ŷ)² / n)`
- R² = `1 - Σ(y - ŷ)² / Σ(y - ȳ)²`
- Mean residual = `Σ(y - ŷ) / n`

Average absolute error: 1.28°C. Positive mean residual indicates slight underprediction. R² explains 91.19% of holdout variation.

```text
Actual vs. predicted LST (°C)
Density: · = 0, ░ = 1–2, ▒ = 3–5, ▓ = 6–10, █ = 11+
Predicted ↑
 48.0 | · · · · · · · · · · · · · ·
 46.2 | · · · · · · · · · · · · ░ ░
 44.4 | · · · · · · · · · · · ░ ░ ░
 42.6 | · · · · · · ░ · · ▒ ▒ ▒ · ·
 40.9 | · · · · · · ▒ · ░ █ ▓ ░ · ·
 39.1 | · · · · · · ▒ ░ █ ▓ ░ · · ·
 37.3 | · · · · · · ▒ █ █ ▒ ░ · · ·
 35.5 | · · · · · █ █ █ ▒ ░ · · · ·
 33.7 | · ░ · ▒ ▒ ▓ ▓ ▒ · · · · · ·
 31.9 | · · · ▒ ▒ ▒ ░ · · · · · · ·
 30.1 | · · · ▒ ▒ ▒ · · · · · · · ·
 28.4 | · ░ ░ · · · · · · · · · · ·
 26.6 | ▒ █ ░ · · · · · · · · · · ·
 24.8 | █ ▓ · · · · · · · · · · · ·
      +-----------------------------
        23                       48
                 Actual →
```

Density near the diagonal indicates agreement between actual and predicted LST.

```text
Residual distribution (°C)
Each block represents approximately 2 observations

-7 to -6 | █ 2
-6 to -5 | █ 2
-5 to -4 | █ 2
-4 to -3 | ██ 4
-3 to -2 | ████ 8
-2 to -1 | ███████████ 22
-1 to  0 | █████████████████████████████████████ 74
 0 to  1 | ██████████████████████████████████████ 75
 1 to  2 | ██████████████████████ 44
 2 to  3 | ██████████████ 28
 3 to  4 | ████ 9
 4 to  5 | ██ 3
 5 to  6 | █ 2
 6 to  7 |  0
```

Positive residuals represent underpredictions, while negative residuals represent overpredictions.

## 6. Model Parameters and Findings

The final regression output reported the following selected parameters:

| Parameter | Estimate | P-value |
|---|---:|---:|
| Tree canopy | -0.01558 | 0.02252 |
| Impervious surfaces | 0.10257 | 0.06395 |
| Lambda | 0.89147 | < 0.001 |

Tree canopy had a significant negative association with LST. Impervious surfaces had a positive but nonsignificant association at 5%. Lambda indicates strong spatial error dependence. Coefficients are standardized-input, log-target estimates, not Celsius changes.

## 7. Model Comparison and Limitations

I compared the saved holdout metrics from the SAR and SEM model artifacts. Both reported 275 observations and selected 12 neighbors.

| Model | k | Feature group | MAE (°C) | RMSE (°C) | R² |
|---|---:|---|---:|---:|---:|
| SAR | 12 | land_cover_plus_area | 1.853882 | 2.495376 | 0.824240 |
| SEM | 12 | land_cover_only | 1.275281 | 1.766718 | 0.911899 |

```text
Holdout error (°C) — shorter is better

SAR MAE                 ████████████████████████ 1.8539
SEM MAE                 ████████████████ 1.2753
SAR RMSE                ████████████████████████████████ 2.4954
SEM RMSE                ███████████████████████ 1.7667
```

```text
Holdout R² — full scale = 1.0

SAR                     ██████████████████████████ 0.8242
SEM                     █████████████████████████████ 0.9119
```

### Comparison Calculations

- MAE reduction: `(1.853882 - 1.275281) / 1.853882 × 100 = 31.21%`
- RMSE reduction: `(2.495376 - 1.766718) / 2.495376 × 100 = 29.20%`
- R² increase: `(0.911899 - 0.824240) × 100 = 8.77 percentage points`

SEM performed better on all three metrics, reducing MAE by 0.58°C. I recommend SEM based on these results, though different feature groups also may explain the improvement.

Confirm matching holdout rows and prediction protocols, including access to known training temperatures. New-scene performance may differ.

Smaller k values produced disconnected-component warnings; none were reported at k = 12 in the initial run. Extended tuning followed initial holdout evaluation but selected the same configuration by validation MAE. Original baseline comparison and application testing remain pending.

## 8. Experiment Tracking (W&B)

Nitika can extend `model_comparison.py` to log both models and tuning results in W&B. Logging is pending; SEM tuning CSV contains fold averages only.

## 9. Output Files

| File | Purpose |
|---|---|
| `sem_model.py` | Training, tuning and evaluation |
| `sem_cv_results.csv` | Final 14-configuration tuning results |
| `sem_test_predictions.csv` | Actual temperatures, predictions and residuals |
| `sem_model_artifact.joblib` | Trained model, scaler, parameters and known training data |
| `model_comparison.py` | Comparison of saved SAR and SEM metrics |
| `model_comparison.csv` | Holdout comparison results |

Run `python -u sem_model.py` from the repository folder containing `train_val_data.csv` and `test_data.csv` to reproduce the results. The script must include the extended k grid to reproduce all 14 configurations.
