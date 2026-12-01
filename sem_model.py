from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import eye
from scipy.sparse.linalg import spsolve
from libpysal.weights import KNN, W
from spreg import ML_Error
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Loaded the training, validation and test datasets
DATA_DIR = Path(__file__).resolve().parent
train_val = pd.read_csv(DATA_DIR / 'train_val_data.csv')
test = pd.read_csv(DATA_DIR / 'test_data.csv')
target = 'log_lst_mean_c'
assert not set(train_val['NPU']) & set(test['NPU'])

# Selected the land cover and scene date features
date_cols = sorted(c for c in train_val if c.startswith('scene_date_'))
land_cols = [
    'pct_nlcd_dev_open_21',
    'pct_nlcd_dev_low_22',
    'pct_nlcd_dev_med_23',
    'pct_nlcd_dev_high_24',
    'pct_nlcd_forest_total',
    'tree_canopy_per_sq_meter_unit',
    'impervious_surfaces_per_sq_meter_unit'
]
# Created two feature groups for tuning
feature_specs = {
    'land_cover_only': land_cols + date_cols,
    'land_cover_plus_area': ['area_sq_m'] + land_cols + date_cols
}


# Built spatial weights for each scene date
def build_weights(df, k):
    df = df.reset_index(drop=True)
    neighbors = {}
    for _, group in df.groupby('scene_date'):
        coords = group[['centroid_x', 'centroid_y']].to_numpy()
        if len(group) == 1:
            neighbors[int(group.index[0])] = []
            continue
        w_scene = KNN.from_array(coords, k=min(k, len(group) - 1),
                                 ids=group.index.tolist())
        neighbors.update(w_scene.neighbors)
    w = W(neighbors, id_order=list(range(len(df))), silence_warnings=True)
    # Standardized the spatial weights
    w.transform = 'r'
    return w


# Trained the SEM using the training data
def train_sem(df, features, k):
    # Scaled the input features
    scaler = StandardScaler()
    X = scaler.fit_transform(df[features].to_numpy())
    y = df[target].to_numpy().reshape(-1, 1)
    w = build_weights(df, k)
    model = ML_Error(y, X, w=w, method='LU', name_y=target,
                     name_x=features)
    return model, scaler


# Predicted temperatures using known training residuals
def predict_sem(model, scaler, known, unknown, features, k):
    combined = pd.concat([known, unknown], ignore_index=True)
    n_known = len(known)
    X = scaler.transform(combined[features].to_numpy())
    X = np.column_stack([np.ones(len(X)), X])
    beta = model.betas[:-1].ravel()
    lam = float(model.lam)
    mean = X @ beta

    # Calculated the spatial error precision matrix
    w = build_weights(combined, k).sparse.tocsr()
    A = eye(len(combined), format='csr') - lam * w
    Q = (A.T @ A).tocsr()
    Q_uu = Q[n_known:, n_known:]
    Q_uk = Q[n_known:, :n_known]
    # Calculated known residuals and estimated unknown residuals
    known_errors = known[target].to_numpy() - mean[:n_known]
    predicted_errors = spsolve(Q_uu, -(Q_uk @ known_errors))
    return mean[n_known:] + predicted_errors


# Converted predictions back to Celsius and calculated evaluation metrics
def evaluate(df, predictions):
    actual = df['lst_mean_c'].to_numpy()
    predicted = np.exp(predictions)
    return {
        'summer_r2': float(r2_score(actual, predicted)),
        'summer_mae_c': float(mean_absolute_error(actual, predicted)),
        'summer_rmse_c': float(np.sqrt(mean_squared_error(actual, predicted))),
        'count': len(df)
    }


# Evaluated each configuration using five-fold cross-validation
def main():
    gkf = GroupKFold(n_splits=5)
    records = []
    # Tested four neighbor sizes and both feature groups
    for k in [3, 5, 8, 12]:
        for spec, features in feature_specs.items():
            folds = []
            # Grouped the folds by NPU to prevent data leakage
            for tr_idx, va_idx in gkf.split(train_val, groups=train_val['NPU']):
                tr = train_val.iloc[tr_idx]
                va = train_val.iloc[va_idx]
                model, scaler = train_sem(tr, features, k)
                preds = predict_sem(model, scaler, tr, va, features, k)
                metrics = evaluate(va, preds)
                metrics['lambda'] = float(model.lam)
                folds.append(metrics)
            # Averaged the validation metrics across all five folds
            scores = pd.DataFrame(folds).mean()
            record = {
                'k': k, 'feature_spec': spec,
                'cv_mae_c': scores['summer_mae_c'],
                'cv_rmse_c': scores['summer_rmse_c'],
                'cv_r2': scores['summer_r2'],
                'mean_lambda': scores['lambda']
            }
            records.append(record)
            print(record, flush=True)

    # Ranked the configurations by validation MAE and exported the results
    results = pd.DataFrame(records).sort_values('cv_mae_c')
    results.to_csv(DATA_DIR / 'sem_cv_results.csv', index=False)
    # Compared the baseline with the best configuration
    baseline = results[(results.k == 5) &
                       (results.feature_spec == 'land_cover_plus_area')]
    print('\nUntuned SEM validation results:\n', baseline.to_string(index=False))
    best = results.iloc[0]
    k = int(best['k'])
    spec = best['feature_spec']
    features = feature_specs[spec]
    print('\nBest configuration:', k, spec)

    # Retrained the best model and evaluated it on the holdout test set
    model, scaler = train_sem(train_val, features, k)
    predictions = predict_sem(model, scaler, train_val, test, features, k)
    metrics = evaluate(test, predictions)
    print('\nFinal SEM holdout metrics:', metrics)
    print(model.summary)

    # Exported the actual temperatures, predictions and residuals
    output = test[['NAME', 'NPU', 'scene_date', 'lst_mean_c']].copy()
    output['predicted_lst_c'] = np.exp(predictions)
    output['residual_c'] = output['lst_mean_c'] - output['predicted_lst_c']
    output.to_csv(DATA_DIR / 'sem_test_predictions.csv', index=False)

    # Saved the model parameters and training data for future predictions
    artifact = {
        'metadata': {
            'model_name': 'Atlanta_UHI_SEM_Model',
            'k_neighbors': k, 'feature_spec': spec, 'target': target,
            'holdout_metrics': metrics, 'aic': float(model.aic),
            'log_likelihood': float(model.logll)
        },
        'best_features': features,
        'scaler': scaler,
        'betas': model.betas[:-1].ravel(),
        'lambda': float(model.lam),
        'known_data': train_val,
        'model': model
    }
    joblib.dump(artifact, DATA_DIR / 'sem_model_artifact.joblib')
    print('\nSEM artifact saved.')


if __name__ == '__main__':
    main()
