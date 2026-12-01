from pathlib import Path
import joblib
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent

# Loaded the trained model artifacts
sar = joblib.load(DATA_DIR / 'sar_model_artifact.joblib')
sem = joblib.load(DATA_DIR / 'sem_model_artifact.joblib')

results = []

# Retrieved the model parameters and evaluation metrics
for name, artifact in [('SAR', sar), ('SEM', sem)]:
    metadata = artifact['metadata']
    metrics = metadata['holdout_metrics']

    results.append({
        'Model': name,
        'Neighbors': metadata['k_neighbors'],
        'Features': metadata['feature_spec'],
        'MAE': metrics['summer_mae_c'],
        'RMSE': metrics['summer_rmse_c'],
        'R2': metrics['summer_r2'],
        'Observations': metrics['count']
    })

# Compared the models based on holdout MAE
comparison = pd.DataFrame(results)
comparison = comparison.sort_values('MAE')

print(comparison.to_string(index=False))

# Calculated the percentage difference in MAE
sar_mae = comparison.loc[
    comparison['Model'] == 'SAR', 'MAE'
].iloc[0]

sem_mae = comparison.loc[
    comparison['Model'] == 'SEM', 'MAE'
].iloc[0]

improvement = ((sar_mae - sem_mae) / sar_mae) * 100

print(f'\nSEM MAE improvement over SAR: {improvement:.2f}%')

# Exported the model comparison
comparison.to_csv(
    DATA_DIR / 'model_comparison.csv',
    index=False
)