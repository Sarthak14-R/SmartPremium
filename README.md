# 💰 SmartPremium: Predicting Insurance Premiums with Machine Learning

Predicts a customer's insurance premium from personal, financial, health and policy details.

**🔗 Live app:** _add your Streamlit Cloud link here_

## Approach
1. **EDA**: 1.2M rows, 20 features; skewed target; ~30% missing in Previous Claims & Occupation.
2. **Feature engineering**: missing-value flags, log income, claims capped at the 99th percentile, date features, feedback score.
3. **Preprocessing**: median/mode imputation, ordinal + one-hot encoding, standard scaling (ColumnTransformer).
4. **Models**: Linear Regression, Decision Tree, Random Forest, XGBoost, trained on log(premium) to optimise RMSLE.
5. **Tuning**: RandomizedSearchCV (3-fold CV) on XGBoost.
6. **MLflow**: all runs tracked; best model registered as `SmartPremiumModel`.
7. **Deployment**: Streamlit app using the full scikit-learn pipeline.

## Results (validation set, 240k rows)
| Model | RMSLE | RMSE | MAE |
|---|---|---|---|
| Baseline (constant) | 1.0964 | 941.5 | 653.6 |
| Linear Regression | 1.0877 | 937.6 | 647.8 |
| Decision Tree | 1.0484 | 921.9 | 621.9 |
| Random Forest | 1.0471 | 921.6 | 621.5 |
| **XGBoost (tuned)** ✅ | **1.0472** | 923.4 | 621.6 |

**Key findings:** whether a value is *missing* was the strongest signal (top feature: `Annual Income Missing`).
Tree models beat linear regression by ~4%, showing non-linear patterns. All models plateau near RMSLE 1.047,
the noise ceiling of this dataset.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `SmartPremium.ipynb`: full analysis with explanations
- `smartpremium_features.py`: feature engineering + preprocessing (shared by notebook and app)
- `smartpremium_model.joblib`: trained pipeline (XGBoost)
- `app.py`: Streamlit web app
