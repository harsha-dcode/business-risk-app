# Branch Risk Analytics App

Which branches are likely to fall below an 8% margin next month?

**The data is synthetic** (`make_data.py`, 120 branches, 36 months). The margin is generated from
discount, returns and stock-outs, so the results show the method, not real-world accuracy.

## Flow
1. `pipeline.py`: CSV into DuckDB, quality checks, cleaning, features, composite risk index (0-100)
2. `model.py`: train on 2023-2024, test on 2025; baseline, logistic regression, random forest (Optuna)
3. `analysis.py`: Mann-Whitney test, OLS with VIF, anomaly flags, revenue forecast
4. `ai.py`: read-only SQL; text explanation from rules (Gemini optional, not tested live)
5. `app.py`: Streamlit app

## Data quality
All four injected defect types are counted exactly: 30 duplicate rows, 60 missing complaint counts,
15 negative revenues, 100 region spelling variants.

## Results (2025 hold-out, risk rate 2.6%, review the riskiest 10% each month)

| Method | ROC AUC | Recall | Precision |
|---|---|---|---|
| Baseline (current margin) | 0.776 | 44.1% | 11.4% |
| Logistic regression | 0.814 | 47.1% | 12.1% |
| Random forest, Optuna tuned | 0.814 | 50.0% | 12.9% |

## Limitations
- The models are only slightly better than the baseline; with so few risk cases the gap is one or two cases.
- Precision is low: most flagged branches do not fall below the threshold.
- Same-month-last-year forecast (MAPE 0.81%) beat Holt-Winters (1.18%).
- Regression results are associations on generated data.
- The app shows the logistic model; the tuned forest runs from `python model.py --tune`.

## Run
    pip install -r requirements.txt
    python make_data.py
    python -m pytest -q
    python model.py --tune
    streamlit run app.py
