# Customer Churn Prediction — Model Report

## 1. Objective
Predict which customers are likely to churn (cancel their subscription) using account, billing, and service-usage attributes, so retention efforts can be targeted at the highest-risk customers.

## 2. Data
A 2,000-row synthetic telco-style dataset was generated with realistic churn drivers: tenure, monthly/total charges, contract type, internet service, tech support, payment method, support-call volume, dependents, and senior-citizen status. Churn was simulated from a logistic risk function (short tenure, month-to-month contracts, high support-call volume, fiber service without tech support, and electronic-check payment all raise risk) plus random noise, giving an overall churn rate of **15.1%** — a realistic, moderately imbalanced target. The same pipeline runs unchanged on a real churn export; only the data-loading step would change.

## 3. Methodology
- **Preprocessing:** numeric features standardized (`StandardScaler`); categorical features one-hot encoded (`OneHotEncoder`, first level dropped). Both are wrapped inside a `ColumnTransformer` + `Pipeline` per model so scaling/encoding are refit inside every cross-validation fold — no data leakage.
- **Split:** stratified 80/20 train/test split (1,600 / 400 rows), preserving the 15% churn rate in both sets.
- **Cross-validation:** 5-fold stratified CV on the training set only, scored on accuracy, precision, recall, F1, and ROC-AUC.
- **Models compared:**
  1. **Logistic Regression** (linear baseline, `class_weight="balanced"`)
  2. **Random Forest** (300 trees, depth 8, `class_weight="balanced"`)
  3. **Gradient Boosting** (default sklearn settings)

  Class weighting was applied to Logistic Regression and Random Forest to counteract the 15%/85% class imbalance, which meaningfully improves recall on the minority (churn) class at a modest accuracy cost.

## 4. Cross-Validation Results (training set, 5-fold mean ± std)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.673 ± 0.024 | 0.275 ± 0.025 | **0.707 ± 0.052** | 0.396 ± 0.032 | **0.772 ± 0.027** |
| Random Forest | 0.784 ± 0.019 | 0.321 ± 0.053 | 0.380 ± 0.067 | 0.347 ± 0.058 | 0.740 ± 0.035 |
| Gradient Boosting | **0.842 ± 0.005** | 0.419 ± 0.094 | 0.116 ± 0.036 | 0.179 ± 0.048 | 0.732 ± 0.035 |

## 5. Held-Out Test Set Results (400 customers, untouched during CV)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.648 | 0.242 | **0.633** | 0.350 | **0.716** |
| Random Forest | 0.795 | 0.338 | 0.383 | **0.359** | 0.693 |
| Gradient Boosting | **0.845** | **0.417** | 0.083 | 0.139 | 0.703 |

Confusion matrix for the top ROC-AUC model (Logistic Regression), on the 400-row test set: 221 true negatives, 119 false positives, 22 false negatives, 38 true positives.

## 6. Model Selection

There is no single "best" model here — the right pick depends on the retention program's cost structure:

- **If the priority is catching as many likely churners as possible** (e.g., a cheap, automated retention email), **Logistic Regression** is the best choice: highest recall (63%) and highest ROC-AUC (0.72), meaning it ranks at-risk customers most reliably, even though its raw accuracy is lower because it flags more customers overall.
- **If the priority is a balanced flag with fewer false alarms** (e.g., a costlier phone-call retention outreach), **Random Forest** offers the best F1 (0.36) and a much stronger accuracy (0.80) than Logistic Regression, with only a modest recall trade-off.
- **Gradient Boosting** achieved the highest accuracy (0.85) but very low recall (8%) without class weighting — it minimizes overall error by mostly predicting "stays," which misses the majority of actual churners and is a poor fit for a churn-detection use case where missing a churner is costlier than a false alarm.

**Recommendation:** deploy **Random Forest** as the primary churn-risk score for balanced day-to-day triage, and consider **Logistic Regression's** probability output as a secondary "wide net" for low-cost outreach campaigns where higher recall is worth more false positives.

## 7. Key Churn Drivers (Random Forest feature importance)
1. **Tenure (months)** — by far the strongest signal; newer customers churn more.
2. **Total charges** and **monthly charges** — higher lifetime/recurring spend correlates with churn risk.
3. **Number of support calls** — frequent support contact is a leading indicator.
4. **Two-year contract** — strongly protective against churn.
5. **Tech support subscription** and **fiber-optic service** — service-mix effects.

These point to concrete retention levers: proactively offering contract upgrades or tech-support bundles to new, high-usage, or high-support-call customers.

## 8. Limitations
- Data is synthetic; a production model should be retrained on real historical churn records before deployment.
- No hyperparameter tuning (e.g., grid/random search) was performed — this is a first-pass model comparison, not a fully tuned production model.
- Precision is currently low across all models (24–42%), meaning a meaningful share of flagged customers will not actually churn; retention-offer costs should be weighed against this before scaling outreach.

## 9. Files
- `churn_classification.ipynb` — full executed notebook (code, plots, metrics)
- `churn_data.csv` — the generated dataset
- `figures/` — all plots (class balance, correlation heatmap, CV comparison, ROC curves, confusion matrix, feature importance)
- `results.json` — all metrics in machine-readable form
