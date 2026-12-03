# Lending Club Loan Default Prediction

Classification models that predict whether a Lending Club loan will be repaid or charged off, built on about 38K historical loans. The main finding is that high overall accuracy hid weak default detection on imbalanced data.

## What it does
Given a loan's terms and the borrower's profile, the models predict `loan_status`: `Fully Paid` or `Charged Off`.

## Approach
1. **Cleaning:** removed stray symbols and text from `emp_length`, `revol_util`, `term` and `int_rate`; filled missing values with medians; dropped identifiers and fields not known at approval time (`installment`, `last_pymnt_amnt`).
2. **EDA:** loan status, term, grade, purpose, loan amount and income distributions; bivariate views against loan status; correlation heatmap and pair plot.
3. **Preparation:** label and one-hot encoding, 80/20 train-test split, SMOTE on the training set only, MinMax scaling.
4. **Models:** Logistic Regression (with threshold tuning), KNN, Decision Tree, Random Forest and XGBoost, each tuned with cross-validated search.

## Key findings
- 85% of loans are Fully Paid and 15% Charged Off (38,770 loans).
- Tuned XGBoost scores best overall (accuracy 0.848, F1 0.918, AUC 0.688), but those scores are for the **Fully Paid** class. Its accuracy is about the same as always predicting Fully Paid (0.849).
- On the **Charged Off** class, XGBoost catches about 1% of defaults. Models that flag more defaults produce many false alarms:

| Model (Charged Off class) | Precision | Recall | F1 |
|---|---|---|---|
| Logistic Regression (optimal threshold) | 0.22 | 0.57 | 0.31 |
| KNN | 0.19 | 0.79 | 0.30 |
| Decision Tree | 0.20 | 0.80 | 0.32 |
| Random Forest | 0.32 | 0.05 | 0.09 |
| XGBoost | 0.35 | 0.01 | 0.01 |

- Best AUC across all models is 0.69, so these features separate defaults only weakly.

## Tech
Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, imbalanced-learn (SMOTE), XGBoost

## Run it
1. Open the notebook in Google Colab.
2. Upload the loan dataset as `loans.csv` (not included in this repo).
3. Run the cells in order.

## Limitations and next steps
- Thresholds for Logistic Regression, KNN and Decision Tree were chosen on the test set.
- SMOTE was applied before cross-validation, which can inflate cross-validation scores.
- `annual_inc` was binned into quartile labels and label-encoded alphabetically, which loses its order.
- Next: stratified cross-validation with SMOTE inside a pipeline, threshold selection on a validation set, precision-recall curves, and feature importance.

## License
Shared for portfolio purposes. All rights reserved.
