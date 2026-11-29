# Diabetes Prediction using Logistic Regression (Minor Project 3)

Predicts whether a patient has diabetes (`Outcome`: 0 = no, 1 = yes) from the Pima Indians Diabetes Database (Kaggle).

## Files
| File | What it is |
|---|---|
| `Diabetes Logistic Regression.ipynb` | Executed notebook with all outputs and graphs |
| `Diabetes Summary Report.pdf` | One-page summary report |
| `requirements.txt` | Python packages needed |

## Approach
1. Load the dataset (the notebook downloads it automatically; a local `diabetes.csv` is used if present)
2. Inspect data and class balance
3. Replace invalid zeros (Glucose, BloodPressure, SkinThickness, Insulin, BMI) with missing values
4. Stratified 80/20 train-test split (`random_state=42`)
5. Pipeline: median imputation, StandardScaler, Logistic Regression with `class_weight='balanced'`
6. Evaluate and interpret coefficients

## Results (test set, 154 samples)
| Metric | Result |
|---|---|
| Accuracy | 0.734 |
| Precision | 0.603 |
| Recall | 0.704 |
| F1-score | 0.650 |
| ROC-AUC | 0.813 |

Confusion matrix: TN = 75, FP = 25, FN = 16, TP = 38.
Glucose and BMI have the strongest positive coefficients.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook "Diabetes Logistic Regression.ipynb"
```
No dataset upload needed; run all cells.

## Limitation
Small historical dataset from a specific population. Suitable for learning classification concepts, not for medical diagnosis.
