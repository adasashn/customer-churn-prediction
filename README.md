# Customer Churn Prediction

An end-to-end machine learning project that predicts whether a telecom customer is likely to leave the service using the IBM Telco Customer Churn dataset.

## Problem
Customer churn is costly for subscription-based businesses. This project builds classification models to identify customers who may cancel their subscriptions.

## Dataset
Download the **Telco Customer Churn** CSV dataset from Kaggle:

https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Place the file named `WA_Fn-UseC_-Telco-Customer-Churn.csv` inside the `data/` directory.

Do not commit the dataset if its license or sharing terms do not permit redistribution.

## Project workflow
1. Data loading and understanding
2. Exploratory data analysis (EDA)
3. Data preprocessing:
   - Convert `TotalCharges` to numeric (invalid/blank values become missing)
   - Median imputation for numeric columns
   - Most-frequent imputation for categorical columns
   - One-hot encoding for categorical variables
   - Standard scaling for numeric variables
4. Train/test split with stratification
5. Model training:
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - XGBoost (optional; skipped if not installed)
6. Evaluation:
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - ROC-AUC
   - Confusion matrix and ROC curve
7. Model improvement:
   - 5-fold stratified cross-validation
   - RandomizedSearchCV for Random Forest
8. Save the final model and run a Streamlit demo

## Installation

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Run training

From the project root:

```bash
python customer_churn.py
```

Outputs:
- `reports/model_comparison.csv`
- `reports/figures/`
- `models/churn_model.joblib`

## Run the demo app

After training:

```bash
streamlit run app.py
```


## Important notes
- The target is `Churn` (`Yes` = 1, `No` = 0).
- `customerID` is removed because it is an identifier rather than a behavioral predictor.
- Preprocessing is inside scikit-learn Pipelines, so imputers, encoders, and scalers are fitted on training data only, helping prevent data leakage.
- The held-out test set is used for final comparison in this compact demo. For a rigorous study, model selection and hyperparameter tuning should be completed using training data and cross-validation, with the test set reserved for one final evaluation.
- Threshold 0.5 is used in the demo; business decisions may require threshold tuning based on the relative cost of false negatives and false positives.

## Limitations
This project is an educational portfolio project. Results depend on the dataset, split, features, and model settings. Predictions should not be treated as certain outcomes or used as the sole basis for customer decisions.
