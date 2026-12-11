"""
Customer Churn Prediction
Run from the project root:
    python customer_churn.py

Expected dataset:
    data/WA_Fn-UseC_-Telco-Customer-Churn.csv
"""

from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay
)
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score,
    RandomizedSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_DIR = ROOT / "models"
FIGURE_DIR = ROOT / "reports" / "figures"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Put WA_Fn-UseC_-Telco-Customer-Churn.csv inside the data/ folder."
        )

    df = pd.read_csv(DATA_PATH)

    required = {"Churn"}
    if not required.issubset(df.columns):
        raise ValueError("Dataset must contain a 'Churn' target column.")

    # TotalCharges can contain blank strings; convert them to numeric NaN.
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Remove identifier: it does not represent a useful customer behavior feature.
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    df = df.dropna(subset=["Churn"])
    df["Churn"] = df["Churn"].astype(int)
    return df


def make_preprocessor(X):
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])


def evaluate_model(name, model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1-score": f1_score(y_test, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    }


def main():
    print("\n--- DATA LOADING ---")
    df = load_data()
    print(f"Dataset shape: {df.shape}")
    print("\nChurn distribution:")
    print(df["Churn"].value_counts().rename(index={0: "No", 1: "Yes"}))
    print("\nMissing values:")
    print(df.isnull().sum())

    # Exploratory Data Analysis
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Churn")
    plt.title("Customer Churn Distribution (0 = No, 1 = Yes)")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "churn_distribution.png", dpi=150)
    plt.close()

    if "tenure" in df.columns:
        plt.figure(figsize=(7, 4))
        sns.histplot(data=df, x="tenure", hue="Churn", bins=30,
                     multiple="stack", kde=False)
        plt.title("Tenure Distribution by Churn")
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / "tenure_by_churn.png", dpi=150)
        plt.close()

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        )
    }

    # XGBoost is optional; the project still runs if it is not installed.
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=RANDOM_STATE,
            n_jobs=-1
        )
    except ImportError:
        print("\nXGBoost is not installed; skipping XGBoost.")
        print("Install it with: pip install xgboost")

    results = []
    fitted_models = {}

    print("\n--- MODEL TRAINING & EVALUATION ---")
    for name, classifier in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", make_preprocessor(X_train)),
            ("classifier", classifier)
        ])
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline
        results.append(evaluate_model(name, pipeline, X_test, y_test))
        print(f"Trained: {name}")

    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
    print("\nModel comparison:")
    print(results_df.to_string(index=False))
    results_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    # Cross-validation for the best baseline model (selected by test ROC-AUC
    # for this compact portfolio workflow; report this selection transparently).
    best_baseline_name = results_df.iloc[0]["Model"]
    best_baseline = fitted_models[best_baseline_name]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(
        best_baseline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
    )
    print(f"\n{best_baseline_name} 5-fold CV ROC-AUC: "
          f"{cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # Hyperparameter tuning for Random Forest.
    rf_pipeline = Pipeline(steps=[
        ("preprocessor", make_preprocessor(X_train)),
        ("classifier", RandomForestClassifier(
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ))
    ])
    param_distributions = {
        "classifier__n_estimators": [200, 300, 500],
        "classifier__max_depth": [None, 8, 12, 20],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4]
    }
    search = RandomizedSearchCV(
        rf_pipeline,
        param_distributions=param_distributions,
        n_iter=12,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0
    )
    print("\n--- RANDOM FOREST HYPERPARAMETER TUNING ---")
    search.fit(X_train, y_train)
    tuned_rf = search.best_estimator_
    print("Best parameters:", search.best_params_)
    print(f"Best CV ROC-AUC: {search.best_score_:.4f}")

    tuned_result = evaluate_model("Tuned Random Forest", tuned_rf, X_test, y_test)
    results_df = pd.concat([results_df, pd.DataFrame([tuned_result])],
                           ignore_index=True)
    results_df = results_df.sort_values("ROC-AUC", ascending=False)
    results_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    # Choose final model based on held-out test ROC-AUC.
    final_name = results_df.iloc[0]["Model"]
    if final_name == "Tuned Random Forest":
        final_model = tuned_rf
    else:
        final_model = fitted_models[final_name]

    final_predictions = final_model.predict(X_test)
    final_probabilities = final_model.predict_proba(X_test)[:, 1]

    print(f"\n--- FINAL MODEL: {final_name} ---")
    print(classification_report(
        y_test, final_predictions, target_names=["No Churn", "Churn"]
    ))
    print("ROC-AUC:", round(roc_auc_score(y_test, final_probabilities), 4))

    ConfusionMatrixDisplay.from_predictions(
        y_test, final_predictions, display_labels=["No Churn", "Churn"],
        cmap="Blues"
    )
    plt.title(f"Confusion Matrix - {final_name}")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    RocCurveDisplay.from_predictions(y_test, final_probabilities)
    plt.title(f"ROC Curve - {final_name}")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "roc_curve.png", dpi=150)
    plt.close()

    joblib.dump(final_model, MODEL_DIR / "churn_model.joblib")
    joblib.dump(list(X.columns), MODEL_DIR / "feature_columns.joblib")

    print("\nSaved:")
    print(f"- {MODEL_DIR / 'churn_model.joblib'}")
    print(f"- {REPORT_DIR / 'model_comparison.csv'}")
    print(f"- Figures: {FIGURE_DIR}")
    print("\nProject pipeline completed.")


if __name__ == "__main__":
    main()
