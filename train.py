"""
train.py
--------
End-to-end training pipeline for the Predictive Maintenance System.

Steps:
1. Load + clean data
2. Encode categoricals
3. Feature engineering
4. Train/test split
5. Handle class imbalance (SMOTE on training set only)
6. Train 5 candidate models
7. Hyperparameter tuning (RandomizedSearchCV) on the best-performing 2
8. Compare all models on Accuracy / Precision / Recall / F1 / ROC-AUC
9. Select the best model
10. Generate a SHAP summary plot for the selected model
11. Save model + scaler + feature list with joblib

Run:
    python train.py
"""

import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless plotting for scripts/servers
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import shap

from utils.preprocessing import load_raw_data, clean_data, encode_categorical
from utils.feature_engineering import engineer_features, select_model_features, FINAL_FEATURE_ORDER

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
MODELS_DIR = "models"


def build_dataset():
    """Load, clean, encode, and engineer features. Returns X, y, and the flag dataframe."""
    df = load_raw_data("data/raw_data.csv")
    df = clean_data(df)
    df = encode_categorical(df)
    df = engineer_features(df)

    X = select_model_features(df)
    y = df["Machine failure"]
    flags = df[["TWF", "HDF", "PWF", "OSF", "RNF"]] if "TWF" in df.columns else None
    return X, y, flags


def evaluate(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }


def main():
    print("=" * 60)
    print("STEP 1-3: Loading data, cleaning, encoding, feature engineering")
    print("=" * 60)
    X, y, _ = build_dataset()
    print(f"Final feature set ({len(FINAL_FEATURE_ORDER)}): {FINAL_FEATURE_ORDER}")
    print(f"Dataset shape: {X.shape}, Failure rate: {y.mean():.2%}")

    print("\n" + "=" * 60)
    print("STEP 4: Train/test split (stratified, 80/20)")
    print("=" * 60)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Scale numeric features (needed for Logistic Regression; harmless for trees)
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)

    print("\n" + "=" * 60)
    print("STEP 5: Handling class imbalance with SMOTE (train set only)")
    print("=" * 60)
    print(f"Before SMOTE: {y_train.value_counts().to_dict()}")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)
    print(f"After SMOTE:  {pd.Series(y_train_bal).value_counts().to_dict()}")

    print("\n" + "=" * 60)
    print("STEP 6: Training baseline models")
    print("=" * 60)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "LightGBM": LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1),
    }

    results = []
    fitted_models = {}
    for name, model in models.items():
        model.fit(X_train_bal, y_train_bal)
        fitted_models[name] = model
        res = evaluate(name, model, X_test_scaled, y_test)
        results.append(res)
        print(f"{name:20s} | Acc={res['accuracy']:.4f} Prec={res['precision']:.4f} "
              f"Rec={res['recall']:.4f} F1={res['f1_score']:.4f} AUC={res['roc_auc']:.4f}")

    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)

    print("\n" + "=" * 60)
    print("STEP 9: Hyperparameter tuning (top 2 models by ROC-AUC)")
    print("=" * 60)
    top2 = results_df.head(2)["model"].tolist()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    param_grids = {
        "Random Forest": {
            "n_estimators": [100, 200, 300, 400],
            "max_depth": [None, 6, 10, 14, 20],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        },
        "XGBoost": {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 4, 5, 6, 8],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.7, 0.8, 1.0],
        },
        "LightGBM": {
            "n_estimators": [100, 200, 300],
            "num_leaves": [15, 31, 63],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [-1, 6, 10],
        },
        "Decision Tree": {
            "max_depth": [None, 4, 6, 8, 10, 14],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        },
        "Logistic Regression": {
            "C": [0.01, 0.1, 1, 10, 100],
            "penalty": ["l2"],
            "solver": ["lbfgs"],
        },
    }

    tuned_models = {}
    for name in top2:
        base_model = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            "XGBoost": XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
            "LightGBM": LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1),
        }[name]

        search = RandomizedSearchCV(
            base_model, param_grids[name], n_iter=8, scoring="roc_auc",
            cv=3, random_state=RANDOM_STATE, n_jobs=-1, verbose=0
        )
        search.fit(X_train_bal, y_train_bal)
        tuned_models[name] = search.best_estimator_
        res = evaluate(f"{name} (Tuned)", search.best_estimator_, X_test_scaled, y_test)
        results.append(res)
        print(f"{name} best params: {search.best_params_}")
        print(f"{name} (Tuned)      | Acc={res['accuracy']:.4f} Prec={res['precision']:.4f} "
              f"Rec={res['recall']:.4f} F1={res['f1_score']:.4f} AUC={res['roc_auc']:.4f}")

    print("\n" + "=" * 60)
    print("STEP 10: Model comparison & selection")
    print("=" * 60)
    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    print(results_df.to_string(index=False))
    results_df.to_csv(f"{MODELS_DIR}/model_comparison.csv", index=False)

    best_row = results_df.iloc[0]
    best_name = best_row["model"].replace(" (Tuned)", "")
    best_model = tuned_models.get(best_name, fitted_models.get(best_name))
    if best_model is None:
        best_model = fitted_models[best_name]
    print(f"\n>>> BEST MODEL SELECTED: {best_row['model']} (ROC-AUC={best_row['roc_auc']}) <<<")

    print("\n" + "=" * 60)
    print("STEP 11: SHAP explainability")
    print("=" * 60)
    try:
        if "Logistic" in best_name:
            explainer = shap.LinearExplainer(best_model, X_train_bal)
        else:
            explainer = shap.TreeExplainer(best_model)
        shap_values = explainer.shap_values(X_test_scaled.iloc[:200])
        sv = shap_values[1] if isinstance(shap_values, list) else shap_values

        plt.figure()
        shap.summary_plot(sv, X_test_scaled.iloc[:200], show=False)
        plt.tight_layout()
        plt.savefig(f"{MODELS_DIR}/shap_summary.png", dpi=150)
        plt.close()
        print(f"SHAP summary plot saved to {MODELS_DIR}/shap_summary.png")

        # Save a background sample for the Flask app's live SHAP explanations
        joblib.dump(X_train_bal.sample(min(200, len(X_train_bal)), random_state=RANDOM_STATE),
                    f"{MODELS_DIR}/shap_background.pkl")
    except Exception as e:
        print(f"SHAP explanation skipped due to: {e}")

    print("\n" + "=" * 60)
    print("STEP 12: Saving model artifacts with Joblib")
    print("=" * 60)
    joblib.dump(best_model, f"{MODELS_DIR}/best_model.pkl")
    joblib.dump(scaler, f"{MODELS_DIR}/scaler.pkl")
    joblib.dump(FINAL_FEATURE_ORDER, f"{MODELS_DIR}/feature_order.pkl")

    meta = {
        "best_model_name": best_row["model"],
        "metrics": best_row.to_dict(),
        "feature_order": FINAL_FEATURE_ORDER,
        "type_map": {"L": 0, "M": 1, "H": 2},
    }
    with open(f"{MODELS_DIR}/model_metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)

    print(f"Saved: {MODELS_DIR}/best_model.pkl, scaler.pkl, feature_order.pkl, model_metadata.json")
    print("\nTraining pipeline complete.")


if __name__ == "__main__":
    main()
