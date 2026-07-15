"""
predict.py
----------
Central prediction service used by the Flask app for both single-record and
batch (CSV) predictions. Loads model artifacts once and exposes a clean
`predict_one()` / `predict_batch()` API so app.py stays thin.
"""

import io
import base64
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from utils.feature_engineering import engineer_features, select_model_features, FINAL_FEATURE_ORDER, RAW_TO_SAFE
from utils.business_logic import get_risk_level, estimate_failure_type, get_maintenance_recommendation

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# ---- Load artifacts once at import time ----
_model = joblib.load(MODELS_DIR / "best_model.pkl")
_scaler = joblib.load(MODELS_DIR / "scaler.pkl")
_feature_order = joblib.load(MODELS_DIR / "feature_order.pkl")
with open(MODELS_DIR / "model_metadata.json") as f:
    _metadata = json.load(f)

_type_map = _metadata.get("type_map", {"L": 0, "M": 1, "H": 2})

try:
    _shap_background = joblib.load(MODELS_DIR / "shap_background.pkl")
    _explainer = shap.TreeExplainer(_model)
    _SHAP_AVAILABLE = True
except Exception:
    _explainer = None
    _SHAP_AVAILABLE = False


def _build_raw_frame(record: dict) -> pd.DataFrame:
    """Turn a single input dict (from the web form or a CSV row) into a raw-schema dataframe."""
    row = {
        "Type": record["Type"],
        "Air temperature [K]": float(record["Air_temperature_K"]),
        "Process temperature [K]": float(record["Process_temperature_K"]),
        "Rotational speed [rpm]": float(record["Rotational_speed_rpm"]),
        "Torque [Nm]": float(record["Torque_Nm"]),
        "Tool wear [min]": float(record["Tool_wear_min"]),
    }
    return pd.DataFrame([row])


def _prepare_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the same encode + feature-engineering pipeline used in training."""
    df = df_raw.copy()
    df["Type"] = df["Type"].map(_type_map).fillna(1).astype(int)
    df = engineer_features(df)
    X = select_model_features(df)
    X_scaled = pd.DataFrame(_scaler.transform(X), columns=X.columns, index=X.index)
    return X_scaled


def _shap_chart_base64(X_scaled_row: pd.DataFrame) -> str:
    """Generate a base64-encoded PNG bar chart of the top SHAP feature contributions."""
    if not _SHAP_AVAILABLE:
        return ""
    shap_values = _explainer.shap_values(X_scaled_row)
    sv = shap_values[1] if isinstance(shap_values, list) else shap_values
    sv = np.array(sv).reshape(-1)

    contrib = pd.Series(sv, index=X_scaled_row.columns).sort_values(key=abs, ascending=True).tail(8)
    colors = ["#ef4444" if v > 0 else "#22c55e" for v in contrib.values]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(contrib.index, contrib.values, color=colors)
    ax.set_xlabel("SHAP value (impact on failure probability)")
    ax.set_title("Top feature contributions")
    ax.axvline(0, color="#333", linewidth=0.8)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def predict_one(record: dict) -> dict:
    """
    Run a full prediction for one machine reading.
    `record` keys: Type, Air_temperature_K, Process_temperature_K,
    Rotational_speed_rpm, Torque_Nm, Tool_wear_min
    """
    df_raw = _build_raw_frame(record)
    X_scaled = _prepare_features(df_raw)

    proba = float(_model.predict_proba(X_scaled)[0, 1])
    prediction = int(proba >= 0.5)
    confidence = float(max(proba, 1 - proba))

    risk_label, risk_color, risk_class = get_risk_level(proba)
    failure_type = estimate_failure_type(
        air_temp=float(record["Air_temperature_K"]),
        process_temp=float(record["Process_temperature_K"]),
        rot_speed=float(record["Rotational_speed_rpm"]),
        torque=float(record["Torque_Nm"]),
        tool_wear=float(record["Tool_wear_min"]),
        machine_type=record["Type"],
    ) if prediction == 1 or proba >= 0.30 else "No Failure Expected"
    recommendation = get_maintenance_recommendation(failure_type, proba)

    shap_chart = _shap_chart_base64(X_scaled)

    return {
        "failure_probability": round(proba * 100, 2),
        "prediction": "Failure" if prediction else "Healthy",
        "confidence": round(confidence * 100, 2),
        "risk_level": risk_label,
        "risk_color": risk_color,
        "risk_class": risk_class,
        "failure_type": failure_type,
        "recommendation": recommendation,
        "shap_chart": shap_chart,
        "model_name": _metadata.get("best_model_name", "Best Model"),
    }


def predict_batch(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Run predictions for a batch CSV. Expects columns matching the raw AI4I
    schema (Type, Air temperature [K], Process temperature [K],
    Rotational speed [rpm], Torque [Nm], Tool wear [min]).
    Returns the input dataframe with prediction columns appended.
    """
    df = df_raw.copy()
    X_scaled = _prepare_features(df)

    probas = _model.predict_proba(X_scaled)[:, 1]
    preds = (probas >= 0.5).astype(int)

    risk_labels, failure_types, recs = [], [], []
    for i, p in enumerate(probas):
        label, _, _ = get_risk_level(p)
        risk_labels.append(label)
        row = df.iloc[i]
        ftype = estimate_failure_type(
            air_temp=row["Air temperature [K]"],
            process_temp=row["Process temperature [K]"],
            rot_speed=row["Rotational speed [rpm]"],
            torque=row["Torque [Nm]"],
            tool_wear=row["Tool wear [min]"],
            machine_type=row["Type"],
        ) if p >= 0.30 else "No Failure Expected"
        failure_types.append(ftype)
        recs.append(get_maintenance_recommendation(ftype, p))

    df["Failure_Probability_%"] = np.round(probas * 100, 2)
    df["Prediction"] = np.where(preds == 1, "Failure", "Healthy")
    df["Risk_Level"] = risk_labels
    df["Failure_Type"] = failure_types
    df["Recommendation"] = recs
    return df
