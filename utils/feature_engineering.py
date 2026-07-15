"""
feature_engineering.py
-----------------------
Domain-driven feature engineering for the predictive maintenance model.
These features encode known physics of rotating machinery so tree models
and linear models alike get useful signal.

IMPORTANT: this module is imported by both the training pipeline and the
Flask inference app, so a single prediction request goes through the exact
same transformations as training data.
"""

import numpy as np
import pandas as pd

# NOTE: XGBoost/LightGBM reject feature names containing [ ] < characters,
# so the *model-facing* feature names are bracket-free. This is the single
# source of truth used by training AND the Flask inference app.
FINAL_FEATURE_ORDER = [
    "Type",
    "Air_temperature_K",
    "Process_temperature_K",
    "Rotational_speed_rpm",
    "Torque_Nm",
    "Tool_wear_min",
    "Temp_diff",
    "Power_W",
    "Wear_Torque_product",
    "Speed_Torque_ratio",
    "Temp_ratio",
]

# Maps raw AI4I column names -> sanitized model-facing names
RAW_TO_SAFE = {
    "Air temperature [K]": "Air_temperature_K",
    "Process temperature [K]": "Process_temperature_K",
    "Rotational speed [rpm]": "Rotational_speed_rpm",
    "Torque [Nm]": "Torque_Nm",
    "Tool wear [min]": "Tool_wear_min",
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw columns to safe names and add engineered features."""
    df = df.copy()
    df = df.rename(columns=RAW_TO_SAFE)

    # Temperature differential -> proxy for heat dissipation efficiency
    df["Temp_diff"] = df["Process_temperature_K"] - df["Air_temperature_K"]

    # Mechanical power (Watts) = Torque (Nm) * Angular velocity (rad/s)
    df["Power_W"] = df["Torque_Nm"] * df["Rotational_speed_rpm"] * (2 * np.pi / 60)

    # Wear x Torque interaction -> proxy for overstrain risk
    df["Wear_Torque_product"] = df["Tool_wear_min"] * df["Torque_Nm"]

    # Speed / torque ratio -> mechanical stress signature
    df["Speed_Torque_ratio"] = df["Rotational_speed_rpm"] / (df["Torque_Nm"] + 1e-3)

    # Process/air temperature ratio -> normalized thermal stress
    df["Temp_ratio"] = df["Process_temperature_K"] / df["Air_temperature_K"]

    return df


def select_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return dataframe restricted to the final ordered feature set used by the model."""
    return df[FINAL_FEATURE_ORDER]
