"""
preprocessing.py
-----------------
Data cleaning + categorical encoding utilities shared by the training
pipeline and the Flask app (so train/serve stay consistent).
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

RAW_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

TYPE_MAP = {"L": 0, "M": 1, "H": 2}  # ordinal: quality variant Low < Medium < High


def load_raw_data(path: str) -> pd.DataFrame:
    """Load the raw CSV dataset."""
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning:
    - drop identifier columns not useful for modelling
    - drop exact duplicate rows
    - handle missing values (median for numeric, mode for categorical)
    - clip physically impossible sensor values
    """
    df = df.copy()

    # Drop ID columns (not predictive, would leak/overfit)
    for col in ["UDI", "Product ID"]:
        if col in df.columns:
            df = df.drop(columns=col)

    # Drop exact duplicates
    df = df.drop_duplicates()

    # Fill missing numeric values with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Fill missing categorical values with mode
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    # Physical sanity bounds (guards against sensor glitches / bad manual input)
    df["Rotational speed [rpm]"] = df["Rotational speed [rpm]"].clip(0, 5000)
    df["Torque [Nm]"] = df["Torque [Nm]"].clip(0, 200)
    df["Tool wear [min]"] = df["Tool wear [min]"].clip(0, 300)

    return df


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """Encode the 'Type' categorical column using a fixed ordinal mapping."""
    df = df.copy()
    if "Type" in df.columns:
        df["Type"] = df["Type"].map(TYPE_MAP).fillna(1).astype(int)
    return df


def get_failure_type(row) -> str:
    """
    Derive a human-readable failure type from the binary failure-mode flags.
    Used for the Flask app's 'Failure type' output.
    """
    if row.get("TWF", 0) == 1:
        return "Tool Wear Failure"
    if row.get("HDF", 0) == 1:
        return "Heat Dissipation Failure"
    if row.get("PWF", 0) == 1:
        return "Power Failure"
    if row.get("OSF", 0) == 1:
        return "Overstrain Failure"
    if row.get("RNF", 0) == 1:
        return "Random Failure"
    return "No Failure"
