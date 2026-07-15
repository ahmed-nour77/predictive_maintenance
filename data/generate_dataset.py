"""
generate_dataset.py
--------------------
Generates a synthetic industrial sensor dataset that mirrors the schema and
statistical behaviour of the AI4I 2020 Predictive Maintenance Dataset
(UCI ML Repository). Use this to run the full pipeline offline; swap in the
real ai4i2020.csv at any time (same column names) with zero downstream
code changes.

Run:
    python data/generate_dataset.py
Output:
    data/raw_data.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_STATE = 42
N_SAMPLES = 10000


def generate_dataset(n_samples: int = N_SAMPLES, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ---- Product type (categorical): L = Low, M = Medium, H = High quality ----
    # AI4I distribution is roughly 60% L, 30% M, 10% H
    types = rng.choice(["L", "M", "H"], size=n_samples, p=[0.6, 0.3, 0.1])

    # ---- Base sensor readings ----
    air_temp = rng.normal(300, 2, n_samples)                       # Kelvin
    process_temp = air_temp + rng.normal(10, 1, n_samples)         # Kelvin, correlated with air temp
    rotational_speed = rng.normal(1500, 180, n_samples).clip(1000, 2900)  # rpm
    torque = rng.normal(40, 10, n_samples).clip(3, 77)              # Nm
    tool_wear = rng.uniform(0, 253, n_samples)                      # minutes

    # Quality variant adds extra tool wear time on average (H machines run longer jobs)
    wear_bonus = np.select([types == "L", types == "M", types == "H"], [0, 5, 10])
    tool_wear = (tool_wear + wear_bonus).clip(0, 260)

    df = pd.DataFrame({
        "UDI": np.arange(1, n_samples + 1),
        "Product ID": [f"{t}{str(i).zfill(5)}" for t, i in zip(types, range(n_samples))],
        "Type": types,
        "Air temperature [K]": air_temp.round(2),
        "Process temperature [K]": process_temp.round(2),
        "Rotational speed [rpm]": rotational_speed.round(0).astype(int),
        "Torque [Nm]": torque.round(2),
        "Tool wear [min]": tool_wear.round(0).astype(int),
    })

    # ---- Failure-mode physics (mirrors AI4I failure logic) ----
    power = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * (2 * np.pi / 60)  # Watts
    temp_diff = df["Process temperature [K]"] - df["Air temperature [K]"]

    twf = ((df["Tool wear [min]"] > 200) & (rng.random(n_samples) < 0.35)).astype(int)
    hdf = ((temp_diff < 8.6) & (df["Rotational speed [rpm]"] < 1380)).astype(int)
    pwf = ((power < 3500) | (power > 9000)).astype(int)
    osf = (
        (df["Tool wear [min]"] * df["Torque [Nm]"] >
         np.select([types == "L", types == "M", types == "H"], [11000, 12000, 13000]))
    ).astype(int)
    rnf = (rng.random(n_samples) < 0.001).astype(int)  # purely random failures

    machine_failure = ((twf + hdf + pwf + osf + rnf) > 0).astype(int)

    df["TWF"] = twf
    df["HDF"] = hdf
    df["PWF"] = pwf
    df["OSF"] = osf
    df["RNF"] = rnf
    df["Machine failure"] = machine_failure

    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = Path(__file__).parent / "raw_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Synthetic dataset saved to {out_path}")
    print(df["Machine failure"].value_counts(normalize=True))
