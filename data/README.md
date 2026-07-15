# Dataset

## Recommended dataset: AI4I 2020 Predictive Maintenance Dataset

This project is built around the **AI4I 2020 Predictive Maintenance Dataset**,
the standard public benchmark for exactly this use case (industrial sensor
readings + machine failure labels + failure-type breakdown).

- UCI Machine Learning Repository:
  https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
- Also mirrored on Kaggle as "Machine Predictive Maintenance Classification" /
  "AI4I 2020 Predictive Maintenance Dataset"

### Columns
| Column | Description |
|---|---|
| UDI | Unique row id |
| Product ID | Product/machine id, prefix L/M/H = quality variant |
| Type | Categorical: L (low), M (medium), H (high) quality variant |
| Air temperature [K] | Sensor reading |
| Process temperature [K] | Sensor reading |
| Rotational speed [rpm] | Sensor reading |
| Torque [Nm] | Sensor reading |
| Tool wear [min] | Sensor reading (minutes of tool usage) |
| Machine failure | Target (0/1) — did the machine fail? |
| TWF | Tool Wear Failure flag |
| HDF | Heat Dissipation Failure flag |
| PWF | Power Failure flag |
| OSF | Overstrain Failure flag |
| RNF | Random Failure flag |

### How to plug in the real dataset
1. Download `ai4i2020.csv` from the link above.
2. Place it at `data/ai4i2020.csv`.
3. Run `python data/generate_dataset.py --use-real data/ai4i2020.csv` (or just
   drop the file in and skip the generator — `utils/preprocessing.py` reads
   whichever CSV is at `data/raw_data.csv`).

### No internet access right now?
This environment cannot reach Kaggle/UCI directly, so `generate_dataset.py`
creates a **synthetic dataset with the exact same schema and realistic
statistical relationships** (failures driven by high torque + low speed,
tool wear thresholds, heat dissipation, etc.) so the entire pipeline runs
end-to-end today. Swap in the real CSV any time — no code changes needed
downstream, since the schema is identical.
