# 🏭 Predictive Maintenance System for Industrial Machines

An end-to-end machine learning system that predicts industrial machine
failures from live sensor readings, and a Flask web dashboard for plant
operators to act on those predictions.

## Project structure
```
predictive_maintenance/
├── data/
│   ├── raw_data.csv              # dataset (synthetic or real AI4I data)
│   ├── generate_dataset.py       # synthetic AI4I-style data generator
│   ├── prediction_history.jsonl  # created at runtime by the web app
│   └── README.md                 # dataset source & schema
├── models/
│   ├── best_model.pkl             # trained model (joblib)
│   ├── scaler.pkl                 # fitted StandardScaler
│   ├── feature_order.pkl          # exact feature column order
│   ├── model_metadata.json        # metrics + config
│   ├── model_comparison.csv       # all 5 models compared
│   └── shap_summary.png           # global SHAP summary plot
├── notebooks/
│   └── 01_EDA.ipynb                # full exploratory data analysis
├── static/
│   ├── css/style.css
│   ├── js/script.js
│   └── uploads/                   # batch prediction reports land here
├── templates/
│   └── index.html                  # dashboard UI
├── utils/
│   ├── preprocessing.py            # cleaning + encoding
│   ├── feature_engineering.py      # engineered features
│   ├── business_logic.py           # risk level / failure type / recommendations
│   └── predict.py                  # inference service used by app.py
├── train.py                         # full training pipeline
├── app.py                           # Flask application
├── requirements.txt
└── README.md
```

## Setup
```bash
pip install -r requirements.txt
```

## 1. Train the model
```bash
python data/generate_dataset.py   # or drop your real ai4i2020.csv in data/raw_data.csv
python train.py
```
This runs the full pipeline: cleaning → encoding → feature engineering →
SMOTE → trains Logistic Regression, Decision Tree, Random Forest, XGBoost,
LightGBM → hyperparameter tuning on the top 2 → picks the best model by
ROC-AUC → SHAP explainability → saves everything to `models/` with Joblib.

**Using a model trained elsewhere (e.g. Google Colab)?** Just drop your
`best_model.pkl`, `scaler.pkl`, `feature_order.pkl`, and
`model_metadata.json` into `models/` — the Flask app picks them up
automatically as long as the feature order matches
`utils/feature_engineering.py::FINAL_FEATURE_ORDER`.

## 2. Run the web app
```bash
python app.py
```
Open **http://127.0.0.1:5000**

### Dashboard features
- **Predict tab** — enter sensor readings (Type, temperatures, rotational
  speed, torque, tool wear) and get: failure probability on an analog
  gauge, risk level (🟢 Healthy / 🟡 Warning / 🔴 High Risk), predicted
  failure type, model confidence, a maintenance recommendation, and a
  live SHAP chart explaining the prediction.
- **Batch Upload tab** — drag & drop a CSV of many machines, see a summary
  + results table, and download the full annotated report.
- **History tab** — every prediction is logged; download any single report
  or clear the history.

## Notes on the dataset
See `data/README.md` for the AI4I 2020 dataset source, schema, and how to
plug in real data instead of the synthetic generator.

## Model versions
If you train on Colab and see `InconsistentVersionWarning` when loading
the model locally, install the exact scikit-learn version pinned in
`requirements.txt` (or match whatever Colab used) to avoid pickle
compatibility issues.
