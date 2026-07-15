"""
app.py
------
Flask web application for the Predictive Maintenance System.

Routes:
    GET  /                    Dashboard (form, results, history, batch upload)
    POST /predict              Single-record prediction (JSON)
    POST /batch_predict        Batch CSV upload -> predictions table (JSON)
    GET  /download_batch       Download the last batch prediction report (CSV)
    GET  /download_single/<id> Download a single prediction report (CSV)
    GET  /history               Return prediction history (JSON)
    POST /history/clear         Clear prediction history
"""

import io
import json
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file, session

from utils.predict import predict_one, predict_batch, _metadata

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
HISTORY_FILE = DATA_DIR / "prediction_history.jsonl"
LAST_BATCH_FILE = BASE_DIR / "static" / "uploads" / "last_batch_result.csv"

app = Flask(__name__)
app.secret_key = "predictive-maintenance-dev-secret"  # fine for local/dev use


# ---------------------------------------------------------------- helpers
def _append_history(record: dict):
    DATA_DIR.mkdir(exist_ok=True)
    record["id"] = str(uuid.uuid4())[:8]
    record["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(HISTORY_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")
    return record


def _read_history(limit: int = 50):
    if not HISTORY_FILE.exists():
        return []
    with open(HISTORY_FILE) as f:
        lines = f.readlines()
    records = [json.loads(l) for l in lines[-limit:]]
    return list(reversed(records))


# ---------------------------------------------------------------- routes
@app.route("/")
def dashboard():
    return render_template(
        "index.html",
        model_name=_metadata.get("best_model_name", "ML Model"),
        model_metrics=_metadata.get("metrics", {}),
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(force=True)
        record = {
            "Type": payload["type"],
            "Air_temperature_K": payload["air_temp"],
            "Process_temperature_K": payload["process_temp"],
            "Rotational_speed_rpm": payload["rot_speed"],
            "Torque_Nm": payload["torque"],
            "Tool_wear_min": payload["tool_wear"],
        }
        result = predict_one(record)

        history_entry = _append_history({
            "type": record["Type"],
            "air_temp": record["Air_temperature_K"],
            "process_temp": record["Process_temperature_K"],
            "rot_speed": record["Rotational_speed_rpm"],
            "torque": record["Torque_Nm"],
            "tool_wear": record["Tool_wear_min"],
            "failure_probability": result["failure_probability"],
            "prediction": result["prediction"],
            "risk_level": result["risk_level"],
            "failure_type": result["failure_type"],
        })
        result["history_id"] = history_entry["id"]
        result["timestamp"] = history_entry["timestamp"]
        return jsonify({"success": True, "result": result})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/batch_predict", methods=["POST"])
def batch_predict():
    try:
        file = request.files.get("csv_file")
        if file is None or file.filename == "":
            return jsonify({"success": False, "error": "No file uploaded."}), 400

        df_raw = pd.read_csv(file)
        required_cols = {"Type", "Air temperature [K]", "Process temperature [K]",
                          "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"}
        missing = required_cols - set(df_raw.columns)
        if missing:
            return jsonify({
                "success": False,
                "error": f"CSV is missing required columns: {', '.join(sorted(missing))}"
            }), 400

        df_result = predict_batch(df_raw)

        (BASE_DIR / "static" / "uploads").mkdir(parents=True, exist_ok=True)
        df_result.to_csv(LAST_BATCH_FILE, index=False)

        summary = {
            "total_rows": int(len(df_result)),
            "predicted_failures": int((df_result["Prediction"] == "Failure").sum()),
            "high_risk_count": int((df_result["Risk_Level"] == "High Risk").sum()),
            "warning_count": int((df_result["Risk_Level"] == "Warning").sum()),
            "healthy_count": int((df_result["Risk_Level"] == "Healthy").sum()),
        }

        preview_cols = ["Type", "Air temperature [K]", "Process temperature [K]",
                         "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
                         "Failure_Probability_%", "Prediction", "Risk_Level", "Failure_Type"]
        preview = df_result[preview_cols].head(100).to_dict(orient="records")

        return jsonify({"success": True, "summary": summary, "preview": preview})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/download_batch")
def download_batch():
    if not LAST_BATCH_FILE.exists():
        return jsonify({"error": "No batch report available yet."}), 404
    return send_file(
        LAST_BATCH_FILE,
        as_attachment=True,
        download_name=f"batch_prediction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mimetype="text/csv",
    )


@app.route("/download_single/<history_id>")
def download_single(history_id):
    records = _read_history(limit=1000)
    match = next((r for r in records if r["id"] == history_id), None)
    if not match:
        return jsonify({"error": "Prediction not found."}), 404

    buf = io.StringIO()
    pd.DataFrame([match]).to_csv(buf, index=False)
    buf.seek(0)
    mem = io.BytesIO(buf.getvalue().encode("utf-8"))
    return send_file(
        mem,
        as_attachment=True,
        download_name=f"prediction_report_{history_id}.csv",
        mimetype="text/csv",
    )


@app.route("/history")
def history():
    return jsonify({"success": True, "history": _read_history()})


@app.route("/history/clear", methods=["POST"])
def clear_history():
    if HISTORY_FILE.exists():
        HISTORY_FILE.unlink()
    return jsonify({"success": True})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
