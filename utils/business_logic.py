"""
business_logic.py
------------------
Domain rules that turn a raw ML probability into something a plant manager
can act on: risk level/color, likely failure type, and a maintenance
recommendation. These mirror the physical failure logic used to generate
the training data (see data/generate_dataset.py) so explanations stay
consistent with what the model actually learned.
"""

import numpy as np


def get_risk_level(probability: float):
    """
    Map failure probability -> (label, color, css_class).
    Green = Healthy, Yellow = Warning, Red = High Risk.
    """
    if probability < 0.30:
        return "Healthy", "#22c55e", "healthy"
    elif probability < 0.60:
        return "Warning", "#eab308", "warning"
    else:
        return "High Risk", "#ef4444", "high-risk"


def estimate_failure_type(air_temp, process_temp, rot_speed, torque, tool_wear, machine_type="M"):
    """
    Heuristic failure-type classifier based on the same physical thresholds
    used to synthesize failure labels (tool wear, heat dissipation, power,
    overstrain). Returns the most likely failure mode given current readings.
    In production this would ideally be a trained multiclass model on
    historical failure-type labels.
    """
    temp_diff = process_temp - air_temp
    power = torque * rot_speed * (2 * np.pi / 60)
    wear_torque = tool_wear * torque

    osf_threshold = {"L": 11000, "M": 12000, "H": 13000}.get(machine_type, 12000)

    scores = {
        "Tool Wear Failure": max(0, (tool_wear - 180) / 70),
        "Heat Dissipation Failure": 1.0 if (temp_diff < 8.6 and rot_speed < 1380) else 0.0,
        "Power Failure": 1.0 if (power < 3500 or power > 9000) else max(0, 1 - abs(power - 6000) / 6000),
        "Overstrain Failure": max(0, (wear_torque - (osf_threshold * 0.8)) / (osf_threshold * 0.4)),
    }

    best = max(scores, key=scores.get)
    if scores[best] <= 0.05:
        return "No Immediate Failure Mode Detected"
    return best


def get_maintenance_recommendation(failure_type: str, probability: float) -> str:
    """Return an actionable maintenance recommendation for the plant team."""
    if probability < 0.30:
        return "No action required. Continue routine monitoring schedule."

    recommendations = {
        "Tool Wear Failure": "Schedule tool replacement within the next shift. Inspect cutting edge wear.",
        "Heat Dissipation Failure": "Check cooling system and airflow around the machine. Verify process/ambient temperature differential.",
        "Power Failure": "Inspect motor load and power supply. Verify torque/speed are within rated operating envelope.",
        "Overstrain Failure": "Reduce load or tool wear before continuing. Inspect for mechanical stress damage.",
        "No Immediate Failure Mode Detected": "Elevated failure probability detected without a clear dominant cause — schedule a general inspection.",
    }
    base = recommendations.get(failure_type, "Schedule a general maintenance inspection.")

    if probability >= 0.60:
        return f"URGENT: {base} Consider halting operation until inspected."
    return base
