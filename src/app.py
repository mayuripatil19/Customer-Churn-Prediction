from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "churn_model.joblib"
app = Flask(__name__)

@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_ready": MODEL_PATH.exists()})

@app.post("/predict")
def predict():
    if not MODEL_PATH.exists():
        return jsonify({"error": "Model not found. Run `python src/train.py` first."}), 503
    payload = request.get_json(silent=True)
    required = ["tenure_months", "monthly_charges", "support_tickets_last_3_months",
                "contract_type", "payment_method"]
    if not isinstance(payload, dict) or any(k not in payload for k in required):
        return jsonify({"error": f"JSON body must include: {', '.join(required)}"}), 400
    try:
        sample = pd.DataFrame([{k: payload[k] for k in required}])
        prediction = joblib.load(MODEL_PATH).predict(sample)[0]
        return jsonify({"predicted_churn": prediction})
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400

if __name__ == "__main__":
    app.run(debug=True)
