from flask import Flask, render_template, request, jsonify
from pathlib import Path
import json
import logging
import numpy as np
import pandas as pd

# coba pakai joblib dulu, kalau tidak ada pakai pickle
try:
    import joblib
    _USE_JOBLIB = True
except Exception:
    import pickle
    _USE_JOBLIB = False

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# =======================
# 1) Lokasi & urutan fitur
# =======================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH   = BASE_DIR / "xgb_model_eval.pkl"
SCALER_PATH  = BASE_DIR / "scaler.pkl"
ENCODER_PATH = BASE_DIR / "label_encoder.pkl"

FEATURES = [
    "Credit_History",
    "Property_Area",
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Dependents",
    "Education",
    "Gender",
    "Married",
    "Self_Employed",
]
CAT_COLS = {"Property_Area", "Dependents", "Education", "Gender", "Married", "Self_Employed"}
NUM_COLS = {"Credit_History", "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"}

THRESHOLD = 0.3  # threshold prediksi

# =======================
# 2) Load artefak (robust)
# =======================
import pickle
try:
    import joblib
except Exception:
    joblib = None

def load_any(path):
    if joblib is not None:
        try:
            return joblib.load(path)
        except Exception as e:
            app.logger.warning("joblib.load gagal untuk %s: %s", path.name, e)
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        raise RuntimeError(f"Gagal memuat {path.name} dgn joblib & pickle: {e}")

try:
    MODEL   = load_any(MODEL_PATH)
    app.logger.info("Loaded model: %s", MODEL_PATH.name)
    SCALER  = load_any(SCALER_PATH)
    app.logger.info("Loaded scaler: %s", SCALER_PATH.name)
    ENCODERS= load_any(ENCODER_PATH)
    app.logger.info("Loaded encoders: %s", ENCODER_PATH.name)
except Exception as e:
    MODEL = None
    SCALER = None
    ENCODERS = {}
    app.logger.error("Artefak tidak termuat: %s", e)

# =======================
# 3) Preprocessing
# =======================
def to_float(x, default=np.nan):
    try:
        if x is None or (isinstance(x, str) and x.strip() == ""):
            return default
        return float(x)
    except Exception:
        return default

def safe_label_transform(enc, value):
    s = str(value)
    try:
        return int(enc.transform([s])[0])
    except Exception:
        if hasattr(enc, "classes_"):
            if "Unknown" in enc.classes_:
                return int(enc.transform(["Unknown"])[0])
            return int(enc.transform([enc.classes_[0]])[0])
        return 0

def preprocess(payload: dict) -> np.ndarray:
    row = {k: payload.get(k) for k in FEATURES}
    df = pd.DataFrame([row])

    # Encode kategori
    enc_map = {}
    for col in CAT_COLS:
        if isinstance(ENCODERS, dict) and col in ENCODERS:
            enc_map[col] = safe_label_transform(ENCODERS[col], df.at[0, col])
        else:
            enc_map[col] = hash(str(df.at[0, col])) % 1000

    # Scale seluruh fitur (karena scaler di-fit pada semua kolom)
    all_map = {}
    all_vec = []
    for c in FEATURES:
        if c in CAT_COLS:
            # encode kategori untuk scaling
            all_vec.append(enc_map[c])
        else:
            all_vec.append(to_float(df.at[0, c]))
    if SCALER is not None:
        all_scaled = SCALER.transform(np.array(all_vec, dtype=float).reshape(1, -1)).ravel()
        for c, v in zip(FEATURES, all_scaled):
            all_map[c] = float(v)
    else:
        for c, v in zip(FEATURES, all_vec):
            all_map[c] = float(v)

    # Gabungkan sesuai urutan FEATURES
    out = []
    for col in FEATURES:
        out.append(all_map[col])
    return np.array(out, dtype=float).reshape(1, -1)

# =======================
# 4) Routes
# =======================
@app.route("/", methods=["GET"])
def home():
    app.logger.info("Rendering index.html from %s", app.template_folder)
    return render_template(
        "index.html",
        married_opts=["Yes","No"],
        education_opts=["Graduate","Not Graduate"],
        credit_history_opts=[0,1],
        property_area_opts=["Urban","Rural","Semiurban"],
        gender_opts=["Male","Female"],
        self_employed_opts=["Yes","No"],
        dependents_opts=["0","1","2","3+"],
    )

@app.route("/status", methods=["GET"])
def status():
    return jsonify({"status":"ok"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json(force=True)
        X = preprocess(payload)
        prob = float(MODEL.predict_proba(X)[0, 1]) if hasattr(MODEL, "predict_proba") else float(MODEL.predict(X)[0])
        # Jika probabilitas > 0, setujui
        pred = 1 if prob > 0 else 0
        label = "Approved" if pred == 1 else "Rejected"
        return jsonify({"ok": True, "prediction": label, "probability": prob})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})
    
if __name__ == "__main__":
    app.logger.info("Running file: %s", Path(__file__).resolve())
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=True)