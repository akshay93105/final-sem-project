import os
import time
import uuid
import pickle
import logging
import numpy as np

from flask import Flask, request, jsonify
import shap

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt = "%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

MODEL_PATH     = os.getenv("MODEL_PATH",  "fraud_model.pkl")
SCALER_PATH    = os.getenv("SCALER_PATH", "scaler.pkl")
NUM_FEATURES   = 30
PORT           = int(os.getenv("PORT", 5000))
DEBUG          = os.getenv("FLASK_ENV", "production") == "development"
TOP_N_FEATURES = 5

# ── Banking domain labels for PCA features ────────────────────────────────────

FEATURE_DOMAIN_LABELS = {
    "Time"  : "Transaction Timing Pattern",
    "V1"    : "Merchant Category Behaviour",
    "V2"    : "Transaction Frequency Pattern",
    "V3"    : "Card Usage Velocity",
    "V4"    : "Geographic Consistency",
    "V5"    : "Spending Category Deviation",
    "V6"    : "Card Present / CNP Indicator",
    "V7"    : "Transaction Hour Anomaly",
    "V8"    : "Account Age Signal",
    "V9"    : "Network Routing Pattern",
    "V10"   : "Counterparty Risk Signal",
    "V11"   : "Authentication Method Score",
    "V12"   : "Billing Address Match",
    "V13"   : "Device Fingerprint Consistency",
    "V14"   : "Geographic Velocity Anomaly",
    "V15"   : "Session Behaviour Pattern",
    "V16"   : "Chargeback History Signal",
    "V17"   : "Cross-Channel Activity",
    "V18"   : "Merchant Fraud Rate",
    "V19"   : "Customer Segment Deviation",
    "V20"   : "Amount-to-Limit Ratio",
    "V21"   : "Recent Decline Rate",
    "V22"   : "International Transaction Flag",
    "V23"   : "Velocity Check (1 hour)",
    "V24"   : "Velocity Check (24 hours)",
    "V25"   : "Terminal Risk Score",
    "V26"   : "Currency Mismatch Indicator",
    "V27"   : "3DS Authentication Result",
    "V28"   : "Issuer Response Pattern",
    "Amount": "Transaction Amount",
}

# ── Flask App ─────────────────────────────────────────────────────────────────

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False


# ── Singleton Registry ────────────────────────────────────────────────────────

class ModelRegistry:
    
    _bundle        = None
    _scaler        = None
    _explainer     = None
    _feature_names = None

    @classmethod
    def load(cls):
        if cls._bundle is not None:
            return

        # ── Model ─────────────────────────────────────────────────────────────
        log.info("Loading model from '%s' ...", MODEL_PATH)
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"'{MODEL_PATH}' not found. Run train_model.py first."
            )
        with open(MODEL_PATH, "rb") as f:
            cls._bundle = pickle.load(f)

        cls._feature_names = cls._bundle.get(
            "features",
            ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
        )
        log.info(
            "Model v%s loaded | best_iteration=%s",
            cls._bundle.get("version", "?"),
            getattr(cls._bundle["model"], "best_iteration", "N/A"),
        )

        # ── Scaler ────────────────────────────────────────────────────────────
        if os.path.exists(SCALER_PATH):
            with open(SCALER_PATH, "rb") as f:
                cls._scaler = pickle.load(f)
            n_cols = getattr(cls._scaler, "n_features_in_", "?")
            log.info("Scaler loaded | n_features_in_=%s (expected 2)", n_cols)
            if n_cols != 2:
                raise RuntimeError(
                    f"Scaler was fit on {n_cols} column(s) but app expects 2 "
                    "[Time, Amount]. Please retrain with the latest train_model.py."
                )
        else:
            log.warning("Scaler '%s' not found — features will NOT be scaled.", SCALER_PATH)

        # ── SHAP TreeExplainer ────────────────────────────────────────────────
        log.info("Initialising SHAP TreeExplainer with probability output...")
       
        background_data = np.zeros((1, NUM_FEATURES)) 
        
        cls._explainer = shap.TreeExplainer(
            cls._bundle["model"],
            data=background_data,           # Added this
            feature_perturbation="interventional", # Added this
            model_output="probability",
        )
        log.info("SHAP ready.")

    # ── Preprocessing ─────────────────────────────────────────────────────────

    @classmethod
    def _preprocess(cls, raw_features: list) -> np.ndarray:
        
        arr = np.array(raw_features, dtype=np.float64).reshape(1, -1)

        # Step 1 — log1p on Amount (col 29)  [must happen BEFORE scaler]
        arr[0, 29] = np.log1p(max(arr[0, 29], 0.0))   # guard against negatives

        # Step 2 — StandardScaler on [Time, Amount] together (shape 1×2)
        if cls._scaler is not None:
            arr[0, [0, 29]] = cls._scaler.transform(arr[:, [0, 29]]).ravel()

        return arr

    # ── Public: fast inference ────────────────────────────────────────────────

    @classmethod
    def predict_proba(cls, features: list) -> float:
        arr   = cls._preprocess(features)
        proba = cls._bundle["model"].predict_proba(arr)[0, 1]
        return float(proba)

    # ── Public: inference + SHAP ──────────────────────────────────────────────

    @classmethod
    def predict_with_shap(cls, features: list) -> tuple:
        arr   = cls._preprocess(features)
        proba = cls._bundle["model"].predict_proba(arr)[0, 1]

        # SHAP values — TreeExplainer with model_output="probability"
        # returns contributions in probability space for each feature.
        shap_vals = cls._explainer.shap_values(arr)

        # Older SHAP returns [class0, class1]; newer returns single array
        if isinstance(shap_vals, list):
            sv = np.array(shap_vals[1][0])
        else:
            sv = np.array(shap_vals[0])

        # Base value (model's average fraud probability across training data)
        ev = cls._explainer.expected_value
        base_value = float(ev[1] if isinstance(ev, (list, np.ndarray)) else ev)

        shap_map = {
            name: round(float(v), 6)
            for name, v in zip(cls._feature_names, sv)
        }

        top_drivers = sorted(shap_map.items(), key=lambda x: abs(x[1]), reverse=True)[:TOP_N_FEATURES]

        shap_detail = {
            "base_value" : round(base_value, 6),
            "shap_values": shap_map,
            "top_drivers": [
                {
                    "feature"      : fname,
                    "domain_label" : FEATURE_DOMAIN_LABELS.get(fname, fname),
                    "shap_value"   : fval,
                    "direction"    : "INCREASES_FRAUD_RISK" if fval > 0 else "DECREASES_FRAUD_RISK",
                    "impact"       : "HIGH" if abs(fval) > 0.1 else ("MEDIUM" if abs(fval) > 0.03 else "LOW"),
                }
                for fname, fval in top_drivers
            ],
        }
        return float(proba), shap_detail

    @classmethod
    def threshold(cls):
        return float(cls._bundle.get("threshold", 0.5))

    @classmethod
    def feature_names(cls):
        return cls._feature_names


# ── Helpers ───────────────────────────────────────────────────────────────────

def validate_request(payload):
    if "features" not in payload:
        return None, "Missing required key: 'features'"
    features = payload["features"]
    if not isinstance(features, (list, tuple)):
        return None, f"'features' must be an array, got {type(features).__name__}"
    if len(features) != NUM_FEATURES:
        return None, f"'features' must contain exactly {NUM_FEATURES} values, got {len(features)}"
    for i, val in enumerate(features):
        if not isinstance(val, (int, float)):
            return None, f"features[{i}] = {repr(val)} is not numeric"
        if not np.isfinite(val):
            return None, f"features[{i}] is non-finite: {val}"
    return list(features), None


def risk_label(score):
    if score < 0.3:   return "GREEN"
    if score <= 0.7:  return "YELLOW"
    return "RED"


def dmn_action(label):
    return {"GREEN": "AUTO_APPROVE", "YELLOW": "TRIGGER_MFA", "RED": "AUTO_BLOCK"}[label]


def build_regulatory_reason(risk_score, label, top_drivers):
    if label == "GREEN":
        return "Transaction approved. No significant fraud indicators detected."

    risk_drivers = [d for d in top_drivers if d["direction"] == "INCREASES_FRAUD_RISK"]
    action_text  = {"YELLOW": "flagged for additional verification", "RED": "blocked"}.get(label, "flagged")

    if not risk_drivers:
        return (
            f"Transaction {action_text} (fraud probability: {risk_score:.1%}). "
            "Unusual combination of transaction attributes detected."
        )

    primary   = risk_drivers[0]
    secondary = risk_drivers[1] if len(risk_drivers) > 1 else None

    reason = (
        f"Transaction {action_text} (fraud probability: {risk_score:.1%}). "
        f"Primary risk factor: {primary['domain_label']} "
        f"(impact: {primary['impact']}, SHAP contribution: {primary['shap_value']:+.4f})."
    )
    if secondary:
        reason += (
            f" Secondary factor: {secondary['domain_label']} "
            f"(impact: {secondary['impact']}, SHAP contribution: {secondary['shap_value']:+.4f})."
        )
    if label == "RED":
        reason += (
            " Transaction automatically blocked per fraud prevention policy. "
            "Contact your bank to dispute. Reference ID provided for audit."
        )
    elif label == "YELLOW":
        reason += " Please complete the additional verification step to proceed."

    return reason


def _plain_english(driver):
    label  = driver["domain_label"]
    val    = driver["shap_value"]
    impact = driver["impact"]
    if val > 0:
        return {
            "HIGH"  : f"The {label} shows a strongly anomalous pattern, significantly increasing fraud risk.",
            "MEDIUM": f"The {label} is outside normal range, moderately increasing fraud risk.",
            "LOW"   : f"The {label} shows a minor deviation that slightly increases fraud risk.",
        }.get(impact, f"{label}: contribution {val:+.4f} (increases risk).")
    else:
        return {
            "HIGH"  : f"The {label} appears normal for this customer, significantly reducing fraud risk.",
            "MEDIUM": f"The {label} is consistent with expected behaviour, moderately reducing fraud risk.",
            "LOW"   : f"The {label} is within normal bounds, slightly reducing fraud risk.",
        }.get(impact, f"{label}: contribution {val:+.4f} (reduces risk).")


def _summary_text(risk_score, label, top_drivers):
    pos = sum(1 for d in top_drivers if d["direction"] == "INCREASES_FRAUD_RISK")
    neg = len(top_drivers) - pos
    primary = top_drivers[0]["domain_label"] if top_drivers else "unknown"
    return (
        f"The model assigned a fraud probability of {risk_score:.1%} (DMN: {label}). "
        f"Of the top {len(top_drivers)} influential features, {pos} increased and {neg} reduced the score. "
        f"The single most influential factor was '{primary}'. "
        f"SHAP values are additive probability contributions; positive = more fraudulent, negative = more legitimate."
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/predict", methods=["POST"])
def predict():
   
    t_start    = time.perf_counter()
    request_id = str(uuid.uuid4())

    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"requestId": request_id, "status": "error",
                        "error": "Body must be valid JSON with Content-Type: application/json"}), 400

    features, err = validate_request(payload)
    if err:
        log.warning("[%s] Validation: %s", request_id, err)
        return jsonify({"requestId": request_id, "status": "error", "error": err}), 400

    try:
        risk_score = ModelRegistry.predict_proba(features)
    except Exception as exc:
        log.exception("[%s] Inference error", request_id)
        return jsonify({"requestId": request_id, "status": "error",
                        "error": f"Inference failed: {exc}"}), 500

    latency_ms = (time.perf_counter() - t_start) * 1000
    label      = risk_label(risk_score)
    log.info("[%s] PREDICT score=%.4f label=%s %.1fms", request_id, risk_score, label, latency_ms)

    return jsonify({
        "requestId" : request_id,
        "riskScore" : round(risk_score, 6),
        "riskLabel" : label,
        "dmnAction" : dmn_action(label),
        "threshold" : round(ModelRegistry.threshold(), 6),
        "status"    : "ok",
        "latencyMs" : round(latency_ms, 3),
    }), 200


@app.route("/predict/explain", methods=["POST"])
def predict_explain():
   
    t_start    = time.perf_counter()
    request_id = str(uuid.uuid4())

    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"requestId": request_id, "status": "error",
                        "error": "Body must be valid JSON with Content-Type: application/json"}), 400

    features, err = validate_request(payload)
    if err:
        log.warning("[%s] Validation: %s", request_id, err)
        return jsonify({"requestId": request_id, "status": "error", "error": err}), 400

    try:
        risk_score, shap_detail = ModelRegistry.predict_with_shap(features)
    except Exception as exc:
        log.exception("[%s] SHAP error", request_id)
        return jsonify({"requestId": request_id, "status": "error",
                        "error": f"Explanation failed: {exc}"}), 500

    latency_ms  = (time.perf_counter() - t_start) * 1000
    label       = risk_label(risk_score)
    top_drivers = shap_detail["top_drivers"]
    base_value  = shap_detail["base_value"]

    reg_reason = build_regulatory_reason(risk_score, label, top_drivers)

    # Annotate each driver with rank, raw input value, and plain-English sentence
    feat_names = ModelRegistry.feature_names()
    for i, driver in enumerate(top_drivers):
        driver["rank"]          = i + 1
        driver["raw_value"]     = round(features[feat_names.index(driver["feature"])], 6)
        driver["plain_english"] = _plain_english(driver)

    shap_sum  = sum(shap_detail["shap_values"].values())
    breakdown = (
        f"base_value({base_value:.4f}) + shap_sum({shap_sum:+.4f}) "
        f"= {base_value + shap_sum:.4f}  [model output: {risk_score:.4f}]"
    )

    explanation = {
        "summary"         : _summary_text(risk_score, label, top_drivers),
        "base_value"      : base_value,
        "predicted_score" : round(risk_score, 6),
        "score_breakdown" : breakdown,
        "top_drivers"     : top_drivers,
        "all_shap_values" : shap_detail["shap_values"],
    }

    log.info("[%s] EXPLAIN score=%.4f label=%s %.1fms", request_id, risk_score, label, latency_ms)

    return jsonify({
        "requestId"        : request_id,
        "riskScore"        : round(risk_score, 6),
        "riskLabel"        : label,
        "dmnAction"        : dmn_action(label),
        "threshold"        : round(ModelRegistry.threshold(), 6),
        "regulatoryReason" : reg_reason,
        "explanation"      : explanation,
        "status"           : "ok",
        "latencyMs"        : round(latency_ms, 3),
    }), 200


@app.route("/health", methods=["GET"])
def health():
    bundle = ModelRegistry._bundle
    return jsonify({
        "status"       : "healthy",
        "modelVersion" : bundle.get("version", "unknown") if bundle else "not-loaded",
        "modelLoaded"  : bundle is not None,
        "shapReady"    : ModelRegistry._explainer is not None,
    }), 200


@app.route("/info", methods=["GET"])
def info():
    return jsonify({
        "numFeatures"  : NUM_FEATURES,
        "featureNames" : ModelRegistry.feature_names(),
        "domainLabels" : FEATURE_DOMAIN_LABELS,
        "threshold"    : ModelRegistry.threshold(),
        "modelVersion" : ModelRegistry._bundle.get("version", "unknown"),
        "preprocessing": {
            "Time"  : "StandardScaler (col 0 of 2-column scaler)",
            "V1-V28": "pass-through (PCA-scaled by Kaggle)",
            "Amount": "log1p first, then StandardScaler (col 1 of 2-column scaler)",
        },
        "endpoints": {
            "POST /predict"         : "Fast inference — no SHAP (GREEN path)",
            "POST /predict/explain" : "Inference + SHAP explanation (YELLOW/RED — required)",
            "GET  /health"          : "Liveness probe",
            "GET  /info"            : "This metadata endpoint",
        },
    }), 200


@app.errorhandler(404)
def not_found(_):
    return jsonify({"status": "error", "error": "Endpoint not found"}), 404


@app.errorhandler(405)
def method_not_allowed(_):
    return jsonify({"status": "error", "error": "Method not allowed"}), 405


# ── Startup ───────────────────────────────────────────────────────────────────

def create_app():
    ModelRegistry.load()
    log.info("Flask microservice ready on port %d", PORT)
    return app


if __name__ == "__main__":
    create_app()
    app.run(host="0.0.0.0", port=PORT, debug=DEBUG)