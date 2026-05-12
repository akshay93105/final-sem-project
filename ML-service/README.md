# Fraud Detection ML System — Phase 1 & 2

Hybrid Decision Intelligence System · ML Components

---

## Architecture Overview

```
[Kaggle CSV]
     │
     ▼
train_model.py  ──►  fraud_model.pkl
                      scaler.pkl
                           │
                           ▼
                        app.py  (Flask :5000)
                           │
                     POST /predict
                           │
                           ▼
                  {"riskScore": 0.034, ...}
                           │
                           ▼
                  Spring Boot DMN Layer
                  GREEN / YELLOW / RED
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

Download `creditcard.csv` from Kaggle:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place it in the same directory as `train_model.py`.

### 3. Train the Model

```bash
python train_model.py
```

Outputs:
- `fraud_model.pkl` — serialised XGBoost model bundle
- `scaler.pkl`       — StandardScaler for Time/Amount features

### 4. Start the Flask Microservice

```bash
# Development
python app.py

# Production (4 workers)
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

---

## API Reference

### POST /predict

**Request**
```json
{
  "features": [0.0, -1.35, -0.07, 2.53, 1.37, -0.33, 0.46, 0.23,
               0.09, 0.36, 0.09, -0.55, -0.61, -0.99, -0.31, 1.46,
               -0.47, 0.20, 0.02, 0.40, 0.25, -0.01, 0.27, -0.11,
               0.06, -0.20, -0.28, -0.14, -0.06, 149.62]
}
```
- `features[0]`    → Time (seconds since baseline)
- `features[1-28]` → V1 through V28 (PCA anonymised features)
- `features[29]`   → Amount (transaction value, raw — service applies log1p)

**Response 200**
```json
{
  "riskScore"  : 0.034217,
  "riskLabel"  : "GREEN",
  "threshold"  : 0.472100,
  "status"     : "ok",
  "latencyMs"  : 2.841
}
```

**Response 400** (validation error)
```json
{
  "riskScore" : null,
  "status"    : "error",
  "error"     : "'features' array must contain exactly 30 values, got 29"
}
```

### GET /health
Liveness probe. Returns `{"status": "healthy", "modelLoaded": true}`.

### GET /info
Returns feature metadata and model version for integration debugging.

---

## DMN Decision Mapping

| riskScore     | riskLabel | Spring Boot Action  |
|---------------|-----------|---------------------|
| < 0.3         | GREEN     | Auto-Approve        |
| 0.3 – 0.7     | YELLOW    | Trigger MFA / OTP   |
| > 0.7         | RED       | Auto-Block          |

---

## Feature Engineering Details

| Index | Name   | Transformation             |
|-------|--------|----------------------------|
| 0     | Time   | StandardScaler (zero-mean) |
| 1-28  | V1-V28 | PCA (pre-scaled by Kaggle) |
| 29    | Amount | log1p → StandardScaler     |

**Imbalance Handling**: `scale_pos_weight = legit_count / fraud_count ≈ 578`
This tells XGBoost that each fraud sample is worth ~578 legit samples in the
loss function — achieving high recall without SMOTE oversampling.

---

## Environment Variables

| Variable     | Default          | Description                    |
|--------------|------------------|--------------------------------|
| MODEL_PATH   | fraud_model.pkl  | Path to serialised model       |
| SCALER_PATH  | scaler.pkl       | Path to serialised scaler      |
| PORT         | 5000             | Flask listening port           |
| FLASK_ENV    | production       | Set to `development` for debug |

---

## Testing the API

```bash
# Health check
curl http://localhost:5000/health

# Predict (legitimate-looking transaction)
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": [0,  -1.35, -0.07, 2.53, 1.37, -0.33,  0.46,  0.23,
                 0.09, 0.36, 0.09, -0.55, -0.61, -0.99, -0.31, 1.46,
                -0.47, 0.20, 0.02,  0.40, 0.25, -0.01,  0.27, -0.11,
                 0.06,-0.20,-0.28, -0.14, -0.06, 149.62]
  }'
```

---

## Integration with Spring Boot

The Spring Boot layer (Phase 3) should:

1. Build the 30-feature vector from `UserTransaction` POJO:
   ```
   features[0]    = transaction.getTimeSinceBaseline()
   features[1-28] = transaction.getPcaFeatures()   // V1-V28
   features[29]   = transaction.getAmount()
   ```

2. POST to `http://ml-service:5000/predict` with 200ms timeout.

3. On timeout → fall back to `MANUAL_REVIEW` status.

4. Pass `riskScore` to Drools/DMN for final GREEN/YELLOW/RED ruling.

---

## Performance Targets

| Metric          | Target   |
|-----------------|----------|
| Fraud Recall    | ≥ 99%    |
| ROC-AUC         | ≥ 0.98   |
| API Latency P95 | < 50ms   |
| Availability    | 99.9%    |
