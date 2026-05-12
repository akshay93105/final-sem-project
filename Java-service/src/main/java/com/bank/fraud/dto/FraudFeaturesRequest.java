package com.bank.fraud.dto;

import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

/**
 * DTO sent to the Python Flask ML service.
 *
 * The Flask endpoint expects exactly:
 *   POST /predict/explain
 *   Body: { "features": [<30 doubles>] }
 *
 * Feature layout (must match train_model.py exactly):
 *   Index 0     → Time   (secondsSinceLastTxn)
 *   Index 1-13  → V1-V13 (default 0.0 — not yet extracted from transaction)
 *   Index 14    → V14    (Card-Not-Present Risk / Location Anomaly signal)
 *                         Set to -4.5 if location != lastLocation
 *   Index 15-28 → V15-V28 (default 0.0)
 *   Index 29    → Amount
 */
@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class FraudFeaturesRequest {

    /**
     * 30-element feature vector.
     * Serialised as: {"features": [0.0, 0.0, ..., 149.62]}
     *
     * Jackson maps the field name "features" directly to the JSON key
     * because @JsonProperty is explicit — avoids any naming convention issues.
     */
    @JsonProperty("features")
    private Double[] features;
}
