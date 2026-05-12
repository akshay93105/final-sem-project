package com.bank.fraud.service;

import com.bank.fraud.dto.FraudFeaturesRequest;
import com.bank.fraud.dto.TransactionRequest;
import org.springframework.stereotype.Service;

import java.util.Arrays;
import java.util.logging.Logger;


@Service
public class VectorisationService {

    private static final Logger log = Logger.getLogger(VectorisationService.class.getName());

    private static final int FEATURE_COUNT      = 30;
    private static final int IDX_TIME           = 0;
    private static final int IDX_V4             = 4;    // Geographic Consistency
    private static final int IDX_V12            = 12;   // Billing Match
    private static final int IDX_V14            = 14;   // Location signal
    private static final int IDX_V17            = 17;   // Merchant category signal
    private static final int IDX_AMOUNT         = 29;

    public FraudFeaturesRequest vectorise(TransactionRequest request) {
        Double[] features = buildFeatureVector(request);
        logVectorSummary(request, features);
        return FraudFeaturesRequest.builder()
                .features(features)
                .build();
    }

    private Double[] buildFeatureVector(TransactionRequest request) {
        // Fill all 30 slots with 0.0 first
        Double[] features = new Double[FEATURE_COUNT];
        Arrays.fill(features, 0.0);

        // Slot 0 — Time
        features[IDX_TIME] = request.getSecondsSinceLastTxn();

        // Slot 14, 4, 12 — Location & Fast Travel Checks
        boolean locationAnomaly = request.getLocation() != null
                && request.getLastLocation() != null
                && !request.getLocation().equalsIgnoreCase(request.getLastLocation());

        if (locationAnomaly) {
            features[IDX_V14] = -8.5; // True fraud signal for location change

            // Fast Travel Rule: Changing cities in less than 1 hour (3600 seconds)
            if (request.getSecondsSinceLastTxn() < 3600) {
                features[IDX_V4]  = 5.5;  // True fraud signal for impossible travel
                features[IDX_V12] = -6.5; // True fraud signal for suspicious billing
            }
        }

        // Slot 17 — Luxury Goods check
        if ("Luxury Goods".equalsIgnoreCase(request.getMerchantCategory())) {
            features[IDX_V17] = -6.0; // True fraud signal for high-risk categories
        }

        // Slot 29 — Amount
        features[IDX_AMOUNT] = request.getAmount();

        return features;
    }

    private void logVectorSummary(TransactionRequest request, Double[] features) {
        boolean locationAnomaly = request.getLocation() != null
                && request.getLastLocation() != null
                && !request.getLocation().equalsIgnoreCase(request.getLastLocation());

        boolean luxuryAnomaly = "Luxury Goods".equalsIgnoreCase(request.getMerchantCategory());
        boolean fastTravel = locationAnomaly && request.getSecondsSinceLastTxn() < 3600;

        log.info(String.format(
                "[VECTOR] txnId=%s | time=%.1f | amount=%.2f | V14=%.1f | V4=%.1f | V17=%.1f | locAnomaly=%b | fastTravel=%b | luxury=%b",
                request.getTransactionId(),
                features[IDX_TIME],
                features[IDX_AMOUNT],
                features[IDX_V14],
                features[IDX_V4],
                features[IDX_V17],
                locationAnomaly,
                fastTravel,
                luxuryAnomaly
        ));
    }
}