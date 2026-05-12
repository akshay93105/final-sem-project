package com.bank.fraud.service;

import com.bank.fraud.dto.FraudEvaluationResponse;
import com.bank.fraud.dto.FraudFeaturesRequest;
import com.bank.fraud.dto.MlResponse;
import com.bank.fraud.dto.TransactionRequest;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.util.Optional;
import java.util.logging.Logger;


@Service
public class FraudEvaluationService {

    private static final Logger log = Logger.getLogger(FraudEvaluationService.class.getName());

    private final VectorisationService vectorisationService;
    private final MlClient             mlClient;
    private final DecisionService      decisionService;
    private final double               highRiskAmount;

    public FraudEvaluationService(
            VectorisationService vectorisationService,
            MlClient mlClient,
            DecisionService decisionService,
            @Value("${fraud.thresholds.high-risk-amount:10000.0}") double highRiskAmount
    ) {
        this.vectorisationService = vectorisationService;
        this.mlClient             = mlClient;
        this.decisionService      = decisionService;
        this.highRiskAmount       = highRiskAmount;
    }

    
    public FraudEvaluationResponse evaluate(TransactionRequest request) {
        String txnId = request.getTransactionId();
        log.info("[PIPELINE] START | txnId=" + txnId
                + " | amount=" + request.getAmount()
                + " | location=" + request.getLastLocation() + "→" + request.getLocation());

        // ── Step 1: Vectorise ──────────────────────────────────────────────────
        FraudFeaturesRequest featuresRequest = vectorisationService.vectorise(request);

        // ── Step 2: Call ML service ────────────────────────────────────────────
        Optional<MlResponse> mlResponseOpt = mlClient.predict(featuresRequest);

        // ── Step 3a: ML service UNREACHABLE → Fail-safe ───────────────────────
        if (mlResponseOpt.isEmpty()) {
            return buildFailSafeResponse(request);
        }

        // ── Step 3b: ML service responded → DMN evaluation ────────────────────
        MlResponse mlResponse = mlResponseOpt.get();
        DecisionService.DmnResult dmnResult = decisionService.evaluate(txnId, mlResponse.getRiskScore());

        // ── Step 4: Build final response ──────────────────────────────────────
        FraudEvaluationResponse response = FraudEvaluationResponse.builder()
                .transactionId      (txnId)
                .decision           (dmnResult.decision())
                .riskBand           (dmnResult.riskBand())
                .riskScore          (mlResponse.getRiskScore())
                .regulatoryReason   (buildRegulatoryReason(mlResponse, dmnResult))
                .dmnReason          (dmnResult.decisionReason())
                .dmnRiskBand        (dmnResult.riskBand())
                .mlRequestId        (mlResponse.getRequestId())
                .mlLatencyMs        (mlResponse.getLatencyMs())
                .failSafeActivated  (false)
                .build();

        log.info(String.format(
            "[PIPELINE] COMPLETE | txnId=%s | score=%.4f | decision=%s | mlLatency=%.1fms",
            txnId, mlResponse.getRiskScore(), dmnResult.decision(),
            mlResponse.getLatencyMs() != null ? mlResponse.getLatencyMs() : -1.0
        ));

        return response;
    }

    // ── Fail-Safe ──────────────────────────────────────────────────────────────

    private FraudEvaluationResponse buildFailSafeResponse(TransactionRequest request) {
        boolean isHighValue  = request.getAmount() > highRiskAmount;
        String  decision     = isHighValue ? "REJECT" : "APPROVE";
        String  riskBand     = isHighValue ? "RED"    : "GREEN";
        String  failSafeDesc = String.format(
            "ML service unreachable. Fail-safe applied: amount %.2f %s threshold %.2f → %s.",
            request.getAmount(),
            isHighValue ? "exceeds" : "is within",
            highRiskAmount,
            decision
        );

        log.warning("[PIPELINE] FAIL-SAFE | txnId=" + request.getTransactionId()
                + " | amount=" + request.getAmount() + " | decision=" + decision);

        return FraudEvaluationResponse.builder()
                .transactionId     (request.getTransactionId())
                .decision          (decision)
                .riskBand          (riskBand)
                .riskScore         (null)    // ML was unreachable — no score available
                .regulatoryReason  (failSafeDesc)
                .dmnReason         ("Fail-safe rule applied — ML service unavailable.")
                .failSafeActivated (true)
                .failSafeReason    (failSafeDesc)
                .build();
    }

    // ── Helpers ───────────────────────────────────────────────────────────────


    private String buildRegulatoryReason(MlResponse mlResponse, DecisionService.DmnResult dmnResult) {
        if ("APPROVE".equals(dmnResult.decision())) {
            return null;  // Approved transactions don't require a rejection reason
        }

        // Prefer the SHAP-generated regulatory reason from Flask (most detailed)
        if (mlResponse.getRegulatoryReason() != null
                && !mlResponse.getRegulatoryReason().isBlank()) {
            return mlResponse.getRegulatoryReason();
        }

        // Fallback: use DMN decision reason
        return dmnResult.decisionReason();
    }
}
