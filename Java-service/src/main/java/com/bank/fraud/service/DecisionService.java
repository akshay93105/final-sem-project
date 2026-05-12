package com.bank.fraud.service;

import com.bank.fraud.dto.FraudEvaluationResponse;
import jakarta.annotation.PostConstruct;
import org.camunda.bpm.dmn.engine.DmnDecision;
import org.camunda.bpm.dmn.engine.DmnDecisionTableResult;
import org.camunda.bpm.dmn.engine.DmnEngine;
import org.camunda.bpm.dmn.engine.DmnEngineConfiguration;
import org.springframework.core.io.ClassPathResource;
import org.springframework.stereotype.Service;

import java.io.InputStream;
import java.util.HashMap;
import java.util.Map;
import java.util.logging.Logger;


@Service
public class DecisionService {

    private static final Logger log = Logger.getLogger(DecisionService.class.getName());

    private static final String DMN_FILE        = "fraud-rules.dmn";
    private static final String DECISION_KEY    = "fraudDecision";
    private static final String INPUT_RISK_SCORE = "riskScore";

    private DmnEngine    dmnEngine;
    private DmnDecision  fraudDecision;

    
    @PostConstruct
    public void init() {
        log.info("[DMN] Initialising Camunda DMN engine...");
        this.dmnEngine = DmnEngineConfiguration
                .createDefaultDmnEngineConfiguration()
                .buildEngine();

        try (InputStream dmnStream = new ClassPathResource(DMN_FILE).getInputStream()) {
            this.fraudDecision = dmnEngine.parseDecision(DECISION_KEY, dmnStream);
            log.info("[DMN] Loaded decision table: " + DECISION_KEY + " from " + DMN_FILE);
        } catch (Exception e) {
            throw new IllegalStateException(
                "[DMN] Failed to load " + DMN_FILE + ": " + e.getMessage(), e
            );
        }
    }


    public DmnResult evaluate(String transactionId, double riskScore) {
        // Build the input context — variable names must match DMN inputExpression text
        Map<String, Object> variables = new HashMap<>();
        variables.put(INPUT_RISK_SCORE, riskScore);

        log.info(String.format("[DMN] Evaluating | txnId=%s | riskScore=%.4f", transactionId, riskScore));

        DmnDecisionTableResult result = dmnEngine.evaluateDecisionTable(fraudDecision, variables);

        if (result.isEmpty()) {
            // This should never happen because the DMN table covers [0,1] fully,
            // but guard defensively — default to REJECT for safety.
            log.severe("[DMN] No matching rule for riskScore=" + riskScore + " — defaulting to REJECT");
            return new DmnResult("REJECT", "RED",
                    "No DMN rule matched for riskScore=" + riskScore + ". Defaulted to REJECT.");
        }

        Map<String, Object> firstResult = result.getFirstResult().getEntryMap();

        String decision      = (String) firstResult.get("decision");
        String riskBand      = (String) firstResult.get("riskBand");
        String decisionReason = (String) firstResult.get("decisionReason");

        log.info(String.format(
            "[DMN] Result | txnId=%s | decision=%s | riskBand=%s",
            transactionId, decision, riskBand
        ));

        return new DmnResult(decision, riskBand, decisionReason);
    }


    public record DmnResult(
        String decision,        // APPROVE | CHALLENGE | REJECT
        String riskBand,        // GREEN   | YELLOW    | RED
        String decisionReason   // Human-readable rule description
    ) {}
}
