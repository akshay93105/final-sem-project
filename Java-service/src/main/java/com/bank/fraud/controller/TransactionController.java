package com.bank.fraud.controller;

import com.bank.fraud.dto.FraudEvaluationResponse;
import com.bank.fraud.dto.TransactionRequest;
import com.bank.fraud.service.FraudEvaluationService;
import jakarta.validation.Valid;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.Map;
import java.util.logging.Logger;


@RestController
@RequestMapping("/api/v1/fraud")
public class TransactionController {

    private static final Logger log = Logger.getLogger(TransactionController.class.getName());

    private final FraudEvaluationService evaluationService;

    public TransactionController(FraudEvaluationService evaluationService) {
        this.evaluationService = evaluationService;
    }

    
    @PostMapping("/evaluate")
    public ResponseEntity<FraudEvaluationResponse> evaluate(
            @Valid @RequestBody TransactionRequest request
    ) {
        log.info("[CONTROLLER] POST /api/v1/fraud/evaluate | txnId=" + request.getTransactionId());

        FraudEvaluationResponse response = evaluationService.evaluate(request);

        log.info("[CONTROLLER] Response | txnId=" + request.getTransactionId()
                + " | decision=" + response.getDecision()
                + " | failSafe=" + response.isFailSafeActivated());

        // Always return HTTP 200 — the fraud decision (APPROVE/REJECT) is in
        // the response body, not in the HTTP status code. HTTP status reflects
        // whether the API call itself succeeded, not the business outcome.
        return ResponseEntity.ok(response);
    }

    /**
     * Global validation error handler.
     * Triggered when @Valid fails on the request body.
     */
    @ExceptionHandler(org.springframework.web.bind.MethodArgumentNotValidException.class)
    public ResponseEntity<Map<String, Object>> handleValidationErrors(
            org.springframework.web.bind.MethodArgumentNotValidException ex
    ) {
        Map<String, String> fieldErrors = new java.util.LinkedHashMap<>();
        ex.getBindingResult().getFieldErrors().forEach(err ->
                fieldErrors.put(err.getField(), err.getDefaultMessage())
        );

        Map<String, Object> errorBody = Map.of(
                "status", "error",
                "message", "Request validation failed",
                "errors", fieldErrors
        );

        log.warning("[CONTROLLER] Validation failed: " + fieldErrors);
        return ResponseEntity.status(HttpStatus.BAD_REQUEST).body(errorBody);
    }

    /**
     * Catch-all handler for unexpected runtime errors.
     */
    @ExceptionHandler(Exception.class)
    public ResponseEntity<Map<String, Object>> handleUnexpectedError(Exception ex) {
        log.severe("[CONTROLLER] Unexpected error: " + ex.getMessage());
        Map<String, Object> errorBody = Map.of(
                "status", "error",
                "message", "An unexpected error occurred. Please try again.",
                "detail", ex.getClass().getSimpleName()
        );
        return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR).body(errorBody);
    }
}
