package com.bank.fraud.dto;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Positive;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

/**
 * Inbound request DTO — represents a human-readable banking transaction.
 *
 * This is what the Spring Boot API receives from the banking frontend or
 * upstream service. The VectorisationService converts this into a Double[30]
 * feature vector before sending it to the ML model.
 *
 * Example JSON:
 * {
 *   "transactionId"       : "TXN-20240601-001",
 *   "amount"              : 1842.00,
 *   "merchantCategory"    : "ELECTRONICS",
 *   "location"            : "Mumbai",
 *   "lastLocation"        : "Delhi",
 *   "secondsSinceLastTxn" : 406.0
 * }
 */
@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class TransactionRequest {

    /**
     * Unique transaction identifier — used for audit trail and idempotency.
     * Example: "TXN-20240601-001"
     */
    @NotBlank(message = "transactionId must not be blank")
    private String transactionId;

    /**
     * Transaction amount in local currency (INR, USD, etc.).
     * Must be positive. Used as feature[29] in the ML vector.
     * Also used in the fail-safe logic: if ML is unreachable and
     * amount > 10,000 → REJECT.
     */
    @NotNull(message = "amount must not be null")
    @Positive(message = "amount must be a positive value")
    private Double amount;

    /**
     * Merchant category code or label.
     * Examples: "ELECTRONICS", "GROCERY", "TRAVEL", "ONLINE"
     * Currently used for logging and future feature expansion.
     */
    @NotBlank(message = "merchantCategory must not be blank")
    private String merchantCategory;

    /**
     * Location of the CURRENT transaction (city, region, or country code).
     * Compared against lastLocation to detect geographic anomalies.
     * Example: "Mumbai"
     */
    @NotBlank(message = "location must not be blank")
    private String location;

    /**
     * Location of the PREVIOUS transaction by this card/account.
     * Used to detect impossible travel or sudden location changes.
     * Example: "Delhi"
     */
    @NotBlank(message = "lastLocation must not be blank")
    private String lastLocation;

    /**
     * Seconds elapsed since the previous transaction on this account.
     * Low values (< 60s) combined with location changes are strong fraud signals.
     * Used as feature[0] (Time) in the ML feature vector.
     */
    @NotNull(message = "secondsSinceLastTxn must not be null")
    @Positive(message = "secondsSinceLastTxn must be positive")
    private Double secondsSinceLastTxn;
}
