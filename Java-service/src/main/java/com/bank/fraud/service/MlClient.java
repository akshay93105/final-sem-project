package com.bank.fraud.service;

import com.bank.fraud.dto.FraudFeaturesRequest;
import com.bank.fraud.dto.MlResponse;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.web.reactive.function.client.WebClient;
import org.springframework.web.reactive.function.client.WebClientRequestException;
import reactor.core.publisher.Mono;

import java.time.Duration;
import java.util.logging.Logger;


@Service
public class MlClient {

    private static final Logger log = Logger.getLogger(MlClient.class.getName());

    private final WebClient webClient;
    private final String predictPath;
    private final int timeoutMs;

    public MlClient(
            WebClient mlWebClient,
            @Value("${ml.service.predict-path:/predict/explain}") String predictPath,
            @Value("${ml.service.timeout-ms:200}") int timeoutMs
    ) {
        this.webClient   = mlWebClient;
        this.predictPath = predictPath;
        this.timeoutMs   = timeoutMs;
    }


    public java.util.Optional<MlResponse> predict(FraudFeaturesRequest featuresRequest) {
        try {
            MlResponse response = webClient
                    .post()
                    .uri(predictPath)
                    .bodyValue(featuresRequest)
                    .retrieve()
                    // Treat 4xx and 5xx as errors — triggers onErrorResume below
                    .onStatus(
                            status -> status.is4xxClientError() || status.is5xxServerError(),
                            clientResponse -> clientResponse.bodyToMono(String.class)
                                    .flatMap(body -> Mono.error(
                                            new RuntimeException("ML service returned HTTP "
                                                    + clientResponse.statusCode() + ": " + body)
                                    ))
                    )
                    .bodyToMono(MlResponse.class)
                    .timeout(Duration.ofMillis(timeoutMs))
                    // ── Error handlers ────────────────────────────────────────
                    .onErrorResume(java.util.concurrent.TimeoutException.class, ex -> {
                        log.warning("[ML-CLIENT] Timeout after " + timeoutMs + "ms — fail-safe activated.");
                        return Mono.empty();
                    })
                    .onErrorResume(WebClientRequestException.class, ex -> {
                        log.warning("[ML-CLIENT] Connection refused / unreachable: " + ex.getMessage());
                        return Mono.empty();
                    })
                    .onErrorResume(Exception.class, ex -> {
                        log.warning("[ML-CLIENT] Unexpected error: " + ex.getClass().getSimpleName()
                                + " — " + ex.getMessage());
                        return Mono.empty();
                    })
                    .block();    // synchronous call — Spring Boot handles thread management

            if (response == null) {
                return java.util.Optional.empty();
            }

            if (!response.isValid()) {
                log.warning("[ML-CLIENT] Flask returned status='" + response.getStatus()
                        + "' — treating as unavailable.");
                return java.util.Optional.empty();
            }

            log.info(String.format(
                "[ML-CLIENT] score=%.4f | label=%s | latency=%.1fms | mlRequestId=%s",
                response.getRiskScore(),
                response.getRiskLabel(),
                response.getLatencyMs() != null ? response.getLatencyMs() : -1.0,
                response.getRequestId()
            ));

            return java.util.Optional.of(response);

        } catch (Exception ex) {
            // Catch anything that escapes the reactive chain (e.g. block() interruption)
            log.severe("[ML-CLIENT] Critical error calling ML service: " + ex.getMessage());
            return java.util.Optional.empty();
        }
    }
}
