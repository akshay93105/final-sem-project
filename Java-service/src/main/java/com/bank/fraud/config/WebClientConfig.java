package com.bank.fraud.config;

import io.netty.channel.ChannelOption;
import io.netty.handler.timeout.ReadTimeoutHandler;
import io.netty.handler.timeout.WriteTimeoutHandler;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.client.reactive.ReactorClientHttpConnector;
import org.springframework.web.reactive.function.client.ExchangeFilterFunction;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.core.publisher.Mono;
import reactor.netty.http.client.HttpClient;

import java.time.Duration;
import java.util.concurrent.TimeUnit;
import java.util.logging.Logger;


@Configuration
public class WebClientConfig {

    private static final Logger log = Logger.getLogger(WebClientConfig.class.getName());

    @Value("${ml.service.base-url:http://localhost:5000}")
    private String mlServiceBaseUrl;

    @Value("${ml.service.timeout-ms:200}")
    private int timeoutMs;

    /**
     * Configures a WebClient bean pointing at the Flask ML service with:
     *   - TCP connect timeout (fail fast if port unreachable)
     *   - Read timeout (fail fast if inference is slow)
     *   - Request/response logging filter for debug visibility
     */
    @Bean
    public WebClient mlWebClient() {
        HttpClient httpClient = HttpClient.create()
                // TCP-level connection timeout
                .option(ChannelOption.CONNECT_TIMEOUT_MILLIS, timeoutMs)
                // Application-level read/write timeouts
                .responseTimeout(Duration.ofMillis(timeoutMs))
                .doOnConnected(conn ->
                        conn.addHandlerLast(new ReadTimeoutHandler(timeoutMs, TimeUnit.MILLISECONDS))
                            .addHandlerLast(new WriteTimeoutHandler(timeoutMs, TimeUnit.MILLISECONDS))
                );

        return WebClient.builder()
                .baseUrl(mlServiceBaseUrl)
                .clientConnector(new ReactorClientHttpConnector(httpClient))
                .defaultHeader("Content-Type", "application/json")
                .defaultHeader("Accept", "application/json")
                .filter(logRequest())
                .filter(logResponse())
                .build();
    }

    // ── Logging filters ───────────────────────────────────────────────────────

    private ExchangeFilterFunction logRequest() {
        return ExchangeFilterFunction.ofRequestProcessor(request -> {
            log.fine(() -> String.format("[ML-CLIENT] --> %s %s", request.method(), request.url()));
            return Mono.just(request);
        });
    }

    private ExchangeFilterFunction logResponse() {
        return ExchangeFilterFunction.ofResponseProcessor(response -> {
            log.fine(() -> String.format("[ML-CLIENT] <-- HTTP %d", response.statusCode().value()));
            return Mono.just(response);
        });
    }
}
