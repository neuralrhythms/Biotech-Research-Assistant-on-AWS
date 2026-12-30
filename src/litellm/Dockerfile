# Dockerfile for the LiteLLM model gateway service.
#
# Builds on the official LiteLLM base image, adds the biomedical gateway
# config, and exposes port 4000 (OpenAI-compatible API).
# The base image already runs as a non-root user — no user creation needed.
#
# Design ref: Model Gateway — LiteLLM ECS Fargate deployment topology.

FROM ghcr.io/berriai/litellm:main-latest

WORKDIR /app

# Copy gateway configuration into the image.
COPY config.yaml /app/config.yaml

EXPOSE 4000

# Use curl (available in LiteLLM base image) against the unauthenticated
# liveliness endpoint. start-period gives LiteLLM time to load config
# before checks begin.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=5 \
  CMD curl -sf http://localhost:4000/health/liveliness || exit 1

# OTEL_EXPORTER_OTLP_ENDPOINT is injected by the ECS task definition at runtime.
ENTRYPOINT ["litellm", "--config", "/app/config.yaml", "--port", "4000", "--host", "0.0.0.0"]
