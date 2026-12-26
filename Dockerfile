# syntax=docker/dockerfile:1
FROM rust:1-bookworm AS builder
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN cargo build --release --locked --bin psionic

FROM debian:bookworm-slim AS runtime
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 psionic \
 && mkdir -p /data \
 && chown -R psionic:psionic /data

COPY --from=builder /src/target/release/psionic /usr/local/bin/psionic

USER psionic
WORKDIR /data
ENV PSIONIC_VAULT=/data
ENV PSIONIC_HOST=0.0.0.0
ENV PSIONIC_PORT=8791

EXPOSE 8791
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD sh -c 'curl -fsS "http://127.0.0.1:${PSIONIC_PORT:-8791}/health" || exit 1'

ENTRYPOINT ["/usr/local/bin/psionic"]
CMD ["serve"]
