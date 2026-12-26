# syntax=docker/dockerfile:1

# Stage 1: Build 100% Pure-Blood Bloodstream (Zero C, Zero FFmpeg dev headers)
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    clang-18 \
    lld-18 \
    make \
    binutils \
    && ln -sf /usr/bin/clang-18 /usr/local/bin/clang \
    && rm -rf /var/lib/apt/lists/*

ARG BLOOD_VERSION=0.0.19
RUN curl -fsSL "https://github.com/anomalyco/blood/releases/download/v${BLOOD_VERSION}/blood-${BLOOD_VERSION}-x86_64-linux.tar.gz" \
    | tar -xz -C /usr/local/bin \
    || (curl -fsSLO https://github.com/anomalyco/blood/raw/HEAD/tools/install/install.sh && sh install.sh && cp "$HOME/.blood/bin/blood" /usr/local/bin/blood && rm -f install.sh)

WORKDIR /src
COPY . .
RUN blood check \
    && blood lint \
    && blood build --release -o bloodstream \
    && readelf -d bloodstream | grep NEEDED

# Stage 2: Minimal zero-FFmpeg, zero-Python runtime image (ONLY libc.so.6!)
FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /src/bloodstream /usr/local/bin/bloodstream
COPY examples/ /app/examples/
COPY LICENSE THIRD_PARTY_NOTICES.md /app/

ENTRYPOINT ["bloodstream"]
CMD ["--help"]
