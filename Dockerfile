# syntax=docker/dockerfile:1

# Stage 1: Build Bloodstream with Blood 0.0.19, Clang 18, and FFmpeg dev headers
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    clang-18 \
    lld-18 \
    make \
    pkg-config \
    libavformat-dev \
    libavcodec-dev \
    libavutil-dev \
    libswscale-dev \
    && ln -sf /usr/bin/clang-18 /usr/local/bin/clang \
    && rm -rf /var/lib/apt/lists/*

ARG BLOOD_VERSION=0.0.19
RUN curl -fsSL "https://github.com/anomalyco/blood/releases/download/v${BLOOD_VERSION}/blood-${BLOOD_VERSION}-x86_64-linux.tar.gz" \
    | tar -xz -C /usr/local/bin \
    || (curl -fsSLO https://github.com/anomalyco/blood/raw/HEAD/tools/install/install.sh && sh install.sh && cp "$HOME/.blood/bin/blood" /usr/local/bin/blood && rm -f install.sh)

WORKDIR /src
COPY . .
RUN mkdir -p .deps/include .deps/lib \
    && blood check \
    && blood lint \
    && blood build --release -o bloodstream

# Stage 2: Minimal runtime image with FFmpeg shared libs + Python AOT model compilers
FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    ffmpeg \
    python3 \
    python3-numpy \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /src/bloodstream /usr/local/bin/bloodstream
COPY tools/ /app/tools/
COPY examples/ /app/examples/
COPY scripts/demo.sh /app/scripts/demo.sh
COPY LICENSE THIRD_PARTY_NOTICES.md /app/

ENTRYPOINT ["bloodstream"]
CMD ["--help"]
