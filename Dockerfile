FROM rust:1.96-slim-trixie@sha256:31ee7fc65186be7e0e0ccb3f2ca305f14e4739e7642a1ae65753aa5d7b874523 AS media-builder
WORKDIR /media
COPY media/Cargo.toml media/Cargo.lock ./
COPY media/src ./src
RUN cargo build --release --locked

FROM node:26-trixie-slim@sha256:0266f6c9d930c7e62881a56f737231ea23fc02b0e96703da0784a09032f71389 AS builder
WORKDIR /app
ENV SKIP_BINARY_DOWNLOAD=1
ENV SKIP_RUST_BUILD=1
ENV ONNXRUNTIME_NODE_INSTALL=skip
COPY package*.json tsconfig.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM node:26-trixie-slim@sha256:0266f6c9d930c7e62881a56f737231ea23fc02b0e96703da0784a09032f71389
WORKDIR /app
RUN DEBIAN_FRONTEND=noninteractive apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  ca-certificates \
  curl \
  bzip2 \
  ffmpeg \
  && arch="$(dpkg --print-architecture)" \
  && if [ "$arch" = "arm64" ]; then \
  CISCO_URL="https://ciscobinary.openh264.org/libopenh264-2.7.0-linux-arm64.8.so.bz2"; \
  CISCO_MD5="1f39253bd96a89f5bad3d0e736bfd37c"; \
  CISCO_SHA256="9ac664b0154fd0868491c2a904397b8a05779874c0603b8b1f16ad15de1ffd82"; \
  else \
  CISCO_URL="https://ciscobinary.openh264.org/libopenh264-2.7.0-linux64.8.so.bz2"; \
  CISCO_MD5="6e421cbde9df2dfe2fadf2098b19351d"; \
  CISCO_SHA256="1522f873a482923c5ec018a4415e1866898197528828c50f90fd300c94620df3"; \
  fi \
  && curl -fsSL "$CISCO_URL" -o /tmp/libopenh264.so.8.bz2 \
  && bzip2 -dc /tmp/libopenh264.so.8.bz2 > /usr/local/lib/libopenh264.so.8 \
  && rm -f /tmp/libopenh264.so.8.bz2 \
  && echo "${CISCO_MD5}  /usr/local/lib/libopenh264.so.8" | md5sum -c - \
  && echo "${CISCO_SHA256}  /usr/local/lib/libopenh264.so.8" | sha256sum -c - \
  && chmod 0644 /usr/local/lib/libopenh264.so.8 \
  && ln -sf /usr/local/lib/libopenh264.so.8 /usr/local/lib/libopenh264.so \
  && ldconfig \
  && apt-get purge -y --auto-remove curl bzip2 \
  && rm -rf /var/lib/apt/lists/*
COPY --from=media-builder /media/target/release/media /usr/local/bin/media
ENV ONNXRUNTIME_NODE_INSTALL=skip
COPY package*.json ./
RUN npm ci --omit=dev && npm cache clean --force
COPY --from=builder --chown=node:node /app/dist ./dist
RUN mkdir -p /app/models /tmp/models-stage && chown -R node:node /app/models
COPY package.json models* /tmp/models-stage/
RUN find /tmp/models-stage -maxdepth 2 -type f \( -name '*.onnx' -o -name '*.json' \) ! -name 'package.json' -exec cp {} /app/models/ \; \
  && chown -R node:node /app/models \
  && rm -rf /tmp/models-stage
USER node
EXPOSE 3005
ENV PORT=3005
ENV HOST=0.0.0.0
ENV XDG_CACHE_HOME=/tmp/cache
ENV MUSCRIPTOR_MODEL_PATH=/app/models/muscriptor-clean.onnx
CMD ["node", "dist/index.js"]
