# Zero-GPL Spatial Mastering Service (IAMF v2.0.0, ITU-R BS.2076 ADM BWF, OAR v1.0 Binaural)
# Pure permissive MIT / Apache-2.0 / BSD-3-Clause / BSD-3-Clause-Clear toolchain.

FROM rust:1.96-slim-trixie@sha256:31ee7fc65186be7e0e0ccb3f2ca305f14e4739e7642a1ae65753aa5d7b874523 AS native-builder
WORKDIR /build
COPY native/Cargo.toml native/Cargo.lock ./
COPY native/src ./src
RUN cargo build --release --locked

FROM node:26-trixie-slim@sha256:0266f6c9d930c7e62881a56f737231ea23fc02b0e96703da0784a09032f71389 AS node-builder
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY tsconfig.json iamf.ts server.ts index.ts ./
RUN npm run build

FROM node:26-trixie-slim@sha256:0266f6c9d930c7e62881a56f737231ea23fc02b0e96703da0784a09032f71389
WORKDIR /app
RUN DEBIAN_FRONTEND=noninteractive apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY package.json package-lock.json ./
RUN npm ci --omit=dev --no-audit --no-fund && npm cache clean --force
COPY --from=node-builder --chown=node:node /app/dist ./dist
COPY --from=native-builder --chown=node:node /build/target/release/master /usr/local/bin/master
USER 1000:1000
EXPOSE 8004
ENV PORT=8004
ENV HOST=0.0.0.0
ENV TMPDIR=/tmp
ENV EXPORT_NATIVE_BIN=/usr/local/bin/master
CMD ["node", "dist/index.js"]
