FROM node:26-alpine@sha256:0a7108bf6c7bf5de370ffb1a3ed6be93d405b43ff159f681a8d18c0e2bc2e402 AS builder
WORKDIR /app
COPY package*.json tsconfig.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM node:26-trixie-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    python3 \
    python3-venv \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/librosa-venv \
    && /opt/librosa-venv/bin/pip install --no-cache-dir librosa==1.0.1 soundfile scikit-learn
COPY package*.json ./
RUN npm ci --omit=dev && npm cache clean --force
COPY --from=builder --chown=node:node /app/dist ./dist
USER node
EXPOSE 3005
ENV PORT=3005
ENV HOST=0.0.0.0
ENV LIBROSA_PYTHON=/opt/librosa-venv/bin/python
ENV NUMBA_CACHE_DIR=/tmp/numba-cache
ENV XDG_CACHE_HOME=/tmp/cache
CMD ["node", "dist/index.js"]
