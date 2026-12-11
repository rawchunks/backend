#!/usr/bin/env bash
set -euo pipefail

secret_trimmed="$(printf '%s' "${THIRDWEB_WEBHOOK_SECRET:-}" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
if [[ -z "$secret_trimmed" ]]; then
  echo "moq: THIRDWEB_WEBHOOK_SECRET is required" >&2
  exit 1
fi

raw_domain="$(printf '%s' "${PROJECT_DOMAIN:-rawchunks.space}" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')"
raw_domain="${raw_domain#https://}"
raw_domain="${raw_domain#http://}"
raw_domain="${raw_domain%%/*}"
MOQ_HOST="moq.${raw_domain:-rawchunks.space}"

umask 077

# Derive the exact HS256 signing key matching backend/broker/rooms.ts
key_b64url="$(
  printf '%s' 'room-ticket' \
    | openssl dgst -sha256 -hmac "$secret_trimmed" -binary \
    | openssl base64 -A \
    | tr '+/' '-_' \
    | tr -d '='
)"

JWK_FILE="/tmp/moq.jwk"
printf '{"kty":"oct","alg":"HS256","kid":"rawchunks","key_ops":["sign","verify"],"k":"%s"}\n' "$key_b64url" > "$JWK_FILE"
unset key_b64url
chmod 600 "$JWK_FILE"

TLS_DIR="/tmp/tls"
mkdir -p "$TLS_DIR"

generate_self_signed() {
  local key_tmp="${TLS_DIR}/tls.key.tmp"
  local crt_tmp="${TLS_DIR}/tls.crt.tmp"
  openssl req -x509 \
    -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 \
    -nodes -sha256 -days 13 \
    -keyout "$key_tmp" \
    -out "$crt_tmp" \
    -subj "/CN=${MOQ_HOST}" \
    -addext "basicConstraints=critical,CA:FALSE" \
    -addext "keyUsage=critical,digitalSignature" \
    -addext "extendedKeyUsage=serverAuth" \
    -addext "subjectAltName=DNS:${MOQ_HOST},DNS:moq,DNS:localhost,IP:127.0.0.1" \
    2>/dev/null
  chmod 600 "$key_tmp"
  chmod 644 "$crt_tmp"
  mv -f "$key_tmp" "${TLS_DIR}/tls.key"
  mv -f "$crt_tmp" "${TLS_DIR}/tls.crt"
}

ROTATOR_PID=""
if [[ -s "/etc/moq/tls/tls.crt" && -s "/etc/moq/tls/tls.key" ]]; then
  CERT_FILE="/etc/moq/tls/tls.crt"
  KEY_FILE="/etc/moq/tls/tls.key"
else
  generate_self_signed
  CERT_FILE="${TLS_DIR}/tls.crt"
  KEY_FILE="${TLS_DIR}/tls.key"
  # Rotate <=14d ECDSA P-256 certificate every 6 days; moq-relay hot-reloads on disk change
  (
    while sleep 518400; do
      generate_self_signed || true
    done
  ) &
  ROTATOR_PID=$!
fi

AUTH_PID=""
GATE_PID=""
RELAY_PID=""

cleanup() {
  local code=$?
  for pid in "$RELAY_PID" "$GATE_PID" "$AUTH_PID" "$ROTATOR_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  wait "$RELAY_PID" 2>/dev/null || true
  wait "$GATE_PID" 2>/dev/null || true
  wait "$AUTH_PID" 2>/dev/null || true
  wait "$ROTATOR_PID" 2>/dev/null || true
  exit "$code"
}
trap cleanup SIGTERM SIGINT

env -i PATH="$PATH" HOME=/tmp \
  /usr/local/bin/moq --log-level info auth serve \
  --listen 127.0.0.1:4440 \
  --key "$JWK_FILE" \
  --expires 10m \
  --revalidate 15s &
AUTH_PID=$!

for _ in $(seq 1 50); do
  if ! kill -0 "$AUTH_PID" 2>/dev/null; then
    echo "moq: auth server exited during startup" >&2
    exit 1
  fi
  if (echo > /dev/tcp/127.0.0.1/4440) 2>/dev/null; then
    break
  fi
  sleep 0.1
done

env -i PATH="$PATH" HOME=/tmp THIRDWEB_WEBHOOK_SECRET="$secret_trimmed" \
  VALKEY_REQUESTS_SERVICE_URI="${VALKEY_REQUESTS_SERVICE_URI:-}" \
  python3 /usr/local/bin/gate.py \
  --listen 0.0.0.0:4443 \
  --auth-upstream http://127.0.0.1:4440 \
  --relay-upstream http://127.0.0.1:4442 \
  --internal-upstream http://127.0.0.1:4441 \
  --cert-path "$CERT_FILE" &
GATE_PID=$!
unset secret_trimmed

for _ in $(seq 1 50); do
  if ! kill -0 "$GATE_PID" 2>/dev/null; then
    echo "moq: revocation gate exited during startup" >&2
    exit 1
  fi
  if (echo > /dev/tcp/127.0.0.1/4443) 2>/dev/null; then
    break
  fi
  sleep 0.1
done

env -i PATH="$PATH" HOME=/tmp \
  /usr/local/bin/moq-relay \
  --listen 0.0.0.0:4443 \
  --listen-tls-cert "$CERT_FILE" \
  --listen-tls-key "$KEY_FILE" \
  --listen-version moq-transport-23,moq-transport-22,moq-transport-20,moq-transport-18,moq-lite-07,moq-lite-06,moq-lite-05,moq-lite-04,moq-lite-03,moq-lite-02,moq-lite-01 \
  --web-http-listen 127.0.0.1:4442 \
  --internal-listen 127.0.0.1:4441 \
  --auth-url http://127.0.0.1:4443/auth \
  --log-level info &
RELAY_PID=$!

wait -n "$AUTH_PID" "$GATE_PID" "$RELAY_PID"
exit_code=$?
cleanup || exit "$exit_code"
