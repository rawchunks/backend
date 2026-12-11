#!/usr/bin/env python3
"""Authenticated revocation and HTTP front-door gate for the GKE MoQ relay.

Binds TCP 4443 alongside moq-relay's UDP 4443 QUIC socket:
- POST /session/<songId>/kick: HMAC-SHA256 authenticated revocation (domain='room-ticket')
  plus immediate live QUIC session revalidation via moq-relay's --internal-listen API.
- POST /session/<songId>/unrevoke: HMAC-SHA256 authenticated revocation clear for re-invited collaborators.
- POST /session/<songId>/close: HMAC-SHA256 authenticated room closure revoking active sessions across replicas.
- GET|POST /auth*: Verifies HS256 JWT (query, Bearer, or moq_auth::Request JSON body) +
  rejects revoked peers (401) before proxying to moq auth serve.
- GET /health, GET /certificate.sha256: Proxies to moq-relay loopback HTTP (or computes cert SHA-256).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import ipaddress
import json
import os
import select
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

TICKET_DOMAIN = "room-ticket"
MOQ_JWT_KID = "rawchunks"
MAX_KICK_SKEW_SEC = 300
DEFAULT_REVOCATION_TTL_SEC = 600
MAX_BODY_BYTES = 64 * 1024
REVALIDATE_CHANNEL = "moq:events:revalidate"


def derive_ticket_key(secret: str) -> bytes:
    clean = secret.strip()
    if not clean:
        raise ValueError("THIRDWEB_WEBHOOK_SECRET is required")
    return hmac.new(clean.encode("utf-8"), TICKET_DOMAIN.encode("utf-8"), hashlib.sha256).digest()


def normalize_address(raw: str) -> str:
    trimmed = raw.strip()
    return trimmed.lower() if trimmed.startswith("0x") or trimmed.startswith("0X") else trimmed


def _b64url_decode(segment: str) -> bytes:
    pad = "=" * ((4 - len(segment) % 4) % 4)
    return base64.urlsafe_b64decode((segment + pad).encode("ascii"))


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _verify_control_signature(
    action: str,
    ticket_key: bytes,
    song_id: str,
    user_address: str,
    ts_raw: str,
    sig_hex: str,
    now_sec: float | None = None,
) -> bool:
    if not song_id or not user_address or not ts_raw or not sig_hex:
        return False
    try:
        ts_val = int(ts_raw.strip())
    except ValueError as err:
        sys.stderr.write(f"[moq-gate] invalid {action} timestamp: {err}\n")
        return False
    now = int(time.time() if now_sec is None else now_sec)
    if abs(now - ts_val) > MAX_KICK_SKEW_SEC:
        return False
    target = normalize_address(user_address)
    payload = f"{action}:{song_id}:{target}:{ts_val}".encode("utf-8")
    expected = hmac.new(ticket_key, payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, sig_hex.strip().lower())


def verify_kick_signature(
    ticket_key: bytes,
    song_id: str,
    user_address: str,
    ts_raw: str,
    sig_hex: str,
    now_sec: float | None = None,
) -> bool:
    return _verify_control_signature("kick", ticket_key, song_id, user_address, ts_raw, sig_hex, now_sec)


def verify_unrevoke_signature(
    ticket_key: bytes,
    song_id: str,
    user_address: str,
    ts_raw: str,
    sig_hex: str,
    now_sec: float | None = None,
) -> bool:
    return _verify_control_signature("unrevoke", ticket_key, song_id, user_address, ts_raw, sig_hex, now_sec)


def verify_close_signature(
    ticket_key: bytes,
    song_id: str,
    ts_raw: str,
    sig_hex: str,
    now_sec: float | None = None,
) -> bool:
    return _verify_control_signature("close", ticket_key, song_id, "*", ts_raw, sig_hex, now_sec)


def verify_moq_jwt(
    ticket_key: bytes,
    token: str,
    now_sec: float | None = None,
) -> tuple[dict[str, Any], str] | None:
    parts = token.strip().split(".")
    if len(parts) != 3 or not all(parts):
        return None
    header_b64, claims_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{claims_b64}".encode("ascii")
    expected_sig = _b64url_encode(hmac.new(ticket_key, signing_input, hashlib.sha256).digest())
    if not hmac.compare_digest(expected_sig, sig_b64):
        return None
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        claims = json.loads(_b64url_decode(claims_b64).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as err:
        sys.stderr.write(f"[moq-gate] malformed JWT JSON payload: {err}\n")
        return None
    if not isinstance(header, dict) or header.get("alg") != "HS256" or header.get("kid") != MOQ_JWT_KID:
        return None
    if not isinstance(claims, dict):
        return None
    exp = claims.get("exp")
    now = time.time() if now_sec is None else now_sec
    if not isinstance(exp, (int, float)) or exp <= now:
        return None
    root = claims.get("root")
    if not isinstance(root, str) or not root.startswith("session/"):
        return None
    song_id = root[len("session/") :].strip("/")
    if not song_id:
        return None
    return claims, song_id
