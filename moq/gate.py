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


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _encode_resp(args: tuple[Any, ...]) -> bytes:
    parts = [f"*{len(args)}\r\n".encode("ascii")]
    for arg in args:
        raw = arg if isinstance(arg, bytes) else str(arg).encode("utf-8")
        parts.append(f"${len(raw)}\r\n".encode("ascii"))
        parts.append(raw)
        parts.append(b"\r\n")
    return b"".join(parts)


def _read_resp_line(rfile: Any) -> bytes:
    line = rfile.readline()
    if not line or not line.endswith(b"\r\n"):
        raise EOFError("Unexpected EOF reading Valkey RESP stream")
    return line[:-2]


def _read_resp(rfile: Any) -> Any:
    prefix = rfile.read(1)
    if not prefix:
        raise EOFError("Unexpected EOF reading Valkey RESP prefix")
    if prefix == b"+":
        return _read_resp_line(rfile).decode("utf-8", errors="replace")
    if prefix == b"-":
        msg = _read_resp_line(rfile).decode("utf-8", errors="replace")
        raise RuntimeError(f"Valkey error: {msg}")
    if prefix == b":":
        return int(_read_resp_line(rfile))
    if prefix == b"$":
        length = int(_read_resp_line(rfile))
        if length < 0:
            return None
        payload = rfile.read(length)
        crlf = rfile.read(2)
        if len(payload) != length or crlf != b"\r\n":
            raise EOFError("Truncated Valkey RESP bulk string")
        return payload.decode("utf-8", errors="replace")
    if prefix == b"*":
        count = int(_read_resp_line(rfile))
        if count < 0:
            return None
        return [_read_resp(rfile) for _ in range(count)]
    raise RuntimeError(f"Unsupported Valkey RESP type byte: {prefix!r}")


class _Stream:
    """Buffered socket reader for Valkey RESP frames without SocketIO timeout poisoning."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._buf = bytearray()
        self._eof = False

    def _has_tls_pending(self) -> bool:
        pending = getattr(self._sock, "pending", None)
        return callable(pending) and pending() > 0

    def _fill(self) -> bool:
        if self._eof:
            return False
        chunk = self._sock.recv(4096)
        if not chunk:
            self._eof = True
            return False
        self._buf.extend(chunk)
        return True

    def poll(self, timeout_sec: float) -> bool:
        """Return True when buffered bytes, readable app data, or EOF are ready; False on idle."""
        if self._buf or self._eof:
            return True
        if not self._has_tls_pending():
            readable, _, _ = select.select([self._sock], [], [], max(0.0, timeout_sec))
            if not readable:
                return False
        prev_timeout = self._sock.gettimeout()
        try:
            self._sock.settimeout(0.0)
            chunk = self._sock.recv(4096)
        except (BlockingIOError, ssl.SSLWantReadError, ssl.SSLWantWriteError):
            return False
        finally:
            if self._sock.fileno() >= 0:
                self._sock.settimeout(prev_timeout)
        if not chunk:
            self._eof = True
            return True
        self._buf.extend(chunk)
        return True

    def read(self, size: int) -> bytes:
        if size <= 0:
            return b""
        while len(self._buf) < size:
            if not self._fill():
                break
        out = bytes(self._buf[:size])
        del self._buf[: len(out)]
        return out

    def readline(self) -> bytes:
        while True:
            idx = self._buf.find(b"\n")
            if idx != -1:
                end = idx + 1
                out = bytes(self._buf[:end])
                del self._buf[:end]
                return out
            if not self._fill():
                out = bytes(self._buf)
                self._buf.clear()
                return out

    def close(self) -> None:
        self._buf.clear()
        self._eof = True


class ValkeyClient:
    """Minimal zero-dependency stdlib RESP2 client supporting redis:// and rediss:// TLS URIs."""

    def __init__(self, uri: str, *, timeout_sec: float = 3.0) -> None:
        parsed = urllib.parse.urlsplit(uri.strip())
        if parsed.scheme not in ("redis", "rediss") or not parsed.hostname:
            raise ValueError("VALKEY_REQUESTS_SERVICE_URI must use redis:// or rediss:// with a hostname")
        self._use_tls = parsed.scheme == "rediss"
        self._host = parsed.hostname
        self._port = int(parsed.port or 6379)
        self._username = urllib.parse.unquote(parsed.username) if parsed.username is not None else None
        self._password = urllib.parse.unquote(parsed.password) if parsed.password is not None else None
        db_raw = (parsed.path or "").lstrip("/").split("/", 1)[0]
        self._db = int(db_raw) if db_raw.isdigit() else 0
        self._timeout_sec = max(0.5, float(timeout_sec))
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._rfile: _Stream | None = None

    def _close_locked(self) -> None:
        if self._rfile is not None:
            self._rfile.close()
            self._rfile = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError as err:
                sys.stderr.write(f"[moq-gate] Valkey socket close warning: {err}\n")
            self._sock = None

    def _connect_locked(self) -> None:
        raw_sock = socket.create_connection((self._host, self._port), timeout=self._timeout_sec)
        raw_sock.settimeout(self._timeout_sec)
        raw_sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        if self._use_tls:
            verify_paths = ssl.get_default_verify_paths()
            if verify_paths.cafile or verify_paths.capath:
                ctx = ssl.create_default_context()
            else:
                cafile = next(
                    (c for c in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt") if os.path.isfile(c)),
                    None,
                )
                ctx = ssl.create_default_context(cafile=cafile)
            sni = None if _is_ip_literal(self._host) else self._host
            try:
                sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=sni)
            except Exception:
                raw_sock.close()
                raise
        else:
            sock = raw_sock
        rfile = _Stream(sock)
        self._sock = sock
        self._rfile = rfile
        if self._password is not None:
            if self._username:
                self._send_and_read_locked(("AUTH", self._username, self._password))
            else:
                self._send_and_read_locked(("AUTH", self._password))
        if self._db > 0:
            self._send_and_read_locked(("SELECT", str(self._db)))

    def _send_and_read_locked(self, args: tuple[Any, ...]) -> Any:
        assert self._sock is not None and self._rfile is not None
        self._sock.sendall(_encode_resp(args))
        return _read_resp(self._rfile)

    def execute(self, *args: Any) -> Any:
        with self._lock:
            last_err: Exception | None = None
            for attempt in range(2):
                try:
                    if self._sock is None or self._rfile is None:
                        self._connect_locked()
                    return self._send_and_read_locked(args)
                except (OSError, EOFError, ConnectionError) as err:
                    last_err = err
                    sys.stderr.write(f"[moq-gate] Valkey command {args[0]} attempt {attempt + 1} failed: {err}\n")
                    self._close_locked()
            assert last_err is not None
            raise last_err

    def open_subscription(self, channel: str, *, read_timeout_sec: float = 10.0) -> tuple[socket.socket, _Stream]:
        """Connect, authenticate, and SUBSCRIBE on a dedicated socket for Pub/Sub consumption."""
        with self._lock:
            self._close_locked()
            self._connect_locked()
            assert self._sock is not None and self._rfile is not None
            ack = self._send_and_read_locked(("SUBSCRIBE", channel))
            if not isinstance(ack, list) or len(ack) < 3 or str(ack[0]).lower() != "subscribe":
                self._close_locked()
                raise RuntimeError(f"Unexpected Valkey SUBSCRIBE reply: {ack!r}")
            self._sock.settimeout(max(0.1, float(read_timeout_sec)))
            return self._sock, self._rfile

    def close(self) -> None:
        with self._lock:
            self._close_locked()


def _resolve_valkey_client(valkey_uri: str | None, valkey_client: Any) -> Any:
    if valkey_client is not None:
        return valkey_client
    resolved = (
        valkey_uri.strip()
        if valkey_uri is not None
        else os.environ.get("VALKEY_REQUESTS_SERVICE_URI", "").strip()
    )
    if not resolved:
        return None
    return ValkeyClient(resolved)


class RevocationStore:
    """Multi-replica room revocation store backed by VALKEY_REQUESTS_SERVICE_URI (memory fallback only when unset)."""

    def __init__(
        self,
        ttl_sec: int = DEFAULT_REVOCATION_TTL_SEC,
        *,
        valkey_uri: str | None = None,
        valkey_client: Any = None,
    ) -> None:
        self._ttl_sec = max(1, int(ttl_sec))
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str], float] = {}
        self._room_closes: dict[str, tuple[int, float]] = {}
        self._valkey = _resolve_valkey_client(valkey_uri, valkey_client)

    @property
    def backend(self) -> str:
        return "valkey" if self._valkey is not None else "memory"

    @staticmethod
    def user_key(song_id: str, user_address: str) -> str:
        return f"moq:revoked:{song_id.strip()}:{normalize_address(user_address)}"

    @staticmethod
    def room_key(song_id: str) -> str:
        return f"moq:revoked:{song_id.strip()}:*"

    def _prune_locked(self, now: float) -> None:
        expired = [key for key, exp in self._entries.items() if exp <= now]
        for key in expired:
            del self._entries[key]
        expired_rooms = [room for room, (_closed_at, exp) in self._room_closes.items() if exp <= now]
        for room in expired_rooms:
            del self._room_closes[room]

    def revoke(self, song_id: str, user_address: str, now_sec: float | None = None) -> float:
        now = time.time() if now_sec is None else now_sec
        expires_at = now + self._ttl_sec
        if self._valkey is not None:
            self._valkey.execute("SET", self.user_key(song_id, user_address), str(int(expires_at)), "EX", self._ttl_sec)
            return expires_at
        key = (song_id.strip(), normalize_address(user_address))
        with self._lock:
            self._prune_locked(now)
            self._entries[key] = expires_at
        return expires_at

    def revoke_room(self, song_id: str, now_sec: float | None = None) -> int:
        now = time.time() if now_sec is None else now_sec
        closed_at = int(now)
        expires_at = now + self._ttl_sec
        clean_song = song_id.strip()
        if self._valkey is not None:
            self._valkey.execute("SET", self.room_key(clean_song), str(closed_at), "EX", self._ttl_sec)
            return closed_at
        with self._lock:
            self._prune_locked(now)
            self._room_closes[clean_song] = (closed_at, expires_at)
        return closed_at

    def unrevoke(self, song_id: str, user_address: str, now_sec: float | None = None) -> bool:
        now = time.time() if now_sec is None else now_sec
        clean_song = song_id.strip()
        clean_user = user_address.strip()
        if self._valkey is not None:
            key = self.room_key(clean_song) if clean_user == "*" else self.user_key(clean_song, clean_user)
            removed = self._valkey.execute("DEL", key)
            return bool(removed and int(removed) > 0)
        with self._lock:
            self._prune_locked(now)
            if clean_user == "*":
                return self._room_closes.pop(clean_song, None) is not None
            key_tuple = (clean_song, normalize_address(clean_user))
            return self._entries.pop(key_tuple, None) is not None

    def is_revoked(
        self,
        song_id: str,
        user_address: str,
        now_sec: float | None = None,
        token_iat: int | float | None = None,
    ) -> bool:
        now = time.time() if now_sec is None else now_sec
        clean_song = song_id.strip()
        if self._valkey is not None:
            vals = self._valkey.execute("MGET", self.user_key(clean_song, user_address), self.room_key(clean_song))
            user_val = vals[0] if isinstance(vals, list) and len(vals) >= 1 else None
            room_val = vals[1] if isinstance(vals, list) and len(vals) >= 2 else None
            if user_val is not None:
                return True
            if room_val is not None:
                try:
                    closed_at = int(room_val)
                except ValueError as err:
                    sys.stderr.write(f"[moq-gate] malformed room close timestamp in Valkey: {err}\n")
                    return True
                return token_iat is None or int(token_iat) <= closed_at
            return False
        key = (clean_song, normalize_address(user_address))
        with self._lock:
            self._prune_locked(now)
            exp = self._entries.get(key)
            if exp is not None and exp > now:
                return True
            room_entry = self._room_closes.get(clean_song)
            if room_entry is not None:
                closed_at, room_exp = room_entry
                if room_exp > now and (token_iat is None or int(token_iat) <= closed_at):
                    return True
            return False


class SessionTracker:
    """Tracks live moq-relay session IDs per (song_id, user_address) in Valkey across replicas (memory only when unset)."""

    def __init__(
        self,
        max_sessions: int = 8192,
        *,
        ttl_sec: int = DEFAULT_REVOCATION_TTL_SEC,
        valkey_uri: str | None = None,
        valkey_client: Any = None,
    ) -> None:
        self._max_sessions = max(16, int(max_sessions))
        self._ttl_sec = max(1, int(ttl_sec))
        self._lock = threading.Lock()
        self._by_peer: dict[tuple[str, str], set[str]] = {}
        self._by_id: dict[str, tuple[str, str]] = {}
        self._valkey = _resolve_valkey_client(valkey_uri, valkey_client)

    @property
    def backend(self) -> str:
        return "valkey" if self._valkey is not None else "memory"

    @staticmethod
    def sessions_key(song_id: str, user_address: str) -> str:
        return f"moq:sessions:{song_id.strip()}:{normalize_address(user_address)}"

    @staticmethod
    def session_meta_key(session_id: str) -> str:
        return f"moq:session:{session_id.strip()}"

    def track(self, song_id: str, user_address: str, session_id: str) -> None:
        sid = session_id.strip()
        clean_song = song_id.strip()
        target = normalize_address(user_address)
        if not sid or not clean_song or not target:
            return
        if self._valkey is not None:
            meta_key = self.session_meta_key(sid)
            prev_raw = self._valkey.execute("GET", meta_key)
            if isinstance(prev_raw, str) and prev_raw:
                try:
                    prev_obj = json.loads(prev_raw)
                    prev_song = str(prev_obj.get("songId") or "")
                    prev_user = str(prev_obj.get("userAddress") or "")
                    if (prev_song, prev_user) != (clean_song, target) and prev_song and prev_user:
                        self._valkey.execute("SREM", self.sessions_key(prev_song, prev_user), sid)
                except ValueError as err:
                    sys.stderr.write(f"[moq-gate] malformed Valkey session meta for {sid}: {err}\n")
            skey = self.sessions_key(clean_song, target)
            self._valkey.execute("SADD", skey, sid)
            self._valkey.execute("EXPIRE", skey, self._ttl_sec)
            self._valkey.execute(
                "SET",
                meta_key,
                json.dumps({"songId": clean_song, "userAddress": target}),
                "EX",
                self._ttl_sec,
            )
            return
        peer_key = (clean_song, target)
        with self._lock:
            prev = self._by_id.get(sid)
            if prev and prev != peer_key:
                prev_set = self._by_peer.get(prev)
                if prev_set:
                    prev_set.discard(sid)
                    if not prev_set:
                        del self._by_peer[prev]
            if len(self._by_id) >= self._max_sessions and sid not in self._by_id:
                oldest_sid = next(iter(self._by_id))
                oldest_peer = self._by_id.pop(oldest_sid)
                oldest_set = self._by_peer.get(oldest_peer)
                if oldest_set:
                    oldest_set.discard(oldest_sid)
                    if not oldest_set:
                        del self._by_peer[oldest_peer]
            self._by_id[sid] = peer_key
            self._by_peer.setdefault(peer_key, set()).add(sid)

    def untrack_session(self, session_id: str) -> bool:
        sid = session_id.strip()
        if not sid:
            return False
        if self._valkey is not None:
            meta_key = self.session_meta_key(sid)
            raw = self._valkey.execute("GET", meta_key)
            if not isinstance(raw, str) or not raw:
                return False
            self._valkey.execute("DEL", meta_key)
            try:
                obj = json.loads(raw)
                song_id = str(obj.get("songId") or "")
                user_address = str(obj.get("userAddress") or "")
                if song_id and user_address:
                    self._valkey.execute("SREM", self.sessions_key(song_id, user_address), sid)
            except ValueError as err:
                sys.stderr.write(f"[moq-gate] malformed Valkey session meta during untrack {sid}: {err}\n")
            return True
        with self._lock:
            peer_key = self._by_id.pop(sid, None)
            if peer_key is None:
                return False
            peer_set = self._by_peer.get(peer_key)
            if peer_set:
                peer_set.discard(sid)
                if not peer_set:
                    del self._by_peer[peer_key]
            return True

    def sessions_for(self, song_id: str, user_address: str) -> list[str]:
        clean_song = song_id.strip()
        target = normalize_address(user_address)
        if self._valkey is not None:
            members = self._valkey.execute("SMEMBERS", self.sessions_key(clean_song, target))
            if not isinstance(members, list):
                return []
            return sorted(str(m) for m in members if isinstance(m, str) and m)
        peer_key = (clean_song, target)
        with self._lock:
            return sorted(self._by_peer.get(peer_key, ()))


def trigger_live_revalidation(
    internal_upstream: str,
    song_id: str,
    session_ids: list[str],
    timeout_sec: float = 2.0,
) -> tuple[bool, int]:
    """Force moq-relay to immediately revalidate live QUIC sessions via --internal-listen POST /sessions/revalidate."""
    clean = internal_upstream.strip().rstrip("/")
    if not clean:
        return False, 0
    parsed = urllib.parse.urlsplit(clean)
    host_header = parsed.netloc
    targets = (
        [f"{clean}/sessions/revalidate?id={urllib.parse.quote(sid, safe='')}" for sid in session_ids]
        if session_ids
        else [f"{clean}/sessions/revalidate?prefix={urllib.parse.quote(f'session/{song_id}', safe='/')}"]
    )
    ok_count = 0
    for url in targets:
        req = urllib.request.Request(
            url,
            data=b"",
            headers={"Host": host_header} if host_header else {},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                resp.read()
                if 200 <= resp.status < 300:
                    ok_count += 1
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            sys.stderr.write(f"[moq-gate] live revalidation call failed for {url}: {err}\n")
    return ok_count > 0, len(targets)


def compute_cert_sha256_hex(cert_path: str) -> str | None:
    if not cert_path or not os.path.isfile(cert_path):
        return None
    try:
        der = subprocess.check_output(
            ["openssl", "x509", "-in", cert_path, "-outform", "DER"],
            stderr=subprocess.PIPE,
            timeout=5,
        )
        return hashlib.sha256(der).hexdigest().lower()
    except (OSError, subprocess.SubprocessError) as err:
        sys.stderr.write(f"[moq-gate] failed to compute certificate SHA-256 from {cert_path}: {err}\n")
        return None


def publish_revalidation_event(
    valkey_client: Any,
    song_id: str,
    user_address: str,
    *,
    channel: str = REVALIDATE_CHANNEL,
) -> bool:
    """Publish a cross-replica live revalidation trigger (<room>:<user> or <room>:*) via Valkey Pub/Sub."""
    if valkey_client is None:
        return False
    clean_song = song_id.strip()
    if not clean_song:
        return False
    target = "*" if user_address.strip() == "*" else normalize_address(user_address)
    if not target:
        return False
    payload = f"{clean_song}:{target}"
    try:
        valkey_client.execute("PUBLISH", channel, payload)
        return True
    except (OSError, EOFError, ConnectionError, RuntimeError) as err:
        sys.stderr.write(f"[moq-gate] Valkey PUBLISH {channel} failed for {payload}: {err}\n")
        return False


class RevalidationSubscriber:
    """Background Valkey Pub/Sub listener that triggers local moq-relay live revalidation on sibling-pod kicks/closes."""

    def __init__(
        self,
        valkey_uri: str,
        internal_upstream: str,
        sessions: SessionTracker,
        *,
        channel: str = REVALIDATE_CHANNEL,
        reconnect_delay_sec: float = 0.5,
        poll_sec: float = 0.25,
        read_timeout_sec: float = 10.0,
        idle_ping_sec: float = 30.0,
    ) -> None:
        self._valkey_uri = valkey_uri.strip()
        self._internal_upstream = internal_upstream.strip().rstrip("/")
        self._sessions = sessions
        self._channel = channel
        self._reconnect_delay_sec = max(0.05, float(reconnect_delay_sec))
        self._poll_sec = max(0.02, float(poll_sec))
        self._read_timeout_sec = max(0.1, float(read_timeout_sec))
        self._idle_ping_sec = max(0.0, float(idle_ping_sec))
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._client = ValkeyClient(self._valkey_uri, timeout_sec=3.0)
        self._thread: threading.Thread | None = None

    def start(self, *, wait_ready_sec: float = 1.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._ready.clear()
        self._thread = threading.Thread(target=self._run, name="moq-revalidate-sub", daemon=True)
        self._thread.start()
        if wait_ready_sec > 0:
            self._ready.wait(timeout=wait_ready_sec)

    def stop(self, timeout_sec: float = 2.0) -> None:
        self._stop.set()
        grace = min(timeout_sec, self._poll_sec + 0.15)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=grace)
        if self._thread is not None and self._thread.is_alive():
            self._client.close()
            self._thread.join(timeout=max(0.1, timeout_sec - grace))
        else:
            self._client.close()

    def _dispatch_payload(self, payload: str) -> None:
        song_id, sep, target = payload.partition(":")
        clean_song = song_id.strip()
        clean_target = target.strip()
        if not sep or not clean_song:
            return
        if not clean_target or clean_target == "*":
            session_ids: list[str] = []
        else:
            try:
                session_ids = self._sessions.sessions_for(clean_song, clean_target)
            except (OSError, EOFError, ConnectionError, RuntimeError) as err:
                sys.stderr.write(f"[moq-gate] subscriber session lookup failed for {payload}: {err}\n")
                session_ids = []
        trigger_live_revalidation(self._internal_upstream, clean_song, session_ids)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                sock, stream = self._client.open_subscription(
                    self._channel,
                    read_timeout_sec=self._read_timeout_sec,
                )
                self._ready.set()
                last_activity = time.monotonic()
                ping_sent_at: float | None = None
                while not self._stop.is_set():
                    if not stream.poll(self._poll_sec):
                        if self._stop.is_set():
                            break
                        now = time.monotonic()
                        if ping_sent_at is not None:
                            if now - ping_sent_at >= self._read_timeout_sec:
                                raise TimeoutError("Valkey Pub/Sub PING timed out")
                        elif self._idle_ping_sec > 0 and now - last_activity >= self._idle_ping_sec:
                            sock.sendall(_encode_resp(("PING",)))
                            ping_sent_at = now
                        continue
                    if self._stop.is_set():
                        break
                    frame = _read_resp(stream)
                    last_activity = time.monotonic()
                    ping_sent_at = None
                    if (
                        isinstance(frame, list)
                        and len(frame) >= 3
                        and str(frame[0]).lower() == "message"
                        and str(frame[1]) == self._channel
                        and isinstance(frame[2], str)
                    ):
                        self._dispatch_payload(frame[2])
            except (EOFError, OSError, ConnectionError, RuntimeError, ValueError) as err:
                if not self._stop.is_set():
                    sys.stderr.write(f"[moq-gate] Valkey Pub/Sub listener error on {self._channel}: {err}\n")
                self._client.close()
                if not self._stop.is_set():
                    self._stop.wait(timeout=self._reconnect_delay_sec)
        self._client.close()


def make_handler(
    ticket_key: bytes,
    revocations: RevocationStore,
    auth_upstream: str,
    relay_upstream: str,
    cert_path: str,
    internal_upstream: str = "",
    sessions: SessionTracker | None = None,
    valkey_client: Any = None,
) -> type[BaseHTTPRequestHandler]:
    clean_auth = auth_upstream.rstrip("/")
    clean_relay = relay_upstream.rstrip("/")
    clean_internal = internal_upstream.rstrip("/")
    session_tracker = sessions if sessions is not None else SessionTracker()
    publisher = valkey_client if valkey_client is not None else getattr(revocations, "_valkey", None)

    class MoqGateHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[moq-gate] {self.address_string()} - {fmt % args}\n")

        def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            self._send_bytes(status, json.dumps(payload).encode("utf-8"), "application/json")

        def _proxy_upstream(self, base_url: str, path_and_query: str, method: str, body: bytes | None) -> None:
            target = f"{base_url}{path_and_query}"
            headers: dict[str, str] = {}
            for key in ("Authorization", "Content-Type", "Accept"):
                val = self.headers.get(key)
                if val:
                    headers[key] = val
            req = urllib.request.Request(target, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    raw = resp.read()
                    ctype = resp.headers.get("Content-Type", "application/octet-stream")
                    self._send_bytes(resp.status, raw, ctype)
            except urllib.error.HTTPError as err:
                err_body = err.read()
                ctype = err.headers.get("Content-Type", "text/plain") if err.headers else "text/plain"
                self._send_bytes(err.code, err_body, ctype)
            except (urllib.error.URLError, TimeoutError, OSError) as err:
                sys.stderr.write(f"[moq-gate] upstream proxy error for {target}: {err}\n")
                self._send_json(502, {"error": "Upstream relay unavailable"})

        def _extract_token_from_query_str(self, query_str: str) -> str:
            if not query_str:
                return ""
            cleaned = query_str[1:] if query_str.startswith("?") else query_str
            query = urllib.parse.parse_qs(cleaned)
            for key in ("jwt", "token"):
                vals = query.get(key)
                if vals and vals[0].strip():
                    return vals[0].strip()
            return ""

        def _extract_auth_envelope(
            self,
            parsed: urllib.parse.ParseResult,
            body: bytes | None,
        ) -> tuple[str, str, str]:
            """Returns (jwt_token, session_id, event_kind) from URL, headers, or moq_auth::Request JSON."""
            session_id = ""
            event_kind = ""
            body_token = ""
            if body:
                try:
                    data = json.loads(body.decode("utf-8"))
                except (ValueError, UnicodeDecodeError) as err:
                    sys.stderr.write(f"[moq-gate] non-JSON auth POST body: {err}\n")
                    data = None
                if isinstance(data, dict):
                    raw_id = data.get("id")
                    if isinstance(raw_id, str):
                        session_id = raw_id.strip()
                    raw_event = data.get("event")
                    if isinstance(raw_event, str):
                        event_kind = raw_event.strip().lower()
                    raw_query = data.get("query")
                    if isinstance(raw_query, str):
                        body_token = self._extract_token_from_query_str(raw_query)
                    if not body_token:
                        raw_token_obj = data.get("token")
                        if isinstance(raw_token_obj, dict) and isinstance(raw_token_obj.get("value"), str):
                            raw_val = raw_token_obj["value"].strip()
                            if raw_val.count(".") == 2:
                                body_token = raw_val
                            elif raw_val:
                                try:
                                    decoded = _b64url_decode(raw_val).decode("utf-8").strip()
                                    if decoded.count(".") == 2:
                                        body_token = decoded
                                except (ValueError, UnicodeDecodeError) as err:
                                    sys.stderr.write(f"[moq-gate] failed to decode moq_auth token value: {err}\n")

            if body_token:
                return body_token, session_id, event_kind

            url_token = self._extract_token_from_query_str(parsed.query)
            if url_token:
                return url_token, session_id, event_kind

            auth_header = self.headers.get("Authorization", "").strip()
            if auth_header.lower().startswith("bearer "):
                return auth_header[7:].strip(), session_id, event_kind

            return "", session_id, event_kind

        def _proxy_auth_upstream(
            self,
            parsed: urllib.parse.ParseResult,
            method: str,
            body: bytes | None,
        ) -> None:
            upstream_path = parsed.path
            if upstream_path == "/auth":
                upstream_path = "/"
            elif upstream_path.startswith("/auth/"):
                upstream_path = upstream_path[len("/auth") :]
            full = f"{upstream_path}?{parsed.query}" if parsed.query else upstream_path
            self._proxy_upstream(clean_auth, full, method, body)

        def _handle_auth(self, method: str) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            body = self._read_body() if method == "POST" else None
            token, session_id, event_kind = self._extract_auth_envelope(parsed, body)

            if event_kind == "end":
                if session_id:
                    session_tracker.untrack_session(session_id)
                if clean_auth:
                    self._proxy_auth_upstream(parsed, method, body)
                    return
                self._send_json(200, {"ended": True, "sessionId": session_id})
                return

            if not token:
                self._send_json(401, {"error": "Missing room ticket"})
                return
            verified = verify_moq_jwt(ticket_key, token)
            if verified is None:
                self._send_json(401, {"error": "Invalid or expired room ticket"})
                return
            claims, song_id = verified
            sub = str(claims.get("sub") or "")
            raw_iat = claims.get("iat")
            token_iat = int(raw_iat) if isinstance(raw_iat, (int, float)) else None
            if sub and revocations.is_revoked(song_id, sub, token_iat=token_iat):
                if session_id:
                    session_tracker.untrack_session(session_id)
                self._send_json(401, {"error": "Room session revoked"})
                return
            if session_id and sub:
                session_tracker.track(song_id, sub, session_id)
            if clean_auth:
                self._proxy_auth_upstream(parsed, method, body)
                return
            self._send_json(200, {"authorized": True, "songId": song_id, "claims": claims})

        def _read_body(self) -> bytes:
            raw_len = self.headers.get("Content-Length")
            if not raw_len:
                return b""
            try:
                length = int(raw_len)
            except ValueError as err:
                sys.stderr.write(f"[moq-gate] invalid Content-Length header: {err}\n")
                return b""
            if length <= 0 or length > MAX_BODY_BYTES:
                return b""
            return self.rfile.read(length)

        def _handle_kick(self, song_id: str) -> None:
            ts_header = self.headers.get("x-room-kick-ts", "")
            sig_header = self.headers.get("x-room-kick-sig", "")
            body = self._read_body()
            try:
                data = json.loads(body.decode("utf-8")) if body else {}
            except (ValueError, UnicodeDecodeError) as err:
                sys.stderr.write(f"[moq-gate] malformed kick JSON body: {err}\n")
                self._send_json(400, {"error": "Invalid JSON body"})
                return
            if not isinstance(data, dict):
                self._send_json(400, {"error": "Invalid JSON object"})
                return
            user_address = str(data.get("userAddress") or "").strip()
            body_song_id = str(data.get("songId") or song_id).strip()
            if not user_address or body_song_id != song_id:
                self._send_json(400, {"error": "songId and userAddress are required"})
                return
            if not verify_kick_signature(ticket_key, song_id, user_address, ts_header, sig_header):
                self._send_json(401, {"error": "Invalid kick signature"})
                return
            expires_at = revocations.revoke(song_id, user_address)
            active_sessions = session_tracker.sessions_for(song_id, user_address)
            revalidated, targeted = trigger_live_revalidation(clean_internal, song_id, active_sessions)
            published = publish_revalidation_event(publisher, song_id, user_address)
            self._send_json(
                200,
                {
                    "kicked": True,
                    "songId": song_id,
                    "userAddress": normalize_address(user_address),
                    "expiresAt": int(expires_at),
                    "revalidated": revalidated,
                    "sessionsTargeted": targeted,
                    "published": published,
                },
            )

        def _handle_unrevoke(self, song_id: str) -> None:
            ts_header = self.headers.get("x-room-unrevoke-ts", "")
            sig_header = self.headers.get("x-room-unrevoke-sig", "")
            body = self._read_body()
            try:
                data = json.loads(body.decode("utf-8")) if body else {}
            except (ValueError, UnicodeDecodeError) as err:
                sys.stderr.write(f"[moq-gate] malformed unrevoke JSON body: {err}\n")
                self._send_json(400, {"error": "Invalid JSON body"})
                return
            if not isinstance(data, dict):
                self._send_json(400, {"error": "Invalid JSON object"})
                return
            user_address = str(data.get("userAddress") or "").strip()
            body_song_id = str(data.get("songId") or song_id).strip()
            if not user_address or body_song_id != song_id:
                self._send_json(400, {"error": "songId and userAddress are required"})
                return
            if not verify_unrevoke_signature(ticket_key, song_id, user_address, ts_header, sig_header):
                self._send_json(401, {"error": "Invalid unrevoke signature"})
                return
            was_revoked = revocations.unrevoke(song_id, user_address)
            self._send_json(
                200,
                {
                    "unrevoked": True,
                    "wasRevoked": was_revoked,
                    "songId": song_id,
                    "userAddress": normalize_address(user_address),
                },
            )

        def _handle_close(self, song_id: str) -> None:
            ts_header = self.headers.get("x-room-close-ts", "")
            sig_header = self.headers.get("x-room-close-sig", "")
            body = self._read_body()
            try:
                data = json.loads(body.decode("utf-8")) if body else {}
            except (ValueError, UnicodeDecodeError) as err:
                sys.stderr.write(f"[moq-gate] malformed close JSON body: {err}\n")
                self._send_json(400, {"error": "Invalid JSON body"})
                return
            if not isinstance(data, dict):
                self._send_json(400, {"error": "Invalid JSON object"})
                return
            body_song_id = str(data.get("songId") or song_id).strip()
            if body_song_id != song_id:
                self._send_json(400, {"error": "songId mismatch"})
                return
            if not verify_close_signature(ticket_key, song_id, ts_header, sig_header):
                self._send_json(401, {"error": "Invalid close signature"})
                return
            closed_at = revocations.revoke_room(song_id)
            revoked_users: list[str] = []
            raw_users = data.get("userAddresses")
            if isinstance(raw_users, list):
                for item in raw_users:
                    if isinstance(item, str) and item.strip():
                        revocations.revoke(song_id, item)
                        revoked_users.append(normalize_address(item))
            revalidated, targeted = trigger_live_revalidation(clean_internal, song_id, [])
            published = publish_revalidation_event(publisher, song_id, "*")
            self._send_json(
                200,
                {
                    "closed": True,
                    "songId": song_id,
                    "closedAt": closed_at,
                    "revokedUsers": revoked_users,
                    "revalidated": revalidated,
                    "sessionsTargeted": targeted,
                    "published": published,
                },
            )

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            if path == "/health":
                if clean_relay:
                    self._proxy_upstream(clean_relay, "/health", "GET", None)
                else:
                    self._send_json(200, {"status": "ok"})
                return
            if path == "/certificate.sha256":
                if clean_relay:
                    self._proxy_upstream(clean_relay, "/certificate.sha256", "GET", None)
                    return
                digest = compute_cert_sha256_hex(cert_path)
                if digest:
                    self._send_bytes(200, (digest + "\n").encode("ascii"), "text/plain; charset=utf-8")
                    return
                self._send_json(503, {"error": "Certificate fingerprint unavailable"})
                return
            if path == "/auth" or path.startswith("/auth/"):
                self._handle_auth("GET")
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            if path == "/auth" or path.startswith("/auth/"):
                self._handle_auth("POST")
                return
            segments = [seg for seg in path.split("/") if seg]
            if len(segments) == 3 and segments[0] == "session" and segments[2] in ("kick", "unrevoke", "close"):
                song_id = urllib.parse.unquote(segments[1]).strip()
                if song_id:
                    if segments[2] == "kick":
                        self._handle_kick(song_id)
                    elif segments[2] == "unrevoke":
                        self._handle_unrevoke(song_id)
                    else:
                        self._handle_close(song_id)
                    return
            self._send_json(404, {"error": "Not found"})

    return MoqGateHandler


def create_server(
    host: str,
    port: int,
    *,
    secret: str,
    auth_upstream: str = "",
    relay_upstream: str = "",
    internal_upstream: str = "",
    cert_path: str = "",
    revocation_ttl_sec: int = DEFAULT_REVOCATION_TTL_SEC,
    valkey_uri: str | None = None,
    valkey_client: Any = None,
) -> tuple[ThreadingHTTPServer, RevocationStore]:
    ticket_key = derive_ticket_key(secret)
    resolved_valkey_uri = (
        valkey_uri.strip()
        if valkey_uri is not None
        else os.environ.get("VALKEY_REQUESTS_SERVICE_URI", "").strip()
    )
    shared_valkey = _resolve_valkey_client(valkey_uri, valkey_client)
    revocations = RevocationStore(
        ttl_sec=revocation_ttl_sec,
        valkey_uri="" if shared_valkey is None else None,
        valkey_client=shared_valkey,
    )
    sessions = SessionTracker(
        ttl_sec=revocation_ttl_sec,
        valkey_uri="" if shared_valkey is None else None,
        valkey_client=shared_valkey,
    )
    handler = make_handler(
        ticket_key,
        revocations,
        auth_upstream,
        relay_upstream,
        cert_path,
        internal_upstream=internal_upstream,
        sessions=sessions,
        valkey_client=shared_valkey,
    )
    server = ThreadingHTTPServer((host, port), handler)
    subscriber: RevalidationSubscriber | None = None
    if resolved_valkey_uri and internal_upstream.strip():
        subscriber = RevalidationSubscriber(resolved_valkey_uri, internal_upstream, sessions)
        subscriber.start()
        setattr(server, "revalidation_subscriber", subscriber)
        orig_server_close = server.server_close

        def _close_with_subscriber() -> None:
            subscriber.stop()
            orig_server_close()

        server.server_close = _close_with_subscriber  # type: ignore[method-assign]
    return server, revocations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MoQ authenticated revocation gate")
    parser.add_argument("--listen", default="0.0.0.0:4443", help="Bind host:port for HTTP gate")
    parser.add_argument("--auth-upstream", default="", help="Upstream moq auth serve base URL")
    parser.add_argument("--relay-upstream", default="", help="Upstream moq-relay loopback HTTP base URL")
    parser.add_argument("--internal-upstream", default="", help="Upstream moq-relay --internal-listen base URL")
    parser.add_argument("--cert-path", default="", help="Optional PEM certificate path for /certificate.sha256")
    parser.add_argument("--revocation-ttl", type=int, default=DEFAULT_REVOCATION_TTL_SEC)
    args = parser.parse_args(argv)

    secret = os.environ.get("THIRDWEB_WEBHOOK_SECRET", "").strip()
    if not secret:
        sys.stderr.write("[moq-gate] THIRDWEB_WEBHOOK_SECRET is required\n")
        return 1

    host, sep, port_str = args.listen.rpartition(":")
    if not sep:
        sys.stderr.write(f"[moq-gate] invalid --listen address: {args.listen}\n")
        return 1
    port = int(port_str)

    server, _ = create_server(
        host or "0.0.0.0",
        port,
        secret=secret,
        auth_upstream=args.auth_upstream,
        relay_upstream=args.relay_upstream,
        internal_upstream=args.internal_upstream,
        cert_path=args.cert_path,
        revocation_ttl_sec=args.revocation_ttl,
    )
    sys.stderr.write(f"[moq-gate] listening on {host or '0.0.0.0'}:{port}\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        sys.stderr.write("[moq-gate] shutting down on signal\n")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
