"""DNS-pinned SSRF-safe public URL validation and R2-authenticated streaming downloads."""
from __future__ import annotations

import http.client
import ipaddress
from pathlib import Path
import socket
from socket import getaddrinfo as resolve_host
import time
import urllib.error
import urllib.parse
import urllib.request


MAX_AUDIO_BYTES = 200 * 1024 * 1024  # Existing API audio upload boundary.
DOWNLOAD_TIMEOUT_SECONDS = 90  # Network I/O bound, not a GPU job deadline.
_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".svc", ".cluster.local")


class DownloadError(ValueError):
    """Typed download/SSRF validation error carrying HTTP status semantics."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def public_url(src: str, *, allow_cloudflare_api: bool = False) -> tuple[urllib.parse.SplitResult, list[str]]:
    parsed = urllib.parse.urlsplit(src)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password:
        raise DownloadError(400, "Invalid source audio URL")
    host = parsed.hostname.lower().rstrip(".")
    if not (allow_cloudflare_api and host == "api.cloudflare.com" and parsed.scheme == "https"):
        if host == "localhost" or host.endswith(_BLOCKED_SUFFIXES):
            raise DownloadError(403, "Source audio URL must resolve to a public address")
    try:
        answers = resolve_host(
            parsed.hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except OSError as exc:
        raise RuntimeError("Source audio host could not be resolved") from exc
    if not answers or any(not ipaddress.ip_address(item[4][0]).is_global for item in answers):
        raise DownloadError(403, "Source audio URL must resolve to a public address")
    ordered = sorted(answers, key=lambda item: 0 if item[0] == socket.AF_INET else 1)
    addresses = list(dict.fromkeys(item[4][0] for item in ordered))
    return parsed, addresses


def _connect_pinned(addresses, port, timeout=None, source_address=None):
    candidates = [addresses] if isinstance(addresses, str) else list(addresses)
    last_exc = None
    for addr in candidates:
        try:
            return socket.create_connection((addr, port), timeout, source_address)
        except OSError as exc:
            last_exc = exc
    if last_exc is not None:
        raise last_exc
    raise OSError("No resolved address available for connection")


class _PinnedHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, request):
        parsed, addresses = public_url(request.full_url)

        def connection(host, **kwargs):
            conn = http.client.HTTPConnection(host, **kwargs)
            conn._create_connection = (
                lambda target, timeout=None, source_address=None: _connect_pinned(
                    addresses, parsed.port or 80, timeout, source_address
                )
            )
            return conn

        return self.do_open(connection, request)


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, request):
        parsed, addresses = public_url(request.full_url)

        def connection(host, **kwargs):
            conn = http.client.HTTPSConnection(host, **kwargs)
            conn._create_connection = (
                lambda target, timeout=None, source_address=None: _connect_pinned(
                    addresses, parsed.port or 443, timeout, source_address
                )
            )
            return conn

        kwargs = {"context": self._context}
        if hasattr(self, "_check_hostname"):
            kwargs["check_hostname"] = self._check_hostname
        return self.do_open(connection, request, **kwargs)


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        public_url(newurl)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and redirected.has_header("Authorization"):
            redirected.remove_header("Authorization")
        return redirected


def download_url(
    src: str,
    target: Path | str,
    *,
    max_bytes: int = MAX_AUDIO_BYTES,
    timeout: float = DOWNLOAD_TIMEOUT_SECONDS,
    require_audio_mime: bool = True,
    require_nonempty: bool = False,
) -> None:
    target_path = Path(target)
    public_url(src)
    req_url = src
    req_headers = {"User-Agent": "rawchunks-audio-worker"}
    try:
        from acestep.api.adapters import r2_authenticated_request

        req_url, req_headers = r2_authenticated_request(src)
        if req_url != src:
            public_url(req_url, allow_cloudflare_api=True)
    except Exception:
        req_url = src
        req_headers = {"User-Agent": "rawchunks-audio-worker"}

    deadline = time.monotonic() + timeout
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _SafeRedirect(),
        _PinnedHTTPHandler(),
        _PinnedHTTPSHandler(),
    )

    def _open_req(url: str, headers: dict[str, str]):
        return opener.open(urllib.request.Request(url, headers=headers), timeout=timeout)

    try:
        try:
            resp_ctx = _open_req(req_url, req_headers)
        except urllib.error.HTTPError:
            if req_url == src:
                raise
            resp_ctx = _open_req(src, {"User-Agent": "rawchunks-audio-worker"})
        with resp_ctx as response, open(target_path, "xb") as out:
            length = response.headers.get("Content-Length")
            if length is not None and int(length) > max_bytes:
                raise DownloadError(413, "Source audio exceeds size limit")
            if require_audio_mime:
                mime = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
                if mime and not (mime.startswith("audio/") or mime == "application/octet-stream"):
                    raise DownloadError(400, "Source response is not audio")
            size = 0
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Source audio download deadline exceeded")
                # Bound each body read as well as the complete transfer.
                raw_socket = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
                if raw_socket is not None:
                    raw_socket.settimeout(remaining)
                chunk = response.read(min(1024 * 1024, max_bytes - size + 1))
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise DownloadError(413, "Source audio exceeds size limit")
                out.write(chunk)
            if require_nonempty and size == 0:
                raise DownloadError(400, "Source audio is empty")
    except BaseException:
        try:
            target_path.unlink()
        except FileNotFoundError:
            pass
        raise
