"""Loopback request guard for the control plane.

The control plane serves the desktop UI and listens on 127.0.0.1 only, but
"loopback" is not by itself a trust boundary for a browser:

- a page on another site can issue *simple* requests (forms, ``text/plain``
  fetches, WebSocket handshakes) to 127.0.0.1 without any CORS preflight;
- DNS rebinding makes such a request same-origin from the browser's point of
  view, which is why pinning the ``Host`` header matters more than CORS.

Mutating requests therefore require a loopback (or desktop-shell) origin, and
every request must name a local host. Nothing here is authentication: a local
process can always call the API. LAN/server exposure is a separate, explicit
feature and stays disabled unless ``NIS_ALLOW_REMOTE`` is set.
"""
from __future__ import annotations

import os
import re
from ipaddress import ip_address

from starlette.middleware.base import ASGIApp
from starlette.responses import JSONResponse, Response

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]", "tauri.localhost", "testserver"}
_LOCAL_ORIGIN = re.compile(r"^https?://(127\.0\.0\.1|localhost|\[::1\]|tauri\.localhost)(:\d+)?$")

CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self' "
       "http://ipc.localhost ipc://localhost http://127.0.0.1:* ws://127.0.0.1:* "
       "http://localhost:* ws://localhost:*; object-src 'none'; base-uri 'self'; "
       "frame-ancestors 'none'; form-action 'self'")
_HEADERS = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Cache-Control": "no-store",
}

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
MUTATION_METHODS = {"POST", "PUT", "PATCH", "DELETE"}


def remote_enabled() -> bool:
    return os.environ.get("NIS_ALLOW_REMOTE", "").lower() in ("1", "true", "yes")


def is_local_host(host: str | None) -> bool:
    if not host:
        return False
    hostname = host.rsplit(":", 1)[0] if not host.startswith("[") else host.rsplit("]", 1)[0] + "]"
    if hostname.lower() in _LOCAL_HOSTS:
        return True
    try:
        return ip_address(hostname).is_loopback
    except ValueError:
        return False


def is_local_origin(origin: str | None) -> bool:
    """No Origin (curl, desktop shell, same-origin navigation) or a loopback origin."""
    return origin is None or bool(_LOCAL_ORIGIN.match(origin.lower()))


def is_cross_site(headers: dict[str, str]) -> bool:
    """A browser on another site is driving this request."""
    return (headers.get("sec-fetch-site", "").lower() == "cross-site"
            or not is_local_origin(headers.get("origin")))


class LoopbackGuard:
    """ASGI middleware: Host pinning, cross-site mutation rejection, security headers."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        if not remote_enabled() and not is_local_host(headers.get("host")):
            await self._reject(scope, receive, send, 403, "non-local Host header rejected")
            return
        if scope["type"] == "websocket" or scope.get("method") in MUTATION_METHODS:
            if is_cross_site(headers):
                await self._reject(scope, receive, send, 403, "cross-site request rejected")
                return
        if scope["type"] == "websocket":
            await self.app(scope, receive, send)
            return

        async def send_wrapped(message):
            if message["type"] == "http.response.start":
                existing = {k.decode("latin-1").lower() for k, _ in message.get("headers") or []}
                message["headers"] = list(message.get("headers") or []) + [
                    (k.encode("latin-1"), v.encode("latin-1")) for k, v in _HEADERS.items()
                    if k.lower() not in existing]
            await send(message)

        await self.app(scope, receive, send_wrapped)

    @staticmethod
    async def _reject(scope, receive, send, status: int, reason: str) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        response: Response = JSONResponse({"detail": reason}, status_code=status)
        await response(scope, receive, send)
