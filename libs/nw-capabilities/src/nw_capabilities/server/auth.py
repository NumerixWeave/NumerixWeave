"""Token authentication and narrow CORS handling for the loopback service."""

from __future__ import annotations

import re
import secrets
from collections.abc import Iterable

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..contracts import ErrorEnvelope
from .handshake import HEALTH_PATH, SERVICE_PROTOCOL_VERSION

AUTH_HEADER = "X-Auth-Token"

_EXACT_ORIGINS = frozenset(
    {
        "tauri://localhost",
        "http://tauri.localhost",
        "https://tauri.localhost",
    }
)
_DEV_ORIGIN = re.compile(r"^http://(?:localhost|127\.0\.0\.1|\[::1\]):\d+$")
_ALLOWED_METHODS = frozenset({"DELETE", "GET", "HEAD", "PATCH", "POST", "PUT"})
_ALLOWED_HEADERS = frozenset(
    {
        "accept",
        "cache-control",
        "content-type",
        "last-event-id",
        AUTH_HEADER.lower(),
    }
)


def generate_token() -> str:
    """Return a URL-safe random token with at least 256 bits of entropy."""

    return secrets.token_urlsafe(32)


def is_allowed_origin(origin: str) -> bool:
    """Whether *origin* is a supported production-Tauri or loopback-dev origin."""

    return origin in _EXACT_ORIGINS or _DEV_ORIGIN.fullmatch(origin) is not None


def _requested_headers(raw: str) -> frozenset[str]:
    return frozenset(part.strip().lower() for part in raw.split(",") if part.strip())


def _cors_headers(origin: str) -> dict[str, str]:
    return {
        "Access-Control-Allow-Origin": origin,
        "Vary": "Origin",
    }


def _preflight_response(origin: str, requested_headers: Iterable[str]) -> Response:
    headers = _cors_headers(origin)
    headers.update(
        {
            "Access-Control-Allow-Methods": ", ".join(sorted(_ALLOWED_METHODS)),
            "Access-Control-Allow-Headers": ", ".join(sorted(requested_headers)),
            "Access-Control-Max-Age": "600",
        }
    )
    return Response(status_code=204, headers=headers)


def _append_vary(mutable: MutableHeaders, value: str) -> None:
    existing = mutable.get("vary")
    if existing is None:
        mutable["Vary"] = value
        return
    values = {part.strip().lower() for part in existing.split(",")}
    if value.lower() not in values:
        mutable["Vary"] = f"{existing}, {value}"


class TokenAndCorsMiddleware:
    """Authenticate all actual non-health requests before route dispatch.

    A browser's valid CORS preflight is the only non-health request allowed
    without the token. Invalid or incomplete OPTIONS requests fall through to
    normal token authentication instead of receiving an unauthenticated CORS
    error response.
    """

    def __init__(self, app: ASGIApp, *, token: str) -> None:
        if not token or any(character.isspace() for character in token):
            raise ValueError("auth token must be non-empty and contain no whitespace")
        self.app = app
        self._token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        method = scope["method"].upper()
        origin = headers.get("origin", "")
        requested_method = headers.get("access-control-request-method", "").upper()
        requested_headers = _requested_headers(headers.get("access-control-request-headers", ""))
        allowed_origin = is_allowed_origin(origin)
        valid_preflight = (
            method == "OPTIONS"
            and allowed_origin
            and requested_method in _ALLOWED_METHODS
            and requested_headers <= _ALLOWED_HEADERS
        )
        if valid_preflight:
            await _preflight_response(origin, requested_headers)(scope, receive, send)
            return

        public_health = method == "GET" and scope["path"] == HEALTH_PATH
        supplied = headers.get(AUTH_HEADER)
        authenticated = supplied is not None and secrets.compare_digest(supplied, self._token)
        cors_headers = _cors_headers(origin) if allowed_origin else {}
        if not public_health and not authenticated:
            error = ErrorEnvelope(
                code="authentication_required",
                message=f"Invalid or missing {AUTH_HEADER}",
                details={"auth_header": AUTH_HEADER, "stage": "authentication"},
                producer_version=SERVICE_PROTOCOL_VERSION,
            )
            response = JSONResponse(
                error.model_dump(mode="json"),
                status_code=401,
                headers=cors_headers,
            )
            await response(scope, receive, send)
            return

        async def send_with_cors(message: Message) -> None:
            if message["type"] == "http.response.start" and cors_headers:
                mutable = MutableHeaders(scope=message)
                mutable["Access-Control-Allow-Origin"] = origin
                _append_vary(mutable, "Origin")
            await send(message)

        await self.app(scope, receive, send_with_cors)


__all__ = ["AUTH_HEADER", "TokenAndCorsMiddleware", "generate_token", "is_allowed_origin"]
