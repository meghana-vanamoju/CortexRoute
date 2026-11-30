"""Destination-safe HTTPX transport helpers for provider adapters."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

from cortexroute.domain import (
    DestinationPolicyError,
    EvidenceSource,
    FailureCode,
    ProviderSpec,
)
from cortexroute.providers.errors import ProviderInvocationError, build_error

_ALLOWED_METHODS = frozenset({"GET", "POST"})
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9._:/-]{1,160}$")
_REQUEST_ID_HEADERS = (
    "x-request-id",
    "x-provider-request-id",
    "x-groq-request-id",
    "x-goog-request-id",
    "x-openrouter-request-id",
)


@dataclass(slots=True)
class ManagedHttpClient:
    """Owned-or-injected HTTPX client with destination and error safeguards."""

    client: httpx.AsyncClient
    provider_spec: ProviderSpec
    owns_client: bool

    async def request(
        self,
        method: str,
        path: str,
        *,
        json_body: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        """Send one JSON request to a validated provider path only."""

        normalized_method = method.upper() if isinstance(method, str) else ""
        if normalized_method not in _ALLOWED_METHODS:
            raise DestinationPolicyError.single("method", "unsupported_method")
        url = self._build_url(path)
        validate_provider_url(url, self.provider_spec)
        try:
            return await self.client.request(
                normalized_method,
                url,
                json=dict(json_body) if json_body is not None else None,
                headers=dict(headers or {}),
            )
        except httpx.TimeoutException:
            raise ProviderInvocationError(build_error(FailureCode.TIMEOUT)) from None
        except httpx.ConnectError:
            raise ProviderInvocationError(build_error(FailureCode.CONNECTION_FAILURE)) from None
        except httpx.NetworkError:
            raise ProviderInvocationError(build_error(FailureCode.CONNECTION_FAILURE)) from None
        except httpx.HTTPError:
            raise ProviderInvocationError(build_error(FailureCode.UNKNOWN_PROVIDER_ERROR)) from None

    async def aclose(self) -> None:
        """Close only a client created by this wrapper."""

        if self.owns_client:
            await self.client.aclose()

    def _build_url(self, path: str) -> str:
        if not isinstance(path, str) or not path or path.startswith("//"):
            raise DestinationPolicyError.single("provider_path", "unsafe_path")
        if "://" in path or any(char in path for char in "?#@\\"):
            raise DestinationPolicyError.single("provider_path", "unsafe_path")
        parts = [part for part in path.split("/") if part]
        if not parts or any(part in {".", ".."} for part in parts):
            raise DestinationPolicyError.single("provider_path", "unsafe_path")
        return str(self.client.base_url.join(path.lstrip("/")))


def create_managed_client(
    provider_spec: ProviderSpec,
    base_url: str,
    timeout_seconds: float,
    *,
    client: httpx.AsyncClient | None = None,
    default_headers: Mapping[str, str] | None = None,
) -> ManagedHttpClient:
    """Create or adopt a client with redirects and proxy inheritance disabled."""

    _validate_timeout(timeout_seconds)
    try:
        base = httpx.URL(base_url)
    except (httpx.InvalidURL, TypeError, ValueError):
        raise DestinationPolicyError.single("base_url", "invalid_url") from None
    validate_provider_url(base, provider_spec, require_path_prefix=True)

    if client is None:
        owned = httpx.AsyncClient(
            base_url=base,
            timeout=timeout_seconds,
            follow_redirects=False,
            trust_env=False,
            headers=dict(default_headers or {}),
        )
        return ManagedHttpClient(client=owned, provider_spec=provider_spec, owns_client=True)

    if not isinstance(client, httpx.AsyncClient):
        raise DestinationPolicyError.single("http_client", "invalid_client")
    if client.is_closed:
        raise DestinationPolicyError.single("http_client", "closed_client")
    if getattr(client, "follow_redirects", True) is not False:
        raise DestinationPolicyError.single("http_client", "redirects_enabled")
    if getattr(client, "_trust_env", True) is not False:
        raise DestinationPolicyError.single("http_client", "proxy_inheritance_enabled")
    if str(client.base_url) != str(base):
        raise DestinationPolicyError.single("http_client", "base_url_mismatch")
    return ManagedHttpClient(client=client, provider_spec=provider_spec, owns_client=False)


def failure_code_for_status(status_code: int) -> FailureCode:
    """Map an HTTP status to a conservative failure category."""

    if status_code in {400, 413, 422}:
        return FailureCode.INVALID_REQUEST
    if status_code == 401:
        return FailureCode.INVALID_CREDENTIAL
    if status_code == 403:
        return FailureCode.PERMISSION_DENIED
    if status_code == 404:
        return FailureCode.UNKNOWN_MODEL
    if status_code in {408, 504}:
        return FailureCode.TIMEOUT
    if status_code == 429:
        return FailureCode.RATE_LIMITING
    if 500 <= status_code <= 599:
        return FailureCode.PROVIDER_UNAVAILABLE
    return FailureCode.UNKNOWN_PROVIDER_ERROR


def error_from_response(
    response: httpx.Response,
    *,
    code: FailureCode | None = None,
    evidence_source: EvidenceSource = EvidenceSource.MOCK_VERIFIED,
) -> ProviderInvocationError:
    """Build a sanitized adapter failure from status and allowlisted headers."""

    return ProviderInvocationError(
        build_error(
            code or failure_code_for_status(response.status_code),
            status_code=response.status_code,
            provider_request_id=extract_provider_request_id(response),
            evidence_source=evidence_source,
        )
    )


def extract_provider_request_id(response: httpx.Response) -> str | None:
    """Return an allowlisted, strictly validated provider request identifier."""

    for name in _REQUEST_ID_HEADERS:
        value = response.headers.get(name)
        if value is None:
            continue
        candidate = value.strip()
        if _SAFE_IDENTIFIER.fullmatch(candidate):
            return str(candidate)
    return None


def parse_json_response(response: httpx.Response, provider_request_id: str | None = None) -> Any:
    """Parse provider JSON without exposing raw payloads in errors."""

    try:
        return response.json()
    except ValueError:
        raise ProviderInvocationError(
            build_error(
                FailureCode.INVALID_RESPONSE,
                status_code=response.status_code,
                provider_request_id=provider_request_id,
            )
        ) from None


def validate_provider_url(
    url: httpx.URL | str, provider_spec: ProviderSpec, *, require_path_prefix: bool = False
) -> None:
    """Validate scheme, origin, host, port, path, and URL components.

    ``HttpUrl`` validation in settings is not treated as an adequate security
    boundary; every outbound request is checked against the provider snapshot.
    """

    raw_url = url if isinstance(url, str) else str(url)
    if ".." in raw_url or "\\" in raw_url:
        raise DestinationPolicyError.single("provider_url", "unsafe_path")
    try:
        parsed = httpx.URL(url) if isinstance(url, str) else url
        parts = urlsplit(str(parsed))
    except (httpx.InvalidURL, TypeError, ValueError):
        raise DestinationPolicyError.single("provider_url", "invalid_url") from None

    expected_scheme = "https" if provider_spec.requires_https else "http"
    if parts.scheme != expected_scheme or not parts.hostname:
        raise DestinationPolicyError.single("provider_url", "scheme_mismatch")

    host = parts.hostname.lower()
    if host not in provider_spec.allowed_hosts:
        raise DestinationPolicyError.single("provider_url", "host_not_allowed")

    try:
        port = parts.port or (443 if expected_scheme == "https" else 80)
    except ValueError:
        raise DestinationPolicyError.single("provider_url", "invalid_port") from None
    if port not in provider_spec.allowed_ports:
        raise DestinationPolicyError.single("provider_url", "port_not_allowed")

    if parts.username is not None or parts.password is not None:
        raise DestinationPolicyError.single("provider_url", "embedded_credentials")
    if parts.query or parts.fragment:
        raise DestinationPolicyError.single("provider_url", "unexpected_components")
    if "\\" in parts.path or ".." in parts.path or "//" in parts.path:
        raise DestinationPolicyError.single("provider_url", "unsafe_path")

    if require_path_prefix and not any(
        parts.path == prefix.rstrip("/") or parts.path.startswith(prefix)
        for prefix in provider_spec.allowed_path_prefixes
    ):
        raise DestinationPolicyError.single("provider_url", "path_prefix_not_allowed")


def _validate_timeout(timeout_seconds: float) -> None:
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise TypeError("timeout must be a number")
    value = float(timeout_seconds)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("timeout must be finite and positive")
