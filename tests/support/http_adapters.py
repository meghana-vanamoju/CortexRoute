"""Reusable HTTPX mock harness for provider adapter contract tests."""

from __future__ import annotations

from collections.abc import Callable

import httpx

from cortexroute.domain import ProviderSpec
from cortexroute.providers.http_utils import ManagedHttpClient, create_managed_client

RequestHandler = Callable[[httpx.Request], httpx.Response]


class HttpAdapterHarness:
    """Inject a credential-free mock client and record request destinations."""

    def __init__(self, provider_spec: ProviderSpec, base_url: str, handler: RequestHandler) -> None:
        self.provider_spec = provider_spec
        self.base_url = base_url
        self._handler = handler
        self.requests: list[httpx.Request] = []

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._handler(request)

    def client(self) -> httpx.AsyncClient:
        """Return a caller-owned client with redirects and proxies disabled."""

        return httpx.AsyncClient(
            transport=httpx.MockTransport(self._handle),
            base_url=self.base_url,
            follow_redirects=False,
            trust_env=False,
        )

    def managed_client(self, timeout_seconds: float = 5.0) -> ManagedHttpClient:
        """Return a managed wrapper around the injected mock client."""

        return create_managed_client(
            self.provider_spec,
            self.base_url,
            timeout_seconds,
            client=self.client(),
        )

    def destination(self, index: int = 0) -> str:
        """Return a recorded destination without exposing request content."""

        return str(self.requests[index].url)
