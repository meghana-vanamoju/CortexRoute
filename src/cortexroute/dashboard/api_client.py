"""Typed HTTP client for the CortexRoute FastAPI backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import requests


@dataclass
class ApiClient:
    base_url: str = "http://127.0.0.1:8000"
    timeout: float = 10.0

    def _url(self, path: str) -> str:
        return f"{self.base_url.rstrip('/')}{path}"

    def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        r = requests.get(self._url(path), params=params, timeout=self.timeout)
        r.raise_for_status()
        return cast(dict[str, Any], r.json())

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        r = requests.post(self._url(path), json=payload, timeout=self.timeout)
        r.raise_for_status()
        return cast(dict[str, Any], r.json())

    def health(self) -> dict[str, Any]:
        return self.get("/health")

    def models(self) -> dict[str, Any]:
        return self.get("/api/v1/models")

    def route(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post("/api/v1/route", payload)

    def execute(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post("/api/v1/execute", payload)

    def history(self, **params: Any) -> dict[str, Any]:
        return self.get("/api/v1/history", params=params)

    def history_detail(self, request_id: str) -> dict[str, Any]:
        return self.get(f"/api/v1/history/{request_id}")

    def analytics_summary(self) -> dict[str, Any]:
        return self.get("/api/v1/analytics/summary")

    def analytics_models(self) -> dict[str, Any]:
        return self.get("/api/v1/analytics/models")

    def analytics_strategies(self) -> dict[str, Any]:
        return self.get("/api/v1/analytics/strategies")

    def benchmark_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.post("/api/v1/benchmarks/run", payload)

    def benchmark_results(self) -> dict[str, Any]:
        return self.get("/api/v1/benchmarks/results")

    def benchmark_artifacts(self) -> dict[str, Any]:
        return self.get("/api/v1/benchmarks/artifacts")

    def benchmark_artifact(self, file_name: str) -> dict[str, Any]:
        return self.get(f"/api/v1/benchmarks/artifacts/{file_name}")

    def ml_status(self) -> dict[str, Any]:
        return self.get("/api/v1/ml/status")
