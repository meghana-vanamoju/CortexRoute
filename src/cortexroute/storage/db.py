# ruff: noqa: E501
"""Lightweight SQLite persistence (stdlib sqlite3)."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


class SQLiteStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=30000")
            self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            "CREATE TABLE IF NOT EXISTS schema_meta (id INTEGER PRIMARY KEY CHECK(id=1), version INTEGER NOT NULL)"
        )
        row = cur.execute("SELECT version FROM schema_meta WHERE id=1").fetchone()
        if row is None:
            cur.execute("INSERT INTO schema_meta(id, version) VALUES(1, ?)", (SCHEMA_VERSION,))
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS requests (
                request_id TEXT PRIMARY KEY,
                created_at_utc TEXT NOT NULL,
                query_length INTEGER NOT NULL,
                routing_strategy TEXT NOT NULL,
                routing_preference TEXT NOT NULL,
                selected_model TEXT,
                selected_provider TEXT,
                execution_mode TEXT NOT NULL,
                evidence_source TEXT NOT NULL,
                status TEXT NOT NULL,
                success INTEGER NOT NULL,
                latency_ms REAL,
                estimated_cost_usd TEXT,
                input_tokens INTEGER,
                output_tokens INTEGER,
                error_code TEXT,
                fallback_count INTEGER NOT NULL DEFAULT 0,
                feature_summary_json TEXT NOT NULL,
                decision_summary_json TEXT NOT NULL,
                attempts_json TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS benchmark_runs (
                run_id TEXT PRIMARY KEY,
                created_at_utc TEXT NOT NULL,
                scenario_count INTEGER NOT NULL,
                summary_json TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def record_request(self, record: dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO requests(
                    request_id, created_at_utc, query_length, routing_strategy, routing_preference,
                    selected_model, selected_provider, execution_mode, evidence_source, status, success,
                    latency_ms, estimated_cost_usd, input_tokens, output_tokens, error_code, fallback_count,
                    feature_summary_json, decision_summary_json, attempts_json
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    record["request_id"],
                    record["created_at_utc"],
                    int(record.get("query_length", 0)),
                    record["routing_strategy"],
                    record["routing_preference"],
                    record.get("selected_model"),
                    record.get("selected_provider"),
                    record["execution_mode"],
                    record["evidence_source"],
                    record["status"],
                    1 if record.get("success") else 0,
                    record.get("latency_ms"),
                    record.get("estimated_cost_usd"),
                    record.get("input_tokens"),
                    record.get("output_tokens"),
                    record.get("error_code"),
                    int(record.get("fallback_count", 0)),
                    json.dumps(record.get("feature_summary", {}), ensure_ascii=False),
                    json.dumps(record.get("decision_summary", {}), ensure_ascii=False),
                    json.dumps(record.get("attempts", []), ensure_ascii=False),
                ),
            )

    def list_history(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        model: str | None = None,
        strategy: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        limit = max(1, min(limit, 100))
        offset = max(0, offset)
        where = []
        params: list[Any] = []
        if model:
            where.append("selected_model = ?")
            params.append(model)
        if strategy:
            where.append("routing_strategy = ?")
            params.append(strategy)
        if status:
            where.append("status = ?")
            params.append(status)
        where_sql = ("WHERE " + " AND ".join(where)) if where else ""
        with self._lock:
            total = self._conn.execute(
                f"SELECT COUNT(*) AS c FROM requests {where_sql}", params
            ).fetchone()["c"]
            rows = self._conn.execute(
                f"SELECT * FROM requests {where_sql} ORDER BY created_at_utc DESC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": [self._row_to_item(r) for r in rows],
        }

    def get_request(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM requests WHERE request_id=?", (request_id,)
            ).fetchone()
        return self._row_to_item(row) if row else None

    def _row_to_item(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["success"] = bool(d["success"])
        d["feature_summary"] = json.loads(d.pop("feature_summary_json") or "{}")
        d["decision_summary"] = json.loads(d.pop("decision_summary_json") or "{}")
        d["attempts"] = json.loads(d.pop("attempts_json") or "[]")
        return d

    def analytics_summary(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*) as total,
                       SUM(CASE WHEN success=1 THEN 1 ELSE 0 END) as successful,
                       AVG(latency_ms) as avg_latency_ms,
                       SUM(CASE WHEN estimated_cost_usd IS NOT NULL THEN CAST(estimated_cost_usd AS REAL) ELSE 0 END) as total_estimated_cost
                FROM requests
                """
            ).fetchone()
            by_model = self._conn.execute(
                "SELECT selected_model as key, COUNT(*) as count FROM requests GROUP BY selected_model ORDER BY count DESC"
            ).fetchall()
            by_strategy = self._conn.execute(
                "SELECT routing_strategy as key, COUNT(*) as count FROM requests GROUP BY routing_strategy ORDER BY count DESC"
            ).fetchall()
            recent = self._conn.execute(
                "SELECT * FROM requests ORDER BY created_at_utc DESC LIMIT 10"
            ).fetchall()
        total = int(row["total"] or 0)
        successful = int(row["successful"] or 0)
        return {
            "total_requests": total,
            "successful_requests": successful,
            "success_rate": (successful / total) if total else 0.0,
            "average_latency_ms": float(row["avg_latency_ms"])
            if row["avg_latency_ms"] is not None
            else None,
            "estimated_cost_usd": float(row["total_estimated_cost"] or 0.0),
            "model_usage": [dict(r) for r in by_model],
            "strategy_distribution": [dict(r) for r in by_strategy],
            "recent_activity": [self._row_to_item(r) for r in recent],
        }

    def analytics_models(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT selected_model as model, COUNT(*) as total,
                       SUM(CASE WHEN success=1 THEN 1 ELSE 0 END) as successful,
                       AVG(latency_ms) as avg_latency_ms,
                       SUM(fallback_count) as fallback_count
                FROM requests GROUP BY selected_model ORDER BY total DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def analytics_strategies(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT routing_strategy as strategy, COUNT(*) as total,
                       SUM(CASE WHEN success=1 THEN 1 ELSE 0 END) as successful,
                       AVG(latency_ms) as avg_latency_ms,
                       SUM(CASE WHEN estimated_cost_usd IS NOT NULL THEN CAST(estimated_cost_usd AS REAL) ELSE 0 END) as estimated_cost
                FROM requests GROUP BY routing_strategy ORDER BY total DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def save_benchmark(self, run_id: str, scenario_count: int, summary: dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO benchmark_runs(run_id, created_at_utc, scenario_count, summary_json) VALUES(?,?,?,?)",
                (
                    run_id,
                    datetime.now(UTC).isoformat(),
                    scenario_count,
                    json.dumps(summary, ensure_ascii=False),
                ),
            )

    def list_benchmarks(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM benchmark_runs ORDER BY created_at_utc DESC LIMIT ?",
                (max(1, min(limit, 100)),),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["summary"] = json.loads(d.pop("summary_json") or "{}")
            out.append(d)
        return out
