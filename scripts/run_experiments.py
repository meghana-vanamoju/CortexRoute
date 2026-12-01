# ruff: noqa: E501
#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import json
import platform
import statistics
import subprocess
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from cortexroute.benchmarking.runner import BenchmarkConfig, export_report, run_benchmark
from cortexroute.execution.service import RoutingExecutionService
from cortexroute.providers.simulation import SimulationFailure
from cortexroute.routing.engine import RoutingEngine
from cortexroute.routing.features import extract_features
from cortexroute.routing.types import RoutingPreference, RoutingStrategy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "experiments"
ART = OUT / "artifacts"


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_routing_rows() -> list[dict[str, Any]]:
    data = json.loads(
        (ROOT / "data/routing/routing-dev-synthetic-v1.json").read_text(encoding="utf-8")
    )
    return list(data.get("rows", []))


def exp1_feature_extraction() -> dict[str, Any]:
    ann = load_jsonl(ROOT / "data/research/fixtures/query-annotations.v1.jsonl")
    queries = load_jsonl(ROOT / "data/research/fixtures/benchmark-queries.v1.jsonl")
    qtext = {q["query_id"]: q["query_text"] for q in queries}
    intents = Counter()
    complexities = Counter()
    feature_rows = []
    for a in ann:
        intents[a["intent"]] += 1
        complexities[a["complexity"]] += 1
        text = qtext.get(a["query_id"], "")
        f = extract_features(text).model_dump()
        feature_rows.append(
            {"query_id": a["query_id"], "intent": a["intent"], "complexity": a["complexity"], **f}
        )
    # distributions
    numeric = [
        "character_count",
        "word_count",
        "sentence_count",
        "average_word_length",
        "context_length",
    ]
    dist = {}
    for k in numeric:
        vals = [float(r[k]) for r in feature_rows]
        dist[k] = {
            "min": min(vals),
            "max": max(vals),
            "mean": statistics.mean(vals),
            "median": statistics.median(vals),
        }
    bools = [
        "question_indicator",
        "mathematical_indicator",
        "programming_indicator",
        "reasoning_indicator",
        "instruction_complexity_indicator",
        "language_related_indicator",
    ]
    bool_dist = {
        k: {
            "true": sum(1 for r in feature_rows if r[k]),
            "false": sum(1 for r in feature_rows if not r[k]),
        }
        for k in bools
    }
    return {
        "experiment_id": "EXP-1",
        "name": "Query feature extraction",
        "dataset_version": "fixture-v1",
        "evidence_mode": "synthetic_fixture_deterministic",
        "git_revision": git_rev(),
        "random_seed": None,
        "sample_size": len(feature_rows),
        "measurement_units": {"counts": "items/chars/words", "indicators": "boolean"},
        "intent_distribution": dict(intents),
        "complexity_distribution": dict(complexities),
        "numeric_feature_distributions": dist,
        "boolean_feature_distributions": bool_dist,
        "representative_examples": feature_rows[:3],
        "limitations": [
            "Fixtures are synthetic development fixtures; no empirical user query distribution claimed."
        ],
    }


def exp2_strategy_comparison() -> dict[str, Any]:
    queries = [
        q["query_text"]
        for q in load_jsonl(ROOT / "data/research/fixtures/benchmark-queries.v1.jsonl")
    ]
    config = BenchmarkConfig(
        name="exp2-fixtures",
        queries=queries,
        preference="balanced",
        seed=42,
        dataset_version="fixture-v1",
    )
    report = run_benchmark(config)
    paths = export_report(report, ART)
    return {
        "experiment_id": "EXP-2",
        "name": "Routing strategy comparison",
        "dataset_version": "fixture-v1",
        "evidence_mode": "simulated",
        "git_revision": git_rev(),
        "random_seed": 42,
        "sample_size": len(queries),
        "config": config.__dict__,
        "measurement_units": report["measurement_units"],
        "strategy_summaries": report["strategy_summaries"],
        "artifact_paths": paths,
        "limitations": report["limitations"],
    }


def eval_model(X_train, y_train, X_test, y_test, labels, seed, kind):
    if kind == "random_forest":
        clf = RandomForestClassifier(n_estimators=50, random_state=seed, max_depth=5)
    else:
        clf = LogisticRegression(random_state=seed, max_iter=200)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    acc = float(accuracy_score(y_test, pred))
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, pred, labels=labels).tolist()
    return {
        "algorithm": kind,
        "accuracy": acc,
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f1),
        "confusion_matrix": cm,
        "labels": labels,
    }


def exp3_ml_eval() -> dict[str, Any]:
    rows = load_routing_rows()
    X = []
    y = []
    for r in rows:
        X.append(extract_features(str(r["query_text"])).ordered_vector())
        y.append(str(r["label_model_key"]))
    X_arr = np.array(X, dtype=float)
    y_arr = np.array(y)
    labels = sorted(set(y_arr.tolist()))
    class_dist = dict(Counter(y_arr.tolist()))
    seed = 42
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X_arr, y_arr, test_size=0.3, random_state=seed, stratify=y_arr
    )
    X_val, X_test, _y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=seed, stratify=y_tmp
    )
    lr = eval_model(X_train, y_train, X_test, y_test, labels, seed, "logistic_regression")
    rf = eval_model(X_train, y_train, X_test, y_test, labels, seed, "random_forest")
    return {
        "experiment_id": "EXP-3",
        "name": "ML development evaluation",
        "dataset_version": "routing-dev-synthetic-v1",
        "evidence_mode": "simulated_synthetic_training",
        "git_revision": git_rev(),
        "random_seed": seed,
        "sample_size": len(rows),
        "dataset_provenance": "synthetic_development_only_rule_derived; empirical=false",
        "class_distribution": class_dist,
        "split_sizes": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "logistic_regression": lr,
        "random_forest_comparison": rf,
        "measurement_units": {"metrics": "ratio [0,1]", "confusion_matrix": "count"},
        "limitations": [
            "Synthetic rule-derived labels; not empirical routing accuracy.",
            "Small test set (7 samples).",
            "Train/val/test split is stratified random, not group-aware by query group IDs.",
            "No tuning on held-out test set.",
            "Stage 4B empirical research pending.",
        ],
    }


def exp4_preferences() -> dict[str, Any]:
    queries = [
        q["query_text"]
        for q in load_jsonl(ROOT / "data/research/fixtures/benchmark-queries.v1.jsonl")
    ]
    engine = RoutingEngine()
    prefs = [RoutingPreference.SPEED, RoutingPreference.COST, RoutingPreference.BALANCED]
    rows = []
    for q in queries:
        sel = {}
        for p in prefs:
            d = engine.route(q, strategy=RoutingStrategy.MULTI_OBJECTIVE, preference=p)
            sel[p.value] = d.selected_model
        rows.append(
            {
                "query": q[:80],
                "speed": sel["speed_optimized"],
                "cost": sel["cost_optimized"],
                "balanced": sel["balanced"],
                "identical": len(set(sel.values())) == 1,
            }
        )
    dist = {
        p.value: dict(
            Counter(
                r[p.value.split("_")[0] if p != RoutingPreference.BALANCED else "balanced"]
                for r in rows
            )
        )
        for p in prefs
    }
    # better dist
    dist = {
        "speed_optimized": dict(Counter(r["speed"] for r in rows)),
        "cost_optimized": dict(Counter(r["cost"] for r in rows)),
        "balanced": dict(Counter(r["balanced"] for r in rows)),
    }
    identical = sum(1 for r in rows if r["identical"])
    return {
        "experiment_id": "EXP-4",
        "name": "Optimization preference comparison",
        "dataset_version": "fixture-v1",
        "evidence_mode": "simulated",
        "git_revision": git_rev(),
        "random_seed": 42,
        "sample_size": len(queries),
        "measurement_units": {"selections": "count"},
        "selection_distributions": dist,
        "identical_decisions": identical,
        "different_decisions": len(rows) - identical,
        "per_query": rows,
        "limitations": [
            "Simulated/heuristic objective scores; no real cost/latency measurements.",
            "Stage 4B empirical research pending.",
        ],
    }


def exp5_failure_resilience() -> dict[str, Any]:
    svc = RoutingExecutionService()
    q = "Explain quantum computing briefly"

    async def run():
        cases = {}
        # successful execution
        r = await svc.execute(
            request_id="exp5-success",
            query=q,
            strategy=RoutingStrategy.RULE_BASED,
            preference=RoutingPreference.BALANCED,
        )
        cases["successful_execution"] = {
            "success": r.success,
            "status": r.status,
            "selected_model": r.selected_model,
            "attempts": len(r.attempts),
            "fallbacks": len(r.fallback_history),
        }
        # retry followed by success (first attempt fails, second succeeds)
        plan = (SimulationFailure.TIMEOUT, None)
        r = await svc.execute(
            request_id="exp5-retry-success",
            query=q,
            strategy=RoutingStrategy.RULE_BASED,
            preference=RoutingPreference.BALANCED,
            simulated_failure_plan=plan,
            max_retries=1,
            max_fallbacks=2,
        )
        cases["retry_followed_by_success"] = {
            "success": r.success,
            "status": r.status,
            "attempts": r.attempts,
            "fallbacks": r.fallback_history,
        }
        # primary model failure followed by successful fallback
        plan = (
            SimulationFailure.PROVIDER_ERROR,
            SimulationFailure.PROVIDER_ERROR,
            None,
        )  # primary fails (no retry for provider_error in current mapping? retryable is timeout/rate_limit/unknown_provider_error; provider_error code may differ)
        r = await svc.execute(
            request_id="exp5-fallback-success",
            query=q,
            strategy=RoutingStrategy.RULE_BASED,
            preference=RoutingPreference.BALANCED,
            simulated_failure_plan=plan,
            max_retries=1,
            max_fallbacks=2,
        )
        cases["primary_failure_followed_by_successful_fallback"] = {
            "success": r.success,
            "status": r.status,
            "attempts": r.attempts,
            "fallbacks": r.fallback_history,
        }
        # retry exhaustion
        r = await svc.execute(
            request_id="exp5-retry-exhaust",
            query=q,
            strategy=RoutingStrategy.RULE_BASED,
            preference=RoutingPreference.BALANCED,
            simulated_failure=SimulationFailure.TIMEOUT,
            max_retries=1,
            max_fallbacks=0,
        )
        cases["retry_exhaustion"] = {
            "success": r.success,
            "status": r.status,
            "error_code": r.error_code,
            "attempts": len(r.attempts),
            "fallbacks": len(r.fallback_history),
        }
        # fallback exhaustion
        r = await svc.execute(
            request_id="exp5-fallback-exhaust",
            query=q,
            strategy=RoutingStrategy.RULE_BASED,
            preference=RoutingPreference.BALANCED,
            simulated_failure=SimulationFailure.TIMEOUT,
            max_retries=0,
            max_fallbacks=2,
        )
        cases["fallback_exhaustion"] = {
            "success": r.success,
            "status": r.status,
            "error_code": r.error_code,
            "attempts": len(r.attempts),
            "fallbacks": len(r.fallback_history),
        }
        # unavailable models
        r = await svc.execute(
            request_id="exp5-unavailable",
            query=q,
            strategy=RoutingStrategy.RULE_BASED,
            preference=RoutingPreference.BALANCED,
            allowed_models=("nope/model-a", "nope/model-b"),
        )
        cases["unavailable_models"] = {
            "success": r.success,
            "status": r.status,
            "error_code": r.error_code,
            "selected_model": r.selected_model,
        }
        # deadline exceeded
        r = await svc.execute(
            request_id="exp5-deadline",
            query=q,
            strategy=RoutingStrategy.RULE_BASED,
            preference=RoutingPreference.BALANCED,
            deadline_seconds=0.000001,
        )
        cases["deadline_exceeded"] = {
            "success": r.success,
            "status": r.status,
            "error_code": r.error_code,
        }
        # invalid provider response
        r = await svc.execute(
            request_id="exp5-invalid",
            query=q,
            strategy=RoutingStrategy.RULE_BASED,
            preference=RoutingPreference.BALANCED,
            simulated_failure=SimulationFailure.INVALID_RESPONSE,
            max_retries=0,
            max_fallbacks=2,
        )
        cases["invalid_provider_response"] = {
            "success": r.success,
            "status": r.status,
            "error_code": r.error_code,
            "attempts": len(r.attempts),
            "fallbacks": len(r.fallback_history),
        }
        return cases

    cases = asyncio.run(run())
    return {
        "experiment_id": "EXP-5",
        "name": "Failure resilience",
        "dataset_version": "n/a",
        "evidence_mode": "simulated_deterministic_failure_injection",
        "git_revision": git_rev(),
        "random_seed": 42,
        "sample_size": len(cases),
        "measurement_units": {"attempts": "count", "fallbacks": "count"},
        "cases": cases,
        "limitations": [
            "Deterministic simulation-only failure injection; no real provider faults.",
            "Production safety boundaries not weakened.",
        ],
    }


def exp6_performance() -> dict[str, Any]:
    queries = [
        q["query_text"]
        for q in load_jsonl(ROOT / "data/research/fixtures/benchmark-queries.v1.jsonl")
    ]
    engine = RoutingEngine()
    svc = RoutingExecutionService()
    import tempfile

    from cortexroute.storage import SQLiteStore

    db = Path(tempfile.mkdtemp()) / "perf.db"
    store = SQLiteStore(db)

    def bench(fn, warmup=3, iters=20):
        for _ in range(warmup):
            fn()
        vals = []
        for _ in range(iters):
            t = time.perf_counter()
            fn()
            vals.append((time.perf_counter() - t) * 1000)
        return {
            "warmup": warmup,
            "iterations": iters,
            "avg_ms": statistics.mean(vals),
            "median_ms": statistics.median(vals),
            "p95_ms": sorted(vals)[int(0.95 * (len(vals) - 1))],
            "min_ms": min(vals),
            "max_ms": max(vals),
        }

    feat = bench(lambda: extract_features(queries[0]))
    route = bench(
        lambda: engine.route(
            queries[0],
            strategy=RoutingStrategy.MULTI_OBJECTIVE,
            preference=RoutingPreference.BALANCED,
        )
    )
    mlp = bench(lambda: engine.ml_router.predict(extract_features(queries[0])))
    i = {"n": 0}

    def persist():
        i["n"] += 1
        store.record_request(
            {
                "request_id": f"perf-{i['n']}",
                "created_at_utc": datetime.now(UTC).isoformat(),
                "query_length": 10,
                "routing_strategy": "rule_based",
                "routing_preference": "balanced",
                "selected_model": "ollama/llama3.2:latest",
                "selected_provider": "ollama",
                "execution_mode": "simulation",
                "evidence_source": "simulated",
                "status": "success",
                "success": True,
                "latency_ms": 1.0,
                "estimated_cost_usd": "0",
                "input_tokens": 1,
                "output_tokens": 1,
                "error_code": None,
                "fallback_count": 0,
                "feature_summary": {},
                "decision_summary": {},
                "attempts": [],
            }
        )

    pers = bench(persist)
    store.close()

    async def api_like():
        await svc.execute(
            request_id="perf-api",
            query=queries[0],
            strategy=RoutingStrategy.MULTI_OBJECTIVE,
            preference=RoutingPreference.BALANCED,
        )

    def run_api():
        asyncio.run(api_like())

    e2e = bench(run_api, warmup=2, iters=10)
    return {
        "experiment_id": "EXP-6",
        "name": "Application performance",
        "dataset_version": "fixture-v1",
        "evidence_mode": "local_software_measurement",
        "git_revision": git_rev(),
        "random_seed": 42,
        "sample_size": len(queries),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "measurement_units": {"time": "ms"},
        "measurements": {
            "feature_extraction": feat,
            "routing_decision": route,
            "ml_prediction": mlp,
            "sqlite_persistence": pers,
            "end_to_end_simulated_execution": e2e,
        },
        "limitations": [
            "Local machine measurements; not comparable across machines.",
            "End-to-end includes simulated provider delay, not real LLM inference latency.",
            "Small sample counts.",
        ],
    }


def exp7_historical() -> dict[str, Any]:
    # Based on existing docs/evidence; no new requests
    return {
        "experiment_id": "EXP-7",
        "name": "Existing real provider evidence",
        "dataset_version": "n/a",
        "evidence_mode": "historical_smoke_test_evidence",
        "git_revision": git_rev(),
        "random_seed": None,
        "sample_size": 4,
        "measurement_units": {"status": "categorical"},
        "results": [
            {
                "provider_model": "ollama/llama3.2:latest",
                "status": "successful_local_smoke_inference",
                "source": "Stage 3 verification evidence",
            },
            {
                "provider_model": "groq/openai/gpt-oss-20b",
                "status": "successful_cloud_smoke_inference",
                "source": "Stage 3 verification evidence",
            },
            {
                "provider_model": "openrouter",
                "status": "unsuccessful_rate_limited_attempt",
                "source": "Stage 3 verification evidence",
            },
            {
                "provider_model": "gemini",
                "status": "real_inference_deferred",
                "source": "Stage 3 verification evidence",
            },
            {
                "provider_model": "qwen 3 8B",
                "status": "real_inference_deferred",
                "source": "Stage 3 verification evidence",
            },
        ],
        "limitations": [
            "Smoke-test observations only; not statistically established model performance distributions.",
            "No new real provider requests in this milestone.",
            "Historical evidence not modified.",
        ],
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    exps = [
        exp1_feature_extraction(),
        exp2_strategy_comparison(),
        exp3_ml_eval(),
        exp4_preferences(),
        exp5_failure_resilience(),
        exp6_performance(),
        exp7_historical(),
    ]
    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_revision": git_rev(),
        "experiments": exps,
    }
    (OUT / "stage-12-15-results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # markdown summary
    lines = [
        "# Stage 12/14/15 Experiment Results",
        "",
        f"- Generated: {summary['generated_at_utc']}",
        f"- Git revision: {summary['git_revision']}",
        "",
        "## Summary",
        "",
    ]
    for e in exps:
        lines.append(f"### {e['experiment_id']} — {e['name']}")
        lines.append(f"- Evidence mode: {e['evidence_mode']}")
        lines.append(f"- Sample size: {e['sample_size']}")
        lines.append(f"- Limitations: {'; '.join(e.get('limitations', []))}")
        lines.append("")
    (OUT / "stage-12-15-summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        json.dumps({"ok": True, "out": str(OUT), "experiments": [e["experiment_id"] for e in exps]})
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
