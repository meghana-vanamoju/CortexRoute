from cortexroute.benchmarking.runner import BenchmarkConfig, run_benchmark


def test_benchmark_runner_smoke() -> None:
    cfg = BenchmarkConfig(
        name="test", queries=["What is 2+2?", "Write a function"], preference="balanced"
    )
    report = run_benchmark(cfg)
    assert report["sample_size"] == 2
    # Default single fixed model produces fixed_local
    assert set(report["strategy_summaries"].keys()) == {
        "fixed_local",
        "rule_based",
        "ml",
        "multi_objective",
    }
    for s in report["strategy_summaries"].values():
        assert "latency_ms" in s
        assert "estimated_cost_usd" in s


def test_benchmark_five_configurations() -> None:
    cfg = BenchmarkConfig(
        name="test5",
        queries=["What is 2+2?", "Write a function"],
        preference="balanced",
        fixed_models=["ollama/llama3.2:latest", "groq/openai/gpt-oss-20b"],
    )
    report = run_benchmark(cfg)
    assert set(report["strategy_summaries"].keys()) == {
        "fixed_local",
        "fixed_cloud",
        "rule_based",
        "ml",
        "multi_objective",
    }
    # Verify fixed model identity
    per_query = report["per_query_observations"]
    fixed_local_rows = [r for r in per_query if r["strategy"] == "fixed_local"]
    fixed_cloud_rows = [r for r in per_query if r["strategy"] == "fixed_cloud"]
    assert all(r["fixed_model"] == "ollama/llama3.2:latest" for r in fixed_local_rows)
    assert all(r["fixed_model"] == "groq/openai/gpt-oss-20b" for r in fixed_cloud_rows)


def test_benchmark_backward_compat_single_fixed() -> None:
    cfg = BenchmarkConfig(
        name="test-compat",
        queries=["What is 2+2?"],
        preference="balanced",
        fixed_model="groq/openai/gpt-oss-20b",
    )
    report = run_benchmark(cfg)
    # Single fixed model should produce fixed_cloud label
    assert "fixed_cloud" in report["strategy_summaries"]
    assert "fixed_local" not in report["strategy_summaries"]
