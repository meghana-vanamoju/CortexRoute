from cortexroute.benchmarking.runner import BenchmarkConfig, run_benchmark


def test_benchmark_runner_smoke() -> None:
    cfg = BenchmarkConfig(
        name="test", queries=["What is 2+2?", "Write a function"], preference="balanced"
    )
    report = run_benchmark(cfg)
    assert report["sample_size"] == 2
    assert set(report["strategy_summaries"].keys()) == {
        "fixed_local",
        "rule_based",
        "ml",
        "multi_objective",
    }
    for s in report["strategy_summaries"].values():
        assert "latency_ms" in s
        assert "estimated_cost_usd" in s
