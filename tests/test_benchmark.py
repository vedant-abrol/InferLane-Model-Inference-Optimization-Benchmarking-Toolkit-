from inferlane.bench.runner import benchmark_callable


def test_benchmark_callable_reports_latency_and_throughput():
    value = {"x": 0}

    def fn():
        value["x"] += 1

    result = benchmark_callable(fn, warmup=1, iters=3)

    assert value["x"] == 4
    assert result.iterations == 3
    assert result.latency.mean_ms >= 0.0
    assert result.throughput > 0.0
