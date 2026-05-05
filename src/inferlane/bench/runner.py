from __future__ import annotations

import statistics
import time
import tracemalloc
from dataclasses import asdict, dataclass
from typing import Callable


@dataclass(frozen=True)
class LatencyStats:
    mean_ms: float
    median_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkResult:
    latency: LatencyStats
    throughput: float
    peak_memory_mb: float
    iterations: int
    warmup: int
    backend: str
    device: str

    def to_dict(self) -> dict[str, float | int | str | dict[str, float]]:
        data = asdict(self)
        data["latency"] = self.latency.to_dict()
        return data


def benchmark_callable(
    fn: Callable[[], object],
    *,
    warmup: int = 10,
    iters: int = 50,
    batch_size: int = 1,
    backend: str = "python",
    device: str = "cpu",
) -> BenchmarkResult:
    if warmup < 0:
        raise ValueError("warmup must be non-negative")
    if iters <= 0:
        raise ValueError("iters must be positive")
    for _ in range(warmup):
        fn()

    latencies = []
    tracemalloc.start()
    try:
        for _ in range(iters):
            start = time.perf_counter()
            fn()
            latencies.append((time.perf_counter() - start) * 1000.0)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    stats = _latency_stats(latencies)
    seconds = sum(latencies) / 1000.0
    throughput = (iters * batch_size) / seconds if seconds else 0.0
    return BenchmarkResult(
        latency=stats,
        throughput=throughput,
        peak_memory_mb=peak / (1024.0 * 1024.0),
        iterations=iters,
        warmup=warmup,
        backend=backend,
        device=device,
    )


def _latency_stats(values: list[float]) -> LatencyStats:
    ordered = sorted(values)
    return LatencyStats(
        mean_ms=float(statistics.fmean(ordered)),
        median_ms=float(statistics.median(ordered)),
        p90_ms=_percentile(ordered, 0.90),
        p95_ms=_percentile(ordered, 0.95),
        p99_ms=_percentile(ordered, 0.99),
    )


def _percentile(ordered: list[float], q: float) -> float:
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * q)))
    return float(ordered[index])
