from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class SensitivityResult:
    name: str
    baseline_score: float
    optimized_score: float
    delta: float
    relative_delta: float

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


def rank_sensitivity(records: Iterable[dict[str, float | str]]) -> list[SensitivityResult]:
    results: list[SensitivityResult] = []
    for record in records:
        name = str(record["name"])
        baseline = float(record["baseline_score"])
        optimized = float(record["optimized_score"])
        delta = baseline - optimized
        rel = delta / baseline if baseline else 0.0
        results.append(SensitivityResult(name, baseline, optimized, delta, rel))
    return sorted(results, key=lambda item: abs(item.relative_delta), reverse=True)
