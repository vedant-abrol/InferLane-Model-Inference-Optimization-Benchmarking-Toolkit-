from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class ParityReport:
    max_abs_error: float
    mean_abs_error: float
    max_rel_error: float
    cosine_similarity: float
    passed: bool

    def to_dict(self) -> dict[str, float | bool]:
        return asdict(self)


def compare_outputs(
    baseline: Iterable[float],
    candidate: Iterable[float],
    *,
    atol: float = 1e-3,
    rtol: float = 1e-2,
    min_cosine: float = 0.999,
) -> ParityReport:
    base = _flatten(baseline)
    cand = _flatten(candidate)
    if len(base) != len(cand):
        raise ValueError(f"shape mismatch: {len(base)} != {len(cand)}")

    abs_err = [abs(left - right) for left, right in zip(base, cand)]
    rel_err = [err / max(abs(left), 1e-12) for err, left in zip(abs_err, base)]
    cosine = _cosine(base, cand)
    passed = bool(
        max(abs_err, default=0.0) <= atol
        or (max(rel_err, default=0.0) <= rtol and cosine >= min_cosine)
    )
    return ParityReport(
        max_abs_error=float(max(abs_err, default=0.0)),
        mean_abs_error=float(sum(abs_err) / len(abs_err) if abs_err else 0.0),
        max_rel_error=float(max(rel_err, default=0.0)),
        cosine_similarity=cosine,
        passed=passed,
    )


def _flatten(value) -> list[float]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (int, float)):
        return [float(value)]
    flattened: list[float] = []
    for item in value:
        if isinstance(item, (list, tuple)) or hasattr(item, "tolist"):
            flattened.extend(_flatten(item))
        else:
            flattened.append(float(item))
    return flattened


def _cosine(left: list[float], right: list[float]) -> float:
    left_norm = sum(value * value for value in left) ** 0.5
    right_norm = sum(value * value for value in right) ** 0.5
    if left_norm == 0.0 and right_norm == 0.0:
        return 1.0
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    dot = sum(left_value * right_value for left_value, right_value in zip(left, right))
    return float(dot / (left_norm * right_norm))
