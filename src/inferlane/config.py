from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class OptimizationConfig:
    quant: str = "none"
    prune: float = 0.0
    fp16: bool = False

    def validate(self) -> None:
        valid_quant = {"none", "int8", "fp16"}
        if self.quant not in valid_quant:
            raise ValueError(f"quant must be one of {sorted(valid_quant)}, got {self.quant!r}")
        if not 0.0 <= self.prune < 1.0:
            raise ValueError("prune must be in [0.0, 1.0)")


@dataclass(frozen=True)
class BenchmarkConfig:
    backend: str = "torch"
    device: str = "cpu"
    warmup: int = 10
    iters: int = 50
    batch_size: int = 1

    def validate(self) -> None:
        if self.warmup < 0:
            raise ValueError("warmup must be non-negative")
        if self.iters <= 0:
            raise ValueError("iters must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    arch: str
    checkpoint: str | None = None
    input_shape: tuple[int, ...] = (1, 3, 224, 224)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        text = Path(path).read_text(encoding="utf-8")
        raw = _load_yaml(text)
        return cls.from_mapping(raw)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "ExperimentConfig":
        opt = OptimizationConfig(**raw.get("optimization", {}))
        bench = BenchmarkConfig(**raw.get("benchmark", {}))
        input_shape = raw.get("input_shape", (1, 3, 224, 224))
        cfg = cls(
            name=raw["name"],
            arch=raw["arch"],
            checkpoint=raw.get("checkpoint"),
            input_shape=tuple(int(part) for part in input_shape),
            optimization=opt,
            benchmark=bench,
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not self.name:
            raise ValueError("name is required")
        if not self.arch:
            raise ValueError("arch is required")
        if any(dim <= 0 for dim in self.input_shape):
            raise ValueError("input_shape dimensions must be positive")
        self.optimization.validate()
        self.benchmark.validate()


def _load_yaml(text: str) -> dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError:
        return _load_simple_yaml(text)
    return yaml.safe_load(text) or {}


def _load_simple_yaml(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        key, sep, value = raw_line.strip().partition(":")
        if not sep:
            raise ValueError("fallback YAML parser only supports key: value mappings")
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if value.strip():
            parent[key] = _parse_scalar(value.strip())
        else:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
    return root


def _parse_scalar(value: str) -> Any:
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part.strip()) for part in inner.split(",")]
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"null", "none"}:
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip("\"'")
