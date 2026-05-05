from __future__ import annotations

import importlib
import json
import time
from pathlib import Path
from typing import Any


def optional_import(module: str, extra: str | None = None) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        hint = f" Install inferlane[{extra}]." if extra else ""
        raise RuntimeError(f"Optional dependency {module!r} is required for this command.{hint}") from exc


def now_ms() -> int:
    return int(time.time() * 1000)


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def parse_shape(value: str) -> tuple[int, ...]:
    try:
        shape = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError(f"invalid shape {value!r}; expected comma-separated ints") from exc
    if not shape or any(dim <= 0 for dim in shape):
        raise ValueError(f"invalid shape {value!r}; dimensions must be positive")
    return shape
