from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class PruneTarget:
    name: str
    module_type: str
    sparsity: float

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


def structured_prune_plan(
    modules: Iterable[tuple[str, str]],
    sparsity: float,
    *,
    include_types: tuple[str, ...] = ("Conv2d", "Linear"),
) -> list[PruneTarget]:
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in [0.0, 1.0)")
    return [
        PruneTarget(name=name, module_type=module_type, sparsity=sparsity)
        for name, module_type in modules
        if module_type in include_types
    ]


def apply_structured_pruning(model, sparsity: float):
    torch = _import_torch()
    prune = _import_prune()
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in [0.0, 1.0)")
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            prune.ln_structured(module, name="weight", amount=sparsity, n=2, dim=0)
            prune.remove(module, "weight")
        elif isinstance(module, torch.nn.Linear):
            prune.ln_structured(module, name="weight", amount=sparsity, n=2, dim=0)
            prune.remove(module, "weight")
    return model


def _import_torch():
    from inferlane.utils import optional_import

    return optional_import("torch", "torch")


def _import_prune():
    torch = _import_torch()
    return torch.nn.utils.prune
