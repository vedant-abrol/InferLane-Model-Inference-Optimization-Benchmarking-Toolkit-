from __future__ import annotations

from pathlib import Path

from .utils import optional_import


def load_torch_model(checkpoint: str | Path, arch: str):
    torch = optional_import("torch", "torch")
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(checkpoint, map_location="cpu")
    if hasattr(payload, "eval"):
        return payload.eval()

    state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    model = build_arch(arch)
    model.load_state_dict(_strip_state_dict_prefix(state_dict))
    return model.eval()


def build_arch(arch: str):
    torchvision = optional_import("torchvision", "torch")
    normalized = arch.replace("-", "_").lower()
    registry = {
        "resnet50": lambda: torchvision.models.resnet50(weights=None),
        "vit_b_16": lambda: torchvision.models.vit_b_16(weights=None),
        "vit_b16": lambda: torchvision.models.vit_b_16(weights=None),
    }
    if normalized not in registry:
        raise ValueError(
            f"Unsupported arch {arch!r}. Provide a checkpoint containing a full torch.nn.Module "
            "or add the architecture to inferlane.models.build_arch."
        )
    return registry[normalized]()


def _strip_state_dict_prefix(state_dict):
    if not isinstance(state_dict, dict):
        return state_dict
    prefixes = ("module.", "model.")
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        for prefix in prefixes:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
        cleaned[new_key] = value
    return cleaned
