from __future__ import annotations


def quantize_dynamic_int8(model):
    torch = _import_torch()
    return torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear},
        dtype=torch.qint8,
    )


def to_fp16(model):
    return model.half()


def _import_torch():
    from inferlane.utils import optional_import

    return optional_import("torch", "torch")
