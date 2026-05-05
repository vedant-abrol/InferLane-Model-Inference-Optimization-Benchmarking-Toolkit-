from __future__ import annotations

from pathlib import Path

from inferlane.utils import optional_import


def export_onnx(
    model,
    sample_input,
    output_path: str | Path,
    *,
    input_names: list[str] | None = None,
    output_names: list[str] | None = None,
    opset: int = 17,
    dynamic_batch: bool = True,
) -> Path:
    torch = optional_import("torch", "torch")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    input_names = input_names or ["input"]
    output_names = output_names or ["output"]
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            input_names[0]: {0: "batch"},
            output_names[0]: {0: "batch"},
        }
    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model,
            sample_input,
            str(out),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset,
        )
    return out
