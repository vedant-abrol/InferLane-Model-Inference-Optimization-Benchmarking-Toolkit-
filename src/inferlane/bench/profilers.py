from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Sequence


def nsight_available() -> bool:
    return shutil.which("nsys") is not None


def run_nsight(command: Sequence[str], output: str | Path) -> Path:
    if not nsight_available():
        raise RuntimeError("Nsight Systems CLI 'nsys' was not found on PATH")
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["nsys", "profile", "-o", str(out), *command],
        check=True,
    )
    return out


def torch_profiler_trace(model, inputs, output_dir: str | Path, *, activities=None) -> Path:
    torch = _import_torch()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if activities is None:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(out)),
    ) as prof:
        model(*inputs if isinstance(inputs, tuple) else (inputs,))
        prof.step()
    return out


def _import_torch():
    from inferlane.utils import optional_import

    return optional_import("torch", "torch")
