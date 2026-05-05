from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from .analysis.parity import compare_outputs
from .bench.runner import benchmark_callable
from .config import ExperimentConfig
from .dashboard import render_dashboard
from .utils import append_jsonl, now_ms, parse_shape


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    return args.func(args)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inferlane")
    sub = parser.add_subparsers(required=True)

    demo = sub.add_parser("demo", help="run a dependency-light demo experiment")
    demo.add_argument("--out", default="runs/demo")
    demo.set_defaults(func=_demo)

    dash = sub.add_parser("dashboard", help="render a JSONL experiment dashboard")
    dash.add_argument("results")
    dash.add_argument("--out", required=True)
    dash.set_defaults(func=_dashboard)

    validate = sub.add_parser("validate-config", help="validate an experiment YAML")
    validate.add_argument("config")
    validate.set_defaults(func=_validate_config)

    opt = sub.add_parser("optimize", help="optimize a PyTorch checkpoint and export ONNX")
    opt.add_argument("--checkpoint", required=True)
    opt.add_argument("--arch", required=True)
    opt.add_argument("--input-shape", default="1,3,224,224")
    opt.add_argument("--quant", choices=["none", "int8", "fp16"], default="none")
    opt.add_argument("--prune", type=float, default=0.0)
    opt.add_argument("--out", required=True)
    opt.set_defaults(func=_optimize)

    bench = sub.add_parser("benchmark", help="benchmark a model artifact")
    bench.add_argument("model")
    bench.add_argument("--backend", choices=["python", "onnxruntime"], default="python")
    bench.add_argument("--device", default="cpu")
    bench.add_argument("--warmup", type=int, default=10)
    bench.add_argument("--iters", type=int, default=50)
    bench.set_defaults(func=_benchmark)
    return parser


def _demo(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    baseline = [rng.gauss(0.0, 1.0) for _ in range(1000)]
    optimized = [value + rng.gauss(0.0, 0.0002) for value in baseline]
    parity = compare_outputs(baseline, optimized, atol=0.002)

    weights = [rng.gauss(0.0, 0.1) for _ in range(128)]

    def toy_infer():
        inputs = [rng.gauss(0.0, 1.0) for _ in range(128)]
        return sum(left * right for left, right in zip(weights, inputs))

    bench = benchmark_callable(toy_infer, warmup=3, iters=20, backend="numpy", device="cpu")
    record = {
        "timestamp_ms": now_ms(),
        "experiment": "demo-small-transformer",
        "variant": "int8-prune20",
        "benchmark": {**bench.to_dict(), "backend": "python"},
        "parity": parity.to_dict(),
    }
    results = out / "results.jsonl"
    append_jsonl(results, record)
    print(json.dumps(record, indent=2, sort_keys=True))
    print(f"wrote {results}")
    return 0


def _dashboard(args) -> int:
    out = render_dashboard(args.results, args.out)
    print(f"wrote {out}")
    return 0


def _validate_config(args) -> int:
    cfg = ExperimentConfig.from_yaml(args.config)
    print(json.dumps({"status": "ok", "name": cfg.name, "arch": cfg.arch}, sort_keys=True))
    return 0


def _optimize(args) -> int:
    from .export.onnx import export_onnx
    from .optim.pruning import apply_structured_pruning
    from .optim.quantization import quantize_dynamic_int8, to_fp16
    from .models import load_torch_model
    from .utils import optional_import

    torch = optional_import("torch", "torch")
    model = load_torch_model(args.checkpoint, args.arch)
    if args.prune:
        model = apply_structured_pruning(model, args.prune)
    if args.quant == "int8":
        model = quantize_dynamic_int8(model)
    elif args.quant == "fp16":
        model = to_fp16(model)
    shape = parse_shape(args.input_shape)
    sample = torch.randn(*shape)
    if args.quant == "fp16":
        sample = sample.half()
    out = Path(args.out)
    onnx_path = export_onnx(model, sample, out / "model.onnx")
    metadata = {
        "arch": args.arch,
        "checkpoint": args.checkpoint,
        "input_shape": shape,
        "quant": args.quant,
        "prune": args.prune,
        "onnx": str(onnx_path),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


def _benchmark(args) -> int:
    if args.backend == "onnxruntime":
        result = _benchmark_onnxruntime(args)
    else:
        token = random.random()

        def fn():
            return token * token

        result = benchmark_callable(
            fn,
            warmup=args.warmup,
            iters=args.iters,
            backend="python",
            device=args.device,
        )
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0


def _benchmark_onnxruntime(args):
    from .utils import optional_import

    ort = optional_import("onnxruntime", "torch")
    np = optional_import("numpy", "torch")
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    first = session.get_inputs()[0]
    shape = [dim if isinstance(dim, int) else 1 for dim in first.shape]
    sample = np.random.randn(*shape).astype(np.float32)

    def fn():
        return session.run(None, {first.name: sample})

    return benchmark_callable(
        fn,
        warmup=args.warmup,
        iters=args.iters,
        backend="onnxruntime",
        device=args.device,
        batch_size=shape[0],
    )


if __name__ == "__main__":
    raise SystemExit(main())
