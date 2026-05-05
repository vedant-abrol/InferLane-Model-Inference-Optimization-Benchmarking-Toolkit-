# InferLane

Model inference optimization and benchmarking toolkit for PyTorch models on Linux.

InferLane applies post-training quantization, structured pruning, ONNX export, parity checks, sensitivity analysis, and repeatable CPU/GPU benchmark runs. It is designed for CNNs, ViTs, and small transformer checkpoints, with optional integrations for PyTorch Profiler, ONNX Runtime, and Nsight Systems.

## Features

- Post-training quantization recipes for dynamic INT8 and FP16 conversion.
- Structured pruning plans for convolutional and linear layers.
- ONNX export with dynamic axes and metadata capture.
- Latency, throughput, and peak-memory benchmark summaries.
- FP32-to-optimized parity checks with configurable regression gates.
- Layer sensitivity ranking to find fragile optimization targets.
- Experiment dashboard that renders JSONL runs into a compact HTML report.
- C++ ONNX Runtime latency harness for deployment-side checks.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
inferlane --help
```

Run the lightweight demo:

```bash
inferlane demo --out runs/demo
inferlane dashboard runs/demo/results.jsonl --out runs/demo/dashboard.html
```

Run tests:

```bash
pytest
```

## Example Workflow

```bash
inferlane optimize \
  --checkpoint resnet50.pt \
  --arch resnet50 \
  --input-shape 1,3,224,224 \
  --quant int8 \
  --prune 0.20 \
  --out runs/resnet50-int8-pruned

inferlane benchmark runs/resnet50-int8-pruned/model.onnx \
  --backend onnxruntime \
  --device cpu \
  --warmup 20 \
  --iters 100
```

The production path expects optional heavyweight packages such as `torch`, `torchvision`, `onnx`, and `onnxruntime`. Core parsing, metric math, dashboard generation, and tests work without those packages so CI can stay fast.

## C++ Harness

The `cpp/` harness is intentionally small and dependency-light. Build it where ONNX Runtime is installed:

```bash
cmake -S cpp -B build-cpp -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build-cpp
./build-cpp/inferlane_bench model.onnx --iters 200 --warmup 20
```

## Repository Layout

```text
src/inferlane/
  analysis/       parity and sensitivity checks
  bench/          benchmark runners and profiler adapters
  export/         ONNX export helpers
  optim/          quantization and structured pruning
  cli.py          command line interface
cpp/              C++ ONNX Runtime benchmark harness
examples/         sample experiment config
tests/            fast unit tests
```
