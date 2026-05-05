#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#ifdef INFERLANE_WITH_ORT
#include <onnxruntime_cxx_api.h>
#endif

namespace {

struct Args {
  std::string model;
  int warmup = 10;
  int iters = 100;
};

Args parse_args(int argc, char** argv) {
  if (argc < 2) {
    throw std::runtime_error("usage: inferlane_bench model.onnx [--warmup N] [--iters N]");
  }
  Args args;
  args.model = argv[1];
  for (int i = 2; i < argc; ++i) {
    std::string key = argv[i];
    if ((key == "--warmup" || key == "--iters") && i + 1 < argc) {
      int value = std::atoi(argv[++i]);
      if (key == "--warmup") {
        args.warmup = value;
      } else {
        args.iters = value;
      }
    }
  }
  if (args.warmup < 0 || args.iters <= 0) {
    throw std::runtime_error("warmup must be non-negative and iters must be positive");
  }
  return args;
}

double percentile(std::vector<double> values, double q) {
  std::sort(values.begin(), values.end());
  auto index = static_cast<size_t>((values.size() - 1) * q + 0.5);
  index = std::min(index, values.size() - 1);
  return values[index];
}

void print_json(const Args& args, const std::vector<double>& latencies) {
  double sum = std::accumulate(latencies.begin(), latencies.end(), 0.0);
  double mean = sum / static_cast<double>(latencies.size());
  double throughput = 1000.0 / mean;
  std::cout << "{\n"
            << "  \"model\": \"" << args.model << "\",\n"
            << "  \"backend\": \"onnxruntime-cpp\",\n"
            << "  \"warmup\": " << args.warmup << ",\n"
            << "  \"iterations\": " << args.iters << ",\n"
            << "  \"latency\": {\n"
            << "    \"mean_ms\": " << mean << ",\n"
            << "    \"p50_ms\": " << percentile(latencies, 0.50) << ",\n"
            << "    \"p90_ms\": " << percentile(latencies, 0.90) << ",\n"
            << "    \"p95_ms\": " << percentile(latencies, 0.95) << ",\n"
            << "    \"p99_ms\": " << percentile(latencies, 0.99) << "\n"
            << "  },\n"
            << "  \"throughput\": " << throughput << "\n"
            << "}\n";
}

#ifdef INFERLANE_WITH_ORT
std::vector<double> run_onnxruntime(const Args& args) {
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "inferlane");
  Ort::SessionOptions session_options;
  session_options.SetIntraOpNumThreads(1);
  Ort::Session session(env, args.model.c_str(), session_options);

  Ort::AllocatorWithDefaultOptions allocator;
  auto input_name = session.GetInputNameAllocated(0, allocator);
  auto output_name = session.GetOutputNameAllocated(0, allocator);
  auto input_info = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
  std::vector<int64_t> shape = input_info.GetShape();
  for (auto& dim : shape) {
    if (dim <= 0) {
      dim = 1;
    }
  }
  size_t element_count = 1;
  for (auto dim : shape) {
    element_count *= static_cast<size_t>(dim);
  }
  std::vector<float> input(element_count, 0.01f);
  Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  auto invoke = [&]() {
    Ort::Value tensor = Ort::Value::CreateTensor<float>(
        memory, input.data(), input.size(), shape.data(), shape.size());
    const char* input_names[] = {input_name.get()};
    const char* output_names[] = {output_name.get()};
    session.Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1, output_names, 1);
  };

  for (int i = 0; i < args.warmup; ++i) {
    invoke();
  }

  std::vector<double> latencies;
  latencies.reserve(static_cast<size_t>(args.iters));
  for (int i = 0; i < args.iters; ++i) {
    auto start = std::chrono::steady_clock::now();
    invoke();
    auto end = std::chrono::steady_clock::now();
    latencies.push_back(std::chrono::duration<double, std::milli>(end - start).count());
  }
  return latencies;
}
#endif

}  // namespace

int main(int argc, char** argv) {
  try {
    Args args = parse_args(argc, argv);
#ifdef INFERLANE_WITH_ORT
    auto latencies = run_onnxruntime(args);
    print_json(args, latencies);
    return 0;
#else
    std::cerr << "This binary was built without ONNX Runtime. Reconfigure with -DONNXRUNTIME_ROOT.\n";
    return 2;
#endif
  } catch (const std::exception& exc) {
    std::cerr << exc.what() << "\n";
    return 1;
  }
}
