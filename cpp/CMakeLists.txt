cmake_minimum_required(VERSION 3.18)
project(inferlane_bench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(inferlane_bench benchmark.cpp)

if(DEFINED ONNXRUNTIME_ROOT)
  target_include_directories(inferlane_bench PRIVATE "${ONNXRUNTIME_ROOT}/include")
  target_link_directories(inferlane_bench PRIVATE "${ONNXRUNTIME_ROOT}/lib")
  target_link_libraries(inferlane_bench PRIVATE onnxruntime)
  target_compile_definitions(inferlane_bench PRIVATE INFERLANE_WITH_ORT=1)
else()
  message(WARNING "ONNXRUNTIME_ROOT not set; building argument/JSON shell only")
endif()
