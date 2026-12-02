cmake_minimum_required(VERSION 3.20)
project(cuozaki LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(CUOZAKI_BUILD_TESTS "Build cuozaki unit tests" ON)
option(CUOZAKI_BUILD_BENCHMARKS "Build cuozaki benchmarks (requires cuBLAS)" ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES "native")
endif()

add_library(cuozaki STATIC
  src/cuozaki.cu
)
add_library(cuozaki::cuozaki ALIAS cuozaki)

target_include_directories(cuozaki PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_compile_options(cuozaki PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>
)

set_target_properties(cuozaki PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  CUDA_SEPARABLE_COMPILATION OFF
)

if(CUOZAKI_BUILD_TESTS)
  enable_testing()
  add_executable(test_cuozaki tests/test_cuozaki.cu)
  target_link_libraries(test_cuozaki PRIVATE cuozaki)
  add_test(NAME cuozaki_tests COMMAND test_cuozaki)
endif()

if(CUOZAKI_BUILD_BENCHMARKS)
  find_package(CUDAToolkit REQUIRED)
  add_executable(bench_cuozaki benchmarks/bench_cuozaki.cu)
  target_link_libraries(bench_cuozaki PRIVATE cuozaki CUDA::cublas)
endif()

install(TARGETS cuozaki EXPORT cuozakiTargets ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
install(EXPORT cuozakiTargets
  FILE cuozakiTargets.cmake
  NAMESPACE cuozaki::
  DESTINATION lib/cmake/cuozaki
)
