#include <cublas_v2.h>
#include <cuozaki/cuozaki.hpp>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK_CUDA(x) do { \
  cudaError_t e_ = (x); \
  if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(1); \
  } \
} while (0)

#define CHECK_CUBLAS(x) do { \
  cublasStatus_t s_ = (x); \
  if (s_ != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s_, __FILE__, __LINE__); \
    exit(1); \
  } \
} while (0)

template <typename Fn>
static float median_ms(Fn&& fn, int warmup = 2, int iters = 6) {
  for (int i = 0; i < warmup; ++i) fn();
  CHECK_CUDA(cudaDeviceSynchronize());
  cudaEvent_t e0, e1;
  CHECK_CUDA(cudaEventCreate(&e0));
  CHECK_CUDA(cudaEventCreate(&e1));
  std::vector<float> t(iters);
  for (int i = 0; i < iters; ++i) {
    CHECK_CUDA(cudaEventRecord(e0));
    fn();
    CHECK_CUDA(cudaEventRecord(e1));
    CHECK_CUDA(cudaEventSynchronize(e1));
    CHECK_CUDA(cudaEventElapsedTime(&t[i], e0, e1));
  }
  CHECK_CUDA(cudaEventDestroy(e0));
  CHECK_CUDA(cudaEventDestroy(e1));
  std::sort(t.begin(), t.end());
  return t[iters / 2];
}

static double rel_frob(const std::vector<double>& ref, const std::vector<double>& got) {
  double d2 = 0.0, r2 = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = ref[i] - got[i];
    d2 += d * d;
    r2 += ref[i] * ref[i];
  }
  return std::sqrt(d2) / std::max(std::sqrt(r2), 1e-30);
}

static void bench_square_dgemm(int n, cublasHandle_t cublas, cuozaki::Workspace* ws) {
  std::mt19937 rng(42 + n);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> hA(static_cast<size_t>(n) * n), hB(static_cast<size_t>(n) * n);
  for (auto& v : hA) v = nd(rng);
  for (auto& v : hB) v = nd(rng);

  double *dA = nullptr, *dB = nullptr, *dC_ref = nullptr, *dC_oz = nullptr;
  CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(double)));
  CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(double)));
  CHECK_CUDA(cudaMalloc(&dC_ref, hA.size() * sizeof(double)));
  CHECK_CUDA(cudaMalloc(&dC_oz, hA.size() * sizeof(double)));
  CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(double), cudaMemcpyHostToDevice));

  const double alpha = 1.0, beta = 0.0;
  // Row-major C = A * B  <==>  Col-major C^T = B^T * A^T
  float t_cublas = median_ms([&]() {
    CHECK_CUBLAS(cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                             &alpha, dB, n, dA, n, &beta, dC_ref, n));
  });
  cuozaki::Timings tm{};
  float t_oz = median_ms([&]() {
    auto st = cuozaki::dgemm(n, n, n, 1.0, dA, n, dB, n, 0.0, dC_oz, n, ws, false);
    if (st != cuozaki::Status::kOk) { fprintf(stderr, "dgemm error %s\n", cuozaki::status_string(st)); exit(1); }
  });
  cuozaki::dgemm(n, n, n, 1.0, dA, n, dB, n, 0.0, dC_oz, n, ws, false, nullptr, &tm);

  std::vector<double> g_ref(hA.size()), g_oz(hA.size());
  CHECK_CUDA(cudaMemcpy(g_ref.data(), dC_ref, g_ref.size() * sizeof(double), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(g_oz.data(), dC_oz, g_oz.size() * sizeof(double), cudaMemcpyDeviceToHost));
  double err = rel_frob(g_ref, g_oz);
  double flops = 2.0 * n * n * n;
  printf("| DGEMM %4d^3 | %8.3f ms (%5.2f TF/s) | %8.3f ms (%6.2f TF/s) | %6.2fx | sc=%.2f rd=%.2f gm=%.2f crt=%.2f | %.1e |\n",
         n, t_cublas, flops / (t_cublas * 1e9), t_oz, flops / (t_oz * 1e9), t_cublas / t_oz,
         tm.scale_ms, tm.reduce_ms, tm.gemm_ms, tm.crt_ms, err);

  CHECK_CUDA(cudaFree(dA)); CHECK_CUDA(cudaFree(dB)); CHECK_CUDA(cudaFree(dC_ref)); CHECK_CUDA(cudaFree(dC_oz));
}

static void bench_dsyrk(int M, int K, cublasHandle_t cublas, cuozaki::Workspace* ws) {
  std::mt19937 rng(77 + M + K);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> hA(static_cast<size_t>(M) * K);
  for (auto& v : hA) v = nd(rng);

  double *dA = nullptr, *dC_ref = nullptr, *dC_oz = nullptr;
  CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(double)));
  CHECK_CUDA(cudaMalloc(&dC_ref, static_cast<size_t>(M) * M * sizeof(double)));
  CHECK_CUDA(cudaMalloc(&dC_oz, static_cast<size_t>(M) * M * sizeof(double)));
  CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));

  const double alpha = 1.0, beta = 0.0;
  // Row-major A[M, K] = Col-major [K, M]; C = A * A^T => col-major A_col^T * A_col
  float t_cublas = median_ms([&]() {
    CHECK_CUBLAS(cublasDsyrk(cublas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, M, K,
                             &alpha, dA, K, &beta, dC_ref, M));
  });
  cuozaki::Timings tm{};
  float t_oz = median_ms([&]() {
    auto st = cuozaki::dsyrk(M, K, 1.0, dA, K, 0.0, dC_oz, M, ws);
    if (st != cuozaki::Status::kOk) { fprintf(stderr, "dsyrk error %s\n", cuozaki::status_string(st)); exit(1); }
  });
  cuozaki::dsyrk(M, K, 1.0, dA, K, 0.0, dC_oz, M, ws, nullptr, &tm);

  std::vector<double> g_ref(static_cast<size_t>(M) * M), g_oz(static_cast<size_t>(M) * M);
  CHECK_CUDA(cudaMemcpy(g_ref.data(), dC_ref, g_ref.size() * sizeof(double), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(g_oz.data(), dC_oz, g_oz.size() * sizeof(double), cudaMemcpyDeviceToHost));
  // Compare upper triangle (cublasDsyrk fills col-major upper == row-major lower!)
  double d2 = 0.0, r2 = 0.0;
  for (int i = 0; i < M; ++i)
    for (int j = 0; j <= i; ++j) {
      double r = g_ref[static_cast<size_t>(i) * M + j];
      double g = g_oz[static_cast<size_t>(i) * M + j];
      d2 += (r - g) * (r - g);
      r2 += r * r;
    }
  double err = std::sqrt(d2) / std::max(std::sqrt(r2), 1e-30);
  double sym_flops = static_cast<double>(M) * (M + 1) * K;
  printf("| DSYRK %4dx%-7d | %8.3f ms (%5.2f TF/s) | %8.3f ms (%6.2f TF/s) | %6.2fx | sc=%.2f rd=%.2f gm=%.2f crt=%.2f | %.1e |\n",
         M, K, t_cublas, sym_flops / (t_cublas * 1e9), t_oz, sym_flops / (t_oz * 1e9), t_cublas / t_oz,
         tm.scale_ms, tm.reduce_ms, tm.gemm_ms, tm.crt_ms, err);

  CHECK_CUDA(cudaFree(dA)); CHECK_CUDA(cudaFree(dC_ref)); CHECK_CUDA(cudaFree(dC_oz));
}

int main() {
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  printf("Device: %s (sm_%d%d, %d SMs, L2=%.1f MB)\n\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));

  cublasHandle_t cublas;
  CHECK_CUBLAS(cublasCreate(&cublas));
  cuozaki::Workspace ws;

  printf("| Shape             | Native FP64 cuBLAS        | cuozaki INT8 TC (53-bit)   | Speedup | Phase Breakdown (ms)              | relFrob |\n");
  printf("|-------------------|---------------------------|----------------------------|---------|-----------------------------------|---------|\n");
  for (int n : {512, 1024, 2048, 4096}) {
    bench_square_dgemm(n, cublas, &ws);
  }
  for (int M : {64, 128, 256, 512}) {
    bench_dsyrk(M, 65536, cublas, &ws);
  }
  for (int M : {128, 256}) {
    bench_dsyrk(M, 262144, cublas, &ws);
  }
  bench_dsyrk(256, 1048576, cublas, &ws);

  CHECK_CUBLAS(cublasDestroy(cublas));
  return 0;
}
