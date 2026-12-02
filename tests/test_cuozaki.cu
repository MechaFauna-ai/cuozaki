#include <cuozaki/cuozaki.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#define CHECK_CUDA(x) do { \
  cudaError_t e_ = (x); \
  if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
    exit(1); \
  } \
} while (0)

#define EXPECT(cond, msg) do { \
  if (!(cond)) { \
    fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
    exit(1); \
  } \
} while (0)

static double rel_frob(const std::vector<double>& ref, const std::vector<double>& got) {
  double d2 = 0.0, r2 = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = ref[i] - got[i];
    d2 += d * d;
    r2 += ref[i] * ref[i];
  }
  return std::sqrt(d2) / std::max(std::sqrt(r2), 1e-30);
}

static void test_dgemm_case(int M, int N, int K, bool trans_b, bool skew, double alpha, double beta,
                            cuozaki::Workspace* ws) {
  std::mt19937 rng(100 + M + N + K + (trans_b ? 7 : 0));
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_int_distribution<int> ed(-20, 20);

  std::vector<double> hA(static_cast<size_t>(M) * K);
  for (int i = 0; i < M; ++i) {
    const double sc = skew ? std::ldexp(1.0, ed(rng)) : 1.0;
    for (int k = 0; k < K; ++k) hA[static_cast<size_t>(i) * K + k] = nd(rng) * sc;
  }
  std::vector<double> hB(static_cast<size_t>(K) * N);
  if (trans_b) {
    for (int j = 0; j < N; ++j) {
      const double sc = skew ? std::ldexp(1.0, ed(rng)) : 1.0;
      for (int k = 0; k < K; ++k) hB[static_cast<size_t>(j) * K + k] = nd(rng) * sc;
    }
  } else {
    std::vector<double> col_sc(N, 1.0);
    if (skew) for (int j = 0; j < N; ++j) col_sc[j] = std::ldexp(1.0, ed(rng));
    for (int k = 0; k < K; ++k)
      for (int j = 0; j < N; ++j) hB[static_cast<size_t>(k) * N + j] = nd(rng) * col_sc[j];
  }
  std::vector<double> hC0(static_cast<size_t>(M) * N);
  for (auto& v : hC0) v = nd(rng);

  std::vector<double> ref(static_cast<size_t>(M) * N, 0.0);
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      double s = 0.0;
      for (int k = 0; k < K; ++k) {
        const double bv = trans_b ? hB[static_cast<size_t>(j) * K + k]
                                  : hB[static_cast<size_t>(k) * N + j];
        s += hA[static_cast<size_t>(i) * K + k] * bv;
      }
      ref[static_cast<size_t>(i) * N + j] = alpha * s + (beta == 0.0 ? 0.0 : beta * hC0[static_cast<size_t>(i) * N + j]);
    }
  }

  double *dA = nullptr, *dB = nullptr, *dC = nullptr;
  CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(double)));
  CHECK_CUDA(cudaMalloc(&dB, hB.size() * sizeof(double)));
  CHECK_CUDA(cudaMalloc(&dC, hC0.size() * sizeof(double)));
  CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(double), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dC, hC0.data(), hC0.size() * sizeof(double), cudaMemcpyHostToDevice));

  auto st = cuozaki::dgemm(M, N, K, alpha, dA, K, dB, trans_b ? K : N, beta, dC, N, ws, trans_b);
  EXPECT(st == cuozaki::Status::kOk, "dgemm returned non-Ok");
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<double> got(hC0.size());
  CHECK_CUDA(cudaMemcpy(got.data(), dC, got.size() * sizeof(double), cudaMemcpyDeviceToHost));
  const double err = rel_frob(ref, got);
  printf("  dgemm(%d x %d x %d, transB=%d, skew=%d, a=%.1f, b=%.1f): relFrob=%.2e\n",
         M, N, K, (int)trans_b, (int)skew, alpha, beta, err);
  EXPECT(err < 1e-13, "dgemm relative Frobenius error >= 1e-13");

  // Determinism check
  CHECK_CUDA(cudaMemcpy(dC, hC0.data(), hC0.size() * sizeof(double), cudaMemcpyHostToDevice));
  st = cuozaki::dgemm(M, N, K, alpha, dA, K, dB, trans_b ? K : N, beta, dC, N, ws, trans_b);
  EXPECT(st == cuozaki::Status::kOk, "dgemm repeat failed");
  std::vector<double> got2(hC0.size());
  CHECK_CUDA(cudaMemcpy(got2.data(), dC, got2.size() * sizeof(double), cudaMemcpyDeviceToHost));
  EXPECT(got == got2, "dgemm not bit-identically deterministic");

  CHECK_CUDA(cudaFree(dA));
  CHECK_CUDA(cudaFree(dB));
  CHECK_CUDA(cudaFree(dC));
}

static void test_dsyrk_case(int M, int K, double alpha, double beta, cuozaki::Workspace* ws) {
  std::mt19937 rng(500 + M + K);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> hA(static_cast<size_t>(M) * K);
  for (auto& v : hA) v = nd(rng);
  std::vector<double> hC0(static_cast<size_t>(M) * M);
  for (int i = 0; i < M; ++i)
    for (int j = i; j < M; ++j) {
      double v = nd(rng);
      hC0[static_cast<size_t>(i) * M + j] = v;
      hC0[static_cast<size_t>(j) * M + i] = v;
    }

  std::vector<double> ref(static_cast<size_t>(M) * M, 0.0);
  for (int i = 0; i < M; ++i)
    for (int j = i; j < M; ++j) {
      double s = 0.0;
      for (int k = 0; k < K; ++k) s += hA[static_cast<size_t>(i) * K + k] * hA[static_cast<size_t>(j) * K + k];
      double v = alpha * s + (beta == 0.0 ? 0.0 : beta * hC0[static_cast<size_t>(i) * M + j]);
      ref[static_cast<size_t>(i) * M + j] = v;
      ref[static_cast<size_t>(j) * M + i] = v;
    }

  double *dA = nullptr, *dC = nullptr;
  CHECK_CUDA(cudaMalloc(&dA, hA.size() * sizeof(double)));
  CHECK_CUDA(cudaMalloc(&dC, hC0.size() * sizeof(double)));
  CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(double), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dC, hC0.data(), hC0.size() * sizeof(double), cudaMemcpyHostToDevice));
  auto st = cuozaki::dsyrk(M, K, alpha, dA, K, beta, dC, M, ws);
  EXPECT(st == cuozaki::Status::kOk, "dsyrk returned non-Ok");
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<double> got(hC0.size());
  CHECK_CUDA(cudaMemcpy(got.data(), dC, got.size() * sizeof(double), cudaMemcpyDeviceToHost));
  const double err = rel_frob(ref, got);
  printf("  dsyrk(%d x %d, a=%.1f, b=%.1f): relFrob=%.2e\n", M, K, alpha, beta, err);
  EXPECT(err < 1e-13, "dsyrk relative Frobenius error >= 1e-13");
  CHECK_CUDA(cudaFree(dA));
  CHECK_CUDA(cudaFree(dC));
}

static void test_weighted_gram_f32(cuozaki::Workspace* ws) {
  const int M = 65;  // 64 features + 1 bias column
  const int K = 3001;
  const int total_cols = 70;
  const int stride = K + 19;
  std::mt19937 rng(999);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::uniform_real_distribution<float> ud(0.05f, 0.5f);
  std::vector<float> hX(static_cast<size_t>(total_cols) * stride);
  for (auto& v : hX) v = nd(rng);
  std::vector<float> hh(stride);
  for (auto& v : hh) v = ud(rng);
  std::vector<int> hIdx(stride);
  std::iota(hIdx.begin(), hIdx.end(), 0);
  std::shuffle(hIdx.begin(), hIdx.end(), rng);
  hIdx.resize(K);
  std::vector<uint8_t> hValid(K, 1);
  for (int r = 0; r < K; r += 11) hValid[r] = 0;
  std::vector<int> hCols(total_cols);
  std::iota(hCols.begin(), hCols.end(), 0);
  std::shuffle(hCols.begin(), hCols.end(), rng);
  hCols.resize(M - 1);

  std::vector<double> ref(static_cast<size_t>(M) * M, 0.0);
  for (int r = 0; r < K; ++r) {
    if (!hValid[r]) continue;
    const int idx = hIdx[r];
    const double hv = hh[idx];
    for (int i = 0; i < M; ++i) {
      const double xi = (i < M - 1) ? hX[static_cast<size_t>(hCols[i]) * stride + idx] : 1.0;
      for (int j = 0; j < M; ++j) {
        const double xj = (j < M - 1) ? hX[static_cast<size_t>(hCols[j]) * stride + idx] : 1.0;
        ref[static_cast<size_t>(i) * M + j] += xi * hv * xj;
      }
    }
  }

  float *dX = nullptr, *dh = nullptr;
  int *dCols = nullptr, *dIdx = nullptr;
  uint8_t* dValid = nullptr;
  double* dG = nullptr;
  CHECK_CUDA(cudaMalloc(&dX, hX.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dh, hh.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&dCols, hCols.size() * sizeof(int)));
  CHECK_CUDA(cudaMalloc(&dIdx, hIdx.size() * sizeof(int)));
  CHECK_CUDA(cudaMalloc(&dValid, hValid.size()));
  CHECK_CUDA(cudaMalloc(&dG, ref.size() * sizeof(double)));
  CHECK_CUDA(cudaMemcpy(dX, hX.data(), hX.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dh, hh.data(), hh.size() * sizeof(float), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dCols, hCols.data(), hCols.size() * sizeof(int), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dIdx, hIdx.data(), hIdx.size() * sizeof(int), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(dValid, hValid.data(), hValid.size(), cudaMemcpyHostToDevice));

  auto st = cuozaki::weighted_gram_f32(M, K, dX, stride, dh, 1.0, dCols, true, dIdx, dValid, dG, M, ws);
  EXPECT(st == cuozaki::Status::kOk, "weighted_gram_f32 returned non-Ok");
  CHECK_CUDA(cudaDeviceSynchronize());
  std::vector<double> got(ref.size());
  CHECK_CUDA(cudaMemcpy(got.data(), dG, got.size() * sizeof(double), cudaMemcpyDeviceToHost));
  const double err = rel_frob(ref, got);
  printf("  weighted_gram_f32(%d x %d, gathered, masked, append_ones): relFrob=%.2e\n", M, K, err);
  EXPECT(err < 1e-13, "weighted_gram_f32 error >= 1e-13");

  // Non-finite check
  double inf_v = std::numeric_limits<double>::infinity();
  double* dBad = nullptr;
  CHECK_CUDA(cudaMalloc(&dBad, 16 * sizeof(double)));
  std::vector<double> hBad(16, 1.0);
  hBad[5] = inf_v;
  CHECK_CUDA(cudaMemcpy(dBad, hBad.data(), 16 * sizeof(double), cudaMemcpyHostToDevice));
  EXPECT(cuozaki::dsyrk(4, 4, 1.0, dBad, 4, 0.0, dG, 4, ws) == cuozaki::Status::kNonFiniteInput,
         "expected kNonFiniteInput on Inf");
  CHECK_CUDA(cudaFree(dBad));
  CHECK_CUDA(cudaFree(dX)); CHECK_CUDA(cudaFree(dh)); CHECK_CUDA(cudaFree(dCols));
  CHECK_CUDA(cudaFree(dIdx)); CHECK_CUDA(cudaFree(dValid)); CHECK_CUDA(cudaFree(dG));
}

int main() {
  if (!cuozaki::is_supported(0)) {
    printf("SKIP: device 0 is below sm_80\n");
    return 0;
  }
  printf("Running cuozaki unit tests...\n");
  cuozaki::Workspace ws;
  test_dgemm_case(37, 53, 129, false, false, 1.0, 0.0, &ws);
  test_dgemm_case(65, 130, 513, true, true, 1.5, -0.5, &ws);
  test_dgemm_case(128, 128, 1024, false, true, 1.0, 0.0, &ws);
  test_dsyrk_case(73, 1500, 1.0, 0.0, &ws);
  test_dsyrk_case(129, 2000, 2.5, 0.25, &ws);
  test_weighted_gram_f32(&ws);
  printf("ALL cuozaki TESTS PASSED! (peak workspace: %.2f MB)\n", ws.allocated_bytes() / (1024.0 * 1024.0));
  return 0;
}
