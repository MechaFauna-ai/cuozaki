#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace cuozaki {

enum class Status : int {
  kOk = 0,
  kUnsupportedDevice = 1,
  kInvalidArgument = 2,
  kNonFiniteInput = 3,
  kCudaError = 4,
};

const char* status_string(Status s);

/// Returns true if the CUDA device has compute capability >= 8.0 (Ampere/Ada/Hopper/Blackwell),
/// required for PTX `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`.
bool is_supported(int device_id = 0);

/// Grow-only reusable GPU workspace holding precomputed CRT tables (s in {16, 17, 18})
/// and temporary staging buffers. Thread-safe across independent Workspace instances and GPUs.
class Workspace {
 public:
  Workspace() = default;
  ~Workspace();

  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;
  Workspace(Workspace&& other) noexcept;
  Workspace& operator=(Workspace&& other) noexcept;

  /// Releases all device memory held by this workspace.
  void clear();

  /// Total bytes currently allocated on device across all grow-only buffers.
  size_t allocated_bytes() const;

  struct Impl;
  Impl* impl();

 private:
  Impl* impl_ = nullptr;
};

/// Optional phase timing breakdown (in milliseconds), populated when non-null.
struct Timings {
  float scale_ms = 0.0f;
  float reduce_ms = 0.0f;
  float gemm_ms = 0.0f;
  float crt_ms = 0.0f;
  float total_ms = 0.0f;
};

/// General FP64 GEMM via 53-bit Ozaki II INT8 Tensor Cores (arXiv:2609.37693):
///   C = alpha * A * B + beta * C
/// where A is [M x K] row-major, B is [K x N] row-major (or [N x K] row-major when trans_b=true),
/// and C is [M x N] row-major.
///
/// Exact integer accumulation modulo 16/17/18 pairwise-coprime moduli <= 239 with exact 192-bit CRT
/// reconstruction and single IEEE-754 rounding. Bit-identically deterministic across runs.
/// Returns Status::kNonFiniteInput if any entry of A or B is NaN/Inf.
Status dgemm(
    int M, int N, int K,
    double alpha,
    const double* d_A, int lda,
    const double* d_B, int ldb,
    double beta,
    double* d_C, int ldc,
    Workspace* ws,
    bool trans_b = false,
    cudaStream_t stream = nullptr,
    Timings* timings = nullptr);

/// Symmetric rank-K update via 53-bit Ozaki II INT8 Tensor Cores (upper-triangle tiles only):
///   C = alpha * A * A^T + beta * C
/// where A is [M x K] row-major and C is [M x M] row-major (both upper and lower triangles filled).
/// Uses half the Reduce bandwidth and 2x fewer Tensor Core ops than general dgemm.
Status dsyrk(
    int M, int K,
    double alpha,
    const double* d_A, int lda,
    double beta,
    double* d_C, int ldc,
    Workspace* ws,
    cudaStream_t stream = nullptr,
    Timings* timings = nullptr);

/// Weighted Gram matrix from float32 feature-major data:
///   G = X^T * diag(h) * X  (or scalar_h * X^T * X when d_h == nullptr)
/// where d_X is feature-major [num_cols x stride], optional d_feat_cols selects M features
/// (if nullptr, uses columns 0..M-1; if append_ones=true, column M-1 is constant 1.0f),
/// optional d_row_indices gathers K rows (if nullptr, uses rows 0..K-1),
/// and optional d_row_valid masks valid rows (1 = include, 0 = skip).
/// Output d_G is [M x M] row-major symmetric FP64.
Status weighted_gram_f32(
    int M, int K,
    const float* d_X, int64_t x_stride,
    const float* d_h,       // nullptr -> constant weight scalar_h (SYRK fast path)
    double scalar_h,        // used when d_h == nullptr
    const int* d_feat_cols, // nullptr -> identity 0..M-1
    bool append_ones,       // if true, last column (M-1) is constant 1.0f
    const int* d_row_indices,
    const uint8_t* d_row_valid,
    double* d_G, int ldg,
    Workspace* ws,
    cudaStream_t stream = nullptr,
    Timings* timings = nullptr);

}  // namespace cuozaki
