# cuozaki

Zero-dependency CUDA C++17 library implementing **53-bit Ozaki Scheme II** (Chinese Remainder Theorem modular FP64 matrix multiplication emulation on INT8 Tensor Cores, [arXiv:2609.37693](https://arxiv.org/abs/2609.37693)) for NVIDIA Ampere / Ada / Hopper / Blackwell GPUs (`sm_80+`).

## Why `cuozaki`?

On modern AI-focused and workstation GPUs (Blackwell RTX 5090, RTX PRO 6000, L40S, RTX 4090, etc.), native FP64 throughput is 1/64 of FP32 (~1.6–1.9 TFLOP/s), while INT8 Tensor Cores deliver **500×+ higher throughput** (~800+ TOP/s). `cuozaki` emulates full 53-bit FP64 matrix products (`DGEMM`, `DSYRK`, and weighted `float32` Gram matrices $X^\top \operatorname{diag}(h) X$) using:

- **Zero external library dependencies** — pure CUDA + PTX `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (no `cuBLAS`, `cuBLASLt`, or `CUTLASS` required at runtime or link time).
- **Optimal INT8 modulus sets $\le 239$** (arXiv:2609.37693 Section IV-C):
  - `16` pairwise-coprime moduli for $K \le 151{,}647$ ($\log_2 P = 124.29$, $K_{\text{acc}} = 151{,}647$)
  - `17` moduli with slabbed accumulation for $K \le 28{,}927{,}306$ ($\log_2 P = 131.79$)
  - `18` moduli covering the full 32-bit inner-dimension range ($K \le 2^{31}-1$, $\log_2 P = 139.27$)
- **Zero FP64 instructions in Scale & Reduce** — exact integer IEEE-754 exponent/mantissa extraction + two-step 32-bit Barrett modular reduction.
- **Exact portable 192-bit (`3×uint64`) CRT reconstruction** with single IEEE-754 rounding (no `__uint128_t`; compiles cleanly on GCC, Clang, MSVC, and NVCC).
- **Bit-identical determinism** — integer modular accumulation is exact, associative, and commutative across any CTA/chunk schedule.

## Benchmarks (RTX 5090 `sm_120`, CUDA 13.5)

Measured with `benchmarks/bench_cuozaki.cu` against native FP64 `cublasDgemm` and `cublasDsyrk`:

| Shape | Native FP64 cuBLAS | `cuozaki` INT8 TC (53-bit) | Speedup | Phase Breakdown (ms) | Rel. Frobenius Error |
|---|---:|---:|---:|---|---:|
| `DGEMM 512³` | 0.191 ms (1.41 TF/s) | **0.120 ms (2.23 TF/s)** | **1.59×** | sc=0.06 rd=0.01 gm=0.03 crt=0.02 | `8.3e-16` |
| `DGEMM 1024³` | 1.190 ms (1.81 TF/s) | **0.487 ms (4.41 TF/s)** | **2.44×** | sc=0.16 rd=0.03 gm=0.22 crt=0.07 | `8.4e-16` |
| `DGEMM 2048³` | 8.863 ms (1.94 TF/s) | **2.052 ms (8.37 TF/s)** | **4.32×** | sc=0.32 rd=0.14 gm=1.31 crt=0.29 | `8.5e-16` |
| `DGEMM 4096³` | 71.097 ms (1.93 TF/s) | **10.911 ms (12.60 TF/s)** | **6.52×** | sc=0.66 rd=0.59 gm=8.57 crt=1.11 | `9.3e-16` |
| `DSYRK 64 × 65,536` | 3.241 ms (0.08 TF/s) | **0.126 ms (2.17 TF/s)** | **25.78×** | sc=0.02 rd=0.05 gm=0.04 crt=0.01 | `5.9e-15` |
| `DSYRK 128 × 65,536` | 3.229 ms (0.34 TF/s) | **0.327 ms (3.31 TF/s)** | **9.88×** | sc=0.06 rd=0.11 gm=0.15 crt=0.01 | `6.5e-15` |
| `DSYRK 256 × 65,536` | 5.913 ms (0.73 TF/s) | **0.708 ms (6.09 TF/s)** | **8.35×** | sc=0.10 rd=0.25 gm=0.35 crt=0.01 | `5.9e-15` |
| `DSYRK 512 × 65,536` | 12.316 ms (1.40 TF/s) | **1.964 ms (8.76 TF/s)** | **6.27×** | sc=0.19 rd=0.53 gm=1.23 crt=0.02 | `6.5e-15` |
| `DSYRK 128 × 262,144` | 16.373 ms (0.26 TF/s) | **1.303 ms (3.32 TF/s)** | **12.57×** | sc=0.19 rd=0.49 gm=0.63 crt=0.01 | `1.2e-14` |
| `DSYRK 256 × 262,144` | 23.651 ms (0.73 TF/s) | **3.120 ms (5.53 TF/s)** | **7.58×** | sc=0.34 rd=1.07 gm=1.72 crt=0.01 | `1.3e-14` |
| `DSYRK 256 × 1,048,576` | 94.335 ms (0.73 TF/s) | **12.373 ms (5.58 TF/s)** | **7.62×** | sc=1.29 rd=4.28 gm=6.86 crt=0.01 | `2.7e-14` |

## API Overview

See [`include/cuozaki/cuozaki.hpp`](include/cuozaki/cuozaki.hpp):

- `cuozaki::is_supported(int device_id = 0)` — checks compute capability $\ge 8.0$.
- `cuozaki::Workspace` — grow-only reusable GPU workspace with per-device CRT tables.
- `cuozaki::dgemm(M, N, K, alpha, d_A, lda, d_B, ldb, beta, d_C, ldc, &ws, trans_b, stream, timings)` — row-major FP64 GEMM.
- `cuozaki::dsyrk(M, K, alpha, d_A, lda, beta, d_C, ldc, &ws, stream, timings)` — upper-triangle symmetric rank-$K$ update $C = \alpha A A^\top + \beta C$.
- `cuozaki::weighted_gram_f32(...)` — weighted Gram $G = X^\top \operatorname{diag}(h) X$ from `float32` feature-major data with optional gather indices, row validity mask, and intercept column (used for GBDT linear trees, ridge/QP normal equations).

## Build & Run

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="80-real;89-real;90-real;120-real"
cmake --build build -j
./build/test_cuozaki
./build/bench_cuozaki
```

### CMake Integration

```cmake
add_subdirectory(cuozaki)
target_link_libraries(your_target PRIVATE cuozaki::cuozaki)
```

## Caveats (from arXiv:2609.37693 Section VIII)

- **Shared-exponent truncation**: Each row of $A$ and column of $B$ is scaled to 53-bit integers relative to its max-magnitude entry. Cross-row/cross-column scale differences ($2^{\pm 20}$) incur zero loss, while extreme intra-row/intra-column dynamic range ($> 2^{53}$) truncates the tiny tail entries.
- **Non-finite inputs**: Returns `Status::kNonFiniteInput` if any entry of `A` or `B` is `NaN` or `Inf`, allowing callers to fall back to native FP64 for exact IEEE-754 propagation.

## Reference

- Pratyai Mazumder, Alexandru Calotoiu, Torsten Hoefler, *"FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have"*, arXiv:2609.37693 (2026).
- Katsuhisa Ozaki, Yuki Uchino, Toshiyuki Imamura, *"Ozaki Scheme II: A GEMM-oriented emulation of floating-point matrix multiplication using an integer modular technique"*, arXiv:2504.08009 (2025).
