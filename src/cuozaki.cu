#include <cuozaki/cuozaki.hpp>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace cuozaki {

namespace {

constexpr int kMaxModuli = 18;
constexpr int kMinModuli = 16;
constexpr int kNumCrtConfigs = 3;  // s = 16, 17, 18
constexpr uint32_t kModuli[kMaxModuli] = {
  239, 237, 236, 235, 233, 229, 227, 223,
  221, 217, 211, 209, 199, 197, 193, 191,
  181, 179
};

constexpr int kExpUnset = INT_MIN;
constexpr int kTileM = 64;
constexpr int kTileN = 64;
constexpr int kTileK = 64;
constexpr int kSmemStride = 68;  // 17 uint32_t -> bank-conflict-free

struct U192 {
  uint64_t w[3];
};

__host__ __device__ __forceinline__ U192 u192_zero() { return {{0ULL, 0ULL, 0ULL}}; }

__host__ __device__ __forceinline__ U192 u192_add(const U192 a, const U192 b) {
  U192 r;
  r.w[0] = a.w[0] + b.w[0];
  const uint64_t c0 = (r.w[0] < a.w[0]) ? 1ULL : 0ULL;
  const uint64_t t1 = a.w[1] + b.w[1];
  const uint64_t c1a = (t1 < a.w[1]) ? 1ULL : 0ULL;
  r.w[1] = t1 + c0;
  const uint64_t c1b = (r.w[1] < t1) ? 1ULL : 0ULL;
  r.w[2] = a.w[2] + b.w[2] + c1a + c1b;
  return r;
}

__host__ __device__ __forceinline__ U192 u192_sub(const U192 a, const U192 b) {
  U192 r;
  r.w[0] = a.w[0] - b.w[0];
  const uint64_t b0 = (a.w[0] < b.w[0]) ? 1ULL : 0ULL;
  const uint64_t t1 = a.w[1] - b.w[1];
  const uint64_t b1a = (a.w[1] < b.w[1]) ? 1ULL : 0ULL;
  r.w[1] = t1 - b0;
  const uint64_t b1b = (t1 < b0) ? 1ULL : 0ULL;
  r.w[2] = a.w[2] - b.w[2] - b1a - b1b;
  return r;
}

__host__ __device__ __forceinline__ bool u192_ge(const U192 a, const U192 b) {
  if (a.w[2] != b.w[2]) return a.w[2] > b.w[2];
  if (a.w[1] != b.w[1]) return a.w[1] > b.w[1];
  return a.w[0] >= b.w[0];
}

__host__ __device__ __forceinline__ uint64_t mul64_u32(
    const uint64_t w, const uint32_t k, const uint64_t cin, uint64_t* cout) {
  const uint64_t lo = (w & 0xFFFFFFFFULL) * k + (cin & 0xFFFFFFFFULL);
  const uint64_t hi = (w >> 32) * k + (cin >> 32) + (lo >> 32);
  *cout = hi >> 32;
  return (hi << 32) | (lo & 0xFFFFFFFFULL);
}

__host__ __device__ __forceinline__ U192 u192_mul_u32(const U192 a, const uint32_t k) {
  U192 r;
  uint64_t c0 = 0, c1 = 0, c2 = 0;
  r.w[0] = mul64_u32(a.w[0], k, 0ULL, &c0);
  r.w[1] = mul64_u32(a.w[1], k, c0, &c1);
  r.w[2] = mul64_u32(a.w[2], k, c1, &c2);
  return r;
}

U192 u192_div_u32_host(const U192 a, const uint32_t d, uint32_t* rem_out = nullptr) {
  U192 q = u192_zero();
  uint64_t rem = 0;
  for (int i = 2; i >= 0; --i) {
    const uint64_t hi_cur = (rem << 32) | (a.w[i] >> 32);
    const uint64_t q_hi = hi_cur / d;
    rem = hi_cur % d;
    const uint64_t lo_cur = (rem << 32) | (a.w[i] & 0xFFFFFFFFULL);
    const uint64_t q_lo = lo_cur / d;
    rem = lo_cur % d;
    q.w[i] = (q_hi << 32) | q_lo;
  }
  if (rem_out != nullptr) *rem_out = static_cast<uint32_t>(rem);
  return q;
}

uint32_t mod_inv_u32_host(const uint32_t a, const uint32_t m) {
  int64_t t = 0, newt = 1;
  int64_t r = static_cast<int64_t>(m), newr = static_cast<int64_t>(a % m);
  while (newr != 0) {
    const int64_t q = r / newr;
    const int64_t tt = t - q * newt; t = newt; newt = tt;
    const int64_t tr = r - q * newr; r = newr; newr = tr;
  }
  if (t < 0) t += static_cast<int64_t>(m);
  return static_cast<uint32_t>(t);
}

__device__ __forceinline__ double u192_to_double_exact(const U192 v) {
  if (v.w[2] == 0ULL && v.w[1] == 0ULL) return static_cast<double>(v.w[0]);
  const int top_word = (v.w[2] != 0ULL) ? 2 : 1;
  const int lz = __clzll(static_cast<long long>(v.w[top_word]));
  const int msb = top_word * 64 + (63 - lz);
  int shift = msb - 52;
  const int widx = shift >> 6;
  const int boff = shift & 63;
  const uint64_t lo = (widx < 3) ? (v.w[widx] >> boff) : 0ULL;
  const uint64_t hi = (boff > 0 && widx + 1 < 3) ? (v.w[widx + 1] << (64 - boff)) : 0ULL;
  uint64_t sig = lo | hi;
  const int rbit_idx = shift - 1;
  const uint64_t round_bit = (v.w[rbit_idx >> 6] >> (rbit_idx & 63)) & 1ULL;
  uint64_t sticky = 0ULL;
  for (int w = 0; w < 3; ++w) {
    const int lo_b = w * 64;
    if (lo_b >= rbit_idx) break;
    const int hi_b = lo_b + 64;
    if (hi_b <= rbit_idx) sticky |= v.w[w];
    else sticky |= (v.w[w] & ((1ULL << (rbit_idx - lo_b)) - 1ULL));
  }
  if (round_bit != 0ULL && (sticky != 0ULL || (sig & 1ULL) != 0ULL)) {
    sig += 1ULL;
    if (sig == (1ULL << 53)) { sig >>= 1; shift += 1; }
  }
  return ldexp(static_cast<double>(sig), shift);
}

struct CrtParams {
  int s;
  uint32_t m[kMaxModuli];
  uint32_t magic[kMaxModuli];
  uint32_t pow24_mod[kMaxModuli];
  uint32_t w_inv[kMaxModuli];
  double inv_m[kMaxModuli];
  U192 M_i[kMaxModuli];
  U192 P;
  U192 P_half;
};

CrtParams build_crt_params_host(const int s) {
  CrtParams p{};
  p.s = s;
  p.P = {{1ULL, 0ULL, 0ULL}};
  for (int i = 0; i < s; ++i) {
    const uint32_t mod = kModuli[i];
    p.m[i] = mod;
    p.magic[i] = static_cast<uint32_t>((1ULL << 32) / mod);
    p.pow24_mod[i] = static_cast<uint32_t>((1ULL << 24) % mod);
    p.inv_m[i] = 1.0 / static_cast<double>(mod);
    p.P = u192_mul_u32(p.P, mod);
  }
  p.P_half = u192_div_u32_host(p.P, 2u);
  for (int i = 0; i < s; ++i) {
    p.M_i[i] = u192_div_u32_host(p.P, p.m[i]);
    uint32_t rem = 0;
    u192_div_u32_host(p.M_i[i], p.m[i], &rem);
    p.w_inv[i] = mod_inv_u32_host(rem, p.m[i]);
  }
  return p;
}

// ============================================================================
// Pure-integer IEEE-754 double & float32 -> 53-bit int64 + 32-bit Barrett mod
// ============================================================================
__device__ __forceinline__ bool double_is_finite_bits(const uint64_t bits) {
  return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

__device__ __forceinline__ int double_exact_exp(const uint64_t abs_bits) {
  const uint64_t exp_raw = abs_bits >> 52;
  if (exp_raw != 0ULL) return static_cast<int>(exp_raw) - 1023;
  const uint64_t mant = abs_bits & 0x000FFFFFFFFFFFFFULL;
  return -1022 - 52 + (63 - __clzll(static_cast<long long>(mant)));
}

__device__ __forceinline__ int64_t double_to_scaled_i64(const double x, const int shift) {
  const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(x));
  const uint64_t abs_bits = bits & 0x7FFFFFFFFFFFFFFFULL;
  if (abs_bits == 0ULL) return 0;
  const uint64_t exp_raw = abs_bits >> 52;
  const uint64_t mant = (exp_raw == 0ULL)
      ? (abs_bits & 0x000FFFFFFFFFFFFFULL)
      : ((abs_bits & 0x000FFFFFFFFFFFFFULL) | 0x0010000000000000ULL);
  const int exp = (exp_raw == 0ULL) ? -1022 : (static_cast<int>(exp_raw) - 1023);
  const int sh = exp - 52 + shift;
  uint64_t u;
  if (sh >= 0) u = mant << sh;
  else if (sh > -53) u = mant >> (-sh);
  else u = 0ULL;
  return ((bits >> 63) != 0ULL) ? -static_cast<int64_t>(u) : static_cast<int64_t>(u);
}

__device__ __forceinline__ bool float_is_finite_bits(const uint32_t bits) {
  return (bits & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ int float_exact_exp(const uint32_t abs_bits) {
  const uint32_t exp_raw = abs_bits >> 23;
  if (exp_raw != 0u) return static_cast<int>(exp_raw) - 127;
  const uint32_t mant = abs_bits & 0x7FFFFFu;
  return -126 - 23 + (31 - __clz(static_cast<int>(mant)));
}

__device__ __forceinline__ int float_mul_exact_exp(const uint32_t ax, const uint32_t ah) {
  const uint32_t ex_raw = ax >> 23, eh_raw = ah >> 23;
  const uint32_t mx = (ex_raw == 0u) ? (ax & 0x7FFFFFu) : ((ax & 0x7FFFFFu) | 0x800000u);
  const uint32_t mh = (eh_raw == 0u) ? (ah & 0x7FFFFFu) : ((ah & 0x7FFFFFu) | 0x800000u);
  const int ex = (ex_raw == 0u) ? -126 : (static_cast<int>(ex_raw) - 127);
  const int eh = (eh_raw == 0u) ? -126 : (static_cast<int>(eh_raw) - 127);
  const uint64_t prod = static_cast<uint64_t>(mx) * static_cast<uint64_t>(mh);
  const int msb = 63 - __clzll(static_cast<long long>(prod));
  return ex + eh - 46 + msb;
}

__device__ __forceinline__ int64_t float_to_scaled_i64(const float x, const int shift) {
  const uint32_t bits = __float_as_uint(x);
  const uint32_t abs_bits = bits & 0x7FFFFFFFu;
  if (abs_bits == 0u) return 0;
  const uint32_t exp_raw = abs_bits >> 23;
  const uint32_t mant = (exp_raw == 0u) ? (abs_bits & 0x7FFFFFu) : ((abs_bits & 0x7FFFFFu) | 0x800000u);
  const int exp = (exp_raw == 0u) ? -126 : (static_cast<int>(exp_raw) - 127);
  const int sh = exp - 23 + shift;
  uint64_t u = (sh >= 0) ? (static_cast<uint64_t>(mant) << sh)
                         : ((sh > -24) ? (static_cast<uint64_t>(mant) >> (-sh)) : 0ULL);
  return ((bits >> 31) != 0u) ? -static_cast<int64_t>(u) : static_cast<int64_t>(u);
}

__device__ __forceinline__ int64_t float_mul_to_scaled_i64(const float x, const float h, const int shift) {
  const uint32_t bx = __float_as_uint(x), bh = __float_as_uint(h);
  const uint32_t ax = bx & 0x7FFFFFFFu, ah = bh & 0x7FFFFFFFu;
  if (ax == 0u || ah == 0u) return 0;
  const uint32_t ex_raw = ax >> 23, eh_raw = ah >> 23;
  const uint32_t mx = (ex_raw == 0u) ? (ax & 0x7FFFFFu) : ((ax & 0x7FFFFFu) | 0x800000u);
  const uint32_t mh = (eh_raw == 0u) ? (ah & 0x7FFFFFu) : ((ah & 0x7FFFFFu) | 0x800000u);
  const int ex = (ex_raw == 0u) ? -126 : (static_cast<int>(ex_raw) - 127);
  const int eh = (eh_raw == 0u) ? -126 : (static_cast<int>(eh_raw) - 127);
  const uint64_t prod = static_cast<uint64_t>(mx) * static_cast<uint64_t>(mh);
  const int sh = ex + eh - 46 + shift;
  uint64_t u = (sh >= 0) ? (prod << sh) : ((sh > -48) ? (prod >> (-sh)) : 0ULL);
  return (((bx ^ bh) >> 31) != 0u) ? -static_cast<int64_t>(u) : static_cast<int64_t>(u);
}

__device__ __forceinline__ int8_t reduce_i64_mod_balanced(
    const int64_t x, const uint32_t m, const uint32_t magic, const uint32_t pow24_mod) {
  const uint64_t u = (x < 0) ? static_cast<uint64_t>(-x) : static_cast<uint64_t>(x);
  const uint32_t hi = static_cast<uint32_t>(u >> 24);
  const uint32_t lo = static_cast<uint32_t>(u & 0xFFFFFFu);
  const uint32_t q1 = __umulhi(hi, magic);
  uint32_t r1 = hi - q1 * m;
  if (r1 >= m) r1 -= m;
  const uint32_t v = r1 * pow24_mod + lo;
  const uint32_t q2 = __umulhi(v, magic);
  uint32_t r = v - q2 * m;
  if (r >= m) r -= m;
  int32_t s = (x < 0 && r != 0u) ? static_cast<int32_t>(m - r) : static_cast<int32_t>(r);
  if (s > static_cast<int32_t>(m >> 1)) s -= static_cast<int32_t>(m);
  return static_cast<int8_t>(s);
}

__device__ __forceinline__ uint32_t reduce_i32_mod_pos(const int32_t x, const uint32_t m, const uint32_t magic) {
  const uint32_t u = (x < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(x)) : static_cast<uint32_t>(x);
  const uint32_t q = __umulhi(u, magic);
  uint32_t r = u - q * m;
  if (r >= m) r -= m;
  if (r >= m) r -= m;
  return (x < 0 && r != 0u) ? (m - r) : r;
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t* d0, int32_t* d1, int32_t* d2, int32_t* d3,
    const uint32_t a0, const uint32_t a1, const uint32_t a2, const uint32_t a3,
    const uint32_t b0, const uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(*d0), "+r"(*d1), "+r"(*d2), "+r"(*d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  __trap();
#endif
}

// ============================================================================
// Generic PTX INT8 Tensor Core GEMM Kernel (supports both full & symmetric UT)
// A_res: [s, M_pad, K_slab_pad], B_res: [s, N_pad, K_slab_pad] (or A_res if SYMMETRIC)
// ============================================================================
template <bool SYMMETRIC>
__global__ void __launch_bounds__(256) ptx_int8_gemm_kernel(
    const int M, const int N, const int M_pad, const int N_pad,
    const int K_slab_pad, const int k_chunk_len,
    const CrtParams* __restrict__ crt,
    const int2* __restrict__ tiles,
    const int8_t* __restrict__ A_res,
    const int8_t* __restrict__ B_res,
    uint32_t* __restrict__ chunk_res) {
  const int tile_idx = static_cast<int>(blockIdx.x);
  const int k_mod = static_cast<int>(blockIdx.y);
  const int k_chunk = static_cast<int>(blockIdx.z);

  const int2 tile_ij = tiles[tile_idx];
  const int row_m0 = tile_ij.x * kTileM;
  const int col_n0 = tile_ij.y * kTileN;
  const bool diag_tile = SYMMETRIC && (tile_ij.x == tile_ij.y);

  const int k_begin = k_chunk * k_chunk_len;
  const int k_end = min(K_slab_pad, k_begin + k_chunk_len);
  if (k_begin >= k_end) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp_id >> 2;
  const int warp_n = warp_id & 3;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const int ld_row = tid >> 2;
  const int ld_k_off = (tid & 3) * 16;

  __shared__ __align__(16) int8_t smem_a[kTileM][kSmemStride];
  __shared__ __align__(16) int8_t smem_b[kTileN][kSmemStride];

  const int8_t* A_plane = A_res + static_cast<size_t>(k_mod) * M_pad * K_slab_pad;
  const int8_t* B_plane = (SYMMETRIC ? A_res : B_res) + static_cast<size_t>(k_mod) * N_pad * K_slab_pad;

  const int fa = row_m0 + ld_row;
  const int fb = col_n0 + ld_row;
  const int8_t* a_ptr = (fa < M_pad) ? (A_plane + static_cast<size_t>(fa) * K_slab_pad) : nullptr;
  const int8_t* b_ptr = (fb < N_pad) ? (B_plane + static_cast<size_t>(fb) * K_slab_pad) : nullptr;

  int32_t acc[2][2][4] = {};

  for (int k0 = k_begin; k0 < k_end; k0 += kTileK) {
    const uint4 va = (a_ptr != nullptr) ? *reinterpret_cast<const uint4*>(a_ptr + k0 + ld_k_off)
                                        : make_uint4(0u, 0u, 0u, 0u);
    uint32_t* sa = reinterpret_cast<uint32_t*>(&smem_a[ld_row][ld_k_off]);
    sa[0] = va.x; sa[1] = va.y; sa[2] = va.z; sa[3] = va.w;
    if (!diag_tile) {
      const uint4 vb = (b_ptr != nullptr) ? *reinterpret_cast<const uint4*>(b_ptr + k0 + ld_k_off)
                                          : make_uint4(0u, 0u, 0u, 0u);
      uint32_t* sb = reinterpret_cast<uint32_t*>(&smem_b[ld_row][ld_k_off]);
      sb[0] = vb.x; sb[1] = vb.y; sb[2] = vb.z; sb[3] = vb.w;
    }
    __syncthreads();

    const int8_t (*b_src)[kSmemStride] = diag_tile ? smem_a : smem_b;
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k_base = ks * 32;
      uint32_t af[2][4], bf[2][2];
      #pragma unroll
      for (int im = 0; im < 2; ++im) {
        const int r0 = warp_m * 32 + im * 16 + group_id;
        af[im][0] = *reinterpret_cast<const uint32_t*>(&smem_a[r0][k_base + tid_in_grp * 4]);
        af[im][1] = *reinterpret_cast<const uint32_t*>(&smem_a[r0 + 8][k_base + tid_in_grp * 4]);
        af[im][2] = *reinterpret_cast<const uint32_t*>(&smem_a[r0][k_base + tid_in_grp * 4 + 16]);
        af[im][3] = *reinterpret_cast<const uint32_t*>(&smem_a[r0 + 8][k_base + tid_in_grp * 4 + 16]);
      }
      #pragma unroll
      for (int in = 0; in < 2; ++in) {
        const int cb = warp_n * 16 + in * 8 + group_id;
        bf[in][0] = *reinterpret_cast<const uint32_t*>(&b_src[cb][k_base + tid_in_grp * 4]);
        bf[in][1] = *reinterpret_cast<const uint32_t*>(&b_src[cb][k_base + tid_in_grp * 4 + 16]);
      }
      #pragma unroll
      for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 2; ++in)
          mma_m16n8k32_s8(&acc[im][in][0], &acc[im][in][1], &acc[im][in][2], &acc[im][in][3],
                          af[im][0], af[im][1], af[im][2], af[im][3], bf[in][0], bf[in][1]);
    }
    __syncthreads();
  }

  const uint32_t mod = crt->m[k_mod];
  const uint32_t mag = crt->magic[k_mod];
  const int s = crt->s;
  const size_t plane = static_cast<size_t>(M_pad) * N_pad;
  uint32_t* out = chunk_res + (static_cast<size_t>(k_chunk) * s + k_mod) * plane;
  #pragma unroll
  for (int im = 0; im < 2; ++im) {
    const int r0 = row_m0 + warp_m * 32 + im * 16 + group_id;
    const int r1 = r0 + 8;
    #pragma unroll
    for (int in = 0; in < 2; ++in) {
      const int c0 = col_n0 + warp_n * 16 + in * 8 + tid_in_grp * 2;
      const int c1 = c0 + 1;
      if (r0 < M && c0 < N && (!SYMMETRIC || c0 >= r0))
        out[static_cast<size_t>(r0) * N_pad + c0] = reduce_i32_mod_pos(acc[im][in][0], mod, mag);
      if (r0 < M && c1 < N && (!SYMMETRIC || c1 >= r0))
        out[static_cast<size_t>(r0) * N_pad + c1] = reduce_i32_mod_pos(acc[im][in][1], mod, mag);
      if (r1 < M && c0 < N && (!SYMMETRIC || c0 >= r1))
        out[static_cast<size_t>(r1) * N_pad + c0] = reduce_i32_mod_pos(acc[im][in][2], mod, mag);
      if (r1 < M && c1 < N && (!SYMMETRIC || c1 >= r1))
        out[static_cast<size_t>(r1) * N_pad + c1] = reduce_i32_mod_pos(acc[im][in][3], mod, mag);
    }
  }
}

template <bool SYMMETRIC>
__global__ void accumulate_chunks_kernel(
    const int M, const int N, const int M_pad, const int N_pad,
    const int num_k_chunks, const bool first_slab,
    const CrtParams* __restrict__ crt,
    const uint32_t* __restrict__ chunk_res,
    uint32_t* __restrict__ running_res) {
  const int i = static_cast<int>(blockIdx.y) * blockDim.y + static_cast<int>(threadIdx.y);
  const int j = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  const int k = static_cast<int>(blockIdx.z);
  if (i >= M || j >= N || (SYMMETRIC && j < i)) return;
  const int s = crt->s;
  const uint32_t mod = crt->m[k];
  const uint32_t mag = crt->magic[k];
  const size_t plane = static_cast<size_t>(M_pad) * N_pad;
  const size_t pos = static_cast<size_t>(i) * N_pad + j;
  uint32_t acc = first_slab ? 0u : running_res[static_cast<size_t>(k) * plane + pos];
  for (int c = 0; c < num_k_chunks; ++c) {
    acc += chunk_res[(static_cast<size_t>(c) * s + k) * plane + pos];
  }
  const uint32_t q = __umulhi(acc, mag);
  uint32_t r = acc - q * mod;
  if (r >= mod) r -= mod;
  if (r >= mod) r -= mod;
  running_res[static_cast<size_t>(k) * plane + pos] = r;
}

template <bool SYMMETRIC>
__global__ void crt_reconstruct_dense_kernel(
    const int M, const int N, const int M_pad, const int N_pad,
    const double alpha, const double beta, const int ldc,
    const CrtParams* __restrict__ crt,
    const uint32_t* __restrict__ running_res,
    const int* __restrict__ shift_a,
    const int* __restrict__ shift_b,
    double* __restrict__ C) {
  const int i = static_cast<int>(blockIdx.y) * blockDim.y + static_cast<int>(threadIdx.y);
  const int j = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (i >= M || j >= N || (SYMMETRIC && j < i)) return;
  const int s = crt->s;
  const size_t plane = static_cast<size_t>(M_pad) * N_pad;
  const size_t pos = static_cast<size_t>(i) * N_pad + j;

  U192 sum = u192_zero();
  double q_est = 0.0;
  for (int k = 0; k < s; ++k) {
    const uint32_t mod = crt->m[k];
    const uint32_t r = running_res[static_cast<size_t>(k) * plane + pos];
    const uint32_t c = (r * crt->w_inv[k]) % mod;
    q_est += static_cast<double>(c) * crt->inv_m[k];
    sum = u192_add(sum, u192_mul_u32(crt->M_i[k], c));
  }
  const uint32_t q_int = static_cast<uint32_t>(floor(q_est));
  U192 qP = u192_mul_u32(crt->P, q_int);
  while (!u192_ge(sum, qP)) qP = u192_sub(qP, crt->P);
  U192 rem = u192_sub(sum, qP);
  while (u192_ge(rem, crt->P)) rem = u192_sub(rem, crt->P);
  double val = u192_ge(rem, crt->P_half)
      ? -u192_to_double_exact(u192_sub(crt->P, rem))
      :  u192_to_double_exact(rem);
  val = ldexp(val, -(shift_a[i] + shift_b[j])) * alpha;
  double& out_ij = C[static_cast<size_t>(i) * ldc + j];
  out_ij = (beta == 0.0) ? val : (val + beta * out_ij);
  if (SYMMETRIC && i != j) {
    double& out_ji = C[static_cast<size_t>(j) * ldc + i];
    out_ji = (beta == 0.0) ? val : (val + beta * out_ji);
  }
}

// ============================================================================
// Scale & Reduce kernels for FP64 DGEMM / DSYRK
// ============================================================================
__global__ void fill_int_kernel(int* ptr, int n, int val) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (i < n) ptr[i] = val;
}

__global__ void scale_rows_f64_kernel(
    const int rows, const int K, const int ld,
    const double* __restrict__ X, int* __restrict__ max_exp, int* __restrict__ nonfinite_flag) {
  const int r = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int k_begin = static_cast<int>((static_cast<int64_t>(blockIdx.x) * K) / gridDim.x);
  const int k_end = static_cast<int>((static_cast<int64_t>(blockIdx.x + 1) * K) / gridDim.x);
  int local_exp = kExpUnset;
  int local_nf = 0;
  const double* row_ptr = X + static_cast<size_t>(r) * ld;
  for (int k = k_begin + tid; k < k_end; k += blockDim.x) {
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(row_ptr[k]));
    if (!double_is_finite_bits(bits)) { local_nf = 1; continue; }
    const uint64_t ab = bits & 0x7FFFFFFFFFFFFFFFULL;
    if (ab != 0ULL) {
      const int e = double_exact_exp(ab);
      if (e > local_exp) local_exp = e;
    }
  }
  __shared__ int s_e[256];
  s_e[tid] = local_exp;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st && s_e[tid + st] > s_e[tid]) s_e[tid] = s_e[tid + st];
    __syncthreads();
  }
  if (tid == 0 && s_e[0] != kExpUnset) atomicMax(&max_exp[r], s_e[0]);
  if (__syncthreads_or(local_nf) != 0 && tid == 0) atomicExch(nonfinite_flag, 1);
}

__global__ void scale_cols_f64_kernel(
    const int K, const int cols, const int ld,
    const double* __restrict__ B, int* __restrict__ max_exp, int* __restrict__ nonfinite_flag) {
  const int c = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  const int k_begin = static_cast<int>((static_cast<int64_t>(blockIdx.y) * K) / gridDim.y);
  const int k_end = static_cast<int>((static_cast<int64_t>(blockIdx.y + 1) * K) / gridDim.y);
  if (c >= cols) return;
  int local_exp = kExpUnset;
  int local_nf = 0;
  for (int k = k_begin; k < k_end; ++k) {
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(B[static_cast<size_t>(k) * ld + c]));
    if (!double_is_finite_bits(bits)) { local_nf = 1; continue; }
    const uint64_t ab = bits & 0x7FFFFFFFFFFFFFFFULL;
    if (ab != 0ULL) {
      const int e = double_exact_exp(ab);
      if (e > local_exp) local_exp = e;
    }
  }
  if (local_exp != kExpUnset) atomicMax(&max_exp[c], local_exp);
  if (local_nf != 0) atomicExch(nonfinite_flag, 1);
}

__global__ void finalize_shifts_kernel(const int n, const int* __restrict__ max_exp, int* __restrict__ shifts) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  if (i >= n) return;
  const int e = max_exp[i];
  shifts[i] = (e == kExpUnset) ? 0 : (52 - e);
}

__global__ void reduce_rows_f64_kernel(
    const int rows, const int rows_pad, const int K, const int slab_pad, const int k_off, const int ld,
    const CrtParams* __restrict__ crt, const double* __restrict__ X, const int* __restrict__ shifts,
    int8_t* __restrict__ out_res) {
  const int k = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (k >= slab_pad) return;
  const int s = crt->s;
  const size_t plane = static_cast<size_t>(rows_pad) * slab_pad;
  const size_t pos = static_cast<size_t>(r) * slab_pad + k;
  if (r >= rows || k_off + k >= K) {
    for (int m = 0; m < s; ++m) out_res[static_cast<size_t>(m) * plane + pos] = 0;
    return;
  }
  const int64_t xi = double_to_scaled_i64(X[static_cast<size_t>(r) * ld + (k_off + k)], shifts[r]);
  for (int m = 0; m < s; ++m) {
    out_res[static_cast<size_t>(m) * plane + pos] =
        reduce_i64_mod_balanced(xi, crt->m[m], crt->magic[m], crt->pow24_mod[m]);
  }
}

__global__ void reduce_cols_f64_kernel(
    const int K, const int cols, const int cols_pad, const int slab_pad, const int k_off, const int ld,
    const CrtParams* __restrict__ crt, const double* __restrict__ B, const int* __restrict__ shifts,
    int8_t* __restrict__ out_res) {
  // Coalesced reads of B[k_off + k, c] transposed into out_res[m, c, k] via 32x32 shared tile
  __shared__ double tile[32][33];
  const int c0 = static_cast<int>(blockIdx.x) * 32;
  const int k0 = static_cast<int>(blockIdx.y) * 32;
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int gc = c0 + tx;
  const int gk = k0 + ty;
  tile[ty][tx] = (gc < cols && k_off + gk < K) ? B[static_cast<size_t>(k_off + gk) * ld + gc] : 0.0;
  __syncthreads();
  const int oc = c0 + ty;
  const int ok = k0 + tx;
  if (oc >= cols_pad || ok >= slab_pad) return;
  const int s = crt->s;
  const size_t plane = static_cast<size_t>(cols_pad) * slab_pad;
  const size_t pos = static_cast<size_t>(oc) * slab_pad + ok;
  if (oc >= cols || k_off + ok >= K) {
    for (int m = 0; m < s; ++m) out_res[static_cast<size_t>(m) * plane + pos] = 0;
    return;
  }
  const int64_t xi = double_to_scaled_i64(tile[tx][ty], shifts[oc]);
  for (int m = 0; m < s; ++m) {
    out_res[static_cast<size_t>(m) * plane + pos] =
        reduce_i64_mod_balanced(xi, crt->m[m], crt->magic[m], crt->pow24_mod[m]);
  }
}

// ============================================================================
// Scale & Reduce kernels for float32 Weighted Gram: G = X^T diag(h) X
// ============================================================================
template <bool HAS_H>
__global__ void scale_gram_f32_kernel(
    const int M, const int K, const int64_t x_stride, const bool append_ones,
    const float* __restrict__ X, const float* __restrict__ h,
    const int* __restrict__ feat_cols, const int* __restrict__ row_indices,
    const uint8_t* __restrict__ row_valid,
    int* __restrict__ max_exp_a, int* __restrict__ max_exp_b, int* __restrict__ nonfinite_flag) {
  const int f = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int r_begin = static_cast<int>((static_cast<int64_t>(blockIdx.x) * K) / gridDim.x);
  const int r_end = static_cast<int>((static_cast<int64_t>(blockIdx.x + 1) * K) / gridDim.x);
  const bool is_ones = append_ones && (f == M - 1);
  const int col = is_ones ? -1 : (feat_cols != nullptr ? feat_cols[f] : f);
  int ea = kExpUnset, eb = kExpUnset, nf = 0;
  for (int r = r_begin + tid; r < r_end; r += blockDim.x) {
    if (row_valid != nullptr && row_valid[r] == 0u) continue;
    const int idx = (row_indices != nullptr) ? row_indices[r] : r;
    const float x = is_ones ? 1.0f : X[static_cast<int64_t>(col) * x_stride + idx];
    const uint32_t bx = __float_as_uint(x);
    if (!float_is_finite_bits(bx)) { nf = 1; continue; }
    const uint32_t ax = bx & 0x7FFFFFFFu;
    if (ax != 0u) {
      const int e = float_exact_exp(ax);
      if (e > ea) ea = e;
    }
    if (HAS_H) {
      const float hv = h[idx];
      const uint32_t bh = __float_as_uint(hv);
      if (!float_is_finite_bits(bh)) { nf = 1; continue; }
      const uint32_t ah = bh & 0x7FFFFFFFu;
      if (ax != 0u && ah != 0u) {
        const int e = float_mul_exact_exp(ax, ah);
        if (e > eb) eb = e;
      }
    }
  }
  __shared__ int s_ea[256], s_eb[256];
  s_ea[tid] = ea;
  if (HAS_H) s_eb[tid] = eb;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) {
      if (s_ea[tid + st] > s_ea[tid]) s_ea[tid] = s_ea[tid + st];
      if (HAS_H && s_eb[tid + st] > s_eb[tid]) s_eb[tid] = s_eb[tid + st];
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (s_ea[0] != kExpUnset) atomicMax(&max_exp_a[f], s_ea[0]);
    if (HAS_H && s_eb[0] != kExpUnset) atomicMax(&max_exp_b[f], s_eb[0]);
  }
  if (__syncthreads_or(nf) != 0 && tid == 0) atomicExch(nonfinite_flag, 1);
}

template <bool HAS_H>
__global__ void reduce_gram_f32_kernel(
    const int M, const int M_pad, const int K, const int slab_pad, const int k_off,
    const int64_t x_stride, const bool append_ones,
    const CrtParams* __restrict__ crt, const float* __restrict__ X, const float* __restrict__ h,
    const int* __restrict__ feat_cols, const int* __restrict__ row_indices,
    const uint8_t* __restrict__ row_valid,
    const int* __restrict__ shift_a, const int* __restrict__ shift_b,
    int8_t* __restrict__ A_res, int8_t* __restrict__ B_res) {
  const int r = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
  const int f = static_cast<int>(blockIdx.y);
  if (r >= slab_pad) return;
  const int s = crt->s;
  const size_t plane = static_cast<size_t>(M_pad) * slab_pad;
  const size_t pos = static_cast<size_t>(f) * slab_pad + r;
  const int gr = k_off + r;
  if (f >= M || gr >= K || (row_valid != nullptr && row_valid[gr] == 0u)) {
    for (int m = 0; m < s; ++m) {
      A_res[static_cast<size_t>(m) * plane + pos] = 0;
      if (HAS_H) B_res[static_cast<size_t>(m) * plane + pos] = 0;
    }
    return;
  }
  const int idx = (row_indices != nullptr) ? row_indices[gr] : gr;
  const bool is_ones = append_ones && (f == M - 1);
  const int col = is_ones ? -1 : (feat_cols != nullptr ? feat_cols[f] : f);
  const float x = is_ones ? 1.0f : X[static_cast<int64_t>(col) * x_stride + idx];
  const int64_t xa = float_to_scaled_i64(x, shift_a[f]);
  const int64_t xb = HAS_H ? float_mul_to_scaled_i64(x, h[idx], shift_b[f]) : 0;
  for (int m = 0; m < s; ++m) {
    const uint32_t mod = crt->m[m], mag = crt->magic[m], p24 = crt->pow24_mod[m];
    A_res[static_cast<size_t>(m) * plane + pos] = reduce_i64_mod_balanced(xa, mod, mag, p24);
    if (HAS_H) B_res[static_cast<size_t>(m) * plane + pos] = reduce_i64_mod_balanced(xb, mod, mag, p24);
  }
}

struct DevBuf {
  void* ptr = nullptr;
  size_t bytes = 0;
  cudaError_t ensure(const size_t need) {
    const size_t want = std::max<size_t>(need, 16);
    if (bytes >= want) return cudaSuccess;
    if (ptr != nullptr) cudaFree(ptr);
    ptr = nullptr;
    bytes = 0;
    cudaError_t e = cudaMalloc(&ptr, want);
    if (e == cudaSuccess) bytes = want;
    return e;
  }
  void release() {
    if (ptr != nullptr) cudaFree(ptr);
    ptr = nullptr;
    bytes = 0;
  }
};

int cached_sm_count(const int device_id) {
  constexpr int kMaxDev = 64;
  static std::atomic<int> counts[kMaxDev];
  if (device_id >= 0 && device_id < kMaxDev) {
    int c = counts[device_id].load(std::memory_order_relaxed);
    if (c > 0) return c;
  }
  int c = 64;
  cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, device_id);
  if (c <= 0) c = 64;
  if (device_id >= 0 && device_id < kMaxDev) counts[device_id].store(c, std::memory_order_relaxed);
  return c;
}

}  // namespace

struct Workspace::Impl {
  int crt_dev = -1;
  DevBuf crt_tables, max_exp_a, max_exp_b, shift_a, shift_b, flag;
  DevBuf a_res, b_res, tiles, chunk_res, running_res;

  ~Impl() { clear(); }
  void clear() {
    crt_dev = -1;
    crt_tables.release(); max_exp_a.release(); max_exp_b.release();
    shift_a.release(); shift_b.release(); flag.release();
    a_res.release(); b_res.release(); tiles.release();
    chunk_res.release(); running_res.release();
  }
  size_t allocated_bytes() const {
    return crt_tables.bytes + max_exp_a.bytes + max_exp_b.bytes + shift_a.bytes + shift_b.bytes +
           flag.bytes + a_res.bytes + b_res.bytes + tiles.bytes + chunk_res.bytes + running_res.bytes;
  }
  cudaError_t ensure_crt(const int dev, cudaStream_t stream) {
    if (crt_dev == dev && crt_tables.ptr != nullptr) return cudaSuccess;
    std::vector<CrtParams> host(kNumCrtConfigs);
    for (int i = 0; i < kNumCrtConfigs; ++i) host[i] = build_crt_params_host(kMinModuli + i);
    const size_t bytes = kNumCrtConfigs * sizeof(CrtParams);
    cudaError_t e = crt_tables.ensure(bytes);
    if (e != cudaSuccess) return e;
    e = cudaMemcpyAsync(crt_tables.ptr, host.data(), bytes, cudaMemcpyHostToDevice, stream);
    if (e == cudaSuccess) crt_dev = dev;
    return e;
  }
};

Workspace::~Workspace() { delete impl_; }
Workspace::Workspace(Workspace&& o) noexcept : impl_(o.impl_) { o.impl_ = nullptr; }
Workspace& Workspace::operator=(Workspace&& o) noexcept {
  if (this != &o) { delete impl_; impl_ = o.impl_; o.impl_ = nullptr; }
  return *this;
}
void Workspace::clear() { if (impl_ != nullptr) impl_->clear(); }
size_t Workspace::allocated_bytes() const { return impl_ != nullptr ? impl_->allocated_bytes() : 0; }
Workspace::Impl* Workspace::impl() {
  if (impl_ == nullptr) impl_ = new Impl();
  return impl_;
}

const char* status_string(const Status s) {
  switch (s) {
    case Status::kOk: return "kOk";
    case Status::kUnsupportedDevice: return "kUnsupportedDevice";
    case Status::kInvalidArgument: return "kInvalidArgument";
    case Status::kNonFiniteInput: return "kNonFiniteInput";
    case Status::kCudaError: return "kCudaError";
  }
  return "kUnknown";
}

bool is_supported(const int device_id) {
  constexpr int kMaxDev = 64;
  static std::atomic<int> cache[kMaxDev];
  if (device_id >= 0 && device_id < kMaxDev) {
    const int v = cache[device_id].load(std::memory_order_relaxed);
    if (v != 0) return v == 2;
  }
  int major = 0;
  bool ok =
      (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_id) == cudaSuccess) &&
      (major >= 8);
  if (ok) {
    cudaFuncAttributes attr{};
    ok = (cudaFuncGetAttributes(&attr, ptx_int8_gemm_kernel<false>) == cudaSuccess) &&
         (attr.ptxVersion >= 80);
  }
  if (device_id >= 0 && device_id < kMaxDev) cache[device_id].store(ok ? 2 : 1, std::memory_order_relaxed);
  return ok;
}

namespace {

int select_crt_idx(const int K) {
  if (K > 28927306) return 2;  // s = 18
  if (K > 151647) return 1;    // s = 17
  return 0;                    // s = 16
}

struct ScopedEvents {
  bool active;
  cudaStream_t stream;
  cudaEvent_t e[5];
  ScopedEvents(bool en, cudaStream_t st) : active(en), stream(st) {
    if (active) for (int i = 0; i < 5; ++i) cudaEventCreate(&e[i]);
  }
  ~ScopedEvents() {
    if (active) for (int i = 0; i < 5; ++i) cudaEventDestroy(e[i]);
  }
  void mark(int i) { if (active) cudaEventRecord(e[i], stream); }
  void write(Timings* t) {
    if (!active || t == nullptr) return;
    cudaEventSynchronize(e[4]);
    cudaEventElapsedTime(&t->scale_ms, e[0], e[1]);
    cudaEventElapsedTime(&t->reduce_ms, e[1], e[2]);
    cudaEventElapsedTime(&t->gemm_ms, e[2], e[3]);
    cudaEventElapsedTime(&t->crt_ms, e[3], e[4]);
    cudaEventElapsedTime(&t->total_ms, e[0], e[4]);
  }
};

Status run_gemm_and_crt(
    const int dev, const bool symmetric, const int M, const int N, const int K,
    const double alpha, const double beta, double* d_C, const int ldc,
    const int crt_idx, const int slab_size,
    const std::function<void(int sl, int k_off, int slab_pad)>& reduce_slab_fn,
    Workspace::Impl* w, cudaStream_t stream, Timings* timings, ScopedEvents* ev) {
  const int s = kMinModuli + crt_idx;
  const int M_pad = ((M + 15) / 16) * 16;
  const int N_pad = ((N + 15) / 16) * 16;
  const CrtParams* d_crt = static_cast<const CrtParams*>(w->crt_tables.ptr) + crt_idx;

  const int nt_m = (M + kTileM - 1) / kTileM;
  const int nt_n = (N + kTileN - 1) / kTileN;
  std::vector<int2> h_tiles;
  for (int ti = 0; ti < nt_m; ++ti) {
    for (int tj = (symmetric ? ti : 0); tj < nt_n; ++tj) {
      h_tiles.push_back(make_int2(ti, tj));
    }
  }
  const int num_tiles = static_cast<int>(h_tiles.size());
  const int K_slab = std::min(K, slab_size);
  const int K_slab_pad = ((K_slab + 63) / 64) * 64;
  const int num_slabs = (K + K_slab - 1) / K_slab;

  const int target_ctas = 2 * cached_sm_count(dev);
  const int desired_k_chunks = std::max(1, (target_ctas + num_tiles * s - 1) / (num_tiles * s));
  int max_k_chunk_len = (K_slab_pad + desired_k_chunks - 1) / desired_k_chunks;
  max_k_chunk_len = std::max(((max_k_chunk_len + 63) / 64) * 64, 256);
  const int max_num_k_chunks = std::max((K_slab_pad + max_k_chunk_len - 1) / max_k_chunk_len, desired_k_chunks);

  if (w->a_res.ensure(static_cast<size_t>(s) * M_pad * K_slab_pad) != cudaSuccess) return Status::kCudaError;
  if (!symmetric && w->b_res.ensure(static_cast<size_t>(s) * N_pad * K_slab_pad) != cudaSuccess)
    return Status::kCudaError;
  if (w->tiles.ensure(static_cast<size_t>(num_tiles) * sizeof(int2)) != cudaSuccess) return Status::kCudaError;
  if (cudaMemcpyAsync(w->tiles.ptr, h_tiles.data(), h_tiles.size() * sizeof(int2),
                      cudaMemcpyHostToDevice, stream) != cudaSuccess)
    return Status::kCudaError;
  const size_t out_plane = static_cast<size_t>(M_pad) * N_pad;
  if (w->chunk_res.ensure(static_cast<size_t>(max_num_k_chunks) * s * out_plane * sizeof(uint32_t)) != cudaSuccess)
    return Status::kCudaError;
  if (w->running_res.ensure(static_cast<size_t>(s) * out_plane * sizeof(uint32_t)) != cudaSuccess)
    return Status::kCudaError;

  float reduce_acc_ms = 0.0f, gemm_acc_ms = 0.0f;
  cudaEvent_t se0 = nullptr, se1 = nullptr, se2 = nullptr;
  if (timings != nullptr) {
    cudaEventCreate(&se0); cudaEventCreate(&se1); cudaEventCreate(&se2);
  }

  for (int sl = 0; sl < num_slabs; ++sl) {
    const int k_off = sl * K_slab;
    const int slab_rows = std::min(K_slab, K - k_off);
    const int slab_pad = ((slab_rows + 63) / 64) * 64;
    int k_chunk_len = (slab_pad + desired_k_chunks - 1) / desired_k_chunks;
    k_chunk_len = std::max(((k_chunk_len + 63) / 64) * 64, 256);
    const int num_k_chunks = (slab_pad + k_chunk_len - 1) / k_chunk_len;

    if (timings != nullptr) cudaEventRecord(se0, stream);
    reduce_slab_fn(sl, k_off, slab_pad);
    if (timings != nullptr) cudaEventRecord(se1, stream);

    const dim3 pgrid(static_cast<unsigned int>(num_tiles),
                     static_cast<unsigned int>(s),
                     static_cast<unsigned int>(num_k_chunks));
    if (symmetric) {
      ptx_int8_gemm_kernel<true><<<pgrid, 256, 0, stream>>>(
          M, N, M_pad, N_pad, slab_pad, k_chunk_len, d_crt,
          static_cast<const int2*>(w->tiles.ptr),
          static_cast<const int8_t*>(w->a_res.ptr),
          static_cast<const int8_t*>(w->a_res.ptr),
          static_cast<uint32_t*>(w->chunk_res.ptr));
    } else {
      ptx_int8_gemm_kernel<false><<<pgrid, 256, 0, stream>>>(
          M, N, M_pad, N_pad, slab_pad, k_chunk_len, d_crt,
          static_cast<const int2*>(w->tiles.ptr),
          static_cast<const int8_t*>(w->a_res.ptr),
          static_cast<const int8_t*>(w->b_res.ptr),
          static_cast<uint32_t*>(w->chunk_res.ptr));
    }
    const dim3 ablk(16, 16);
    const dim3 agrd(static_cast<unsigned int>((N + 15) / 16),
                    static_cast<unsigned int>((M + 15) / 16),
                    static_cast<unsigned int>(s));
    if (symmetric) {
      accumulate_chunks_kernel<true><<<agrd, ablk, 0, stream>>>(
          M, N, M_pad, N_pad, num_k_chunks, sl == 0, d_crt,
          static_cast<const uint32_t*>(w->chunk_res.ptr),
          static_cast<uint32_t*>(w->running_res.ptr));
    } else {
      accumulate_chunks_kernel<false><<<agrd, ablk, 0, stream>>>(
          M, N, M_pad, N_pad, num_k_chunks, sl == 0, d_crt,
          static_cast<const uint32_t*>(w->chunk_res.ptr),
          static_cast<uint32_t*>(w->running_res.ptr));
    }
    if (timings != nullptr) {
      cudaEventRecord(se2, stream);
      cudaEventSynchronize(se2);
      float rm = 0, gm = 0;
      cudaEventElapsedTime(&rm, se0, se1);
      cudaEventElapsedTime(&gm, se1, se2);
      reduce_acc_ms += rm;
      gemm_acc_ms += gm;
    }
  }
  ev->mark(3);

  const dim3 cblk(16, 16);
  const dim3 cgrd(static_cast<unsigned int>((N + 15) / 16), static_cast<unsigned int>((M + 15) / 16));
  const int* sb = symmetric ? static_cast<const int*>(w->shift_a.ptr)
                            : static_cast<const int*>(w->shift_b.ptr);
  if (symmetric) {
    crt_reconstruct_dense_kernel<true><<<cgrd, cblk, 0, stream>>>(
        M, N, M_pad, N_pad, alpha, beta, ldc, d_crt,
        static_cast<const uint32_t*>(w->running_res.ptr),
        static_cast<const int*>(w->shift_a.ptr), sb, d_C);
  } else {
    crt_reconstruct_dense_kernel<false><<<cgrd, cblk, 0, stream>>>(
        M, N, M_pad, N_pad, alpha, beta, ldc, d_crt,
        static_cast<const uint32_t*>(w->running_res.ptr),
        static_cast<const int*>(w->shift_a.ptr), sb, d_C);
  }
  ev->mark(4);
  if (timings != nullptr) {
    cudaEventDestroy(se0); cudaEventDestroy(se1); cudaEventDestroy(se2);
    ev->write(timings);
    timings->reduce_ms = reduce_acc_ms;
    timings->gemm_ms = gemm_acc_ms;
    timings->total_ms = timings->scale_ms + timings->reduce_ms + timings->gemm_ms + timings->crt_ms;
  }
  return (cudaGetLastError() == cudaSuccess) ? Status::kOk : Status::kCudaError;
}

}  // namespace

Status dgemm(
    const int M, const int N, const int K,
    const double alpha,
    const double* d_A, const int lda,
    const double* d_B, const int ldb,
    const double beta,
    double* d_C, const int ldc,
    Workspace* ws,
    const bool trans_b,
    cudaStream_t stream,
    Timings* timings) {
  if (M <= 0 || N <= 0 || K <= 0 || d_A == nullptr || d_B == nullptr || d_C == nullptr || ws == nullptr) {
    return Status::kInvalidArgument;
  }
  int dev = 0;
  cudaGetDevice(&dev);
  if (!is_supported(dev)) return Status::kUnsupportedDevice;

  Workspace::Impl* w = ws->impl();
  if (w->ensure_crt(dev, stream) != cudaSuccess) return Status::kCudaError;
  if (w->max_exp_a.ensure(M * sizeof(int)) != cudaSuccess ||
      w->max_exp_b.ensure(N * sizeof(int)) != cudaSuccess ||
      w->shift_a.ensure(M * sizeof(int)) != cudaSuccess ||
      w->shift_b.ensure(N * sizeof(int)) != cudaSuccess ||
      w->flag.ensure(sizeof(int)) != cudaSuccess) {
    return Status::kCudaError;
  }

  ScopedEvents ev(timings != nullptr, stream);
  ev.mark(0);

  cudaMemsetAsync(w->flag.ptr, 0, sizeof(int), stream);
  fill_int_kernel<<<(M + 255) / 256, 256, 0, stream>>>(static_cast<int*>(w->max_exp_a.ptr), M, kExpUnset);
  fill_int_kernel<<<(N + 255) / 256, 256, 0, stream>>>(static_cast<int*>(w->max_exp_b.ptr), N, kExpUnset);

  const int k_blks = std::min(64, std::max(1, (K + 4095) / 4096));
  scale_rows_f64_kernel<<<dim3(k_blks, M), 256, 0, stream>>>(
      M, K, lda, d_A, static_cast<int*>(w->max_exp_a.ptr), static_cast<int*>(w->flag.ptr));
  if (trans_b) {
    scale_rows_f64_kernel<<<dim3(k_blks, N), 256, 0, stream>>>(
        N, K, ldb, d_B, static_cast<int*>(w->max_exp_b.ptr), static_cast<int*>(w->flag.ptr));
  } else {
    scale_cols_f64_kernel<<<dim3((N + 255) / 256, k_blks), 256, 0, stream>>>(
        K, N, ldb, d_B, static_cast<int*>(w->max_exp_b.ptr), static_cast<int*>(w->flag.ptr));
  }
  finalize_shifts_kernel<<<(M + 255) / 256, 256, 0, stream>>>(
      M, static_cast<const int*>(w->max_exp_a.ptr), static_cast<int*>(w->shift_a.ptr));
  finalize_shifts_kernel<<<(N + 255) / 256, 256, 0, stream>>>(
      N, static_cast<const int*>(w->max_exp_b.ptr), static_cast<int*>(w->shift_b.ptr));

  int h_nf = 0;
  cudaMemcpyAsync(&h_nf, w->flag.ptr, sizeof(int), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  if (h_nf != 0) return Status::kNonFiniteInput;
  ev.mark(1);
  ev.mark(2);

  const int crt_idx = select_crt_idx(K);
  const CrtParams* d_crt = static_cast<const CrtParams*>(w->crt_tables.ptr) + crt_idx;
  const int M_pad = ((M + 15) / 16) * 16;
  const int N_pad = ((N + 15) / 16) * 16;
  const int max_dim = std::max(M_pad, N_pad);
  const int slab_size = (max_dim >= 4096) ? 4096 : ((max_dim >= 1024) ? 16384 : 65536);

  return run_gemm_and_crt(
      dev, false, M, N, K, alpha, beta, d_C, ldc, crt_idx, slab_size,
      [&](int /*sl*/, int k_off, int slab_pad) {
        reduce_rows_f64_kernel<<<dim3((slab_pad + 255) / 256, M_pad), 256, 0, stream>>>(
            M, M_pad, K, slab_pad, k_off, lda, d_crt, d_A,
            static_cast<const int*>(w->shift_a.ptr), static_cast<int8_t*>(w->a_res.ptr));
        if (trans_b) {
          reduce_rows_f64_kernel<<<dim3((slab_pad + 255) / 256, N_pad), 256, 0, stream>>>(
              N, N_pad, K, slab_pad, k_off, ldb, d_crt, d_B,
              static_cast<const int*>(w->shift_b.ptr), static_cast<int8_t*>(w->b_res.ptr));
        } else {
          reduce_cols_f64_kernel<<<dim3((N_pad + 31) / 32, (slab_pad + 31) / 32), dim3(32, 32), 0, stream>>>(
              K, N, N_pad, slab_pad, k_off, ldb, d_crt, d_B,
              static_cast<const int*>(w->shift_b.ptr), static_cast<int8_t*>(w->b_res.ptr));
        }
      },
      w, stream, timings, &ev);
}

Status dsyrk(
    const int M, const int K,
    const double alpha,
    const double* d_A, const int lda,
    const double beta,
    double* d_C, const int ldc,
    Workspace* ws,
    cudaStream_t stream,
    Timings* timings) {
  if (M <= 0 || K <= 0 || d_A == nullptr || d_C == nullptr || ws == nullptr) return Status::kInvalidArgument;
  int dev = 0;
  cudaGetDevice(&dev);
  if (!is_supported(dev)) return Status::kUnsupportedDevice;

  Workspace::Impl* w = ws->impl();
  if (w->ensure_crt(dev, stream) != cudaSuccess) return Status::kCudaError;
  if (w->max_exp_a.ensure(M * sizeof(int)) != cudaSuccess ||
      w->shift_a.ensure(M * sizeof(int)) != cudaSuccess ||
      w->flag.ensure(sizeof(int)) != cudaSuccess) {
    return Status::kCudaError;
  }

  ScopedEvents ev(timings != nullptr, stream);
  ev.mark(0);

  cudaMemsetAsync(w->flag.ptr, 0, sizeof(int), stream);
  fill_int_kernel<<<(M + 255) / 256, 256, 0, stream>>>(static_cast<int*>(w->max_exp_a.ptr), M, kExpUnset);
  const int k_blks = std::min(64, std::max(1, (K + 4095) / 4096));
  scale_rows_f64_kernel<<<dim3(k_blks, M), 256, 0, stream>>>(
      M, K, lda, d_A, static_cast<int*>(w->max_exp_a.ptr), static_cast<int*>(w->flag.ptr));
  finalize_shifts_kernel<<<(M + 255) / 256, 256, 0, stream>>>(
      M, static_cast<const int*>(w->max_exp_a.ptr), static_cast<int*>(w->shift_a.ptr));

  int h_nf = 0;
  cudaMemcpyAsync(&h_nf, w->flag.ptr, sizeof(int), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  if (h_nf != 0) return Status::kNonFiniteInput;
  ev.mark(1);
  ev.mark(2);

  const int crt_idx = select_crt_idx(K);
  const CrtParams* d_crt = static_cast<const CrtParams*>(w->crt_tables.ptr) + crt_idx;
  const int M_pad = ((M + 15) / 16) * 16;
  const int slab_size = (M_pad >= 4096) ? 4096 : ((M_pad >= 1024) ? 16384 : 65536);

  return run_gemm_and_crt(
      dev, true, M, M, K, alpha, beta, d_C, ldc, crt_idx, slab_size,
      [&](int /*sl*/, int k_off, int slab_pad) {
        reduce_rows_f64_kernel<<<dim3((slab_pad + 255) / 256, M_pad), 256, 0, stream>>>(
            M, M_pad, K, slab_pad, k_off, lda, d_crt, d_A,
            static_cast<const int*>(w->shift_a.ptr), static_cast<int8_t*>(w->a_res.ptr));
      },
      w, stream, timings, &ev);
}

Status weighted_gram_f32(
    const int M, const int K,
    const float* d_X, const int64_t x_stride,
    const float* d_h,
    const double scalar_h,
    const int* d_feat_cols,
    const bool append_ones,
    const int* d_row_indices,
    const uint8_t* d_row_valid,
    double* d_G, const int ldg,
    Workspace* ws,
    cudaStream_t stream,
    Timings* timings) {
  if (M <= 0 || K <= 0 || d_X == nullptr || d_G == nullptr || ws == nullptr) return Status::kInvalidArgument;
  int dev = 0;
  cudaGetDevice(&dev);
  if (!is_supported(dev)) return Status::kUnsupportedDevice;

  Workspace::Impl* w = ws->impl();
  if (w->ensure_crt(dev, stream) != cudaSuccess) return Status::kCudaError;
  if (w->max_exp_a.ensure(M * sizeof(int)) != cudaSuccess ||
      w->max_exp_b.ensure(M * sizeof(int)) != cudaSuccess ||
      w->shift_a.ensure(M * sizeof(int)) != cudaSuccess ||
      w->shift_b.ensure(M * sizeof(int)) != cudaSuccess ||
      w->flag.ensure(sizeof(int)) != cudaSuccess) {
    return Status::kCudaError;
  }

  const bool has_h = (d_h != nullptr);
  ScopedEvents ev(timings != nullptr, stream);
  ev.mark(0);

  cudaMemsetAsync(w->flag.ptr, 0, sizeof(int), stream);
  fill_int_kernel<<<(M + 255) / 256, 256, 0, stream>>>(static_cast<int*>(w->max_exp_a.ptr), M, kExpUnset);
  if (has_h) fill_int_kernel<<<(M + 255) / 256, 256, 0, stream>>>(static_cast<int*>(w->max_exp_b.ptr), M, kExpUnset);

  const int row_blks = std::min(64, std::max(1, (K + 4095) / 4096));
  if (has_h) {
    scale_gram_f32_kernel<true><<<dim3(row_blks, M), 256, 0, stream>>>(
        M, K, x_stride, append_ones, d_X, d_h, d_feat_cols, d_row_indices, d_row_valid,
        static_cast<int*>(w->max_exp_a.ptr), static_cast<int*>(w->max_exp_b.ptr), static_cast<int*>(w->flag.ptr));
  } else {
    scale_gram_f32_kernel<false><<<dim3(row_blks, M), 256, 0, stream>>>(
        M, K, x_stride, append_ones, d_X, nullptr, d_feat_cols, d_row_indices, d_row_valid,
        static_cast<int*>(w->max_exp_a.ptr), static_cast<int*>(w->max_exp_b.ptr), static_cast<int*>(w->flag.ptr));
  }
  finalize_shifts_kernel<<<(M + 255) / 256, 256, 0, stream>>>(
      M, static_cast<const int*>(w->max_exp_a.ptr), static_cast<int*>(w->shift_a.ptr));
  if (has_h) {
    finalize_shifts_kernel<<<(M + 255) / 256, 256, 0, stream>>>(
        M, static_cast<const int*>(w->max_exp_b.ptr), static_cast<int*>(w->shift_b.ptr));
  }

  int h_nf = 0;
  cudaMemcpyAsync(&h_nf, w->flag.ptr, sizeof(int), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  if (h_nf != 0) return Status::kNonFiniteInput;
  ev.mark(1);
  ev.mark(2);

  const int crt_idx = select_crt_idx(K);
  const CrtParams* d_crt = static_cast<const CrtParams*>(w->crt_tables.ptr) + crt_idx;
  const int M_pad = ((M + 15) / 16) * 16;
  const int slab_size = (M_pad > 128) ? 32768 : 65536;

  // Note: even when has_h is true, X^T diag(h) X is symmetric!
  // We compute full symmetric output via upper-triangle when !has_h (A==B), or general A*B^T upper-tri.
  // For simplicity and reuse, use symmetric=true when !has_h (half Reduce traffic + diagonal reuse)
  // and symmetric=false with A*B^T when has_h.
  return run_gemm_and_crt(
      dev, !has_h, M, M, K, has_h ? 1.0 : scalar_h, 0.0, d_G, ldg, crt_idx, slab_size,
      [&](int /*sl*/, int k_off, int slab_pad) {
        if (has_h) {
          reduce_gram_f32_kernel<true><<<dim3((slab_pad + 255) / 256, M_pad), 256, 0, stream>>>(
              M, M_pad, K, slab_pad, k_off, x_stride, append_ones, d_crt,
              d_X, d_h, d_feat_cols, d_row_indices, d_row_valid,
              static_cast<const int*>(w->shift_a.ptr), static_cast<const int*>(w->shift_b.ptr),
              static_cast<int8_t*>(w->a_res.ptr), static_cast<int8_t*>(w->b_res.ptr));
        } else {
          reduce_gram_f32_kernel<false><<<dim3((slab_pad + 255) / 256, M_pad), 256, 0, stream>>>(
              M, M_pad, K, slab_pad, k_off, x_stride, append_ones, d_crt,
              d_X, nullptr, d_feat_cols, d_row_indices, d_row_valid,
              static_cast<const int*>(w->shift_a.ptr), static_cast<const int*>(w->shift_a.ptr),
              static_cast<int8_t*>(w->a_res.ptr), static_cast<int8_t*>(w->a_res.ptr));
        }
      },
      w, stream, timings, &ev);
}

}  // namespace cuozaki
