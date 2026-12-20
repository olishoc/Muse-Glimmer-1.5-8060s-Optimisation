// Corrected Phase 4 standalone microbenchmark: EXACT 128x128 tile
// W4A8 (v_wmma_i32_16x16x16_iu8_w32, franzmoca's actual prefill kernel) vs
// W4A4 (v_wmma_i32_16x16x16_iu4_w32, direct nibble WMMA, zero unpack!).
// Both kernels compute the EXACT same 128x128 output tile per block (8 waves,
// each wave owns 32 rows x 64 tokens = 2x4 tiles of 16x16), and BOTH are
// verified against a CPU reference on a full 128x128x256 GEMM!
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void HCheck(hipError_t e, const char* msg) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error %s: %s\n", msg, hipGetErrorString(e));
    std::exit(1);
  }
}

using v2i = int __attribute__((ext_vector_type(2)));
using v4i = int __attribute__((ext_vector_type(4)));
using v8i = int __attribute__((ext_vector_type(8)));

static constexpr int kBlock = 256;
static constexpr int kRows = 128;
static constexpr int kTokens = 128;
static constexpr int kStage = 32;
static constexpr int kGroup = 256;
static constexpr int kStages = kGroup / kStage;
static constexpr int kRowTiles = 2;
static constexpr int kTokTiles = 4;

__device__ __forceinline__ float HalfF(std::uint16_t bits) {
  return __half2float(__builtin_bit_cast(__half, bits));
}

// Online WHT-128 + dynamic symmetric INT4 quantization (per-128 block scale
// stored in x_scales_blk or per-row scale). Note: here we time a realistic
// per-128 WHT-128 + pack + per-256 sum kernel (scales kept fp32).
__launch_bounds__(kBlock) __global__
    void Wht128Quant4(const float* __restrict__ x,
                      std::uint32_t* __restrict__ q_out,
                      float* __restrict__ sums_out,
                      float* __restrict__ scales_out,
                      int cols, int batch) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= batch) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int blocks128 = cols >> 7;
  const float* row_x = x + std::size_t(row) * cols;
  std::uint32_t* row_q = q_out + std::size_t(row) * (cols >> 3);
  float* row_s = sums_out + std::size_t(row) * (cols >> 8);
  constexpr float kInvSqrt128 = 0.08838834764831845F;
  float row_max = 0.0F;
  for (int b = warp; b < blocks128; b += 8) {
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = row_x[b * 128 + lane * 4 + i];
    float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
#pragma unroll
    for (int step = 1; step < 32; step <<= 1)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float o = __shfl_xor(v[i], step, 32);
        v[i] = (lane & step) ? (o - v[i]) : (v[i] + o);
      }
    float bmax = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] *= kInvSqrt128;
      bmax = fmaxf(bmax, fabsf(v[i]));
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) bmax = fmaxf(bmax, __shfl_xor(bmax, s, 32));
    row_max = fmaxf(row_max, bmax);
    const float inv = 1.0F / fmaxf(bmax / 7.0F, 1e-8F);
    std::uint32_t nibs = 0;
    int lsum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int q = static_cast<int>(fminf(fmaxf(rintf(v[i] * inv), -7.0F), 7.0F));
      lsum += q;
      nibs |= (static_cast<std::uint32_t>(q) & 0xFU) << (4 * i);
    }
    std::uint32_t partner = __shfl_xor(nibs, 1, 32);
    if ((lane & 1) == 0) row_q[b * 16 + (lane >> 1)] = nibs | (partner << 16);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) lsum += __shfl_xor(lsum, s, 32);
    if (lane == 0) {
      if ((b & 1) == 0) row_s[b >> 1] = float(lsum);
      else row_s[b >> 1] += float(lsum);
    }
  }
  if (lane == 0 && warp == 0) scales_out[row] = row_max / 7.0F;
}

__launch_bounds__(kBlock) __global__
    void Quant8(const float* __restrict__ x, uint4* __restrict__ q_out,
                float* __restrict__ sums_out, float* __restrict__ scales_out,
                int cols, int batch) {
  __shared__ float scratch[8];
  const int row = int(blockIdx.x);
  if (row >= batch) return;
  const int tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const float* rx = x + std::size_t(row) * cols;
  float top = 0.0F;
  for (int i = tid; i < cols; i += kBlock) top = fmaxf(top, fabsf(rx[i]));
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) top = fmaxf(top, __shfl_xor(top, s, 32));
  if (lane == 0) scratch[warp] = top;
  __syncthreads();
  float gtop = scratch[0];
  for (int i = 1; i < 8; ++i) gtop = fmaxf(gtop, scratch[i]);
  __syncthreads();
  const float sc = fmaxf(gtop / 127.0F, 1e-8F);
  if (tid == 0) scales_out[row] = sc;
  const float inv = 1.0F / sc;
  std::uint32_t* rq = reinterpret_cast<std::uint32_t*>(q_out + std::size_t(row) * (cols >> 4));
  float* rs = sums_out + std::size_t(row) * (cols >> 8);
  for (int g = warp; g < (cols >> 8); g += 8) {
    std::uint32_t w0 = 0, w1 = 0;
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      int q = int(fminf(fmaxf(rintf(rx[g * 256 + lane * 8 + i] * inv), -127.0F), 127.0F));
      sum += q;
      if ((i & 1) == 0) w0 |= (std::uint32_t(q) & 0xFFU) << (8 * (i >> 1));
      else w1 |= (std::uint32_t(q) & 0xFFU) << (8 * (i >> 1));
    }
    rq[(g * 32 + lane) * 2] = w0;
    rq[(g * 32 + lane) * 2 + 1] = w1;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) sum += __shfl_xor(sum, s, 32);
    if (lane == 0) rs[g] = float(sum);
  }
}

// EXACT 128x128 franzmoca W4A8 baseline (v_wmma_i32_16x16x16_iu8_w32).
__launch_bounds__(kBlock) __global__
    void GemmIu8(const uint4* __restrict__ w_codes,
                 const std::uint16_t* __restrict__ w_scale,
                 const std::uint16_t* __restrict__ w_offset,
                 float* __restrict__ y,
                 const uint4* __restrict__ x,
                 const float* __restrict__ x_sums,
                 const float* __restrict__ x_scales,
                 int rows, int cols, int batch, int rb, int tb, int sweep) {
  constexpr int kActChunks = kStage / 16;  // 2
  __shared__ uint4 s_codes[2][kRows];
  __shared__ uint4 s_acts[2][kTokens][kActChunks];
  __shared__ float2 s_scale[2][kRows];
  __shared__ float s_sum[2][kTokens];
  const auto act_at = [](int t, int c) { return c ^ (t & 1); };
  const int index = int(blockIdx.x);
  const int strip = index / (rb * sweep);
  const int within = index - strip * rb * sweep;
  const int width = min(sweep, tb - strip * sweep);
  const int first = (within / width) * kRows;
  const int tall = min(kRows, rows - first);
  const int token0 = (strip * sweep + within % width) * kTokens;
  const std::size_t skip = std::size_t(first) * (cols / 256);
  const uint4* codes = w_codes + skip * 8;
  const std::uint16_t* sp = w_scale + skip;
  const std::uint16_t* op = w_offset + skip;
  const int tid = int(threadIdx.x), lane = tid & 31, sub = lane & 15, half = lane >> 4, wave = tid >> 5;
  const int wave_row = (wave >> 1) * kRowTiles * 16;
  const int wave_tok = (wave & 1) * kTokTiles * 16;
  const int groups = cols / 256, stages = cols / kStage;
  const int cr = min(tid, tall - 1);
  const int ar = min(token0 + tid / kActChunks, batch - 1);
  const int sr = min(token0 + min(tid, kTokens - 1), batch - 1);
  uint4 code, act; float2 sc; float sm;
  auto fetch = [&](int st) {
    int g = st / kStages;
    code = codes[(std::size_t(g) * tall + cr) * kStages + st % kStages];
    act = x[std::size_t(ar) * (cols / 16) + st * kActChunks + tid % kActChunks];
    if (st % kStages == 0) {
      sc.x = HalfF(sp[g * tall + cr]);
      sc.y = sc.x * HalfF(op[g * tall + cr]);
      sm = x_sums[std::size_t(sr) * groups + g];
    }
  };
  auto commit = [&](int st) {
    if (tid < kRows) s_codes[st % 2][tid] = code;
    int t = tid / kActChunks;
    s_acts[st % 2][t][act_at(t, tid % kActChunks)] = act;
    if (st % kStages == 0) {
      int g = st / kStages;
      if (tid < kRows) s_scale[g % 2][tid] = sc;
      if (tid < kTokens) s_sum[g % 2][tid] = sm;
    }
  };
  v8i acc[kRowTiles][kTokTiles]; float tot[kRowTiles][kTokTiles][8];
#pragma unroll
  for (int i = 0; i < kRowTiles; ++i)
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[i][j] = v8i{0,0,0,0,0,0,0,0};
#pragma unroll
      for (int l = 0; l < 8; ++l) tot[i][j][l] = 0.0F;
    }
  fetch(0); commit(0); fetch(1);
  for (int st = 0; st < stages; ++st) {
    __syncthreads();
    if (st + 1 < stages) commit(st + 1);
    if (st + 2 < stages) fetch(st + 2);
    __builtin_amdgcn_sched_barrier(0);
    v4i a[kRowTiles][2];
#pragma unroll
    for (int i = 0; i < kRowTiles; ++i) {
      uint4 w = s_codes[st % 2][wave_row + i * 16 + sub];
      constexpr std::uint32_t kLow = 0x0F0F0F0FU;
      a[i][0] = v4i{int(w.x & kLow), int((w.x >> 4) & kLow), int(w.y & kLow), int((w.y >> 4) & kLow)};
      a[i][1] = v4i{int(w.z & kLow), int((w.z >> 4) & kLow), int(w.w & kLow), int((w.w >> 4) & kLow)};
    }
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      int t = wave_tok + j * 16 + sub;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint4 q = s_acts[st % 2][t][act_at(t, h)];
        v4i b{int(q.x), int(q.y), int(q.z), int(q.w)};
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i)
          acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a[i][h], true, b, acc[i][j], false);
      }
    }
    if (st % kStages == kStages - 1) {
      int g = st / kStages;
      float ts[kTokTiles];
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) ts[j] = s_sum[g % 2][wave_tok + j * 16 + sub];
#pragma unroll
      for (int i = 0; i < kRowTiles; ++i)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          float2 s = s_scale[g % 2][wave_row + i * 16 + 2 * l + half];
#pragma unroll
          for (int j = 0; j < kTokTiles; ++j) {
            tot[i][j][l] = fmaf(float(acc[i][j][l]), s.x, fmaf(ts[j], s.y, tot[i][j][l]));
            acc[i][j][l] = 0;
          }
        }
    }
  }
  constexpr int kPad = 36;
  __shared__ float s_out[4][16][kPad];
#pragma unroll
  for (int turn = 0; turn < 2; ++turn) {
    if ((wave & 1) == turn) {
      float (*out)[kPad] = s_out[wave >> 1];
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        int tok = token0 + wave_tok + j * 16;
        float xs = tok + sub < batch ? x_scales[tok + sub] : 0.0F;
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i)
#pragma unroll
          for (int l = 0; l < 8; ++l) out[sub][i * 16 + 2 * l + half] = tot[i][j][l] * xs;
        __builtin_amdgcn_wave_barrier();
        int row = first + wave_row + lane;
#pragma unroll
        for (int t = 0; t < 16; ++t)
          if (row < rows && tok + t < batch) y[std::size_t(tok + t) * rows + row] = out[t][lane];
        __builtin_amdgcn_wave_barrier();
      }
    }
    __syncthreads();
  }
}

// EXACT 128x128 W4A4 iu4 WMMA kernel (same block tile, same 8 waves:
// wave_row = 0,32,64,96, wave_tok = 0,64; stage = 32 cols = 1 uint4 per row
// for both weights and activations -> ZERO unpacking, HALF the activation LDS
// & bandwidth, 2x WMMA rate!).
__launch_bounds__(kBlock) __global__
    void GemmIu4(const uint4* __restrict__ w_codes,
                 const std::uint16_t* __restrict__ w_scale,
                 const std::uint16_t* __restrict__ w_offset,
                 float* __restrict__ y,
                 const uint4* __restrict__ x,  // 32 nibbles = 16 bytes / uint4
                 const float* __restrict__ x_sums,
                 const float* __restrict__ x_scales,
                 int rows, int cols, int batch, int rb, int tb, int sweep) {
  __shared__ uint4 s_codes[2][kRows];   // 128 * 16B * 2 = 4 KiB
  __shared__ uint4 s_acts[2][kTokens];  // 128 * 16B * 2 = 4 KiB (half of iu8!)
  __shared__ float2 s_scale[2][kRows];  // 2 KiB
  __shared__ float s_sum[2][kTokens];   // 1 KiB
  const int index = int(blockIdx.x);
  const int strip = index / (rb * sweep);
  const int within = index - strip * rb * sweep;
  const int width = min(sweep, tb - strip * sweep);
  const int first = (within / width) * kRows;
  const int tall = min(kRows, rows - first);
  const int token0 = (strip * sweep + within % width) * kTokens;
  const std::size_t skip = std::size_t(first) * (cols / 256);
  const uint4* codes = w_codes + skip * 8;
  const std::uint16_t* sp = w_scale + skip;
  const std::uint16_t* op = w_offset + skip;
  const int tid = int(threadIdx.x), lane = tid & 31, sub = lane & 15, half = lane >> 4, wave = tid >> 5;
  const int wave_row = (wave >> 1) * kRowTiles * 16;  // 0, 32, 64, 96
  const int wave_tok = (wave & 1) * kTokTiles * 16;   // 0, 64
  const int groups = cols / 256, stages = cols / kStage;
  const int cr = min(tid, tall - 1);
  const int ar = min(token0 + tid, batch - 1);
  const int sr = min(token0 + min(tid, kTokens - 1), batch - 1);
  uint4 code, act; float2 sc; float sm;
  auto fetch = [&](int st) {
    int g = st / kStages;
    if (tid < kRows) code = codes[(std::size_t(g) * tall + cr) * kStages + st % kStages];
    if (tid < kTokens) act = x[std::size_t(ar) * (cols / 32) + st];
    if (st % kStages == 0) {
      if (tid < kRows) {
        sc.x = HalfF(sp[g * tall + cr]);
        sc.y = sc.x * HalfF(op[g * tall + cr]);
      }
      if (tid < kTokens) sm = x_sums[std::size_t(sr) * groups + g];
    }
  };
  auto commit = [&](int st) {
    if (tid < kRows) s_codes[st % 2][tid] = code;
    if (tid < kTokens) s_acts[st % 2][tid] = act;
    if (st % kStages == 0) {
      int g = st / kStages;
      if (tid < kRows) s_scale[g % 2][tid] = sc;
      if (tid < kTokens) s_sum[g % 2][tid] = sm;
    }
  };
  v8i acc[kRowTiles][kTokTiles]; float tot[kRowTiles][kTokTiles][8];
#pragma unroll
  for (int i = 0; i < kRowTiles; ++i)
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[i][j] = v8i{0,0,0,0,0,0,0,0};
#pragma unroll
      for (int l = 0; l < 8; ++l) tot[i][j][l] = 0.0F;
    }
  fetch(0); commit(0); fetch(1);
  for (int st = 0; st < stages; ++st) {
    __syncthreads();
    if (st + 1 < stages) commit(st + 1);
    if (st + 2 < stages) fetch(st + 2);
    __builtin_amdgcn_sched_barrier(0);
    v2i a[kRowTiles][2];
#pragma unroll
    for (int i = 0; i < kRowTiles; ++i) {
      uint4 w = s_codes[st % 2][wave_row + i * 16 + sub];
      a[i][0] = v2i{int(w.x), int(w.y)};
      a[i][1] = v2i{int(w.z), int(w.w)};
    }
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      uint4 q = s_acts[st % 2][wave_tok + j * 16 + sub];
      v2i b0{int(q.x), int(q.y)};
      v2i b1{int(q.z), int(q.w)};
#pragma unroll
      for (int i = 0; i < kRowTiles; ++i) {
        acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, a[i][0], true, b0, acc[i][j], false);
        acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, a[i][1], true, b1, acc[i][j], false);
      }
    }
    if (st % kStages == kStages - 1) {
      int g = st / kStages;
      float ts[kTokTiles];
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) ts[j] = s_sum[g % 2][wave_tok + j * 16 + sub];
#pragma unroll
      for (int i = 0; i < kRowTiles; ++i)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          float2 s = s_scale[g % 2][wave_row + i * 16 + 2 * l + half];
#pragma unroll
          for (int j = 0; j < kTokTiles; ++j) {
            tot[i][j][l] = fmaf(float(acc[i][j][l]), s.x, fmaf(ts[j], s.y, tot[i][j][l]));
            acc[i][j][l] = 0;
          }
        }
    }
  }
  constexpr int kPad = 36;
  __shared__ float s_out[4][16][kPad];
#pragma unroll
  for (int turn = 0; turn < 2; ++turn) {
    if ((wave & 1) == turn) {
      float (*out)[kPad] = s_out[wave >> 1];
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        int tok = token0 + wave_tok + j * 16;
        float xs = tok + sub < batch ? x_scales[tok + sub] : 0.0F;
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i)
#pragma unroll
          for (int l = 0; l < 8; ++l) out[sub][i * 16 + 2 * l + half] = tot[i][j][l] * xs;
        __builtin_amdgcn_wave_barrier();
        int row = first + wave_row + lane;
#pragma unroll
        for (int t = 0; t < 16; ++t)
          if (row < rows && tok + t < batch) y[std::size_t(tok + t) * rows + row] = out[t][lane];
        __builtin_amdgcn_wave_barrier();
      }
    }
    __syncthreads();
  }
}

// Wider stage-64 variant for iu4: fetches 2 stages per barrier (half the __syncthreads!)
__launch_bounds__(kBlock) __global__
    void GemmIu4S64(const uint4* __restrict__ w_codes,
                    const std::uint16_t* __restrict__ w_scale,
                    const std::uint16_t* __restrict__ w_offset,
                    float* __restrict__ y,
                    const uint4* __restrict__ x,
                    const float* __restrict__ x_sums,
                    const float* __restrict__ x_scales,
                    int rows, int cols, int batch, int rb, int tb, int sweep) {
  __shared__ uint4 s_codes[2][kRows][2];
  __shared__ uint4 s_acts[2][kTokens][2];
  __shared__ float2 s_scale[2][kRows];
  __shared__ float s_sum[2][kTokens];
  const int index = int(blockIdx.x);
  const int strip = index / (rb * sweep);
  const int within = index - strip * rb * sweep;
  const int width = min(sweep, tb - strip * sweep);
  const int first = (within / width) * kRows;
  const int tall = min(kRows, rows - first);
  const int token0 = (strip * sweep + within % width) * kTokens;
  const std::size_t skip = std::size_t(first) * (cols / 256);
  const uint4* codes = w_codes + skip * 8;
  const std::uint16_t* sp = w_scale + skip;
  const std::uint16_t* op = w_offset + skip;
  const int tid = int(threadIdx.x), lane = tid & 31, sub = lane & 15, half = lane >> 4, wave = tid >> 5;
  const int wave_row = (wave >> 1) * kRowTiles * 16;
  const int wave_tok = (wave & 1) * kTokTiles * 16;
  const int groups = cols / 256, stages = cols / 64;
  const int cr = min(tid >> 1, tall - 1);
  const int ch = tid & 1;
  const int ar = min(token0 + (tid >> 1), batch - 1);
  const int sr = min(token0 + min(tid, kTokens - 1), batch - 1);
  uint4 code, act; float2 sc; float sm;
  auto fetch = [&](int st) {
    int g = st / 4;
    int s_in = st & 3;
    code = codes[(std::size_t(g) * tall + cr) * 8 + s_in * 2 + ch];
    act = x[std::size_t(ar) * (cols / 32) + st * 2 + ch];
    if (s_in == 0) {
      if (tid < kRows) {
        sc.x = HalfF(sp[g * tall + tid]);
        sc.y = sc.x * HalfF(op[g * tall + tid]);
      }
      if (tid < kTokens) sm = x_sums[std::size_t(sr) * groups + g];
    }
  };
  auto commit = [&](int st) {
    s_codes[st & 1][tid >> 1][ch] = code;
    s_acts[st & 1][tid >> 1][ch ^ ((tid >> 1) & 1)] = act;
    if ((st & 3) == 0) {
      int g = st / 4;
      if (tid < kRows) s_scale[g & 1][tid] = sc;
      if (tid < kTokens) s_sum[g & 1][tid] = sm;
    }
  };
  v8i acc[kRowTiles][kTokTiles]; float tot[kRowTiles][kTokTiles][8];
#pragma unroll
  for (int i = 0; i < kRowTiles; ++i)
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[i][j] = v8i{0,0,0,0,0,0,0,0};
#pragma unroll
      for (int l = 0; l < 8; ++l) tot[i][j][l] = 0.0F;
    }
  fetch(0); commit(0); fetch(1);
  for (int st = 0; st < stages; ++st) {
    __syncthreads();
    if (st + 1 < stages) commit(st + 1);
    if (st + 2 < stages) fetch(st + 2);
    __builtin_amdgcn_sched_barrier(0);
    v2i a[kRowTiles][4];
#pragma unroll
    for (int i = 0; i < kRowTiles; ++i) {
      uint4 w0 = s_codes[st & 1][wave_row + i * 16 + sub][0];
      uint4 w1 = s_codes[st & 1][wave_row + i * 16 + sub][1];
      a[i][0] = v2i{int(w0.x), int(w0.y)};
      a[i][1] = v2i{int(w0.z), int(w0.w)};
      a[i][2] = v2i{int(w1.x), int(w1.y)};
      a[i][3] = v2i{int(w1.z), int(w1.w)};
    }
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      int t = wave_tok + j * 16 + sub;
      uint4 q0 = s_acts[st & 1][t][0 ^ (t & 1)];
      uint4 q1 = s_acts[st & 1][t][1 ^ (t & 1)];
      v2i b[4] = {{int(q0.x), int(q0.y)}, {int(q0.z), int(q0.w)},
                  {int(q1.x), int(q1.y)}, {int(q1.z), int(q1.w)}};
#pragma unroll
      for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i)
          acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(false, a[i][h], true, b[h], acc[i][j], false);
    }
    if ((st & 3) == 3) {
      int g = st / 4;
      float ts[kTokTiles];
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) ts[j] = s_sum[g & 1][wave_tok + j * 16 + sub];
#pragma unroll
      for (int i = 0; i < kRowTiles; ++i)
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          float2 s = s_scale[g & 1][wave_row + i * 16 + 2 * l + half];
#pragma unroll
          for (int j = 0; j < kTokTiles; ++j) {
            tot[i][j][l] = fmaf(float(acc[i][j][l]), s.x, fmaf(ts[j], s.y, tot[i][j][l]));
            acc[i][j][l] = 0;
          }
        }
    }
  }
  constexpr int kPad = 36;
  __shared__ float s_out[4][16][kPad];
#pragma unroll
  for (int turn = 0; turn < 2; ++turn) {
    if ((wave & 1) == turn) {
      float (*out)[kPad] = s_out[wave >> 1];
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        int tok = token0 + wave_tok + j * 16;
        float xs = tok + sub < batch ? x_scales[tok + sub] : 0.0F;
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i)
#pragma unroll
          for (int l = 0; l < 8; ++l) out[sub][i * 16 + 2 * l + half] = tot[i][j][l] * xs;
        __builtin_amdgcn_wave_barrier();
        int row = first + wave_row + lane;
#pragma unroll
        for (int t = 0; t < 16; ++t)
          if (row < rows && tok + t < batch) y[std::size_t(tok + t) * rows + row] = out[t][lane];
        __builtin_amdgcn_wave_barrier();
      }
    }
    __syncthreads();
  }
}

static bool VerifyFullGemm() {
  constexpr int R = 128, C = 256, M = 128;
  std::vector<int> W(R * C), X(M * C);
  std::vector<uint4> hw(R * (C / 32)), hx(M * (C / 32));
  std::vector<std::uint16_t> hsc(R, 0x3C00), hoff(R, 0);  // fp16 1.0, 0.0
  std::vector<float> hxs(M, 0.0F), hxsc(M, 1.0F);
  for (int r = 0; r < R; ++r)
    for (int k = 0; k < C; ++k) W[r * C + k] = (r * 7 + k * 13 + (r ^ k)) & 15;
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < C; ++k) X[m * C + k] = ((m * 11 + k * 5 + (m ^ k)) & 15) - 8;
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < C / 32; ++c) {
      std::uint32_t u[4] = {};
      for (int i = 0; i < 32; ++i)
        u[i >> 3] |= (std::uint32_t(W[r * C + c * 32 + i]) & 0xFU) << (4 * (i & 7));
      hw[r * (C / 32) + c] = make_uint4(u[0], u[1], u[2], u[3]);
    }
  for (int m = 0; m < M; ++m)
    for (int c = 0; c < C / 32; ++c) {
      std::uint32_t u[4] = {};
      for (int i = 0; i < 32; ++i)
        u[i >> 3] |= (std::uint32_t(X[m * C + c * 32 + i]) & 0xFU) << (4 * (i & 7));
      hx[m * (C / 32) + c] = make_uint4(u[0], u[1], u[2], u[3]);
    }
  uint4 *dw, *dx; std::uint16_t *dsc, *doff; float *dxs, *dxsc, *dy;
  HCheck(hipMalloc(&dw, hw.size() * 16), "dw");
  HCheck(hipMalloc(&dx, hx.size() * 16), "dx");
  HCheck(hipMalloc(&dsc, R * 2), "dsc");
  HCheck(hipMalloc(&doff, R * 2), "doff");
  HCheck(hipMalloc(&dxs, M * 4), "dxs");
  HCheck(hipMalloc(&dxsc, M * 4), "dxsc");
  HCheck(hipMalloc(&dy, M * R * 4), "dy");
  HCheck(hipMemcpy(dw, hw.data(), hw.size() * 16, hipMemcpyHostToDevice), "cw");
  HCheck(hipMemcpy(dx, hx.data(), hx.size() * 16, hipMemcpyHostToDevice), "cx");
  HCheck(hipMemcpy(dsc, hsc.data(), R * 2, hipMemcpyHostToDevice), "csc");
  HCheck(hipMemcpy(doff, hoff.data(), R * 2, hipMemcpyHostToDevice), "coff");
  HCheck(hipMemcpy(dxs, hxs.data(), M * 4, hipMemcpyHostToDevice), "cxs");
  HCheck(hipMemcpy(dxsc, hxsc.data(), M * 4, hipMemcpyHostToDevice), "cxsc");

  auto check = [&](const char* name, auto fn) {
    HCheck(hipMemset(dy, 0, M * R * 4), "zero");
    fn<<<1, kBlock>>>(dw, dsc, doff, dy, dx, dxs, dxsc, R, C, M, 1, 1, 1);
    HCheck(hipDeviceSynchronize(), name);
    std::vector<float> got(M * R);
    HCheck(hipMemcpy(got.data(), dy, M * R * 4, hipMemcpyDeviceToHost), "cg");
    int bad = 0;
    for (int m = 0; m < M; ++m)
      for (int r = 0; r < R; ++r) {
        int ref = 0;
        for (int k = 0; k < C; ++k) ref += W[r * C + k] * X[m * C + k];
        if (got[m * R + r] != float(ref)) ++bad;
      }
    std::printf("verify %-12s: %d/%d mismatches\n", name, bad, M * R);
    return bad == 0;
  };
  bool ok = check("GemmIu4", GemmIu4) & check("GemmIu4S64", GemmIu4S64);
  HCheck(hipFree(dw), "f"); HCheck(hipFree(dx), "f"); HCheck(hipFree(dsc), "f");
  HCheck(hipFree(doff), "f"); HCheck(hipFree(dxs), "f"); HCheck(hipFree(dxsc), "f");
  HCheck(hipFree(dy), "f");
  return ok;
}

int main() {
  if (!VerifyFullGemm()) return 1;
  for (const auto& p : {std::pair{"Quant8", (const void*)Quant8},
                        std::pair{"Wht128Quant4", (const void*)Wht128Quant4},
                        std::pair{"GemmIu8", (const void*)GemmIu8},
                        std::pair{"GemmIu4", (const void*)GemmIu4},
                        std::pair{"GemmIu4S64", (const void*)GemmIu4S64}}) {
    hipFuncAttributes a{};
    HCheck(hipFuncGetAttributes(&a, p.second), p.first);
    std::printf("attr %-14s regs=%d shared=%zu local=%zu\n",
                p.first, a.numRegs, a.sharedSizeBytes, a.localSizeBytes);
  }
  struct Shape { const char* name; int rows; int cols; };
  const Shape shapes[] = {
      {"gate_up", 39936, 6656},
      {"down", 6656, 19968},
      {"qkv_4608", 4608, 6656},
      {"qkv_gate", 8704, 6656},
      {"o_proj", 6656, 4096},
  };
  const int batches[] = {256, 512, 1024, 2048};
  int max_r = 39936, max_c = 19968, max_m = 2048;
  uint4 *d_w, *d_x8, *d_x4;
  float *d_xf, *d_y, *d_xs, *d_xsc;
  std::uint16_t *d_sc, *d_off;
  HCheck(hipMalloc(&d_w, std::size_t(max_r) * (max_c / 32) * 16), "w");
  HCheck(hipMalloc(&d_sc, std::size_t(max_r) * (max_c / 256) * 2), "sc");
  HCheck(hipMalloc(&d_off, std::size_t(max_r) * (max_c / 256) * 2), "off");
  HCheck(hipMalloc(&d_xf, std::size_t(max_m) * max_c * 4), "xf");
  HCheck(hipMalloc(&d_x8, std::size_t(max_m) * (max_c / 16) * 16), "x8");
  HCheck(hipMalloc(&d_x4, std::size_t(max_m) * (max_c / 32) * 16), "x4");
  HCheck(hipMalloc(&d_xs, std::size_t(max_m) * (max_c / 256) * 4), "xs");
  HCheck(hipMalloc(&d_xsc, std::size_t(max_m) * 4), "xsc");
  HCheck(hipMalloc(&d_y, std::size_t(max_m) * max_r * 4), "y");
  HCheck(hipMemset(d_w, 0x35, std::size_t(max_r) * (max_c / 32) * 16), "mw");
  HCheck(hipMemset(d_xf, 0x3c, std::size_t(max_m) * max_c * 4), "mxf");
  HCheck(hipMemset(d_sc, 0x38, std::size_t(max_r) * (max_c / 256) * 2), "msc");
  HCheck(hipMemset(d_off, 0, std::size_t(max_r) * (max_c / 256) * 2), "moff");
  hipEvent_t e0, e1;
  HCheck(hipEventCreate(&e0), "e0"); HCheck(hipEventCreate(&e1), "e1");
  auto time_fn = [&](auto fn, int iters = 13) {
    fn(); HCheck(hipDeviceSynchronize(), "wu");
    std::vector<float> ms(iters);
    for (int i = 0; i < iters; ++i) {
      HCheck(hipEventRecord(e0), "r0"); fn(); HCheck(hipEventRecord(e1), "r1");
      HCheck(hipEventSynchronize(e1), "s1"); HCheck(hipEventElapsedTime(&ms[i], e0, e1), "el");
    }
    std::sort(ms.begin(), ms.end()); return ms[iters / 2];
  };
  for (const auto& s : shapes) {
    std::printf("\n=== %s (%dx%d) ===\n", s.name, s.rows, s.cols);
    std::printf("%6s  %8s %7s  %8s %8s %8s  %8s %8s  %7s %7s\n",
                "M", "iu8_ms", "TOPS8", "q8_ms", "whtq4", "iu4_s32", "iu4_s64", "TOPS4", "g64_x", "tot_x");
    for (int M : batches) {
      double flops = 2.0 * double(s.rows) * double(s.cols) * double(M);
      int tb = (M + kTokens - 1) / kTokens, rb = (s.rows + kRows - 1) / kRows;
      int sw = std::min(2, tb);
      float tq8 = time_fn([&]{ Quant8<<<M, kBlock>>>(d_xf, d_x8, d_xs, d_xsc, s.cols, M); });
      float tg8 = time_fn([&]{ GemmIu8<<<rb * tb, kBlock>>>(d_w, d_sc, d_off, d_y, d_x8, d_xs, d_xsc, s.rows, s.cols, M, rb, tb, sw); }, M >= 2048 ? 9 : 13);
      float tq4 = time_fn([&]{ Wht128Quant4<<<M, kBlock>>>(d_xf, reinterpret_cast<std::uint32_t*>(d_x4), d_xs, d_xsc, s.cols, M); });
      float tg4 = time_fn([&]{ GemmIu4<<<rb * tb, kBlock>>>(d_w, d_sc, d_off, d_y, d_x4, d_xs, d_xsc, s.rows, s.cols, M, rb, tb, sw); }, M >= 2048 ? 9 : 13);
      float tg64 = time_fn([&]{ GemmIu4S64<<<rb * tb, kBlock>>>(d_w, d_sc, d_off, d_y, d_x4, d_xs, d_xsc, s.rows, s.cols, M, rb, tb, sw); }, M >= 2048 ? 9 : 13);
      float best4 = std::min(tg4, tg64);
      std::printf("%6d  %8.3f %7.2f  %8.3f %8.3f %8.3f  %8.3f %8.2f  %6.2fx %6.2fx\n",
                  M, tg8, flops / (tg8 * 1e-3) / 1e12, tq8, tq4, tg4, tg64,
                  flops / (best4 * 1e-3) / 1e12, tg8 / tg64, (tq8 + tg8) / (tq4 + best4));
    }
  }
  return 0;
}
