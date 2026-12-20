// Corrected Phase 3 standalone microbenchmark: EXACT 128x128 GemmKernel from
// franzmoca/hip/packed_gemm.hip.cpp (kRows = kRowGroup = 128, kTokens = 128)
// vs sweep=1,2,4,8, token/row swizzle, and single-buffered LDS.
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

using v4i = int __attribute__((ext_vector_type(4)));
using v8i = int __attribute__((ext_vector_type(8)));

static constexpr int kBlock = 256;
static constexpr int kRows = 128;    // kRowGroup = 128!
static constexpr int kTokens = 128;
static constexpr int kStage = 32;
static constexpr int kGroup = 256;
static constexpr int kStages = kGroup / kStage;
static constexpr int kRowTiles = 2;  // 4 waves in rows * 32 = 128 rows
static constexpr int kTokTiles = 4;  // 2 waves in toks * 64 = 128 toks
static constexpr int kActChunks = kStage / 16;  // 2
static_assert(kRows <= kBlock && kTokens * kActChunks == kBlock);

__device__ __forceinline__ float HalfF(std::uint16_t bits) {
  return __half2float(__builtin_bit_cast(__half, bits));
}

template <bool kSwizzleRows, bool kSingleBuf, bool kSetPrio>
__launch_bounds__(kBlock) __global__
    void GemmIu8T(const uint4* __restrict__ w_codes,
                  const std::uint16_t* __restrict__ w_scale,
                  const std::uint16_t* __restrict__ w_offset,
                  float* __restrict__ y,
                  const uint4* __restrict__ x,
                  const float* __restrict__ x_sums,
                  const float* __restrict__ x_scales,
                  int rows, int cols, int batch,
                  int row_blocks, int tok_blocks, int sweep) {
  constexpr int kBuf = kSingleBuf ? 1 : 2;
  __shared__ uint4 s_codes[kBuf][kRows];
  __shared__ uint4 s_acts[kBuf][kTokens][kActChunks];
  __shared__ float2 s_scale[kBuf][kRows];
  __shared__ float s_sum[kBuf][kTokens];
  const auto act_at = [](int token, int c) { return c ^ (token & 1); };

  const int index = static_cast<int>(blockIdx.x);
  int rb_idx, tb_idx;
  if constexpr (!kSwizzleRows) {
    const int strip = index / (row_blocks * sweep);
    const int within = index - strip * row_blocks * sweep;
    const int width = min(sweep, tok_blocks - strip * sweep);
    rb_idx = within / width;
    tb_idx = strip * sweep + within % width;
  } else {
    const int strip = index / (tok_blocks * sweep);
    const int within = index - strip * tok_blocks * sweep;
    const int height = min(sweep, row_blocks - strip * sweep);
    rb_idx = strip * sweep + within % height;
    tb_idx = within / height;
  }
  const int first = rb_idx * kRows;
  const int tall = min(kRows, rows - first);
  const int token0 = tb_idx * kTokens;

  const std::size_t skip = std::size_t(first) * (cols / 256);
  const uint4* codes = w_codes + skip * 8;
  const std::uint16_t* scale_p = w_scale + skip;
  const std::uint16_t* offset_p = w_offset + skip;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half = lane >> 4;
  const int wave = tid >> 5;
  const int wave_row = (wave >> 1) * kRowTiles * 16;
  const int wave_tok = (wave & 1) * kTokTiles * 16;
  const int groups = cols / 256;
  const int stages = cols / kStage;

  const int code_row = min(tid, tall - 1);
  const int act_row = min(token0 + tid / kActChunks, batch - 1);
  const int sum_row = min(token0 + min(tid, kTokens - 1), batch - 1);
  uint4 code, act;
  float2 scale;
  float sum;
  const auto fetch = [&](int stage) {
    const int g = stage / kStages;
    code = codes[(std::size_t(g) * tall + code_row) * kStages + stage % kStages];
    act = x[std::size_t(act_row) * (cols / 16) + stage * kActChunks + tid % kActChunks];
    if (stage % kStages == 0) {
      scale.x = HalfF(scale_p[g * tall + code_row]);
      scale.y = scale.x * HalfF(offset_p[g * tall + code_row]);
      sum = x_sums[std::size_t(sum_row) * groups + g];
    }
  };
  const auto commit = [&](int stage) {
    const int b = kSingleBuf ? 0 : (stage % 2);
    if (tid < kRows) s_codes[b][tid] = code;
    const int token = tid / kActChunks;
    s_acts[b][token][act_at(token, tid % kActChunks)] = act;
    if (stage % kStages == 0) {
      const int gb = kSingleBuf ? 0 : ((stage / kStages) % 2);
      if (tid < kRows) s_scale[gb][tid] = scale;
      if (tid < kTokens) s_sum[gb][tid] = sum;
    }
  };

  v8i acc[kRowTiles][kTokTiles];
  float total[kRowTiles][kTokTiles][8];
#pragma unroll
  for (int i = 0; i < kRowTiles; ++i)
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[i][j] = v8i{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int l = 0; l < 8; ++l) total[i][j][l] = 0.0F;
    }

  if constexpr (!kSingleBuf) {
    fetch(0);
    commit(0);
    fetch(1);
    for (int stage = 0; stage < stages; ++stage) {
      __syncthreads();
      if (stage + 1 < stages) commit(stage + 1);
      if (stage + 2 < stages) fetch(stage + 2);
      __builtin_amdgcn_sched_barrier(0);
      if constexpr (kSetPrio) __builtin_amdgcn_s_setprio(1);
      v4i a[kRowTiles][2];
#pragma unroll
      for (int i = 0; i < kRowTiles; ++i) {
        const uint4 word = s_codes[stage % 2][wave_row + i * 16 + sub];
        constexpr std::uint32_t kLow = 0x0F0F0F0FU;
        a[i][0] = v4i{int(word.x & kLow), int((word.x >> 4) & kLow),
                      int(word.y & kLow), int((word.y >> 4) & kLow)};
        a[i][1] = v4i{int(word.z & kLow), int((word.z >> 4) & kLow),
                      int(word.w & kLow), int((word.w >> 4) & kLow)};
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        const int token = wave_tok + j * 16 + sub;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint4 q = s_acts[stage % 2][token][act_at(token, h)];
          const v4i b{int(q.x), int(q.y), int(q.z), int(q.w)};
#pragma unroll
          for (int i = 0; i < kRowTiles; ++i)
            acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                false, a[i][h], true, b, acc[i][j], false);
        }
      }
      if constexpr (kSetPrio) __builtin_amdgcn_s_setprio(0);
      if (stage % kStages == kStages - 1) {
        const int g = stage / kStages;
        float token_sum[kTokTiles];
#pragma unroll
        for (int j = 0; j < kTokTiles; ++j)
          token_sum[j] = s_sum[g % 2][wave_tok + j * 16 + sub];
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i)
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const float2 s = s_scale[g % 2][wave_row + i * 16 + 2 * l + half];
#pragma unroll
            for (int j = 0; j < kTokTiles; ++j) {
              total[i][j][l] = fmaf(static_cast<float>(acc[i][j][l]), s.x,
                                    fmaf(token_sum[j], s.y, total[i][j][l]));
              acc[i][j][l] = 0;
            }
          }
      }
    }
  } else {
    fetch(0);
    commit(0);
    for (int stage = 0; stage < stages; ++stage) {
      __syncthreads();
      if (stage + 1 < stages) fetch(stage + 1);
      if constexpr (kSetPrio) __builtin_amdgcn_s_setprio(1);
      v4i a[kRowTiles][2];
#pragma unroll
      for (int i = 0; i < kRowTiles; ++i) {
        const uint4 word = s_codes[0][wave_row + i * 16 + sub];
        constexpr std::uint32_t kLow = 0x0F0F0F0FU;
        a[i][0] = v4i{int(word.x & kLow), int((word.x >> 4) & kLow),
                      int(word.y & kLow), int((word.y >> 4) & kLow)};
        a[i][1] = v4i{int(word.z & kLow), int((word.z >> 4) & kLow),
                      int(word.w & kLow), int((word.w >> 4) & kLow)};
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        const int token = wave_tok + j * 16 + sub;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint4 q = s_acts[0][token][act_at(token, h)];
          const v4i b{int(q.x), int(q.y), int(q.z), int(q.w)};
#pragma unroll
          for (int i = 0; i < kRowTiles; ++i)
            acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                false, a[i][h], true, b, acc[i][j], false);
        }
      }
      if constexpr (kSetPrio) __builtin_amdgcn_s_setprio(0);
      if (stage % kStages == kStages - 1) {
        float token_sum[kTokTiles];
#pragma unroll
        for (int j = 0; j < kTokTiles; ++j)
          token_sum[j] = s_sum[0][wave_tok + j * 16 + sub];
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i)
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            const float2 s = s_scale[0][wave_row + i * 16 + 2 * l + half];
#pragma unroll
            for (int j = 0; j < kTokTiles; ++j) {
              total[i][j][l] = fmaf(static_cast<float>(acc[i][j][l]), s.x,
                                    fmaf(token_sum[j], s.y, total[i][j][l]));
              acc[i][j][l] = 0;
            }
          }
      }
      __syncthreads();
      if (stage + 1 < stages) commit(stage + 1);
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
        const int token = token0 + wave_tok + j * 16;
        const float x_scale = token + sub < batch ? x_scales[token + sub] : 0.0F;
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i)
#pragma unroll
          for (int l = 0; l < 8; ++l)
            out[sub][i * 16 + 2 * l + half] = total[i][j][l] * x_scale;
        __builtin_amdgcn_wave_barrier();
        const int row = first + wave_row + lane;
#pragma unroll
        for (int t = 0; t < 16; ++t)
          if (row < rows && token + t < batch)
            y[std::size_t(token + t) * rows + row] = out[t][lane];
        __builtin_amdgcn_wave_barrier();
      }
    }
    __syncthreads();
  }
}

static void PrintAttrs(const char* name, const void* fn) {
  hipFuncAttributes a{};
  HCheck(hipFuncGetAttributes(&a, fn), name);
  std::printf("attr %-16s regs=%d shared=%zu local=%zu\n",
              name, a.numRegs, a.sharedSizeBytes, a.localSizeBytes);
}

int main() {
  PrintAttrs("base_2buf", (const void*)GemmIu8T<false, false, false>);
  PrintAttrs("base_2buf_prio", (const void*)GemmIu8T<false, false, true>);
  PrintAttrs("swz_2buf", (const void*)GemmIu8T<true, false, false>);
  PrintAttrs("single_buf", (const void*)GemmIu8T<false, true, true>);

  struct Shape { const char* name; int rows; int cols; };
  const Shape shapes[] = {
      {"gate_up", 39936, 6656},
      {"down", 6656, 19968},
      {"qkv_gate", 8704, 6656},
      {"o_proj", 6656, 4096},
  };
  const int batches[] = {256, 352, 512, 1024, 1204, 2048, 2304, 2400, 2560};

  int max_rows = 39936, max_cols = 19968, max_batch = 2560;
  uint4 *d_w, *d_x;
  std::uint16_t *d_sc, *d_off;
  float *d_y, *d_xs, *d_xsc;
  HCheck(hipMalloc(&d_w, std::size_t(max_rows) * (max_cols / 32) * 16), "d_w");
  HCheck(hipMalloc(&d_sc, std::size_t(max_rows) * (max_cols / 256) * 2), "d_sc");
  HCheck(hipMalloc(&d_off, std::size_t(max_rows) * (max_cols / 256) * 2), "d_off");
  HCheck(hipMalloc(&d_x, std::size_t(max_batch) * (max_cols / 16) * 16), "d_x");
  HCheck(hipMalloc(&d_xs, std::size_t(max_batch) * (max_cols / 256) * 4), "d_xs");
  HCheck(hipMalloc(&d_xsc, std::size_t(max_batch) * 4), "d_xsc");
  HCheck(hipMalloc(&d_y, std::size_t(max_batch) * max_rows * 4), "d_y");
  HCheck(hipMemset(d_w, 0x35, std::size_t(max_rows) * (max_cols / 32) * 16), "mw");
  HCheck(hipMemset(d_sc, 0x38, std::size_t(max_rows) * (max_cols / 256) * 2), "msc");
  HCheck(hipMemset(d_off, 0, std::size_t(max_rows) * (max_cols / 256) * 2), "moff");
  HCheck(hipMemset(d_x, 0x02, std::size_t(max_batch) * (max_cols / 16) * 16), "mx");
  HCheck(hipMemset(d_xs, 0, std::size_t(max_batch) * (max_cols / 256) * 4), "mxs");
  HCheck(hipMemset(d_xsc, 0x3c, std::size_t(max_batch) * 4), "mxsc");

  hipEvent_t e0, e1;
  HCheck(hipEventCreate(&e0), "e0");
  HCheck(hipEventCreate(&e1), "e1");

  auto bench = [&](auto fn, int rows, int cols, int batch, int sweep) {
    int rb = (rows + kRows - 1) / kRows;
    int tb = (batch + kTokens - 1) / kTokens;
    int sw = std::min(sweep, tb);
    fn<<<rb * tb, kBlock>>>(d_w, d_sc, d_off, d_y, d_x, d_xs, d_xsc, rows, cols, batch, rb, tb, sw);
    HCheck(hipDeviceSynchronize(), "wu");
    int iters = batch >= 2048 ? 9 : 15;
    std::vector<float> ms(iters);
    for (int i = 0; i < iters; ++i) {
      HCheck(hipEventRecord(e0), "r0");
      fn<<<rb * tb, kBlock>>>(d_w, d_sc, d_off, d_y, d_x, d_xs, d_xsc, rows, cols, batch, rb, tb, sw);
      HCheck(hipEventRecord(e1), "r1");
      HCheck(hipEventSynchronize(e1), "s1");
      HCheck(hipEventElapsedTime(&ms[i], e0, e1), "el");
    }
    std::sort(ms.begin(), ms.end());
    return ms[iters / 2];
  };

  for (const auto& s : shapes) {
    std::printf("\n=== %s (%dx%d) ===\n", s.name, s.rows, s.cols);
    std::printf("%6s  %9s %7s  %9s  %9s  %9s  %9s  %9s  %9s\n",
                "M", "base_s2", "TOPS", "base_s1", "base_s4", "base_s8",
                "prio_s2", "swz_s4", "1buf_s2");
    for (int M : batches) {
      double flops = 2.0 * double(s.rows) * double(s.cols) * double(M);
      float t_b2 = bench(GemmIu8T<false, false, false>, s.rows, s.cols, M, 2);
      float t_b1 = bench(GemmIu8T<false, false, false>, s.rows, s.cols, M, 1);
      float t_b4 = bench(GemmIu8T<false, false, false>, s.rows, s.cols, M, 4);
      float t_b8 = bench(GemmIu8T<false, false, false>, s.rows, s.cols, M, 8);
      float t_pr = bench(GemmIu8T<false, false, true>, s.rows, s.cols, M, 2);
      float t_sw = bench(GemmIu8T<true, false, false>, s.rows, s.cols, M, 4);
      float t_1b = bench(GemmIu8T<false, true, true>, s.rows, s.cols, M, 2);
      std::printf("%6d  %7.3fms %7.2f  %7.3fms  %7.3fms  %7.3fms  %7.3fms  %7.3fms  %7.3fms\n",
                  M, t_b2, flops / (t_b2 * 1e-3) / 1e12, t_b1, t_b4, t_b8, t_pr, t_sw, t_1b);
    }
  }
  return 0;
}
