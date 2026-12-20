# v0.2.0 Results & Engineering Notes (Z13 `gfx1151`, Balanced 93 W)

## Flag Matrix (Logged on Startup)

| Env var | Default | Class | Status / Finding |
| --- | --- | --- | --- |
| `MUSE_TREE_NODES` | `15` (`0` = chain) | Lossless | Live; +17–35% prose/ML/sampled |
| `MUSE_TREE_SAMPLED` | `1` | Lossless | Live; byte-identical seeded sampling |
| `MUSE_TREE_TEMPERATURE` | `1.0` | Lossless | Live; `1.35` + `beta=-0.10` trims greedy rounds 538→520 (−3.3%) |
| `MUSE_TREE_BETA` | `0.0` | Lossless | Live; `-0.10` trimmed greedy rounds on 7/7 prompts (538→527) |
| `MUSE_DRAFT_TEMP_U` | `1.0` | Lossless | Live; divides unary score in `ScoreKernel` |
| `MUSE_DRAFT_LAMBDA` | `1.0` | Lossless | Live; scales bilinear score in `ScoreKernel` |
| `MUSE_SAM_HYBRID` | `0` | Lossless | Live (opt-in); keep OFF by default (`first_pos` SAM hit 9/48 greedy, 0/51 stress) |
| `MUSE_PREFILL_UBATCH` | `2048` | Lossless | Live; `2048` beats `1024` and `512` (565.0 vs 507.6 vs 497.7 tok/s) |
| `MUSE_PREFILL_W4A4` | `0` (`1` sel / `2` +down) | Opt-in lossy | Live; **+16–28% E2E prefill**, 9/9 tools, JSON ✓, LRU ✓, `math_nll` 0.0998 vs 0.1016 |
| `MUSE_TREE_STATS` | `0` | Telemetry | Live |
| `MUSE_PROFILE_PREFILL` | `0` | Telemetry | Live; layer-10 `hipEvent` timing when `=1` |

## Track 1A — Tree Temperature & Depth Bonus (`track1a_ab`)

Exact round counts across 7 prompts (400 tok, SHA-256 identical to `plain`):

- Greedy: `(1.0, 0.0)` = **538** rounds → `(1.0, -0.10)` = **527** (−2.0%, 7/7 prompts improved) → `(1.35, -0.10)` = **520** (−3.3%; chat 43→39 rd / 37.2 tok/s, json 49→46, mlres2 104→98, mlresearch 85→82).
- Sampled `T=1.0, top_p=0.95, top_k=64, seed=7`: `(1.0, 0.0)` = **478** → `(1.0, -0.10)` = **477**.

## Track 1B — `MUSE_SAM_HYBRID=1`

- Dual flat-vector O(1)-amortized `SuffixAutomaton` (`sam_prompt` + `sam_dyn`), prefix-share first, lowest-reach leaf eviction, dynamic slot cap 4 (8 when `match_len >= 6 && ema > 0.5`).
- Byte-identical SHA-256 across all 6 greedy + 3 sampled prompts (`code`, `json`, `prose`, `mlresearch`, `refactor`, `repeat_json`).
- Round counts: `code`/`json`/`prose`/`mlresearch` unchanged (`52`/`49`/`151`/`85`); `refactor` `36→38` greedy (`30→31` sampled), `repeat_json` `29→32` greedy (`31→33` sampled). `first_pos` SAM hit `9/48` greedy, `18/37` sampled, `0/51` in 1,600 stress rounds — keep default `0`.

## Track 1C — Long-Output Stress Gate & UAD Swap-In

- **11/11 SHA-256 exact vs no-drafter decode** (`STRESS_MISMATCHES: []`): 5 × 800-tok greedy + 5 × 800-tok `T=1.0` + 12,819-tok multi-turn prompt (`67.51 tok/s` vs `12.56 tok/s`, **5.37×**).
- **UAD check (`--sessions 2 --context 16384 --cache-disk ...`)**: 3 concurrent streaming requests cleanly ran `batched-w2` chains with zero crash; solo follow-up re-entered 15-draft tree mode; 5-turn tool loop produced zero empty responses with `gufo_prefix_cache_hits_total` climbing `0 → 689 → 1495 → 2325 → 3179`. Note: `gufo` `component-cache-v1` ignores `--cache-disk-staging-bytes` and streams checkpoints of any size through an internal 8 MiB pinned buffer.

## Track 2A — `gfx1151` Prefill Audit (`packed_gemm` W4A8 `iu8`)

Note: upstream `franzmoca/hip/packed_gemm.hip.cpp` is **already W4A8 (`v_wmma_i32_16x16x16_iu8_w32`)**, not BF16.
Standalone exact `128×128` microbench (`scripts/probe/prefill_bench.hip`):

- Flat `29–33.4 TOPS` from `M = 256` to `M = 2560` — **no 32 MiB MALL cliff** and **no `M = 2400` tail bug**.
- `-mcumode`, `sweep ∈ {1,2,4,8}`, row/token swizzle, `s_setprio`, and single-buffered LDS (`16,896 B` vs `24,576 B`) are all within ±2–5% because `184` VGPRs cap occupancy, not LDS.
- Earlier `424 tok/s` served measurement was a **3,252-token** prompt (`2048 + 1204`) under sustained Balanced power droop.
- E2E `MUSE_PREFILL_UBATCH` sweep (2K / 3.25K): `2048` (**565.0 / 526.5 tok/s**) > `1024` (507.6 / 479.8) > `512` (497.7 / 468.4).

## Track 2B — W4A4 `v_wmma_i32_16x16x16_iu4_w32` Prefill (`MUSE_PREFILL_W4A4`)

- Full-matrix CPU verification: **`0/16384` mismatches**; `local=0` (zero scratch spills).
- Burst standalone `128×128` (`wmma_iu4_bench.hip`, incl. online WHT-128 + INT4 quant): `gate_up` **1.73×** (`M=512`), **1.77×** (`M=1024`), **1.84×** (`M=2048`, `52.7 TOPS` vs `28.3`).
- Sustained 52-iter (`iu4_sustain.hip`, Z13 Balanced wall): `iu8` `29.7 → 33.0–35.6 ms` (`30.6–33.0 TOPS`); `iu4` `20.0 → 24.2–25.5 ms` (`42.7–45.0 TOPS`, **1.39–1.40× sustained**).
- Fused `AddNormWht128` + `float4` `Wht128Quant4` + GPU weight rotation at load (+0.1 s for `=1`, +1.0 s for `=2`).
- E2E served quality & speed gate (`w4a4_quality.py`, non-profiled + profiled runs):

| Arm | 2K Prefill | 3.25K Prefill | `p17` (2K/3K) | Math | `math_nll` | JSON | LRU | Tools |
| --- | ---: | ---: | :---: | :---: | ---: | :---: | :---: | :---: |
| `iu8` (`=0`) | 518.5–565.8 | 481.2–526.5 | `629/629` | `11:40 / 168 km` | `0.1016` | ✓ | ✓ | `9/9` |
| `w4a4_sel` (`=1`) | 566.4–616.2 | 510.1–590.1 | `629/629` | `11:40 / 168 km` | `0.1132` | ✓ | ✓ | `9/9` |
| `w4a4_down` (`=2`) | **603.1–680.0** | **578.9–651.6** | `629/629` | `11:40 / 168 km` | **`0.0998`** | ✓ | ✓ | `9/9` |

*(Extra VRAM: `~8.4 GiB` for `=1`, `~14.5 GiB` for `=2`, `0` when `=0`. Balanced 93 W governor caps `iu4` clock ~20–25% lower than `iu8` burst, explaining why `680 tok/s` sits below burst projections.)*

## Remaining / Untested (v0.3 Backlog)

- **Track 3 (`MUSE_BATCH_TREE=1`)**: not yet implemented; crossover verified by `prefill_bench`/`iu4_sustain` (`M=32..48` memory-bound, `M=64..128` compute-bound where `iu4` gains ~40% sustained).
- **Track 4 (`MUSE_NPU_PREFILL=1`)**: XRT SDK headers present, no `C:\iron` venv or `xrt-smi` on `PATH`; not attempted.
- Image input on Windows tree build, >2,048-token generations, full WikiText PPL (only `math_nll` measured), and `MUSE_PREFILL_W4A4=2` in Turbo mode remain untested.
