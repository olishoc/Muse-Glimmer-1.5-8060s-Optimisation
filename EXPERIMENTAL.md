# Muse on the Radeon 8060S: what changed after v0.2

This is a **research snapshot**, not a replacement for [v0.2.0](https://github.com/olishoc/Muse-Glimmer-1.5-8060s-Optimisation/tree/v0.2.0). It targets [franzmoca's MIT-licensed Muse extension](https://github.com/franzmoca/muse-glimmer-gufo-extension) for [Gufo](https://github.com/gufo-org/gufo). Thanks to the upstream authors for the model runtime, Windows engine infrastructure and DFlash-2 support. The patch adds Windows extension support and optimisation experiments for the Z13. It contains neither weights nor prebuilt executables.

## Start with the measured baseline

On my **64 GB** ROG Flow Z13 (Ryzen AI Max+ 395, Radeon 8060S, Windows 11, G-Helper Balanced **93 W**), the biggest reliable improvement was using 16 verification slots for a **tree** instead of a single chain. If the target selects a second-choice token, its descendants may already be verified. A miss still uses the target's token. This is not relaxed acceptance.

The [paired chain/tree results](README.md) are the best starting point: sampled code **50.0 → 59.6**, maths **50.7 → 62.5**, ML research **29.2 → 39.5** and chat **20.3 → 26.6** generated tokens/s. Greedy and seeded outputs were checked against undrafted generation on those prompts. [Longer stress and prefill tests](BENCHMARKS-V02.md) are separate. The power profile is not a wall-power reading. I haven't benchmarked a 128 GB machine.

## What the experimental patch adds

- **Wider GPU staging:** reuse more data per synchronisation in the multi-row matrix-vector kernels. In the verification probe, 16 rows fell from 83.35 to 81.43 ms and 32 from 115.14 to 93.52 ms. The latter is not a 19% end-to-end speedup.
- **Dynamic shortlist for the draft model:** use a small PCA projection plus common, prompt and recent tokens to select candidate rows from the existing head. The target still evaluates all 202,048 tokens. Static truncation lost too many useful code tokens.
- **Faster loading:** parallel reads of cached weight buffers and a binary tokenizer cache. I saw a **4.39 s** engine load on a warm cache in a shared-W4A4/Q8 experiment. That is neither a cold start nor time to first text. With my separate W4A8 [Pi desktop setup](https://github.com/olishoc/Universal-Agent-Desktop/blob/main/docs/muse-glimmer.md), a smoke test took **10.54 s** from unloaded to first visible text and **0.62 s** to first text on a follow-up.

### How much did draft tuning add?

One seven-prompt screen, one warm-up, one session, 32K context, thinking disabled, `temperature=1`, `top_p=0.95`, `top_k=64`, `seed=7`. Values are generated tokens/s, not prompt processing. The tuned arm combined rank 16, shortlist 65,536, INT4 draft, fused convolution, beta −0.10, draft temperature 1.35 and Windows scheduling hints. Both arms used 16 verification rows and a W4A8 target. This is a single screen, not a confidence interval or an isolated estimate of PCA's effect.

| Task | Tree baseline | Tuned tree |
| --- | ---: | ---: |
| Code | 44.66 | 45.58 |
| Maths | 61.27 | 62.78 |
| JSON | 64.32 | 63.99 |
| ML research | 34.14 | 34.02 |
| Chat | 24.08 | 24.26 |
| Prose | 21.88 | 23.39 |
| Short edit (58 tokens) | 98.54 | 102.59 |
| **Unweighted mean** | **49.84** | **50.94** |

The saved 12-hex SHA-256 prefixes of the seven responses matched the tree baseline. This does not prove universal parity. The short edit ran at 116.72 tokens/s with a wider tree, but other tasks slowed down. Different suites, reply lengths and prompt dates explain why these values should not be combined with the earlier 400-token benchmark. The production build used for local testing predates the latest ragged-attention source fix. These numbers are not benchmarks of a fresh build of this exact snapshot.

## Try it separately

1. Follow [BUILD-WINDOWS.md](BUILD-WINDOWS.md) using **only** [franz-windows-experimental.diff](patches/franz-windows-experimental.diff) on the [pinned upstream commit](UPSTREAM_PIN.txt). Use a separate build directory. Patch SHA-256: `dbca9707d9a31fb52ee40726093230a8a664413973ca1f88cfc1d7cf9e54d8bb`.
2. Start in a clean command prompt with no inherited experimental `MUSE_*` settings. Keep the official INT4 model directory read-only. For a single-session comparison, use this starting point:

```bat
set MUSE_TREE_NODES=16
set MUSE_TREE_SAMPLED=1
set MUSE_BATCH_TREE=0
set MUSE_PREFILL_W4A4=0
set MUSE_W4A4_SHARED_WEIGHTS=0
set MUSE_W4A4_DECODE=0
set MUSE_GLOBAL_KV_Q8=0
"%BUILD_DIR%\gufo.exe" serve llm --model "%MODEL_DIR%" --dflash-model "%MODEL_DIR%\assistant" --speculative dflash2 --served-model-name muse-glimmer --host 127.0.0.1 --port 18422 --sessions 1 --context 32768 --cache-ram-bytes off
```

3. Compare against `MUSE_TREE_NODES=0` for a chain and remove the two DFlash options for an undrafted reference. Restart between settings. For cached loading, set `MUSE_LOAD_CACHE` to a new private directory **outside** the weights. Allow tens of GB of disk space. Use a fresh directory when changing weights or builds. Do not share weight caches or read caches from untrusted sources. `--cache-ram-bytes` is a different option.

### Optional: generate your own PCA table

Set `MUSE_DUMP_DRAFT_H` to a **new file path** outside the weights before starting a single-session server with dynamic trimming off. The dump is truncated on startup. Use only non-sensitive calibration text, generate several hundred draft rounds, then stop the server. Unset the dump flag. Keep the dump private: it includes token IDs and hidden states. The builder needs Python 3 and NumPy.

```bat
set MUSE_DUMP_DRAFT_H=
python scripts\build_pca.py --model-dir "%MODEL_DIR%" --dump draft_h_dump.bin --out pca16_draft.bin --rank 16
set "MUSE_VOCABTRIM_PCA=%CD%\pca16_draft.bin"
set MUSE_DRAFT_VOCABTRIM=65536
set MUSE_DRAFT_INT4=1
set MUSE_DRAFT_FUSE_CONV=1
set MUSE_TREE_BETA=-0.10
set MUSE_DRAFT_TEMP_U=1.35
```

Restart the same server. The builder's recall report is in-sample, not a quality test. Use separate prompts to measure acceptance and speed. `MUSE_WIN_PIN` is deliberately omitted from the starter settings.

## Open problems and contributions

- **Concurrent trees:** earlier ragged runs produced incorrect text. A transpose fix passed isolated attention tests, but served end-to-end greedy and seeded parity still needs rechecking. Do not use those old batch numbers or enable `MUSE_BATCH_TREE` for real work.
- **Determinism:** a long rank-32 shortlist run diverged once; subsequent matches do not explain it. A minimal reproducer with first divergent token index would help.
- **Precision:** W4A4 and quantised KV are optional, potentially lossy experiments. Keep them separate from exact verification comparisons.

PRs and reproducible results are welcome, especially on a **128 GB Z13**. Report machine, OS, runtime and commits, power profile, context depth, cache state, sampling settings, accepted tokens per round, round time and output hashes. Please interleave A/B and B/A trials, discard warm-ups, and report the paired median and spread. Keep weights, dumps, private conversations and credentials out of issues and commits.
