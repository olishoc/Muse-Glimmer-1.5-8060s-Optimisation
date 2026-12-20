![Muse Glimmer 1.5 · ROG Flow Z13 / Radeon 8060S · 30B INT4 / DFlash-2 / Windows 11](assets/muse-z13.png)

<p align="center">
  <a href="#run-it-on-your-z13"><strong>Run it</strong></a>　·　
  <a href="#benchmarks"><strong>Benchmarks</strong></a>　·　
  <a href="#under-the-hood"><strong>Optimisations</strong></a>　·　
  <a href="#pi-desktop"><strong>Pi Desktop</strong></a>　·　
  <a href="EXPERIMENTAL.md"><strong>Experimental build</strong></a>
</p>

# Muse Glimmer 1.5 on the Radeon 8060S

I wanted to see how fast I could run Meta's 30B model on my Z13 without changing the weights. On a **64 GB ROG Flow Z13** in Balanced mode, I got **59.6 tokens/s writing code**, **62.5 doing maths** and **26.6 chatting**. The interesting part: the faster decoder gave me the same answers, byte for byte, on all seven benchmark prompts.

This is a Windows HIP patch set for [Francesco Moca's Muse extension](https://github.com/franzmoca/muse-glimmer-gufo-extension) running inside [Gufo](https://github.com/gufo-org/gufo). You'll need the upstream source and Meta's weights. There’s no bundled `.exe` or GGUF conversion.

## Benchmarks

**What does a tree buy you?** Both columns use DFlash-2. The first checks one proposed continuation at a time. The second spends the same 16 verification slots checking several possible continuations at once.

| 400-token reply | Chain (tok/s) | Tree (tok/s) | Paired gain |
| :-- | --: | --: | --: |
| Code | 50.0 | **59.6** | +19.5% |
| Maths | 50.7 | **62.5** | +23.4% |
| JSON | 80.1 | **85.5** | +6.6% |
| ML research | 29.2 | **39.5** | +35.2% |
| ML research, second prompt | 24.2 | **32.3** | +31.9% |
| Prose | 20.1 | **25.8** | +27.6% |
| Chat | 20.3 | **26.6** | +27.9% |

JSON was fastest, but research gained the most. If you're mainly chatting, **26.6 tok/s** is the number to look at, not 85.5.

<details>
<summary><strong>Test setup, greedy results and output checks</strong></summary>

Windows 11 · Radeon 8060S (`gfx1151`) · G-Helper Balanced 93 W profile · one session · thinking off. The power profile is not a measurement at the wall. I haven't measured a 128 GB Z13 or confirmed that a 32 GB machine fits.

Sampled runs used `temperature=1.0`, `top_p=0.95`, `top_k=64`, `seed=7`. Runs were interleaved AB/BA with the warm-up discarded. Gains are median paired changes, not ratios of rounded table entries. These are **generation** rates, excluding prompt processing.

| Greedy decoding | Chain (tok/s) | Tree (tok/s) | Paired change |
| :-- | --: | --: | --: |
| Code | 72.2 | 77.8 | +7.8% |
| Maths | 73.3 | 72.9 | −0.6% |
| JSON | 78.1 | 81.2 | +3.0% |
| ML research | 39.1 | 46.6 | +19.1% |
| ML research, second prompt | 32.7 | 37.7 | +17.0% |
| Prose | 21.3 | 26.4 | +23.5% |
| Chat | 30.1 | 33.1 | +10.9% |

For **both** greedy and seeded sampling, all seven tree outputs matched the SHA-256 hashes from the target model running **without** a drafter. A separate stress test passed **11/11** comparisons. On its 12,819-token multi-turn prompt, the tree generated **67.51 tok/s** versus **12.56 tok/s** without drafting. That's a different baseline from the chain above.

[Tree design and paired results](TREE-VERIFY.md) · [Stress tests and precision trade-offs](BENCHMARKS-V02.md) · [A/B runner](scripts/tree_ab.py)

</details>

## Run it on your Z13

**Start with [v0.2.0](https://github.com/olishoc/Muse-Glimmer-1.5-8060s-Optimisation/tree/v0.2.0)** for the tested tree decoder. Use the [experimental snapshot](EXPERIMENTAL.md) if you want to work on load time, draft speed or GPU kernels. Both are complete patches against the same upstream commit. **Pick one; don't stack them.**

1. Get Meta's [30B INT4 model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) and [DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant). Set `MODEL_DIR` to the model folder, with the assistant in `%MODEL_DIR%\assistant`.
2. Follow the [Windows build guide](BUILD-WINDOWS.md) with the [pinned source revisions](UPSTREAM_PIN.txt). The tested toolchain is TheRock ROCm 10.1.0 / Clang 24. Keep its environment local to your build shell.
3. From that Windows **Command Prompt**, launch a single 32K session. This starts with the W4A8 target and leaves the optional W4A4 prefill path off.

```bat
set MUSE_TREE_NODES=15
set MUSE_TREE_SAMPLED=1
set MUSE_PREFILL_W4A4=0
"%BUILD_DIR%\gufo.exe" serve llm ^
  --model "%MODEL_DIR%" --dflash-model "%MODEL_DIR%\assistant" ^
  --speculative dflash2 --served-model-name muse-glimmer ^
  --host 127.0.0.1 --port 18422 --sessions 1 --context 32768 ^
  --cache-ram-bytes off
```

In a second terminal, run `curl.exe http://127.0.0.1:18422/v1/models`. Look for `muse-glimmer`. Point an OpenAI-compatible client at `http://127.0.0.1:18422/v1` or [connect Pi Desktop](#pi-desktop).

## Under the hood

**Why 15 nodes if the GPU checks 16 rows?** One row holds the current token. DFlash-2 gets the other 15 slots. A chain spends them all on a single guess; if the first word is wrong, the rest go to waste. A tree can put a few slots into alternatives near the start.

```text
                          ┌─ cache ── the ── result
Current token ──► We ─────┤
                          ├─ store ── the ── result
                          └─ return ── early
```

The target model still scores its **full vocabulary**. If it picks `store` rather than `cache`, we can keep going down that branch without another pass. Only the winning path enters the KV cache. [How masking, positions and cache compaction work →](TREE-VERIFY.md)

### What changed after v0.2.0?

| Experimental change | What I measured |
| :-- | :-- |
| **Wider GPU staging** — reuse 256 columns of weights per tile instead of 64 | 32-row verification fell from **115.14 to 93.52 ms** in a GPU probe. At 16 rows it fell from 83.35 to 81.43 ms. |
| **Dynamic draft shortlist** — use PCA to pick promising words, plus recent and prompt tokens | With INT4 drafting, fused convolution and tree tuning, a separate seven-prompt run averaged **50.94 vs 49.84 tok/s**. Only the drafter gets a shortlist. |
| **Parallel weight reads and a binary tokenizer cache** | **4.39 s** engine load with a warm cache in a shared-W4A4/Q8 experiment. This excludes the time to generate the first token. |

That 50.94 average includes a **58-token edit at 102.59 tok/s**. It isn't a sustained chat speed or a rerun of the 400-token table. These measurements come from development builds, not a fresh benchmark of every change in the snapshot. [Full results, flags and PCA table builder →](EXPERIMENTAL.md)

> [!WARNING]
> **Keep `MUSE_BATCH_TREE=0` in experimental builds.** Earlier concurrent tree runs produced incorrect text. A kernel fix passed isolated tests, but server-level parity is still unverified. Use the chain fallback for concurrent sessions.

<details>
<summary><strong>Prefill speed, memory cost and tuning switches</strong></summary>

**Prefill** is how fast Muse reads your prompt. The optional W4A4 path in v0.2.0 improved it by **16–28%**, reaching **680 tok/s at 2K** and **652 tok/s at 3.25K**. It can change outputs. Mode 2 also used about **14.5 GiB extra memory** in that build. Start with it off, especially on a 64 GB machine.

| v0.2.0 switch | Default | What to try |
| :-- | :-- | :-- |
| `MUSE_TREE_NODES` | `15` | `0` restores the DFlash-2 chain for an A/B test. |
| `MUSE_TREE_SAMPLED` | `1` | `0` keeps sampled requests on chains. |
| `MUSE_TREE_TEMPERATURE` | `1.0` | Changes how the drafter scores branches, not the target sampling temperature. |
| `MUSE_TREE_STATS` | unset | Any nonempty value logs depth and sibling-rank histograms every 200 trees. Unset it to disable logging. |
| `MUSE_TREE_SHAPE` | unset | `chain` exercises the tree code with a single path for debugging. |
| `MUSE_PREFILL_W4A4` | `0` | `1` for selected projections, `2` to include down projections. Both are potentially lossy. |

Restart Gufo between settings. For the undrafted baseline, remove `--dflash-model` and `--speculative` **and their values**. See the [full flag matrix](BENCHMARKS-V02.md) for calibration, memory and quality tests.

</details>

## Pi Desktop

I use [Universal Agent Desktop](https://github.com/olishoc/Universal-Agent-Desktop), my desktop harness for Pi. In **Settings → Models**, discover the server on port `18422` for a quick chat. For automatic reasoning effort, follow the [Muse profile setup](https://github.com/olishoc/Universal-Agent-Desktop/blob/main/docs/muse-glimmer.md).

| My local profile | Configuration | Use it for |
| :-- | :-- | :-- |
| `swift/muse-glimmer` | Solo · up to 256K configured | One long coding session with tree verification |
| `swift/muse-glimmer-team` | Team · 4 × 32K configured | Parallel agents with the chain fallback |

Those are separate server configurations, not what the 32K command above starts. In my W4A8 desktop smoke test, the first text appeared after **10.54 s** from unloaded and **0.62 s** on a follow-up. Load/Unload controls require a separate local power helper.

## Got a Z13? Try to beat these numbers.

I'd especially like to see results from a **128 GB Z13**. [Open an issue](https://github.com/olishoc/Muse-Glimmer-1.5-8060s-Optimisation/issues) or send a PR with your change, machine, power profile, context depth, patch revision and sampling settings. Show the before/after speed **and** whether the output hashes still match. A slowdown with a good explanation is useful too.

[Benchmark scripts](scripts/) · [Offline tree simulator](tools/tree_sim.py) · [GPU probes](scripts/probe/) · [Upstream pins](UPSTREAM_PIN.txt)

Built on [franzmoca/muse-glimmer-gufo-extension](https://github.com/franzmoca/muse-glimmer-gufo-extension) and [gufo-org/gufo](https://github.com/gufo-org/gufo). [MIT licence](LICENSE) · [Third-party credits](NOTICE). Model weights are not included.
