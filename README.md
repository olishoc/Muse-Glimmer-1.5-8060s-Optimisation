# Muse-Glimmer-1.5-8060s-Optimisation

Windows 11 + AMD Radeon 8060S (`gfx1151`, ASUS ROG Flow Z13 Balanced 93 W) patches,
diagnostics, and benchmarks for **Meta Muse Glimmer 1.5 30B INT4** with DFlash-2
speculative decoding.

> **Important disambiguation:** This repository targets
> [`franzmoca/muse-glimmer-gufo-extension`](https://github.com/franzmoca/muse-glimmer-gufo-extension)
> (MIT license, Meta's official INT4 safetensors release), **not**
> `mecattaf/muse-glimmer-gufo-extension` listed on `gufo.blog/extensions`.

Exact upstream commits are pinned in [UPSTREAM_PIN.txt](UPSTREAM_PIN.txt).

## v0.1.0 Highlights — Exact B=16 Tree Verify

DFlash-2 outputs a 15 × 16 candidate lattice with pairwise edge scores in a single
draft pass. Replacing single-chain verification with best-first branching tree
verification inside the existing 16-row forward pass improves decode speed by
**+17% to +35%** on prose, ML research, chat, and sampled workloads while staying
**byte-identical** to undrafted decoding (both greedy and seeded sampling).

Measured on Windows 11, Radeon 8060S (`gfx1151`), G-Helper Balanced 93 W,
400-token replies, thinking disabled, interleaved ABBA (warm-up discarded,
median paired delta):

| Prompt | Greedy chain → tree | Delta | Sampled (`T=1, top_p=0.95, top_k=64`) chain → tree | Delta |
| --- | ---: | ---: | ---: | ---: |
| code | 72.2 → 77.8 tok/s | +7.8% | 50.0 → 59.6 tok/s | +19.5% |
| maths | 73.3 → 72.9 tok/s | −0.6% (noise) | 50.7 → 62.5 tok/s | +23.4% |
| json | 78.1 → 81.2 tok/s | +3.0% | 80.1 → 85.5 tok/s | +6.6% |
| ML research | 39.1 → 46.6 tok/s | +19.1% | 29.2 → 39.5 tok/s | +35.2% |
| prose | 21.3 → 26.4 tok/s | +23.5% | 20.1 → 25.8 tok/s | +27.6% |
| chat | 30.1 → 33.1 tok/s | +10.9% | 20.3 → 26.6 tok/s | +27.9% |
| mlres2 | 32.7 → 37.7 tok/s | +17.0% | 24.2 → 32.3 tok/s | +31.9% |

Every output SHA-256 hash matches the no-drafter baseline across all 7 prompts
for both greedy and seeded sampling. See [TREE-VERIFY.md](TREE-VERIFY.md) for the
design, exactness proof, KV-compaction race fix, and offline simulation notes.

## Active Environment Flags (v0.1.0)

Read at server startup and logged once:

| Env var | Default | Description |
| --- | --- | --- |
| `MUSE_TREE_NODES` | `15` | Number of draft nodes in the B=16 tree (`0` restores original chains) |
| `MUSE_TREE_SAMPLED` | `1` (on) | Enable coupled exact tree verification for sampled requests (`0` keeps sampled on chains) |
| `MUSE_TREE_TEMPERATURE` | `1.0` | Scoring temperature for greedy tree expansion |
| `MUSE_TREE_STATS` | `0` | Set to `1` to log accepted depth / sibling-rank histograms every 200 trees |
| `MUSE_TREE_SHAPE` | *(unset)* | Debug: set to `chain` to run a chain shape through the tree code path |

## Known v0.1.0 Limits

- Single-request decode only uses tree verification; batched concurrent sessions automatically stay on chains.
- Image input and >400-token generations have not yet been stress-tested on the Windows tree build.
- `B > 16` requires extending `packed_gemv`'s `kMaxGemvRows = 16` kernel (otherwise it triggers a second weight pass and regresses badly).
- Verified on Windows 11 with ROCm 10.1.0 / clang 24; Linux upstream builds are unaffected when `${GUFO_CLANG_OPTION}` is empty.

## Documentation & Files

- [BUILD-WINDOWS.md](BUILD-WINDOWS.md) — clean build instructions (in-tree extension, ROCm 10.1 / clang 24 notes).
- [TREE-VERIFY.md](TREE-VERIFY.md) — architecture, exactness rules, microbenchmarks, and A/B results.
- [UPSTREAM_PIN.txt](UPSTREAM_PIN.txt) — pinned `franzmoca` and `gufo` commit SHAs.
- `patches/franz-windows-tree-verify.diff` — combined patch against pinned `franzmoca` commit.
- `tools/tree_sim.py` — offline tree-verify simulator over `draft_probe tree` lattice dumps.
- `scripts/` — parameterized Windows build and A/B benchmark scripts.

## Note on Upstreaming to `franzmoca`

If submitting changes upstream to `franzmoca/muse-glimmer-gufo-extension`, split the
patch into three small PRs:
1. Windows / `clang-cl` build fixes only (`${GUFO_CLANG_OPTION}`, OpenMP guard, `extension.json` platform list, test fixture portability).
2. Opt-in tree verification (`MUSE_TREE_NODES`, `MUSE_TREE_SAMPLED`, `MUSE_TREE_STATS`) with the paired A/B table and exactness tests.
3. `tools/tree_sim.py` and `TREE-VERIFY.md`.

## License

MIT — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights are not included.
