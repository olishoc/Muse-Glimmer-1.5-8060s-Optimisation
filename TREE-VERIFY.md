# Tree Verify for `franzmoca/muse-glimmer-gufo-extension` (Windows, Z13)

Patch: `patches/franz-windows-tree-verify.diff` (against `franzmoca` commit
`ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf`; also includes the Windows-port build
fixes, probe modes, and Windows test fixture port).

## Idea

DFlash-2 already outputs a lattice: 15 positions × 16 candidates + pairwise scores.
Instead of verifying one chain through it, verify the 15 likeliest *paths*
(best-first by drafter path probability) in the same 16-row forward pass. A 16-row
forward costs ~6 ms more than 1 row on `gfx1151`, so filling it with siblings is
nearly free; prose previously truncated its chain to ~6 rows.

For sampled requests, every node at depth `d` shares the sampler's uniform `u_d`,
so each node's likeliest child is the drafter's draw at `u_d` (coupled, weighted by
the sampled calibration), and other children are ranked by drafter probability.
Acceptance checks whether the child equals the exact token the sampler draws, so
output is **byte-identical** to undrafted seeded sampling, not merely
same-distribution.

## Exactness (Byte-Identical to Plain Decode)

- Rows are written to consecutive slots `p0..p0+15`; RoPE uses `p0 + depth` (`PrepareArgs.depth`).
- Each tree row attends a per-row copy of its last 1–2 key tiles laid out exactly
  as the chain of its ancestors would be (`BuildTreeTail`), so the matrix-core sums
  see the same operands in the same positions as a chain → same bits (E4/E8 rules).
- After acceptance, the winning path's K/V (52 target layers + 5 drafter rings) is
  moved to consecutive slots (`CompactKv`). Moves ascend and each source is past its
  destination; one thread owns one component, so in-thread order is race-free.
  (An initial version spread moves across blocks and raced when `path = [0,2,3,...]`;
  fixed and verified with probe + repeated served SHA-256 checks.)
- Verification gates: `draft_probe treeexact` (logits and every layer residual vs
  1-row decode, 640 rows, 108 off the main chain: 0 differ), `executor_test`
  random trees through ring wraps over noise, and served SHA-256 hashes vs
  no-drafter runs across 7 prompts.

## Env Flags (Read at Server Start, Logged Once)

- `MUSE_TREE_NODES` (default `15`; `0` = original chains)
- `MUSE_TREE_SAMPLED` (default `1`; `0` keeps sampled requests on chains)
- `MUSE_TREE_TEMPERATURE` (greedy tree scoring temperature, default `1.0`)
- `MUSE_TREE_STATS=1` logs accepted depth / sibling-rank histograms every 200 trees
- `MUSE_TREE_SHAPE=chain` debug: tree code path with a chain shape

Only single-request decode uses trees; batched sessions keep chains.

## Offline Simulation (`tools/tree_sim.py` over `draft_probe tree` dumps)

Z13 timing model (verify `77.5 + 0.4 ms/row`, draft `13.85 ms`, CPU `2.5 ms`).
Chain-adaptive → tree16 tok/s: code `66.1 → 74.5`, maths `59.8 → 65.4`,
json `82.2 → 86.6`, ML research `40.9 → 47.8`, prose `22.4 → 26.3`,
chat `26.2 → 30.8`, mlres2 `32.8 → 36.8`. `B > 16` needs a second GEMV pass
(`kMaxGemvRows = 16`) and loses badly unless the GEMV kernel is extended past 16 rows.

## Served Results (Z13, G-Helper Balanced 93 W, 400 tokens, thinking off)

Interleaved ABBA, warm-up discarded, paired median delta; every output SHA-256
hash matches the no-drafter run (greedy and sampled `T=1.0, top_p=0.95, top_k=64, seed=7`):

| Prompt | Greedy chain → tree | Delta | Sampled chain → tree | Delta |
| --- | ---: | ---: | ---: | ---: |
| code | 72.2 → 77.8 | +7.8% | 50.0 → 59.6 | +19.5% |
| maths | 73.3 → 72.9 | −0.6% (noise) | 50.7 → 62.5 | +23.4% |
| json | 78.1 → 81.2 | +3.0% | 80.1 → 85.5 | +6.6% |
| ML research | 39.1 → 46.6 | +19.1% | 29.2 → 39.5 | +35.2% |
| prose | 21.3 → 26.4 | +23.5% | 20.1 → 25.8 | +27.6% |
| chat | 30.1 → 33.1 | +10.9% | 20.3 → 26.6 | +27.9% |
| mlres2 | 32.7 → 37.7 | +17.0% | 24.2 → 32.3 | +31.9% |

Cost (`draft_probe treecost`, depth 2048): 16-row forward `83.3–83.7 ms`
consecutive vs `84.0–84.8 ms` with tree tails; compaction `0.13–0.29 ms`.

Other checks (2026-12-19):
- Windows processor boost `0` vs `4`: speed unchanged (~−2..5% J/tok noise on prose/ML, left at `4`).
- `hipMemGetInfo`: 43.9 GiB reported, ~21 GB used, zero spill.
- No rocBLAS/hipBLASLt calls exist in `franzmoca`'s extension.
