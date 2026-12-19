"""Paired A/B stats from tree_ab runs: per prompt, median and IQR of tok/s per arm,
and median paired % delta (B vs A) over adjacent pairs. Skips run 0 (warm-up)."""
import json, statistics as st, sys
path, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
rows = [json.loads(l) for l in open(path)]
runs = {}
for r in rows:
    kind, idx = r["label"].rsplit("-", 1)
    runs.setdefault(int(idx), (kind, {}))[1][r["prompt"]] = r
order = sorted(i for i in runs if i > 0)
prompts = list(runs[order[0]][1])
def q(xs):
    xs = sorted(xs); n = len(xs)
    return xs[n // 4], st.median(xs), xs[(3 * n) // 4]
print(f"{'prompt':11s} {a:>18s} {b:>18s}   paired delta median [IQR]   hashes")
for p in prompts:
    va = [runs[i][1][p]["decode_tps"] for i in order if runs[i][0] == a]
    vb = [runs[i][1][p]["decode_tps"] for i in order if runs[i][0] == b]
    # pair each b run with the nearest a run (ABBA order -> adjacent)
    ia = [i for i in order if runs[i][0] == a]; ib = [i for i in order if runs[i][0] == b]
    deltas = []
    for j in ib:
        k = min(ia, key=lambda i: (abs(i - j), i))
        deltas.append(100 * (runs[j][1][p]["decode_tps"] / runs[k][1][p]["decode_tps"] - 1))
    hashes = {runs[i][1][p]["hash"] for i in order}
    la, ma, ua = q(va); lb, mb, ub = q(vb); ld, md, ud = q(deltas)
    print(f"{p:11s} {ma:6.1f} [{la:.1f}-{ua:.1f}] {mb:6.1f} [{lb:.1f}-{ub:.1f}]   {md:+6.1f}% [{ld:+.1f}..{ud:+.1f}]   {len(hashes)} distinct")
