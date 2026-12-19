"""Offline tree-verify simulator over draft_probe 'tree' lattice dumps.

Replays greedy decoding of each reply round by round: a round drafts at the
current position, verifies some rows, accepts the longest prefix of the true
(greedy) reply contained in the drafted chain/tree, then moves on.
"""
import argparse, heapq, math, struct, sys
import numpy as np

T_DRAFT, T_CPU = 13.85, 2.5


def t_verify(rows, beyond16="linear"):
    if rows <= 16:
        return 77.5 + 6.0 * (rows - 1) / 15
    if beyond16 == "linear":
        return 83.5 + 0.4 * (rows - 16)
    return 83.5 + 77.5 * math.ceil((rows - 16) / 16)  # second weight pass


def load(path):
    out = []
    with open(path, "rb") as f:
        data = f.read()
    o = 0
    def i32():
        nonlocal o
        v = struct.unpack_from("<i", data, o)[0]; o += 4; return v
    while o < len(data):
        assert i32() == 0x54524545
        n = i32(); name = data[o:o + n].decode(); o += n
        block, k, prompt, size = i32(), i32(), i32(), i32()
        toks = np.frombuffer(data, np.int32, size, o); o += size * 4
        npos = i32()
        lat = {}
        for _ in range(npos):
            at = i32()
            c = np.frombuffer(data, np.int32, (block - 1) * k, o).reshape(block - 1, k); o += c.nbytes
            s = np.frombuffer(data, np.float32, (block - 1) * k * k, o).reshape(block - 1, k, k); o += s.nbytes
            lat[at] = (c, s)
        out.append(dict(name=name, block=block, k=k, prompt=prompt, toks=toks, lat=lat))
    return out


def softmax(row, temp=1.0):
    z = (row.astype(np.float64) - row.max()) / temp
    p = np.exp(z)
    return p / p.sum()


def truth_path(c, toks, at):
    """Candidate indices of the true continuation, as long as it stays in the lattice."""
    path = []
    for t in range(c.shape[0]):
        if at + 1 + t >= len(toks):
            break
        hit = np.nonzero(c[t] == toks[at + 1 + t])[0]
        if len(hit) == 0:
            break
        path.append(int(hit[0]))
    return path


def chain(c, s):
    path, conf, prev = [], [], 0
    for t in range(c.shape[0]):
        p = softmax(s[t, prev])
        b = int(p.argmax())
        path.append(b); conf.append(p[b]); prev = b
    return path, conf


def best_first(s, nodes, temp=1.0, max_depth=15):
    """Top-`nodes` paths by drafter path probability (EAGLE-2/Sequoia-style).
    Returns {path tuple: path prob}."""
    tree = {}
    heap = []
    p0 = softmax(s[0, 0], temp)
    for b in range(len(p0)):
        heapq.heappush(heap, (-p0[b], (b,)))
    while heap and len(tree) < nodes:
        negp, path = heapq.heappop(heap)
        tree[path] = -negp
        d = len(path)
        if d < max_depth:
            p = softmax(s[d, path[-1]], temp)
            for b in np.argsort(-p)[:8]:
                heapq.heappush(heap, (negp * p[b], path + (int(b),)))
    return tree


def accepted_tree(tree, truth):
    n = 0
    while n < len(truth) and tuple(truth[:n + 1]) in tree:
        n += 1
    return n


class Calib:
    MID = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.93, 0.97, 0.99]
    def __init__(self):
        self.seen = [16.0] * 12; self.acc = [16.0 * m for m in self.MID]
    @staticmethod
    def bin(c):
        if c < 0.9: return int(max(c, 0) * 10)
        return 9 if c < 0.95 else 10 if c < 0.98 else 11
    def est(self, c):
        b = self.bin(c); return self.acc[b] / self.seen[b]
    def obs(self, c, ok):
        b = self.bin(c); self.seen[b] += 1; self.acc[b] += ok
        if self.seen[b] > 1024: self.seen[b] /= 2; self.acc[b] /= 2


def choose_width(conf, cal, max_rows=16):
    reach, exp, best_w, w = 1.0, 1.0, 0, 0
    best = exp / (T_DRAFT + t_verify(1))
    while w + 1 < max_rows and w < len(conf):
        reach *= cal.est(conf[w]); w += 1; exp += reach
        r = exp / (T_DRAFT + t_verify(1 + w))
        if r > best: best, best_w = r, w
    return best_w


def run(doc, policy, **kw):
    toks, lat, at = doc["toks"], doc["lat"], doc["prompt"]
    cal = kw.get("cal") or Calib()
    tokens = time = rounds = 0.0
    hist = {}
    while at in lat:
        c, s = lat[at]
        truth = truth_path(c, toks, at)
        if policy == "plain":
            acc, rows, draft = 0, 1, 0.0
        elif policy == "chain":
            path, conf = chain(c, s)
            w = kw["width"] if kw.get("width") is not None else choose_width(conf, cal)
            acc = 0
            while acc < min(w, len(truth)) and path[acc] == truth[acc]:
                acc += 1
            for i in range(min(w, acc + 1)):
                cal.obs(conf[i], i < acc)
            rows, draft = 1 + w, T_DRAFT
        elif policy == "tree":
            nodes = kw["nodes"]
            tree = best_first(s, nodes, kw.get("temp", 1.0))
            acc = accepted_tree(tree, truth)
            # which sibling rank was the first token past the greedy chain
            rows, draft = 1 + len(tree), T_DRAFT
        elif policy == "hybrid":
            # chain when its first steps are confident, otherwise a full tree
            path, conf = chain(c, s)
            if np.prod(conf[:kw.get("gate_depth", 4)]) >= kw["gate"]:
                w = 15
                acc = 0
                while acc < min(w, len(truth)) and path[acc] == truth[acc]:
                    acc += 1
                rows = 1 + w
            else:
                tree = best_first(s, kw["nodes"], kw.get("temp", 1.0))
                acc = accepted_tree(tree, truth); rows = 1 + len(tree)
            draft = T_DRAFT
        acc = min(acc, len(toks) - at - 1)
        tokens += 1 + acc
        time += draft + t_verify(rows, kw.get("beyond16", "linear")) + T_CPU
        rounds += 1
        hist[acc] = hist.get(acc, 0) + 1
        at += 1 + acc
    return tokens, time, rounds


def rank_stats(doc):
    """Where the truth sits: per depth, rank of the true child under the true parent."""
    toks, lat = doc["toks"], doc["lat"]
    ranks = np.zeros((15, 17))  # rank 0..15, 16 = absent
    for at, (c, s) in lat.items():
        prev = 0
        for t in range(15):
            if at + 1 + t >= len(toks):
                break
            hit = np.nonzero(c[t] == toks[at + 1 + t])[0]
            if len(hit) == 0:
                ranks[t, 16] += 1; break
            b = int(hit[0]); p = softmax(s[t, prev])
            ranks[t, int((p > p[b]).sum())] += 1
            prev = b
    return ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--ranks", action="store_true")
    a = ap.parse_args()
    docs = load(a.dump)
    cols = [("plain", "plain", {}), ("chain-adapt", "chain", {}), ("chain15", "chain", {"width": 15})]
    for n in (7, 15):
        cols.append((f"tree{n+1}", "tree", {"nodes": n}))
    cols.append(("tree16 t1.5", "tree", {"nodes": 15, "temp": 1.5}))
    for n in (23, 31, 47):
        cols.append((f"tree{n+1}-lin", "tree", {"nodes": n}))
    cols.append(("tree32-2pass", "tree", {"nodes": 31, "beyond16": "step"}))
    cols.append(("hyb16 g.5", "hybrid", {"nodes": 15, "gate": 0.5}))
    print("tok/s (tokens/round)".ljust(14) + "".join(c[0].rjust(14) for c in cols))
    for d in docs:
        line = d["name"].ljust(14)
        for _, pol, kw in cols:
            tk, tm, r = run(d, pol, **kw)
            line += f"{1000*tk/tm:7.1f} ({tk/r:4.2f})".rjust(14)
        print(line)
        if a.ranks:
            rk = rank_stats(d)
            tot = rk.sum(1, keepdims=True); tot[tot == 0] = 1
            for t in range(6):
                print("   depth", t + 1, " ".join(f"{x:.2f}" for x in (rk[t, [0, 1, 2, 3, 4]] / tot[t, 0])),
                      " >=5:", f"{rk[t,5:16].sum()/tot[t,0]:.2f}", " absent:", f"{rk[t,16]/tot[t,0]:.2f}", " n=", int(tot[t,0]))


if __name__ == "__main__":
    main()
