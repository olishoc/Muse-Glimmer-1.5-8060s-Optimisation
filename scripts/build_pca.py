"""Build a PCA draft lm_head shortlist table from:
  - DFlash-2 hidden state dump (MUSE_DUMP_DRAFT_H)
  - Read-only target lm_head in model-00001-of-00004.safetensors
  - Read-only tokenizer.json merge frequencies

Also reports offline top-16 candidate recall @ K=8192, 16384, 32768!
Keep the calibration dump and derived table private and outside the model directory.
"""
import argparse, collections, json, os, struct, time
from pathlib import Path

import numpy as np

def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)

def read_safetensors_header(path):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen).decode("utf-8"))
    return header, 8 + hlen

def load_dump(path):
    with open(path, "rb") as f:
        header = f.read(16)
        if header != struct.pack("<4I", 0x44483135, 15, 6656, 16):
            raise ValueError("expected Muse DFlash-2 calibration data (15 x 6656, top 16)")
        _, drafts, hidden, topk = struct.unpack("<4I", header)
        rec_bytes = 4 + drafts * topk * 4 + drafts * hidden * 2
        anchors, cands, hs = [], [], []
        while True:
            buf = f.read(rec_bytes)
            if not buf:
                break
            if len(buf) != rec_bytes:
                raise ValueError("truncated dump record; stop the calibration server first")
            off = 0
            a = struct.unpack_from("<i", buf, off)[0]; off += 4
            c = np.frombuffer(buf, dtype=np.int32, count=drafts * topk, offset=off).reshape(drafts, topk).copy(); off += drafts * topk * 4
            h = np.frombuffer(buf, dtype=np.uint16, count=drafts * hidden, offset=off).reshape(drafts, hidden).copy()
            anchors.append(a)
            cands.append(c)
            hs.append(h)
    if not anchors:
        raise ValueError("empty calibration dump")
    return drafts, hidden, topk, np.array(anchors, dtype=np.int32), np.stack(cands), np.stack(hs)

def compute_pca_basis(hs_bf16, rank):
    # hs_bf16: [R, drafts, H]
    H = bf16_to_f32(hs_bf16.reshape(-1, hs_bf16.shape[-1]))
    # q0 = normalized mean(H)
    mean = H.mean(axis=0, dtype=np.float64).astype(np.float32)
    q0 = mean / (np.linalg.norm(mean) + 1e-12)
    # Remove q0 component so u_1..u_{rank-1} are orthogonal to mean direction.
    proj0 = H @ q0
    Hc = H - np.outer(proj0, q0)
    # Fast randomized SVD for top (rank - 1) directions.
    rng = np.random.default_rng(42)
    k = rank - 1
    p = k + 12
    Omega = rng.standard_normal((Hc.shape[1], p), dtype=np.float32)
    Y = Hc @ Omega
    for _ in range(3):
        Q_r, _ = np.linalg.qr(Y, mode="reduced")
        Z = Hc.T @ Q_r
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = Hc @ Qz
    Q_r, _ = np.linalg.qr(Y, mode="reduced")
    B = Q_r.T @ Hc
    _, s, Vt = np.linalg.svd(B, full_matrices=False)
    basis = np.vstack([q0[None, :], Vt[:k, :]])
    # Final QR orthonormalization
    Q, _ = np.linalg.qr(basis.T, mode="reduced")
    Q = Q.T.astype(np.float32)
    # Explained energy ratio
    tot_e = float(np.sum(H.astype(np.float64) ** 2))
    cap_e = float(np.sum((H @ Q.T).astype(np.float64) ** 2))
    print(f"PCA rank={rank}: N={H.shape[0]} D={H.shape[1]} energy_captured={100*cap_e/tot_e:.2f}% top_sv={[round(float(x),1) for x in s[:min(10,len(s))]]}")
    return Q

def project_lm_head(Q, model_dir):
    rank, D = Q.shape
    shard = model_dir / "model-00001-of-00004.safetensors"
    header, base = read_safetensors_header(shard)
    mp = header["lm_head.weight_packed"]
    ms = header["lm_head.weight_scale"]
    mo = header["lm_head.weight_offset"]
    V = ms["shape"][0]
    G = ms["shape"][1]
    assert G * 256 == D, f"unexpected shape {ms['shape']} D={D}"
    assert mp["shape"] == [V, D // 2], f"unexpected packed shape {mp['shape']}"
    print(f"Projecting lm_head [{V}, {D}] (gs=256) onto Q [{rank}, {D}]...")
    t0 = time.perf_counter()
    # Read the full scale and offset tables (~20 MiB total).
    with open(shard, "rb") as f:
        f.seek(base + ms["data_offsets"][0])
        scales = np.frombuffer(f.read(ms["data_offsets"][1] - ms["data_offsets"][0]), dtype=np.float16).reshape(V, G)
        f.seek(base + mo["data_offsets"][0])
        offsets = np.frombuffer(f.read(mo["data_offsets"][1] - mo["data_offsets"][0]), dtype=np.float16).reshape(V, G)
        T = np.empty((rank, V), dtype=np.float16)
        # Dequantize in chunks of 4096 rows to keep peak RAM small.
        chunk = 4096
        f.seek(base + mp["data_offsets"][0])
        for v0 in range(0, V, chunk):
            v1 = min(V, v0 + chunk)
            n = v1 - v0
            raw = np.frombuffer(f.read(n * (D // 2)), dtype=np.uint8).reshape(n, D // 2)
            # Even = low nibble, Odd = high nibble -> unpack to float32 [n, G, 256]
            w = np.empty((n, D), dtype=np.float32)
            w[:, 0::2] = (raw & 0x0F).astype(np.float32)
            w[:, 1::2] = (raw >> 4).astype(np.float32)
            sc = scales[v0:v1].astype(np.float32)[:, :, None]
            off = offsets[v0:v1].astype(np.float32)[:, :, None]
            w = (w.reshape(n, G, 256) + off) * sc
            proj = w.reshape(n, D) @ Q.T  # [n, rank]
            T[:, v0:v1] = proj.T.astype(np.float16)
    print(f"Projected lm_head in {time.perf_counter()-t0:.2f}s; T shape={T.shape} ({T.nbytes/1048576:.2f} MiB)")
    return T, V

def build_core_ids(V, anchors, cands, model_dir, max_core=8192):
    seen = set()
    core = []
    def push(tid):
        tid = int(tid)
        if 0 <= tid < V and tid not in seen and len(core) < max_core:
            seen.add(tid)
            core.append(tid)
    # 1. Byte fallback + Muse specials
    for i in range(256): push(i)
    for i in range(200000, 200100): push(i)
    # 2. Output-frequency calibrated from real DFlash-2 top-16 + anchors (weight top-1 higher)
    freq = collections.Counter()
    for a in anchors:
        freq[int(a)] += 8
    for r in range(cands.shape[0]):
        for d in range(cands.shape[1]):
            for k in range(cands.shape[2]):
                freq[int(cands[r, d, k])] += max(1, 8 - k // 2)
    for tid, _ in freq.most_common(max_core):
        push(tid)
    # 3. Fill remainder using tokenizer.json merges order
    tok_path = model_dir / "tokenizer.json"
    if len(core) < max_core and os.path.exists(tok_path):
        tj = json.load(open(tok_path, encoding="utf-8"))
        vocab = tj["model"]["vocab"]
        for m in tj["model"]["merges"]:
            merged = (m[0] + m[1]) if isinstance(m, list) else m.replace(" ", "", 1)
            tid = vocab.get(merged)
            if tid is not None:
                push(tid)
                if len(core) >= max_core:
                    break
    return np.array(core, dtype=np.int32)

def eval_recall(Q, T, core_ids, anchors, cands, hs_bf16, Ks=(8192, 16384, 32768)):
    Tf = T.astype(np.float32)  # [rank, V]
    R = hs_bf16.shape[0]
    V = T.shape[1]
    # Subsample long calibration runs for the offline recall estimate.
    step = max(1, R // 100)
    print(f"\nOffline recall over {len(range(0, R, step))} sampled rounds (top-1 & top-4 of full-vocab DFlash-2):")
    for K in Ks:
        core_used = core_ids[:K // 4]
        core_set = set(int(x) for x in core_used)
        # Also test static core only
        hits_pca_top1, hits_pca_top4, tot1, tot4 = 0, 0, 0, 0
        hits_core_top1, tot_c = 0, 0
        core_full = set(int(x) for x in core_ids[:K])
        for r in range(0, R, step):
            # Rolling recent window of anchors in this dump
            rec = set(int(x) for x in anchors[max(0, r-48):r+1])
            fixed = core_set | rec
            H = bf16_to_f32(hs_bf16[r])  # [15, D]
            alpha = H @ Q.T  # [15, rank]
            scores = (alpha @ Tf).max(axis=0)  # [V]
            for fid in fixed:
                scores[fid] = 1e9
            top_idx = np.argpartition(scores, -K)[-K:]
            s_set = set(int(x) for x in top_idx)
            for d in range(cands.shape[1]):
                t1 = int(cands[r, d, 0])
                hits_pca_top1 += (t1 in s_set)
                hits_core_top1 += (t1 in core_full)
                tot1 += 1
                tot_c += 1
                for k in range(4):
                    hits_pca_top4 += (int(cands[r, d, k]) in s_set)
                    tot4 += 1
        print(f"  K={K:5d} (core={len(core_used):4d}): PCA+core+recent top1={100*hits_pca_top1/tot1:5.2f}% top4={100*hits_pca_top4/tot4:5.2f}% | core_only top1={100*hits_core_top1/tot_c:5.2f}%")

def write_pca_bin(out_path, Q, T, core_ids):
    rank, hidden = Q.shape
    vocab = T.shape[1]
    with open(out_path, "xb") as f:
        f.write(struct.pack("<4I", 0x50434137, vocab, hidden, rank))
        f.write(Q.astype(np.float32).tobytes())
        f.write(T.astype(np.float16).tobytes())
        f.write(struct.pack("<I", len(core_ids)))
        f.write(core_ids.astype(np.int32).tobytes())
    print(f"Wrote {out_path} ({os.path.getsize(out_path)/1048576:.2f} MiB)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("pca16_draft.bin"))
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    if not 2 <= args.rank <= 32:
        ap.error("rank must be between 2 and 32")
    if not args.eval_only and (args.out.exists() or args.model_dir.resolve() in args.out.resolve().parents):
        ap.error("choose a new output file outside the model directory")
    drafts, hidden, topk, anchors, cands, hs = load_dump(args.dump)
    if len(hs) * drafts < args.rank:
        ap.error("too few calibration rows for the selected rank")
    print(f"Loaded dump: {hs.shape[0]} rounds, drafts={drafts}, hidden={hidden}, topk={topk}")
    Q = compute_pca_basis(hs, args.rank)
    T, V = project_lm_head(Q, args.model_dir)
    core_ids = build_core_ids(V, anchors, cands, args.model_dir, max_core=8192)
    eval_recall(Q, T, core_ids, anchors, cands, hs)
    if not args.eval_only:
        write_pca_bin(args.out, Q, T, core_ids)

if __name__ == "__main__":
    main()
