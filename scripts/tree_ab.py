"""Interleaved A/B of chain vs tree verify (env MUSE_TREE_NODES), via muse_bench.py.

Required env vars (or CLI flags via muse_bench.py):
  GUFO_EXE   path to gufo.exe
  MODEL_DIR  path to Muse-Glimmer-1.5-30B-INT4 directory (with assistant/ subdir)
"""
import os, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
out = sys.argv[1]
order = sys.argv[2].split(",")          # e.g. plain,chain,tree,tree,chain
prompts = sys.argv[3] if len(sys.argv) > 3 else "code,maths,json,mlresearch,prose,chat,mlres2"
sampling = sys.argv[4] if len(sys.argv) > 4 else "greedy"
gufo = os.environ.get("GUFO_EXE")
model = os.environ.get("MODEL_DIR")
if not gufo or not model:
    sys.exit("Set GUFO_EXE and MODEL_DIR environment variables.")
assistant = os.environ.get("DFLASH_MODEL_DIR", os.path.join(model, "assistant"))
base = [sys.executable, os.path.join(here, "muse_bench.py"), "--gufo", gufo,
        "--model", model, "--out", out, "--prompts", prompts, "--sampling", sampling]
for i, kind in enumerate(order):
    env = dict(os.environ, MUSE_TREE_STATS="1")
    extra = ["--", "--context", os.environ.get("MUSE_CONTEXT", "65536")]
    if kind != "plain":
        extra += ["--dflash-model", assistant]
    if kind == "chain":
        env["MUSE_TREE_NODES"] = "0"
    elif kind == "treechain":
        env["MUSE_TREE_SHAPE"] = "chain"
    elif kind.startswith("tree"):
        spec = kind[4:]
        nodes, _, temp = spec.partition("t")
        if nodes:
            env["MUSE_TREE_NODES"] = nodes
        if temp:
            env["MUSE_TREE_TEMPERATURE"] = temp
    subprocess.run(base + ["--label", f"{kind}-{i}"] + extra, env=env, check=True)
