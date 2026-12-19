"""Served decode benchmark for Muse Glimmer 1.5 on gufo (mecattaf or franzmoca extension).

Starts `gufo serve llm` with the given options, sends each prompt once (non-streamed),
and records server-reported decode/prefill speed, token counts and an output hash.
Prompts 1-3 match franzmoca's tools/check_serving.py so numbers compare to his table.

  python muse_bench.py --gufo EXE --model PATH --label NAME --out FILE.jsonl
                       [--sampling greedy|t1] [--max-tokens 400] -- <extra server args>
"""
import argparse, hashlib, json, subprocess, sys, time, urllib.error, urllib.request

PROMPTS = {
    "code": "Write a Python class for an LRU cache with get, put and a size limit, "
            "with docstrings and a few tests.",
    "maths": "Solve step by step: a train leaves at 9:40 at 84 km/h, another at "
             "10:10 from the same station at 112 km/h. When and where does the "
             "second catch the first?",
    "prose": "Write a short story about a lighthouse keeper who finds a letter.",
    "json": "Return only a JSON array of 12 objects describing fictional employees with "
            "fields id (int), name, department, salary (int), skills (array of 3 strings) "
            "and active (bool).",
    "mlresearch": "Explain how grouped-query attention reduces KV-cache memory, derive the "
                  "memory per token for 32 query heads, 2 KV heads and head_dim 128 in "
                  "bf16, then give a short PyTorch snippet implementing it.",
}
PROMPTS["chat"] = ("What are three practical tips for staying focused when working from home? "
                   "Keep it conversational.")
PROMPTS["mlres2"] = ("Summarize the main idea of speculative decoding for large language models, "
                     "why it is lossless, and what limits its speedup in practice.")
PROMPTS["prefill2k"] = (" ".join(f"Item {i}: the value of parameter p{i} is {i * 37 % 1000}."
                                 for i in range(220))
                        + " Question: what is the value of parameter p17? Answer with the number only.")
MAX_TOKENS = {"prefill2k": 8}
SAMPLING = {"greedy": {"temperature": 0},
            "t1": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": 7}}


class Power:
    """Background Energy Meter sampler (power_sampler.ps1); averages watts over a window."""
    def __init__(self, path):
        import os
        self.path = path
        if os.path.exists(path):
            os.remove(path)
        here = os.path.dirname(os.path.abspath(__file__))
        self.proc = subprocess.Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                                      "-File", os.path.join(here, "power_sampler.ps1"), "-Out", path],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def window(self, start, end):
        rows = []
        try:
            for line in open(self.path):
                t, apu, gpu, cpu = (float(x or 0) for x in line.strip().split(","))
                if start <= t <= end:
                    rows.append((apu, gpu, cpu))
        except FileNotFoundError:
            pass
        if not rows:
            return None
        n = len(rows)
        return {"apu_w": round(sum(r[0] for r in rows) / n / 1000, 1),
                "gpu_w": round(sum(r[1] for r in rows) / n / 1000, 1),
                "cpu_w": round(sum(r[2] for r in rows) / n / 1000, 1), "samples": n}

    def stop(self):
        self.proc.terminate()


def post(url, body, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gufo", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sampling", choices=SAMPLING, default="greedy")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--port", type=int, default=18431)
    ap.add_argument("--prompts", default=",".join(PROMPTS))
    ap.add_argument("--direct", type=int, default=1, help="1 = thinking off (franzmoca's setting)")
    ap.add_argument("--power", type=int, default=0, help="1 = sample Energy Meter watts, report J/token")
    ap.add_argument("extra", nargs="*")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"
    log = open(a.out + f".{a.label}.server.log", "wb")
    power = Power(a.out + f".{a.label}.power.csv") if a.power else None
    idle = None
    if power:
        t_idle = time.time(); time.sleep(10); idle = power.window(t_idle + 2, time.time())
        print(f"idle before load: {idle}", flush=True)
    cmd = [a.gufo, "serve", "llm", "--model", a.model, "--host", "127.0.0.1",
           "--port", str(a.port), "--sessions", "1", *a.extra]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    try:
        while True:
            if proc.poll() is not None:
                sys.exit(f"server exited {proc.returncode}; see {log.name}")
            try:
                urllib.request.urlopen(url + "/v1/models", timeout=2); break
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(0.5)
        load_s = time.time() - t0
        extra = {"chat_template_kwargs": {"enable_thinking": False}} if a.direct else {}
        post(url + "/v1/chat/completions",
             {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8, "temperature": 0}, 600)
        with open(a.out, "a") as f:
            for name in a.prompts.split(","):
                body = {"messages": [{"role": "user", "content": PROMPTS[name]}],
                        "max_tokens": MAX_TOKENS.get(name, a.max_tokens), **SAMPLING[a.sampling], **extra}
                start = time.time()
                r = post(url + "/v1/chat/completions", body, 1800)
                wall = time.time() - start
                u = r.get("usage", {})
                msg = r["choices"][0]["message"]
                text = (msg.get("reasoning_content") or "") + "\x00" + (msg.get("content") or "")
                g = u.get("gufo", {})
                dec = u.get("completion_tokens_per_second")
                if dec is None and g.get("decode_ms"):
                    dec = u["completion_tokens"] / (g["decode_ms"] / 1000)
                row = {"label": a.label, "sampling": a.sampling, "prompt": name,
                       "completion_tokens": u.get("completion_tokens"),
                       "prompt_tokens": u.get("prompt_tokens"),
                       "decode_tps": round(dec, 2) if dec else None,
                       "prefill_tps": u.get("prompt_tokens_per_second"),
                       "wall_s": round(wall, 3), "load_s": round(load_s, 1),
                       "finish": r["choices"][0].get("finish_reason"),
                       "hash": hashlib.sha256(text.encode()).hexdigest()[:16],
                       "usage": u, "args": a.extra, "text": text}
                if power:
                    time.sleep(1.0)  # let the sampler pass the end of the request
                    pw = power.window(start + 0.3, start + wall)
                    row["power"] = pw; row["idle"] = idle
                    if pw and row["completion_tokens"]:
                        row["j_per_tok"] = round(pw["apu_w"] * wall / row["completion_tokens"], 3)
                f.write(json.dumps(row) + "\n"); f.flush()
                print(f"{a.label:24s} {a.sampling:6s} {name:10s} {row['completion_tokens']:>4} tok "
                      f"decode {row['decode_tps']} tok/s  pp {row['prefill_tps'] or 0:.0f}  wall {wall:.1f}s  {row['hash']}"
                      + (f"  APU {row['power']['apu_w']} W GPU {row['power']['gpu_w']} W  {row.get('j_per_tok')} J/tok"
                         if row.get("power") else ""), flush=True)
    finally:
        if power:
            power.stop()
        proc.terminate()
        try: proc.wait(60)
        except subprocess.TimeoutExpired: proc.kill()


if __name__ == "__main__":
    main()
