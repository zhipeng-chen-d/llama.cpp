import argparse, ctypes, hashlib, json, os, re, subprocess, sys, threading, time
import psutil

ROOT = r"D:\ai工作区"
BENCH = os.path.join(ROOT, "les-bench")
LES_EXE = os.path.join(ROOT, "llama-les", "build", "bin", "llama-cli.exe")
BASE_EXE = os.path.join(ROOT, "llama-les-base", "build", "bin", "llama-cli.exe")
BASE_CUDA_EXE = os.path.join(ROOT, "llama-les-base", "build-cuda", "bin", "llama-cli.exe")
CUDA_DLL_DIRS = [
    os.path.join(ROOT, "cuda-wheels", "nvidia", "cuda_runtime", "bin"),
    os.path.join(ROOT, "cuda-wheels", "nvidia", "cublas", "bin"),
    os.path.join(ROOT, "llama-les-base", "build-cuda", "bin"),
]

CASES = {
    "case1": {"file": os.path.join(BENCH, "case1.txt"), "ctx": 4096},
    "case2": {"file": os.path.join(BENCH, "case2.txt"), "ctx": 4096},
    "case3": {"file": os.path.join(BENCH, "case3.txt"), "ctx": 8192},
}

LES_MODEL = os.path.join(ROOT, "models", "minicpm-v-4.7-35b-a3b", "MiniCPM-V-4_7-35B-A3B-Q4_K_M.les.gguf")
ORIG_MODEL = os.path.join(ROOT, "models", "minicpm-v-4.7-35b-a3b", "MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf")

COMMON = ["-n", "128", "--ignore-eos", "--temp", "0", "-s", "42",
          "--fit", "off", "-b", "512", "-ub", "512", "--perf", "-lv", "4", "-st"]

RE_PREFILL = re.compile(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?([\d.]+)\s*tokens per second")
RE_EVAL = re.compile(r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens\s*\(.*?([\d.]+)\s*tokens per second")
RE_LOAD = re.compile(r"llama_perf_context_print:.*load time\s*=\s*([\d.]+)\s*ms")


def arm_cmd(arm, case, args):
    c = CASES[case]
    ng = args.ngl
    th = args.threads
    tb = args.threads_batch
    if arm == "base_cuda":
        # official moe-cache needs a GPU backend; offload all layers and mirror the
        # author's 4-thread CPU setting (the CPU only feeds the cache/upload path)
        ng = 99
        th = 4
        tb = 4
    if arm == "les":
        exe = LES_EXE
        model = args.les_model or LES_MODEL
        extra = ["-nr", "--moe-slot-bank", str(args.bank), "--moe-decode-window", str(args.window),
                 "--moe-prefill-resident", str(args.resident)]
    elif arm == "base":
        exe = BASE_EXE
        model = args.orig_model or ORIG_MODEL
        extra = ["-nr"]
    elif arm == "base_cache":
        exe = BASE_EXE
        model = args.orig_model or ORIG_MODEL
        extra = ["-nr", "-cmoe", "--moe-cache-mib", str(args.cache_mib), "--moe-cache-cpu-share", "0"]
    elif arm == "base_cuda":
        exe = BASE_CUDA_EXE
        model = args.orig_model or ORIG_MODEL
        # official moe-cache on CUDA is not bit-deterministic across the cache/disk split
        # (greedy tie-breaking can differ when the expert set is routed through host cache);
        # run the author's 4-thread CPU configuration to mirror RESULTS_1225.md.
        extra = ["-nr", "-cmoe", "--moe-cache-mib", str(args.cache_mib), "--moe-cache-cpu-share", "0"]
        if args.cache_fit is not None:
            extra += ["--moe-cache-fit"]
    elif arm == "base_plain":
        exe = BASE_EXE
        model = args.orig_model or ORIG_MODEL
        extra = ["-nr"]
    else:
        raise SystemExit("unknown arm " + arm)
    cmd = [exe, "-m", model, "-f", c["file"], "-c", str(c["ctx"]),
           "-t", str(th), "-tb", str(tb), "-ngl", str(ng)]
    cmd += COMMON + extra
    return cmd


class _Nvml:
    """Minimal NVML reader (ctypes) for total GPU memory used, so CUDA runs report VRAM peak."""
    class _Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    def __init__(self):
        self.lib = None
        self.handles = []
        try:
            lib = None
            for cand in (os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvml.dll"),
                         os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA Corporation", "NVSMI", "nvml.dll")):
                if os.path.exists(cand):
                    lib = ctypes.WinDLL(cand)
                    break
            if lib is None:
                return
            lib.nvmlInit_v2.restype = ctypes.c_int
            if lib.nvmlInit_v2() != 0:
                return
            lib.nvmlDeviceGetCount_v2.argtypes = [ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetCount_v2.restype = ctypes.c_int
            lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
            lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
            lib.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(self._Mem)]
            lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
            n = ctypes.c_uint(0)
            if lib.nvmlDeviceGetCount_v2(ctypes.byref(n)) != 0:
                return
            for i in range(n.value):
                h = ctypes.c_void_p()
                if lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)) == 0:
                    self.handles.append(h)
            self.lib = lib
        except Exception:
            self.lib = None

    def used_mib(self):
        if self.lib is None:
            return None
        total = 0
        try:
            for h in self.handles:
                m = self._Mem()
                if self.lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(m)) == 0:
                    total += int(m.used)
            return round(total / 1048576.0, 1)
        except Exception:
            return None


def run_once(cmd, env, tag, timeout):
    env = env.copy()
    env["PATH"] = ";".join(CUDA_DLL_DIRS) + ";" + env.get("PATH", "")
    out_f = os.path.join(BENCH, "runs", tag + ".stdout.txt")
    err_f = os.path.join(BENCH, "runs", tag + ".stderr.log")
    os.makedirs(os.path.dirname(out_f), exist_ok=True)
    nv = _Nvml()
    gpu_idle = nv.used_mib()
    peak_gpu_used = gpu_idle or 0
    last_gpu_sample = 0.0
    t0 = time.time()
    with open(out_f, "wb") as out, open(err_f, "wb") as err:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=err, env=env,
                             creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        peak_wset = 0
        peak_pagefile = 0
        peak_rss_seen = 0
        proc = psutil.Process(p.pid)
        timed_out = False
        while True:
            rc = p.poll()
            try:
                mi = proc.memory_info()
                peak_wset = max(peak_wset, int(getattr(mi, "peak_wset", 0)))
                peak_pagefile = max(peak_pagefile, int(getattr(mi, "peak_pagefile", 0)))
                peak_rss_seen = max(peak_rss_seen, int(getattr(mi, "rss", 0)))
            except Exception:
                pass
            if time.time() - last_gpu_sample >= 0.25:
                last_gpu_sample = time.time()
                u = nv.used_mib()
                if u is not None:
                    peak_gpu_used = max(peak_gpu_used, u)
            if rc is not None:
                break
            if time.time() - t0 > timeout:
                timed_out = True
                try:
                    p.kill()
                except Exception:
                    pass
                break
            time.sleep(0.1)
        rc = p.wait()
        u = nv.used_mib()
        if u is not None:
            peak_gpu_used = max(peak_gpu_used, u)
    dt = time.time() - t0
    stderr_txt = open(err_f, "r", encoding="utf-8", errors="replace").read()
    mp = RE_PREFILL.search(stderr_txt)
    me = RE_EVAL.search(stderr_txt)
    stdout_bytes = open(out_f, "rb").read()
    sha = hashlib.sha256(stdout_bytes).hexdigest()
    # llama-cli prints a banner (build/model path differ between LES and baseline), then
    # "> <prompt echo><generated text>", a timing footer "[ Prompt: x t/s | ... ]" and a
    # trailing "> ". Hash only the prompt echo + generated text so arms are comparable.
    text = stdout_bytes.decode("utf-8", errors="replace")
    idx = text.find("\n> ")
    if idx >= 0:
        text = text[idx + 3:]
    text = re.sub(r"\[ Prompt: [^\]\n]*\]", "", text)
    text = text.replace("Exiting...", "")
    text = text.rstrip()
    if text.endswith(">"):
        text = text[:-1].rstrip()
    text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {
        "tag": tag,
        "cmd": cmd,
        "rc": rc,
        "timed_out": timed_out,
        "wall_s": round(dt, 2),
        "prefill_tps": float(mp.group(3)) if mp else None,
        "prefill_tokens": int(mp.group(2)) if mp else None,
        "decode_tps": float(me.group(3)) if me else None,
        "decode_tokens": int(me.group(2)) if me else None,
        "peak_wset_mib": round(peak_wset / 1048576, 1),
        "peak_pagefile_mib": round(peak_pagefile / 1048576, 1),
        "gpu_idle_used_mib": gpu_idle,
        "gpu_peak_used_mib": round(peak_gpu_used, 1) if gpu_idle is not None else None,
        "stdout_sha256": sha,
        "text_sha256": text_sha,
        "stdout_bytes": len(stdout_bytes),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--threads-batch", type=int, default=16)
    ap.add_argument("--ngl", type=int, default=0)
    ap.add_argument("--bank", type=int, default=256)
    ap.add_argument("--window", type=int, default=80)
    ap.add_argument("--resident", type=int, default=32)
    ap.add_argument("--cache-mib", type=int, default=4800)
    ap.add_argument("--cache-fit", type=int, default=None)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--les-model", default=None)
    ap.add_argument("--orig-model", default=None)
    ap.add_argument("--out", default=os.path.join(BENCH, "results.jsonl"))
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    env = os.environ.copy()
    for kv in args.env:
        k, _, v = kv.partition("=")
        env[k] = v

    cmd = arm_cmd(args.arm, args.case, args)
    results = []
    for i in range(args.warmup + args.rounds):
        is_warm = i < args.warmup
        tag = f"{args.arm}_{args.case}_{'warm' if is_warm else f'r{i - args.warmup + 1}'}_{int(time.time())}"
        r = run_once(cmd, env, tag, args.timeout)
        r["arm"] = args.arm
        r["case"] = args.case
        r["warmup"] = is_warm
        r["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        r["note"] = args.note
        r["env_extra"] = args.env
        r["args"] = vars(args)
        print(json.dumps({k: r[k] for k in ("tag", "rc", "timed_out", "wall_s", "prefill_tokens", "prefill_tps",
                                             "decode_tokens", "decode_tps", "peak_wset_mib", "peak_pagefile_mib",
                                             "stdout_sha256")}), flush=True)
        if not is_warm:
            results.append(r)
        if r["rc"] != 0:
            print("NONZERO RC:", r["rc"], "stderr tail:", open(os.path.join(BENCH, "runs", tag + ".stderr.log"), encoding="utf-8", errors="replace").read()[-2000:], flush=True)
            break
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
