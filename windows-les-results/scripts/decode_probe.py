import argparse, json, os, statistics as st, sys, time
import run_bench

BENCH = run_bench.BENCH
LES_MODEL = r"C:\ai-models-archive\minicpm-v-4.7-35b-a3b\MiniCPM-V-4_7-35B-A3B-Q4_K_M.les.gguf"
ORIG_MODEL = r"C:\ai-models-archive\minicpm-v-4.7-35b-a3b\MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf"

CASES = {
    "case1": {"file": os.path.join(BENCH, "case1.txt"), "ctx": 4096},
    "case2": {"file": os.path.join(BENCH, "case2.txt"), "ctx": 4096},
    "case3": {"file": os.path.join(BENCH, "case3.txt"), "ctx": 8192},
}

COMMON = ["--ignore-eos", "--temp", "0", "-s", "42",
          "--fit", "off", "-b", "512", "-ub", "512", "--perf", "-lv", "4", "-st"]


def build(arm, case, n_predict, bank=256, window=80, resident=32, threads=16, tb=16, ng=0):
    c = CASES[case]
    if arm == "les":
        exe = run_bench.LES_EXE
        model = LES_MODEL
        extra = ["-nr", "--moe-slot-bank", str(bank), "--moe-decode-window", str(window),
                 "--moe-prefill-resident", str(resident)]
    elif arm == "base_plain":
        exe = run_bench.BASE_EXE
        model = ORIG_MODEL
        extra = ["-nr"]
    else:
        raise SystemExit("unknown arm " + arm)
    return [exe, "-m", model, "-f", c["file"], "-c", str(c["ctx"]),
            "-t", str(threads), "-tb", str(tb), "-ngl", str(ng),
            "-n", str(n_predict)] + COMMON + extra


CONFIGS = {
    # name: (arm, env overrides / removals, kwargs)
    "les_dir1":   ("les", {"LLAMA_MOE_DIRECT_IO": "1"}, {}),
    "les_auto":   ("les", {"LLAMA_MOE_DIRECT_IO": None, "LLAMA_MOE_F_NOCACHE": None}, {}),
    "les_buf0":   ("les", {"LLAMA_MOE_DIRECT_IO": "0"}, {}),
    "les_win112": ("les", {"LLAMA_MOE_DIRECT_IO": "1"}, {"window": 112}),
    "les_win64":  ("les", {"LLAMA_MOE_DIRECT_IO": "1"}, {"window": 64}),
    "les_win96":  ("les", {"LLAMA_MOE_DIRECT_IO": "1"}, {"window": 96}),
    "les_win128": ("les", {"LLAMA_MOE_DIRECT_IO": "1"}, {"window": 128}),
    "les_nolook": ("les", {"LLAMA_MOE_DIRECT_IO": "1", "LLAMA_MOE_LOOKAHEAD_PREFETCH": "0"}, {}),
    "les_res0":   ("les", {"LLAMA_MOE_DIRECT_IO": "1"}, {"resident": 0}),
    "base_plain": ("base_plain", {}, {}),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", required=True, help="comma separated config names")
    ap.add_argument("--case", default="case1")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--tag", default="decode_probe")
    ap.add_argument("--out", default=os.path.join(BENCH, "results_decode_probe.jsonl"))
    ap.add_argument("--window", type=int, default=80)
    ap.add_argument("--bank", type=int, default=256)
    ap.add_argument("--resident", type=int, default=32)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--save-prefix", default="probe")
    args = ap.parse_args()
    names = args.names.split(",")
    all_rows = []
    for rd in range(0, args.warmup + args.rounds):
        is_warm = rd < args.warmup
        order = names if rd % 2 == 0 else list(reversed(names))
        for name in order:
            arm, env_ovr, kw = CONFIGS[name]
            env = os.environ.copy()
            for k in ("LLAMA_MOE_DIRECT_IO", "LLAMA_MOE_F_NOCACHE"):
                env.pop(k, None)
            for k, v in env_ovr.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = v
            for kv in args.env:
                k, _, v = kv.partition("=")
                env[k] = v
            bkw = {"bank": args.bank, "window": args.window, "resident": args.resident}
            bkw.update(kw)
            cmd = build(arm, args.case, args.n, **bkw)
            idx = rd - args.warmup + 1
            tag = f"{args.save_prefix}_{name}_{args.case}_n{args.n}_{'warm' if is_warm else f'r{idx}'}_{time.strftime('%Y%m%d-%H%M%S')}"
            r = run_bench.run_once(cmd, env, tag, args.timeout)
            r.update({"config": name, "arm": arm, "case": args.case, "warmup": is_warm,
                      "note": args.tag, "n": args.n,
                      "window": bkw["window"], "bank": bkw["bank"], "resident": bkw["resident"],
                      "env_direct_io": env.get("LLAMA_MOE_DIRECT_IO")})
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            all_rows.append(r)
            print(json.dumps({"tag": tag, "config": name, "warm": is_warm,
                              "rc": r["rc"], "pf_tps": r["prefill_tps"], "dec_tps": r["decode_tps"],
                              "dec_tok": r["decode_tokens"], "wall_s": r["wall_s"],
                              "wset": r["peak_wset_mib"], "page": r["peak_pagefile_mib"],
                              "text_sha": (r.get("text_sha256") or "")[:16]}), flush=True)
            if r["rc"] != 0:
                errp = os.path.join(BENCH, "runs", tag + ".stderr.log")
                print("NONZERO RC", r["rc"], open(errp, encoding="utf-8", errors="replace").read()[-2000:], flush=True)
                return 1
    print("DONE")


if __name__ == "__main__":
    raise SystemExit(main())
