import argparse, json, os, sys, time
import run_bench

BENCH = run_bench.BENCH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", required=True, help="comma separated: les,base_cache,base_plain")
    ap.add_argument("--cases", default="case1,case2,case3")
    ap.add_argument("--rounds", type=int, default=5)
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
    ap.add_argument("--env-les", action="append", default=[])
    ap.add_argument("--env-base", action="append", default=[])
    ap.add_argument("--les-model", default=None)
    ap.add_argument("--orig-model", default=None)
    ap.add_argument("--tag", default="matrix")
    ap.add_argument("--out", default=os.path.join(BENCH, "results.jsonl"))
    args = ap.parse_args()
    arms = args.arms.split(",")
    cases = args.cases.split(",")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    def do_run(arm, case, is_warm, idx):
        env = os.environ.copy()
        if arm == "les":
            for kv in args.env_les:
                k, _, v = kv.partition("=")
                env[k] = v
        else:
            for kv in args.env_base:
                k, _, v = kv.partition("=")
                env[k] = v
        cmd = run_bench.arm_cmd(arm, case, args)
        ts = time.strftime("%Y%m%d-%H%M%S")
        tag = f"{args.tag}_{arm}_{case}_{'warm' if is_warm else f'r{idx}'}_{ts}"
        r = run_bench.run_once(cmd, env, tag, args.timeout)
        r.update({"arm": arm, "case": case, "warmup": is_warm, "note": args.tag, "env_extra": args.env_les if arm == "les" else args.env_base, "args": vars(args)})
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(json.dumps({k: r[k] for k in ("tag", "arm", "case", "warmup", "rc", "wall_s", "prefill_tokens", "prefill_tps", "decode_tokens", "decode_tps", "peak_wset_mib", "peak_pagefile_mib", "stdout_sha256")}), flush=True)
        if r["rc"] != 0:
            errp = os.path.join(BENCH, "runs", tag + ".stderr.log")
            print("NONZERO RC", r["rc"], open(errp, encoding="utf-8", errors="replace").read()[-3000:], flush=True)
        return r

    results = []
    for case in cases:
        for arm in arms:
            for w in range(args.warmup):
                do_run(arm, case, True, w + 1)
        for rd in range(1, args.rounds + 1):
            order = arms if rd % 2 == 1 else list(reversed(arms))
            for arm in order:
                r = do_run(arm, case, False, rd)
                results.append(r)
                if r["rc"] != 0:
                    print("ABORTING due to nonzero rc", flush=True)
                    return 1
    print("ALL DONE", len(results), "measured runs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
