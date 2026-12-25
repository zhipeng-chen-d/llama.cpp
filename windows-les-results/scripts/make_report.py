import json, os, statistics as st, sys

BENCH = os.path.dirname(os.path.abspath(__file__))

def med(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return st.median(vals)

def fmt(v, nd=2):
    if v is None:
        return "n/a"
    return f"{v:.{nd}f}"

def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BENCH, "results_matrix_task1.jsonl")
    tag = sys.argv[2] if len(sys.argv) > 2 else "task1"
    rows = []
    for line in open(src, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("note") != tag or r.get("warmup"):
            continue
        rows.append(r)

    by = {}
    for r in rows:
        by.setdefault((r["case"], r["arm"]), []).append(r)
    cases = [c for c in ("case1", "case2", "case3") if any(k[0] == c for k in by)]
    arms = ["les", "base_plain", "base_cuda"]

    lines = []
    lines.append("# MiniCPM-V-4.7-35B-A3B · Windows 实测（Task 1）")
    lines.append("")
    lines.append("- 硬件：AMD Ryzen 9 8940HX (16C/32T)、16 GiB DDR5、RTX 5060 Laptop 8 GB、NVMe SSD、Windows 11 10.0.26300")
    lines.append("- 模型：MiniCPM-V-4_7-35B-A3B-Q4_K_M（原始 19.71 GiB）及 `convert_les_gguf.py pack` 生成的 `.les.gguf`（verify: 653 tensors byte-identical）")
    lines.append("- LES 臂：`D:\\ai工作区\\llama-les`（`feat/windows-overlapped-io` @ 33d5d05，基于 `feat/support-les` @ 0e22214，`src/llama-moe-slot.cpp` Windows 并行 OVERLAPPED ReadFile / FILE_FLAG_NO_BUFFERING 直读适配），MSVC Release CPU；`-nr --moe-slot-bank 256 --moe-decode-window 80 --moe-prefill-resident 32 -t 16 -tb 16 -ngl 0`，env `LLAMA_MOE_DIRECT_IO=1`（对应 macOS 的 `LLAMA_MOE_F_NOCACHE=1`）")
    lines.append("- CPU 基线 `base_plain`：官方 commit `15dd768f9` CPU 构建，原始 GGUF，`-nr -t 16 -tb 16 -ngl 0`")
    lines.append("- GPU 基线 `base_cuda`：官方 commit `15dd768f9` CUDA 构建（官方 `-cmoe` 强制要求 GPU 后端，纯 CPU 会报 `MoE cache requires a GPU backend`），原始 GGUF，`-nr -cmoe --moe-cache-mib 4096 --moe-cache-cpu-share 0 -ngl 99 -t 4 -tb 4`，env `LLAMA_MOE_CACHE_DIRECT_IO=1`（对齐作者 RESULTS_1225.md 的 4 线程配置；8 GB 显存放不下 4800 MiB cache + 全层 offload，故 cache 调至 4096）")
    lines.append("- 公共 flags：`-n 128 --ignore-eos --temp 0 -s 42 --fit off -b 512 -ub 512 --perf -lv 4 -st`（`-st/--single-turn` 即作者命令里的 `-no-cnv`）")
    lines.append("- 计存口径：`peak wset` = Windows `PeakWorkingSet64`；`peak pagefile` = `PeakPagefileUsage`（提交峰值）；`GPU delta` = 运行期间 NVML used 峰值 − 运行前 GPU used 空闲值")
    lines.append("- 流程：每 case × arm 先 1 次 warmup 不计入，再 3 轮正式测量，奇偶轮反转 arm 顺序，串行单进程；`case1/case2` 输入 207/69 tokens（`-c 4096`），`case3` 为本地按宏文档重建的 ~8100 字中文长文（`make_case3.py`，本 tokenizer 下实测 4124 tokens，`-c 8192`，与 Mac 记录的 4124 tokens 对齐）")
    lines.append("- 备注：`case3` 为对齐 Mac 的 4124 tokens 重新生成并重跑（`make_case3.py`，`case3.txt` 8219 字符）；`base_cuda` 的 case3 r3 在开启 VPN 客户端期间运行，prefill 偏低（55.5 t/s），r1/r2 为 123.4/106.5 t/s，表格取中位数")
    lines.append("- decode 退化排查（已更新）：见 `RESULTS_WINDOWS_decode.md`。结论：不是 `LLAMA_MOE_DIRECT_IO=1` 或 128-token 冷窗口导致——`-n 256` 比值仍约 0.75x，decode 缓冲读（auto page cache）更慢（4.80 vs 5.55 t/s）；根因是 LES decode 每 token 仍有 22~37 个专家未命中需同步读盘（~27 ms/token，占总差 ~29 ms/token 的绝大部分），而 base_plain 靠 mmap 页缓存/缺页并发掩盖；LES 扣掉同步读后 compute 与基线相当。关 lookahead 仅 decode +2% 但 prefill −30%，缩 window 省内存但 decode −9%，扩 window 在 16 GiB 桌面占用下触发换页抖动，均不可取")
    lines.append("- 正确性：`les` 与 `base_plain` 三个 case 的生成文本 sha256 完全一致；`base_cuda` 在 case1 一致，case2/case3 因 GPU 与 CPU 的浮点归约顺序不同、贪心解码在近似并列处出现分叉，与其自身 3 轮内一致（并非 LES 正确性问题）")
    lines.append("")
    lines.append("| case | arm | rounds | prefill t/s | decode t/s | peak wset MiB | peak pagefile MiB | GPU delta MiB | text sha16 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
    summary = {}
    for c in cases:
        for a in arms:
            rs = by.get((c, a), [])
            if not rs:
                continue
            def mm(key):
                vs = [r[key] for r in rs if r.get(key) is not None]
                if not vs:
                    return None, None, None
                return st.median(vs), min(vs), max(vs)
            p = mm("prefill_tps"); d = mm("decode_tps"); w = mm("peak_wset_mib"); pf = mm("peak_pagefile_mib")
            gd = []
            for r in rs:
                if r.get("gpu_peak_used_mib") is not None and r.get("gpu_idle_used_mib") is not None:
                    gd.append(max(0.0, r["gpu_peak_used_mib"] - r["gpu_idle_used_mib"]))
            g = (st.median(gd), min(gd), max(gd)) if gd else (None, None, None)
            sha = sorted({r.get("text_sha256", "")[:16] for r in rs})
            tri = lambda t, nd=2: "n/a" if t[0] is None else f"{t[0]:.{nd}f} [{t[1]:.{nd}f}, {t[2]:.{nd}f}]"
            lines.append(f"| {c} | {a} | {len(rs)} | {tri(p)} | {tri(d)} | {tri(w,1)} | {tri(pf,1)} | {tri(g,1)} | {','.join(sha)} |")
            summary[(c, a)] = {"n": len(rs), "prefill": p, "decode": d, "wset": w, "pagefile": pf, "gpu": g, "sha": sha}

    lines.append("")
    lines.append("## 配对倍数（vs CPU 基线 base_plain）")
    lines.append("")
    lines.append("| case | prefill 倍数 | decode 倍数 | peak wset 差 MiB |")
    lines.append("|---|---:|---:|---:|")
    for c in cases:
        l = summary.get((c, "les")); o = summary.get((c, "base_plain"))
        if not l or not o or not l["prefill"][0] or not o["prefill"][0]:
            continue
        pr = l["prefill"][0] / o["prefill"][0]
        dr = l["decode"][0] / o["decode"][0]
        wd = (l["wset"][0] - o["wset"][0]) if l["wset"][0] is not None and o["wset"][0] is not None else None
        lines.append(f"| {c} | {pr:.3f}x | {dr:.3f}x | {wd:+.1f} |" if wd is not None else f"| {c} | {pr:.3f}x | {dr:.3f}x | n/a |")

    lines.append("")
    lines.append("## 配对倍数（vs GPU 官方 moe-cache 基线 base_cuda）")
    lines.append("")
    lines.append("| case | prefill 倍数 | decode 倍数 | peak wset 差 MiB | GPU delta 差 MiB |")
    lines.append("|---|---:|---:|---:|---:|")
    for c in cases:
        l = summary.get((c, "les")); o = summary.get((c, "base_cuda"))
        if not l or not o:
            continue
        pr = l["prefill"][0] / o["prefill"][0] if l["prefill"][0] and o["prefill"][0] else None
        dr = l["decode"][0] / o["decode"][0] if l["decode"][0] and o["decode"][0] else None
        wd = (l["wset"][0] - o["wset"][0]) if l["wset"][0] is not None and o["wset"][0] is not None else None
        gd = (l["gpu"][0] - o["gpu"][0]) if l["gpu"][0] is not None and o["gpu"][0] is not None else None
        f1 = lambda v: f"{v:.3f}x" if v is not None else "n/a"
        f2 = lambda v: f"{v:+.1f}" if v is not None else "n/a"
        lines.append(f"| {c} | {f1(pr)} | {f1(dr)} | {f2(wd)} | {f2(gd)} |")

    lines.append("")
    lines.append("## 逐轮原始数据（prefill t/s / decode t/s / peak wset MiB / peak pagefile MiB / GPU delta MiB）")
    lines.append("")
    lines.append("| 轮 | case | arm | prefill | decode | wset | pagefile | gpu |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|")
    cnt = {}
    for r in rows:
        c, a = r["case"], r["arm"]
        cnt[(c, a)] = cnt.get((c, a), 0) + 1
        g = None
        if r.get("gpu_peak_used_mib") is not None and r.get("gpu_idle_used_mib") is not None:
            g = max(0.0, r["gpu_peak_used_mib"] - r["gpu_idle_used_mib"])
        lines.append(f"| r{cnt[(c,a)]} | {c} | {a} | {fmt(r.get('prefill_tps'))} | {fmt(r.get('decode_tps'))} | {fmt(r.get('peak_wset_mib'),1)} | {fmt(r.get('peak_pagefile_mib'),1)} | {fmt(g,1)} |")

    out = "\n".join(lines) + "\n"
    print(out)
    with open(os.path.join(BENCH, "RESULTS_WINDOWS_task1.md"), "w", encoding="utf-8") as f:
        f.write(out)

if __name__ == "__main__":
    main()
