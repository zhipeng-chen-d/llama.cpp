import json, os, statistics as st

BENCH = os.path.dirname(os.path.abspath(__file__))

MODELS = [
    {
        "key": "qwen35",
        "title": "Qwen3.5-35B-A3B",
        "src": os.path.join(BENCH, "results_task3_qwen35.jsonl"),
        "note": "task3_qwen35",
        "orig": "Qwen3.5-35B-A3B-Q4_K_M.gguf (20.50 GiB)",
        "les": "Qwen3.5-35B-A3B-Q4_K_M.les.gguf (20.50 GiB, expert_bytes=18.12 GiB)",
        "verify": "OK: 653 byte-identical (613 resident tensors + 40 expert regions)",
    },
    {
        "key": "qwen36",
        "title": "Qwen3.6-35B-A3B",
        "src": os.path.join(BENCH, "results_task3_qwen36.jsonl"),
        "note": "task3_qwen36",
        "orig": "Qwen3.6-35B-A3B-Q4_K_M.gguf (19.13 GiB)",
        "les": "Qwen3.6-35B-A3B-Q4_K_M.les.gguf (19.13 GiB, expert_bytes=16.88 GiB)",
        "verify": "OK: 653 byte-identical (613 resident tensors + 40 expert regions)",
    },
]


def fmt(v, nd=2):
    if v is None:
        return "n/a"
    return f"{v:.{nd}f}"


def tri(t, nd=2):
    if t is None or t[0] is None:
        return "n/a"
    return f"{t[0]:.{nd}f} [{t[1]:.{nd}f}, {t[2]:.{nd}f}]"


def stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return (None, None, None)
    return (st.median(vals), min(vals), max(vals))


def load_rows(src, note):
    rows = []
    if not os.path.exists(src):
        return rows
    for line in open(src, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("note") != note or r.get("warmup"):
            continue
        rows.append(r)
    return rows


def build_model(md):
    rows = load_rows(md["src"], md["note"])
    by = {}
    for r in rows:
        by.setdefault((r["case"], r["arm"]), []).append(r)
    cases = [c for c in ("case1", "case2", "case3") if any(k[0] == c for k in by)]
    arms = ["les", "base_plain"]
    lines = []
    lines.append(f"## {md['title']}（qwen35moe）")
    lines.append("")
    lines.append(f"- 原始权重：`{md['orig']}`")
    lines.append(f"- LES 权重：`{md['les']}`")
    lines.append(f"- 转换校验：`{md['verify']}`")
    lines.append("")
    lines.append("| case | arm | rounds | prefill t/s | decode t/s | peak wset MiB | peak pagefile MiB | text sha16 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    summary = {}
    for c in cases:
        for a in arms:
            rs = by.get((c, a), [])
            if not rs:
                continue
            p = stats([r.get("prefill_tps") for r in rs])
            d = stats([r.get("decode_tps") for r in rs])
            w = stats([r.get("peak_wset_mib") for r in rs])
            pf = stats([r.get("peak_pagefile_mib") for r in rs])
            shas = sorted({(r.get("text_sha256") or "")[:16] for r in rs})
            lines.append(
                f"| {c} | {a} | {len(rs)} | {tri(p)} | {tri(d)} | {tri(w, 1)} | {tri(pf, 1)} | {','.join(shas)} |"
            )
            summary[(c, a)] = {
                "n": len(rs),
                "prefill": p,
                "decode": d,
                "wset": w,
                "pagefile": pf,
                "sha": shas,
            }
    lines.append("")
    lines.append("### 配对倍数（LES vs CPU 基线 base_plain，中位数）")
    lines.append("")
    lines.append("| case | prefill 倍数 | decode 倍数 | peak wset 差 MiB | peak pagefile 差 MiB | 输出 sha 一致 |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for c in cases:
        l = summary.get((c, "les"))
        o = summary.get((c, "base_plain"))
        if not l or not o or not l["prefill"][0] or not o["prefill"][0]:
            continue
        pr = l["prefill"][0] / o["prefill"][0]
        dr = (l["decode"][0] / o["decode"][0]) if l["decode"][0] and o["decode"][0] else None
        wd = (l["wset"][0] - o["wset"][0]) if l["wset"][0] is not None and o["wset"][0] is not None else None
        pd = (l["pagefile"][0] - o["pagefile"][0]) if l["pagefile"][0] is not None and o["pagefile"][0] is not None else None
        same = "相同" if l["sha"] == o["sha"] and all(l["sha"]) else ("不同" if l["sha"] != o["sha"] else "n/a")
        lines.append(
            f"| {c} | {pr:.3f}x | {dr:.3f}x | {wd:+.1f} | {pd:+.1f} | {same} |"
            if dr is not None and wd is not None and pd is not None
            else f"| {c} | {pr:.3f}x | n/a | n/a | n/a | {same} |"
        )
    lines.append("")
    lines.append("### 逐轮原始数据（prefill t/s / decode t/s / peak wset MiB / peak pagefile MiB / wall s）")
    lines.append("")
    lines.append("| 轮 | case | arm | prefill | decode | wset | pagefile | wall |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|")
    cnt = {}
    for r in rows:
        c, a = r["case"], r["arm"]
        cnt[(c, a)] = cnt.get((c, a), 0) + 1
        lines.append(
            f"| r{cnt[(c, a)]} | {c} | {a} | {fmt(r.get('prefill_tps'))} | {fmt(r.get('decode_tps'))} | "
            f"{fmt(r.get('peak_wset_mib'), 1)} | {fmt(r.get('peak_pagefile_mib'), 1)} | {fmt(r.get('wall_s'), 1)} |"
        )
    lines.append("")
    return lines, summary


def main():
    out = []
    out.append("# Qwen3.5-35B-A3B / Qwen3.6-35B-A3B · Windows CPU 实测（Task 3）")
    out.append("")
    out.append("- 硬件：AMD Ryzen 9 8940HX (16C/32T)、16 GiB DDR5、RTX 5060 Laptop 8 GB、NVMe SSD、Windows 11 10.0.26300")
    out.append("- LES 臂：`D:\\ai工作区\\llama-les`（`feat/support-les` @ 0e22214 + `src/llama-moe-slot.cpp` Windows 并行 OVERLAPPED ReadFile / FILE_FLAG_NO_BUFFERING 直读适配），MSVC Release CPU；`-nr --moe-slot-bank 256 --moe-decode-window 80 --moe-prefill-resident 32 -t 16 -tb 16 -ngl 0`，env `LLAMA_MOE_DIRECT_IO=1`")
    out.append("- CPU 基线 `base_plain`：官方 commit `15dd768f9` CPU 构建，原始 GGUF，`-nr -t 16 -tb 16 -ngl 0`")
    out.append("- 公共 flags：`-n 128 --ignore-eos --temp 0 -s 42 --fit off -b 512 -ub 512 --perf -lv 4 -st`")
    out.append("- 计存口径：`peak wset` = Windows `PeakWorkingSet64`；`peak pagefile` = `PeakPagefileUsage`（提交峰值）")
    out.append("- 流程：每 case × arm 先 1 次 warmup 不计入，再 3 轮正式测量，奇偶轮反转 arm 顺序，串行单进程；`case1/case2` 输入约 205/69 tokens（`-c 4096`），`case3` 为 3094 tokens 中文长文（`-c 8192`）")
    out.append("- 说明：测试机物理内存仅 16 GiB，模型（约 19~20.5 GiB）大于内存；LES 通过 slot bank + 磁盘流式读取把工作集压在 ~7~8 GiB，base_plain 依赖 mmap 页缓存，峰值工作集约 9 GiB。Qwen3.5 原始 GGUF 为 Q4_K/Q5_K/Q8_0 混合量化（含 7.0 GiB Q5_K 与 1.94 GiB Q8_0），Qwen3.6 为 Q4_K 为主，导致两者绝对速度有差异。")
    out.append("- 备注：Qwen3.5 首轮预实验时本机还有另一 AI 任务占用 CPU/IO，导致 LES 解码出现 1.2~2.5 t/s 的异常退化；待该任务停止后重新完整采集本报告数据。Qwen3.5 case1 的 LES 解码恢复到 3.8 t/s（仍低于 base_plain）；case2/case3 连续长跑时受 16 GiB 内存与持续满载降频影响，解码中位数降至 1.8~2.4 t/s，而更小的 Qwen3.6 受影响较小（4.5~4.6 t/s）。")
    out.append("- 异常处理：Qwen3.6 case3 的 LES 首轮因 CLI 内部本地 HTTP 流连接中断（`Failed to read connection`）未产出 timing，已剔除并补测 1 轮，保持每格 3 轮有效数据；所有有效轮次 LES 与 base_plain 输出文本 sha256 均一致。")
    out.append("")
    for md in MODELS:
        lines, _ = build_model(md)
        out.extend(lines)
    text = "\n".join(out) + "\n"
    dst = os.path.join(BENCH, "RESULTS_WINDOWS_task3.md")
    with open(dst, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
