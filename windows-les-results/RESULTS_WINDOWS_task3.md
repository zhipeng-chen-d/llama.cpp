# Qwen3.5-35B-A3B / Qwen3.6-35B-A3B · Windows CPU 实测（Task 3）

- 硬件：AMD Ryzen 9 8940HX (16C/32T)、16 GiB DDR5、RTX 5060 Laptop 8 GB、NVMe SSD、Windows 11 10.0.26300
- LES 臂：`D:\ai工作区\llama-les`（`feat/support-les` @ 0e22214 + `src/llama-moe-slot.cpp` Windows 并行 OVERLAPPED ReadFile / FILE_FLAG_NO_BUFFERING 直读适配），MSVC Release CPU；`-nr --moe-slot-bank 256 --moe-decode-window 80 --moe-prefill-resident 32 -t 16 -tb 16 -ngl 0`，env `LLAMA_MOE_DIRECT_IO=1`
- CPU 基线 `base_plain`：官方 commit `15dd768f9` CPU 构建，原始 GGUF，`-nr -t 16 -tb 16 -ngl 0`
- 公共 flags：`-n 128 --ignore-eos --temp 0 -s 42 --fit off -b 512 -ub 512 --perf -lv 4 -st`
- 计存口径：`peak wset` = Windows `PeakWorkingSet64`；`peak pagefile` = `PeakPagefileUsage`（提交峰值）
- 流程：每 case × arm 先 1 次 warmup 不计入，再 3 轮正式测量，奇偶轮反转 arm 顺序，串行单进程；`case1/case2` 输入约 205/69 tokens（`-c 4096`），`case3` 为 3094 tokens 中文长文（`-c 8192`）
- 说明：测试机物理内存仅 16 GiB，模型（约 19~20.5 GiB）大于内存；LES 通过 slot bank + 磁盘流式读取把工作集压在 ~7~8 GiB，base_plain 依赖 mmap 页缓存，峰值工作集约 9 GiB。Qwen3.5 原始 GGUF 为 Q4_K/Q5_K/Q8_0 混合量化（含 7.0 GiB Q5_K 与 1.94 GiB Q8_0），Qwen3.6 为 Q4_K 为主，导致两者绝对速度有差异。
- 备注：Qwen3.5 首轮预实验时本机还有另一 AI 任务占用 CPU/IO，导致 LES 解码出现 1.2~2.5 t/s 的异常退化；待该任务停止后重新完整采集本报告数据。Qwen3.5 case1 的 LES 解码恢复到 3.8 t/s（仍低于 base_plain）；case2/case3 连续长跑时受 16 GiB 内存与持续满载降频影响，解码中位数降至 1.8~2.4 t/s，而更小的 Qwen3.6 受影响较小（4.5~4.6 t/s）。
- 异常处理：Qwen3.6 case3 的 LES 首轮因 CLI 内部本地 HTTP 流连接中断（`Failed to read connection`）未产出 timing，已剔除并补测 1 轮，保持每格 3 轮有效数据；所有有效轮次 LES 与 base_plain 输出文本 sha256 均一致。

## Qwen3.5-35B-A3B（qwen35moe）

- 原始权重：`Qwen3.5-35B-A3B-Q4_K_M.gguf (20.50 GiB)`
- LES 权重：`Qwen3.5-35B-A3B-Q4_K_M.les.gguf (20.50 GiB, expert_bytes=18.12 GiB)`
- 转换校验：`OK: 653 byte-identical (613 resident tensors + 40 expert regions)`

| case | arm | rounds | prefill t/s | decode t/s | peak wset MiB | peak pagefile MiB | text sha16 |
|---|---|---:|---:|---:|---:|---:|---|
| case1 | les | 3 | 34.24 [30.55, 34.60] | 3.84 [3.28, 3.84] | 7118.9 [7023.0, 7695.7] | 8035.5 [8033.9, 8035.6] | 077172d09f66235f |
| case1 | base_plain | 3 | 22.53 [22.50, 23.18] | 5.20 [5.06, 5.37] | 9073.1 [8972.7, 9308.8] | 980.7 [980.5, 981.5] | 077172d09f66235f |
| case2 | les | 3 | 16.36 [16.18, 16.87] | 2.35 [2.21, 3.37] | 7041.9 [6340.9, 7622.0] | 8034.0 [8032.9, 8034.7] | e84c88d28908b661 |
| case2 | base_plain | 3 | 11.56 [10.93, 11.79] | 4.85 [4.79, 5.07] | 9191.7 [9163.7, 9206.9] | 977.8 [977.5, 978.6] | e84c88d28908b661 |
| case3 | les | 3 | 60.72 [60.18, 61.12] | 1.83 [1.60, 2.95] | 8294.5 [8215.4, 8392.9] | 8191.4 [8191.2, 8191.5] | a988d61295d50bc0 |
| case3 | base_plain | 3 | 21.79 [21.08, 23.06] | 5.07 [4.90, 5.08] | 9434.2 [9009.7, 9444.5] | 1134.5 [1134.3, 1135.0] | a988d61295d50bc0 |

### 配对倍数（LES vs CPU 基线 base_plain，中位数）

| case | prefill 倍数 | decode 倍数 | peak wset 差 MiB | peak pagefile 差 MiB | 输出 sha 一致 |
|---|---:|---:|---:|---:|---|
| case1 | 1.520x | 0.738x | -1954.2 | +7054.8 | 相同 |
| case2 | 1.415x | 0.485x | -2149.8 | +7056.2 | 相同 |
| case3 | 2.787x | 0.361x | -1139.7 | +7056.9 | 相同 |

### 逐轮原始数据（prefill t/s / decode t/s / peak wset MiB / peak pagefile MiB / wall s）

| 轮 | case | arm | prefill | decode | wset | pagefile | wall |
|---:|---|---|---:|---:|---:|---:|---:|
| r1 | case1 | les | 34.60 | 3.84 | 7118.9 | 8035.5 | 48.9 |
| r1 | case1 | base_plain | 22.50 | 5.06 | 9073.1 | 980.5 | 45.2 |
| r2 | case1 | base_plain | 22.53 | 5.20 | 8972.7 | 980.7 | 47.9 |
| r2 | case1 | les | 34.24 | 3.28 | 7023.0 | 8035.6 | 53.7 |
| r3 | case1 | les | 30.55 | 3.84 | 7695.7 | 8033.9 | 47.9 |
| r3 | case1 | base_plain | 23.18 | 5.37 | 9308.8 | 981.5 | 43.9 |
| r1 | case2 | les | 16.87 | 3.37 | 7622.0 | 8032.9 | 49.8 |
| r1 | case2 | base_plain | 11.79 | 5.07 | 9206.9 | 977.5 | 47.5 |
| r2 | case2 | base_plain | 11.56 | 4.79 | 9163.7 | 978.6 | 43.4 |
| r2 | case2 | les | 16.18 | 2.21 | 7041.9 | 8034.0 | 70.4 |
| r3 | case2 | les | 16.36 | 2.35 | 6340.9 | 8034.7 | 65.8 |
| r3 | case2 | base_plain | 10.93 | 4.85 | 9191.7 | 977.8 | 43.2 |
| r1 | case3 | les | 61.12 | 1.83 | 8294.5 | 8191.5 | 129.0 |
| r1 | case3 | base_plain | 23.06 | 5.07 | 9434.2 | 1134.3 | 170.6 |
| r2 | case3 | base_plain | 21.79 | 4.90 | 9009.7 | 1135.0 | 178.9 |
| r2 | case3 | les | 60.72 | 1.60 | 8215.4 | 8191.2 | 138.9 |
| r3 | case3 | les | 60.18 | 2.95 | 8392.9 | 8191.4 | 102.8 |
| r3 | case3 | base_plain | 21.08 | 5.08 | 9444.5 | 1134.5 | 183.6 |

## Qwen3.6-35B-A3B（qwen35moe）

- 原始权重：`Qwen3.6-35B-A3B-Q4_K_M.gguf (19.13 GiB)`
- LES 权重：`Qwen3.6-35B-A3B-Q4_K_M.les.gguf (19.13 GiB, expert_bytes=16.88 GiB)`
- 转换校验：`OK: 653 byte-identical (613 resident tensors + 40 expert regions)`

| case | arm | rounds | prefill t/s | decode t/s | peak wset MiB | peak pagefile MiB | text sha16 |
|---|---|---:|---:|---:|---:|---:|---|
| case1 | les | 3 | 36.35 [35.04, 37.15] | 4.51 [3.44, 4.92] | 7700.8 [7351.1, 8074.8] | 7556.6 [7556.4, 7556.9] | 251cb0bcf7c699c6 |
| case1 | base_plain | 3 | 24.04 [23.62, 24.30] | 5.75 [5.59, 5.83] | 9127.9 [9003.9, 9271.1] | 977.9 [977.7, 978.2] | 251cb0bcf7c699c6 |
| case2 | les | 3 | 17.82 [17.81, 18.42] | 4.46 [4.32, 4.62] | 8059.8 [8043.8, 8087.7] | 7556.2 [7555.8, 7556.3] | 978a0bcb0306670e |
| case2 | base_plain | 3 | 12.43 [11.84, 13.20] | 5.53 [3.75, 5.59] | 9068.3 [9052.2, 9142.2] | 975.0 [974.9, 975.8] | 978a0bcb0306670e |
| case3 | les | 3 | 62.10 [47.37, 62.11] | 4.63 [4.57, 5.07] | 8447.9 [8263.3, 8756.9] | 7713.4 [7713.2, 7713.5] | 701e23e194832c9e |
| case3 | base_plain | 3 | 28.33 [25.75, 31.90] | 5.37 [4.98, 5.48] | 11053.6 [10133.7, 11135.8] | 1131.9 [1131.9, 1132.0] | 701e23e194832c9e |

### 配对倍数（LES vs CPU 基线 base_plain，中位数）

| case | prefill 倍数 | decode 倍数 | peak wset 差 MiB | peak pagefile 差 MiB | 输出 sha 一致 |
|---|---:|---:|---:|---:|---|
| case1 | 1.512x | 0.784x | -1427.1 | +6578.7 | 相同 |
| case2 | 1.434x | 0.807x | -1008.5 | +6581.2 | 相同 |
| case3 | 2.192x | 0.862x | -2605.7 | +6581.5 | 相同 |

### 逐轮原始数据（prefill t/s / decode t/s / peak wset MiB / peak pagefile MiB / wall s）

| 轮 | case | arm | prefill | decode | wset | pagefile | wall |
|---:|---|---|---:|---:|---:|---:|---:|
| r1 | case1 | les | 37.15 | 4.51 | 7351.1 | 7556.4 | 41.9 |
| r1 | case1 | base_plain | 23.62 | 5.75 | 9127.9 | 977.7 | 43.1 |
| r2 | case1 | base_plain | 24.30 | 5.59 | 9003.9 | 977.9 | 46.6 |
| r2 | case1 | les | 36.35 | 3.44 | 7700.8 | 7556.6 | 51.3 |
| r3 | case1 | les | 35.04 | 4.92 | 8074.8 | 7556.9 | 40.1 |
| r3 | case1 | base_plain | 24.04 | 5.83 | 9271.1 | 978.2 | 41.4 |
| r1 | case2 | les | 17.82 | 4.62 | 8087.7 | 7556.3 | 39.2 |
| r1 | case2 | base_plain | 11.84 | 3.75 | 9142.2 | 974.9 | 49.8 |
| r2 | case2 | base_plain | 12.43 | 5.59 | 9052.2 | 975.0 | 39.7 |
| r2 | case2 | les | 17.81 | 4.46 | 8043.8 | 7556.2 | 40.2 |
| r3 | case2 | les | 18.42 | 4.32 | 8059.8 | 7555.8 | 40.1 |
| r3 | case2 | base_plain | 13.20 | 5.53 | 9068.3 | 975.8 | 38.9 |
| r1 | case3 | base_plain | 25.75 | 4.98 | 11135.8 | 1131.9 | 157.5 |
| r2 | case3 | base_plain | 28.33 | 5.37 | 11053.6 | 1131.9 | 144.3 |
| r1 | case3 | les | 47.37 | 5.07 | 8756.9 | 7713.4 | 98.3 |
| r2 | case3 | les | 62.10 | 4.63 | 8447.9 | 7713.5 | 84.3 |
| r3 | case3 | base_plain | 31.90 | 5.48 | 10133.7 | 1132.0 | 131.1 |
| r3 | case3 | les | 62.11 | 4.57 | 8263.3 | 7713.2 | 86.0 |

