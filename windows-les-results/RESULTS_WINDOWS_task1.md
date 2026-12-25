# MiniCPM-V-4.7-35B-A3B · Windows 实测（Task 1）

- 硬件：AMD Ryzen 9 8940HX (16C/32T)、16 GiB DDR5、RTX 5060 Laptop 8 GB、NVMe SSD、Windows 11 10.0.26300
- 模型：MiniCPM-V-4_7-35B-A3B-Q4_K_M（原始 19.71 GiB）及 `convert_les_gguf.py pack` 生成的 `.les.gguf`（verify: 653 tensors byte-identical）
- LES 臂：`D:\ai工作区\llama-les`（`feat/windows-overlapped-io` @ 33d5d05，基于 `feat/support-les` @ 0e22214，`src/llama-moe-slot.cpp` Windows 并行 OVERLAPPED ReadFile / FILE_FLAG_NO_BUFFERING 直读适配），MSVC Release CPU；`-nr --moe-slot-bank 256 --moe-decode-window 80 --moe-prefill-resident 32 -t 16 -tb 16 -ngl 0`，env `LLAMA_MOE_DIRECT_IO=1`（对应 macOS 的 `LLAMA_MOE_F_NOCACHE=1`）
- CPU 基线 `base_plain`：官方 commit `15dd768f9` CPU 构建，原始 GGUF，`-nr -t 16 -tb 16 -ngl 0`
- GPU 基线 `base_cuda`：官方 commit `15dd768f9` CUDA 构建（官方 `-cmoe` 强制要求 GPU 后端，纯 CPU 会报 `MoE cache requires a GPU backend`），原始 GGUF，`-nr -cmoe --moe-cache-mib 4096 --moe-cache-cpu-share 0 -ngl 99 -t 4 -tb 4`，env `LLAMA_MOE_CACHE_DIRECT_IO=1`（对齐作者 RESULTS_1225.md 的 4 线程配置；8 GB 显存放不下 4800 MiB cache + 全层 offload，故 cache 调至 4096）
- 公共 flags：`-n 128 --ignore-eos --temp 0 -s 42 --fit off -b 512 -ub 512 --perf -lv 4 -st`（`-st/--single-turn` 即作者命令里的 `-no-cnv`）
- 计存口径：`peak wset` = Windows `PeakWorkingSet64`；`peak pagefile` = `PeakPagefileUsage`（提交峰值）；`GPU delta` = 运行期间 NVML used 峰值 − 运行前 GPU used 空闲值
- 流程：每 case × arm 先 1 次 warmup 不计入，再 3 轮正式测量，奇偶轮反转 arm 顺序，串行单进程；`case1/case2` 输入 207/69 tokens（`-c 4096`），`case3` 为本地按宏文档重建的 ~8100 字中文长文（`make_case3.py`，本 tokenizer 下实测 4124 tokens，`-c 8192`，与 Mac 记录的 4124 tokens 对齐）
- 备注：`case3` 为对齐 Mac 的 4124 tokens 重新生成并重跑（`make_case3.py`，`case3.txt` 8219 字符）；`base_cuda` 的 case3 r3 在开启 VPN 客户端期间运行，prefill 偏低（55.5 t/s），r1/r2 为 123.4/106.5 t/s，表格取中位数
- decode 退化排查（已更新）：见 `RESULTS_WINDOWS_decode.md`。结论：不是 `LLAMA_MOE_DIRECT_IO=1` 或 128-token 冷窗口导致——`-n 256` 比值仍约 0.75x，decode 缓冲读（auto page cache）更慢（4.80 vs 5.55 t/s）；根因是 LES decode 每 token 仍有 22~37 个专家未命中需同步读盘（~27 ms/token，占总差 ~29 ms/token 的绝大部分），而 base_plain 靠 mmap 页缓存/缺页并发掩盖；LES 扣掉同步读后 compute 与基线相当。关 lookahead 仅 decode +2% 但 prefill −30%，缩 window 省内存但 decode −9%，扩 window 在 16 GiB 桌面占用下触发换页抖动，均不可取
- 正确性：`les` 与 `base_plain` 三个 case 的生成文本 sha256 完全一致；`base_cuda` 在 case1 一致，case2/case3 因 GPU 与 CPU 的浮点归约顺序不同、贪心解码在近似并列处出现分叉，与其自身 3 轮内一致（并非 LES 正确性问题）

| case | arm | rounds | prefill t/s | decode t/s | peak wset MiB | peak pagefile MiB | GPU delta MiB | text sha16 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| case1 | les | 3 | 39.91 [38.19, 39.91] | 5.80 [5.45, 6.02] | 7592.3 [7175.4, 8115.8] | 8227.5 [8226.2, 8228.6] | 30.4 [20.5, 57.1] | 2a7625577ea64599 |
| case1 | base_plain | 3 | 26.77 [24.82, 27.09] | 6.92 [6.87, 7.21] | 9458.5 [8981.9, 10470.9] | 979.9 [979.0, 980.2] | 21.8 [6.4, 105.2] | 2a7625577ea64599 |
| case1 | base_cuda | 3 | 46.55 [46.14, 47.21] | 13.51 [13.09, 13.61] | 5155.8 [4949.3, 5731.7] | 7709.2 [7708.1, 7709.7] | 5935.4 [5925.8, 5959.6] | 2a7625577ea64599 |
| case2 | les | 3 | 18.15 [18.00, 18.25] | 5.22 [5.05, 5.29] | 7822.9 [7813.0, 7827.1] | 8225.2 [8225.1, 8225.4] | 26.0 [19.5, 37.7] | 0bf3a473eabcbd96 |
| case2 | base_plain | 3 | 11.48 [11.45, 12.63] | 6.34 [6.11, 6.39] | 9421.3 [9246.9, 9435.8] | 976.5 [976.2, 978.1] | 58.4 [0.0, 78.4] | 0bf3a473eabcbd96 |
| case2 | base_cuda | 3 | 18.45 [18.31, 18.70] | 10.38 [9.12, 10.64] | 5441.1 [4947.7, 5585.2] | 7707.9 [7707.2, 7708.5] | 5911.9 [5886.2, 5989.1] | 909f5e5e2b5680bf |
| case3 | les | 3 | 69.61 [65.26, 71.80] | 4.43 [3.31, 5.00] | 7911.7 [7819.5, 8163.8] | 8382.3 [8382.0, 8382.4] | 74.9 [46.1, 299.5] | 6b147fb2f65ec4fd |
| case3 | base_plain | 3 | 35.92 [21.73, 36.77] | 6.48 [6.16, 6.50] | 9777.3 [9333.6, 10662.5] | 1133.4 [1133.1, 1133.7] | 127.7 [21.3, 726.8] | 6b147fb2f65ec4fd |
| case3 | base_cuda | 3 | 106.52 [55.53, 123.36] | 14.50 [9.43, 14.94] | 5803.7 [4796.7, 5894.8] | 8038.3 [8036.3, 8039.2] | 6206.0 [6125.3, 6218.6] | 9943810e1c372249 |

## 配对倍数（vs CPU 基线 base_plain）

| case | prefill 倍数 | decode 倍数 | peak wset 差 MiB |
|---|---:|---:|---:|
| case1 | 1.491x | 0.838x | -1866.2 |
| case2 | 1.581x | 0.823x | -1598.4 |
| case3 | 1.938x | 0.684x | -1865.6 |

## 配对倍数（vs GPU 官方 moe-cache 基线 base_cuda）

| case | prefill 倍数 | decode 倍数 | peak wset 差 MiB | GPU delta 差 MiB |
|---|---:|---:|---:|---:|
| case1 | 0.857x | 0.429x | +2436.5 | -5905.0 |
| case2 | 0.984x | 0.503x | +2381.8 | -5885.9 |
| case3 | 0.653x | 0.306x | +2108.0 | -6131.1 |

## 逐轮原始数据（prefill t/s / decode t/s / peak wset MiB / peak pagefile MiB / GPU delta MiB）

| 轮 | case | arm | prefill | decode | wset | pagefile | gpu |
|---:|---|---|---:|---:|---:|---:|---:|
| r1 | case1 | les | 39.91 | 6.02 | 8115.8 | 8227.5 | 57.1 |
| r1 | case1 | base_plain | 26.77 | 6.87 | 10470.9 | 979.0 | 6.4 |
| r1 | case1 | base_cuda | 46.14 | 13.61 | 5731.7 | 7708.1 | 5935.4 |
| r2 | case1 | base_cuda | 47.21 | 13.51 | 5155.8 | 7709.7 | 5925.8 |
| r2 | case1 | base_plain | 24.82 | 7.21 | 9458.5 | 980.2 | 105.2 |
| r2 | case1 | les | 39.91 | 5.80 | 7592.3 | 8228.6 | 30.4 |
| r3 | case1 | les | 38.19 | 5.45 | 7175.4 | 8226.2 | 20.5 |
| r3 | case1 | base_plain | 27.09 | 6.92 | 8981.9 | 979.9 | 21.8 |
| r3 | case1 | base_cuda | 46.55 | 13.09 | 4949.3 | 7709.2 | 5959.6 |
| r1 | case2 | les | 18.00 | 5.05 | 7813.0 | 8225.4 | 19.5 |
| r1 | case2 | base_plain | 12.63 | 6.34 | 9421.3 | 976.2 | 78.4 |
| r1 | case2 | base_cuda | 18.70 | 10.38 | 5441.1 | 7707.2 | 5911.9 |
| r2 | case2 | base_cuda | 18.45 | 9.12 | 4947.7 | 7707.9 | 5989.1 |
| r2 | case2 | base_plain | 11.45 | 6.39 | 9435.8 | 978.1 | 0.0 |
| r2 | case2 | les | 18.25 | 5.22 | 7827.1 | 8225.2 | 26.0 |
| r3 | case2 | les | 18.15 | 5.29 | 7822.9 | 8225.1 | 37.7 |
| r3 | case2 | base_cuda | 18.31 | 10.64 | 5585.2 | 7708.5 | 5886.2 |
| r3 | case2 | base_plain | 11.48 | 6.11 | 9246.9 | 976.5 | 58.4 |
| r1 | case3 | les | 71.80 | 5.00 | 8163.8 | 8382.4 | 74.9 |
| r1 | case3 | base_plain | 36.77 | 6.50 | 9777.3 | 1133.1 | 127.7 |
| r1 | case3 | base_cuda | 123.36 | 14.50 | 5803.7 | 8036.3 | 6218.6 |
| r2 | case3 | base_cuda | 106.52 | 14.94 | 4796.7 | 8038.3 | 6206.0 |
| r2 | case3 | base_plain | 35.92 | 6.16 | 9333.6 | 1133.7 | 21.3 |
| r2 | case3 | les | 69.61 | 3.31 | 7819.5 | 8382.0 | 299.5 |
| r3 | case3 | les | 65.26 | 4.43 | 7911.7 | 8382.3 | 46.1 |
| r3 | case3 | base_plain | 21.73 | 6.48 | 10662.5 | 1133.4 | 726.8 |
| r3 | case3 | base_cuda | 55.53 | 9.43 | 5894.8 | 8039.2 | 6125.3 |
