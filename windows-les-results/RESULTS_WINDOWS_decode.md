# Windows LES decode 退化排查（MiniCPM-V-4.7-35B-A3B, CPU）

- 硬件/构建：Ryzen 9 8940HX 16C/32T、16 GiB DDR5（模型 19.71 GiB > RAM）、NVMe、Windows 11 10.0.26300；`D:\ai工作区\llama-les`（`feat/windows-overlapped-io` @ 33d5d05，MSVC Release CPU）。
- 目的：Task 1 / Task 3 中 Windows LES 的 decode 低于官方 CPU mmap 基线（0.68~0.84x / 0.36~0.86x），而 Mac `RESULTS_1225.md` 为 1.04~1.12x。定位原因，判断是否与 PR #43 的 Windows I/O 适配有关。
- 脚本：`decode_probe.py`；原始数据：`results_decode_probe_d1.jsonl`、`results_decode_probe_d3.jsonl`；日志：`runs/d1_*`、`runs/d3_*`。

## 1. 实验与结果（case1，MiniCPM-V-4.7 `.les.gguf`，`-t 16 -tb 16 -ngl 0`，warmup 1 不计入）

### d1：输出长度 256 tokens，对比 `LLAMA_MOE_DIRECT_IO` 策略

| config | env | prefill t/s (warm / r1 / r2) | decode t/s (warm / r1 / r2) | decode 中位数 | peak pagefile MiB |
|---|---|---|---:|---:|---:|
| les_dir1 | `LLAMA_MOE_DIRECT_IO=1`（直读） | 38.12 / 37.12 / 37.29 | 6.02 / 5.68 / 5.43 | 5.55 | 8228.3 |
| les_auto | 不设（auto：prefill 直读，decode page cache） | 38.45 / 37.65 / 38.33 | 5.49 / 4.89 / 4.71 | 4.80 | 8210.7 |
| base_plain | 官方 15dd768f9 CPU，原始 GGUF | 25.71 / 23.95 / 29.73 | 7.16 / 7.08 / 7.72 | 7.40 | 979.8 |

（d1 的 prefill 轮值：les_dir1 38.12 / 37.12 / 37.29，中位数 37.20；les_auto 38.45 / 37.65 / 38.33，中位数 37.99；base_plain 25.71 / 23.95 / 29.73，中位数 26.84。）

结论：把 decode 从 128 扩到 256 tokens 后，LES / base_plain 的 decode 比值仍约 0.75x（中位数口径）；page cache 缓冲读（auto / buf0）的 decode 反而比直读更慢（4.80 vs 5.56）。说明 **decode 退化不是 `LLAMA_MOE_DIRECT_IO=1` 造成的，也不是 128 tokens 冷窗口 / 统计窗口造成的**（冷启动只解释几个百分点）。

### d3：输出长度 192 tokens，调参对比（case1）

| config | 说明 | prefill 中位数 t/s | decode 中位数 t/s | decode 轮值 (r1, r2) | peak pagefile MiB |
|---|---|---:|---:|---|---:|
| les_dir1 | 默认：window 80 + K=8，resident 32，lookahead on | 41.17 | **6.19** | 6.20, 6.18 | 8228.1 |
| les_nolook | `LLAMA_MOE_LOOKAHEAD_PREFETCH=0`（K=0） | 30.60 | 6.33 | 6.11, 6.54 | 7627.0 |
| les_res0 | `--moe-prefill-resident 0` | 39.03 | 6.05 | 6.01, 6.09 | 8228.1 |
| les_win64 | `--moe-decode-window 64`（K=8） | 40.02 | 5.79 | 5.66, 5.92 | 7063.5 |
| base_plain | 官方 CPU mmap 基线 | 28.46 | **7.56** | 7.31, 7.82 | 979.6 |

- 关掉 lookahead prefetch 只让 decode 快约 2%，但 prefill 从 40.8 掉到 30.6 t/s（prefill 跨层预取也关掉了），不划算。
- prefill-resident 0/32 对 decode 无影响。
- 缩小 window 到 64 省 1.16 GiB 提交内存，但 decode 慢约 9%。
- 调大 window（96 / 112）在 16 GiB 且桌面还有 ~6 GiB 占用时不可行：窗口 96 时 pagefile 9393 MiB（warmup decode 4.85 t/s），窗口 112 时 pagefile 10558 MiB、可用内存 ~80 MiB，出现明显换页抖动（warmup decode 1.68 t/s）。这两组数据不作正式结论，仅说明内存上限。

## 2. 日志量化：decode 的差距几乎全部来自"同步专家读"

来自 `runs/d1_les_dir1_case1_n256_r1_*.stderr.log`（stable 阶段）：

- decode 每 token 仍有 `miss=22~37`（总请求 320 = 40 层 × 8 专家），即每 token 需从 NVMe 读 `42~68 MiB` 专家数据。
- 每 token 的 `pmgmt`（`process()` 内耗时，主体就是 `install_pending` 同步读）稳定在 **~27 ms/token**（decode #128→#224：`pmgmt` +2618 ms / 96 token ≈ 27.3 ms/token）；抽样日志 `pread_wall=23~53 ms`、`pread_sum=42~98 ms`。
- 性能折算：base_plain decode 132 ms/token（7.67 t/s），les decode 161 ms/token（6.19 t/s），差 ~29 ms/token；LES 扣掉 27 ms 同步读后 ≈ 134 ms/token，与 base_plain 基本持平 → **二者 compute 时间相当，decode 差距 ≈ 同步专家读的 I/O 等待**。
- `lookahead-prefetch`（深度 8、单 worker）在 256 tokens 中 read=3430，约 13 次/token，只覆盖 ~35 次 miss/token 的三分之一左右（skipped=1494 是上一个任务未完成被丢弃）。

## 3. 结论

1. **不是 PR #43 Windows I/O 适配引入的问题**：直读（`LLAMA_MOE_DIRECT_IO=1`）在 Windows 上对 decode 也是最快的选项；缓冲读（page cache）在 16 GiB、模型 > RAM 的机器上更慢。
2. **根因是 LES slot-bank decode 路径的固有代价**：每 token 仍有 22~37 个未命中专家需同步从磁盘读取（约 27~30 ms/token），而官方 CPU 基线通过 mmap 页缓存/缺页由计算线程并发掩盖了这部分时延。在 CPU-only Windows 上 compute 本身二者相当。Mac `RESULTS_1225.md` 的 LES 臂带 `-ngl 99`（Metal GPU 计算），且统一内存/无独立 8 GiB 显存约束，不能直接搬到 Windows CPU-only 场景。
3. **在 16 GiB 机器上没有免费的参数解**：扩大 window 需要更多私有提交内存（80→96/112 会触发换页抖动）；关 lookahead 只让 decode +2% 但 prefill −30%；缩 window 省内存但 decode 更慢。
4. 若要进一步缩小 Windows CPU 的 decode 差距，需要设计层面的改动（例如把 decode miss 读取从逐层 `install_pending` 同步阻塞改为更充分的异步预取/与计算重叠，或多 worker 预取），超出本 PR（Windows I/O 适配）范围；本 PR 的结论仍是 prefill 加速 1.49~1.94x 与更低的峰值工作集。
