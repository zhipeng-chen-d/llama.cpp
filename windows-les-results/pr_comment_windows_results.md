### Windows CPU validation summary (Task 1 + Task 3)

Everything below was measured on this PR's branch (`feat/windows-overlapped-io` @ 33d5d05, based on `feat/support-les` @ 0e22214) unless noted. Raw scripts/logs are on my Windows box; I can attach them or push a branch if useful.

**Machine / build**: AMD Ryzen 9 8940HX (16C/32T), 16 GiB DDR5 (model size 19.1–20.5 GiB > RAM), RTX 5060 Laptop 8 GB, NVMe SSD, Windows 11 10.0.26300; MSVC 19.44 Release CPU (`GGML_NATIVE=ON`).

**Common flags**: `-n 128 --ignore-eos --temp 0 -s 42 --fit off -b 512 -ub 512 --perf -lv 4 -st`; `-nr` for all arms. Each cell: 1 warmup (not counted) + 3 measured rounds, alternating arm order, serial single process. Values are median [min, max].

#### 1. MiniCPM-V-4.7-35B-A3B-Q4_K_M (`qwen35moe`)

- `les`: `-nr --moe-slot-bank 256 --moe-decode-window 80 --moe-prefill-resident 32 -t 16 -tb 16 -ngl 0`, env `LLAMA_MOE_DIRECT_IO=1`
- `base_plain`: official commit `15dd768f9` CPU build, original GGUF, `-nr -t 16 -tb 16 -ngl 0`
- `base_cuda`: official `15dd768f9` CUDA build, `-nr -cmoe --moe-cache-mib 4096 --moe-cache-cpu-share 0 -ngl 99 -t 4 -tb 4`, env `LLAMA_MOE_CACHE_DIRECT_IO=1`

| case | arm | prefill t/s | decode t/s | peak wset MiB | peak pagefile MiB | GPU delta MiB | text sha16 |
|---|---|---:|---:|---:|---:|---:|---|
| case1 | les | 39.91 [38.19, 39.91] | 5.80 [5.45, 6.02] | 7592.3 | 8227.5 | 30.4 | 2a7625577ea64599 |
| case1 | base_plain | 26.77 [24.82, 27.09] | 6.92 [6.87, 7.21] | 9458.5 | 979.9 | 21.8 | 2a7625577ea64599 |
| case1 | base_cuda | 46.55 [46.14, 47.21] | 13.51 [13.09, 13.61] | 5155.8 | 7709.2 | 5935.4 | 2a7625577ea64599 |
| case2 | les | 18.15 [18.00, 18.25] | 5.22 [5.05, 5.29] | 7822.9 | 8225.2 | 26.0 | 0bf3a473eabcbd96 |
| case2 | base_plain | 11.48 [11.45, 12.63] | 6.34 [6.11, 6.39] | 9421.3 | 976.5 | 58.4 | 0bf3a473eabcbd96 |
| case2 | base_cuda | 18.45 [18.31, 18.70] | 10.38 [9.12, 10.64] | 5441.1 | 7707.9 | 5911.9 | 909f5e5e2b5680bf |
| case3 | les | 69.61 [65.26, 71.80] | 4.43 [3.31, 5.00] | 7911.7 | 8382.3 | 74.9 | 6b147fb2f65ec4fd |
| case3 | base_plain | 35.92 [21.73, 36.77] | 6.48 [6.16, 6.50] | 9777.3 | 1133.4 | 127.7 | 6b147fb2f65ec4fd |
| case3 | base_cuda | 106.52 [55.53, 123.36] | 14.50 [9.43, 14.94] | 5803.7 | 8038.3 | 6206.0 | 9943810e1c372249 |

Paired medians:

| case | vs base_plain prefill | vs base_plain decode | wset diff MiB | vs base_cuda prefill | vs base_cuda decode | GPU diff MiB |
|---|---:|---:|---:|---:|---:|---:|
| case1 | 1.491x | 0.838x | -1866.2 | 0.857x | 0.429x | -5905.0 |
| case2 | 1.581x | 0.823x | -1598.4 | 0.984x | 0.503x | -5885.9 |
| case3 | 1.938x | 0.684x | -1865.6 | 0.653x | 0.306x | -6131.1 |

case3 prompt was rebuilt to **4124 prefill tokens** to match the Mac `RESULTS_1225.md` count (local Chinese doc prefix ~8100 chars + fixed summary question).

#### 2. Qwen3.5-35B-A3B / Qwen3.6-35B-A3B (`qwen35moe`, Windows CPU only: les vs base_plain)

`les` arm: same flags/env as above (`-t 16 -tb 16 -ngl 0`, `LLAMA_MOE_DIRECT_IO=1`). `base_plain`: official `15dd768f9` CPU build, original GGUF.

**Qwen3.5-35B-A3B** (orig 20.50 GiB, LES 20.50 GiB, expert_bytes 18.12 GiB):

| case | arm | prefill t/s | decode t/s | peak wset MiB | peak pagefile MiB | text sha16 |
|---|---|---:|---:|---:|---:|---|
| case1 | les | 34.24 [30.55, 34.60] | 3.84 [3.28, 3.84] | 7118.9 | 8035.5 | 077172d09f66235f |
| case1 | base_plain | 22.53 [22.50, 23.18] | 5.20 [5.06, 5.37] | 9073.1 | 980.7 | 077172d09f66235f |
| case2 | les | 16.36 [16.18, 16.87] | 2.35 [2.21, 3.37] | 7041.9 | 8034.0 | e84c88d28908b661 |
| case2 | base_plain | 11.56 [10.93, 11.79] | 4.85 [4.79, 5.07] | 9191.7 | 977.8 | e84c88d28908b661 |
| case3 | les | 60.72 [60.18, 61.12] | 1.83 [1.60, 2.95] | 8294.5 | 8191.4 | a988d61295d50bc0 |
| case3 | base_plain | 21.79 [21.08, 23.06] | 5.07 [4.90, 5.08] | 9434.2 | 1134.5 | a988d61295d50bc0 |

Paired (les / base_plain): case1 **1.520x** prefill / 0.738x decode / wset -1954.2 / pagefile +7054.8; case2 **1.415x** / 0.485x / -2149.8 / +7056.2; case3 **2.787x** / 0.361x / -1139.7 / +7056.9.

**Qwen3.6-35B-A3B** (orig 19.13 GiB, LES 19.13 GiB, expert_bytes 16.88 GiB):

| case | arm | prefill t/s | decode t/s | peak wset MiB | peak pagefile MiB | text sha16 |
|---|---|---:|---:|---:|---:|---|
| case1 | les | 36.35 [35.04, 37.15] | 4.51 [3.44, 4.92] | 7700.8 | 7556.6 | 251cb0bcf7c699c6 |
| case1 | base_plain | 24.04 [23.62, 24.30] | 5.75 [5.59, 5.83] | 9127.9 | 977.9 | 251cb0bcf7c699c6 |
| case2 | les | 17.82 [17.81, 18.42] | 4.46 [4.32, 4.62] | 8059.8 | 7556.2 | 978a0bcb0306670e |
| case2 | base_plain | 12.43 [11.84, 13.20] | 5.53 [3.75, 5.59] | 9068.3 | 975.0 | 978a0bcb0306670e |
| case3 | les | 62.10 [47.37, 62.11] | 4.63 [4.57, 5.07] | 8447.9 | 7713.4 | 701e23e194832c9e |
| case3 | base_plain | 28.33 [25.75, 31.90] | 5.37 [4.98, 5.48] | 11053.6 | 1131.9 | 701e23e194832c9e |

Paired (les / base_plain): case1 **1.512x** prefill / 0.784x decode / wset -1427.1 / pagefile +6578.7; case2 **1.434x** / 0.807x / -1008.5 / +6581.2; case3 **2.192x** / 0.862x / -2605.7 / +6581.5. (Task 3 case3 used the original 3092-token `case3.txt`; only the Task 1 MiniCPM case3 was re-run with the 4124-token rebuild.)

#### 3. Conversion: `pack` -> `verify` -> `probe`

`convert_les_gguf.py pack` / `verify` / `probe` on all three models:

| model | arch | layout | layers | n_expert / used | expert_bytes | bytes_per_slot_total | bytes/slot/layer | verify |
|---|---|---|---:|---|---:|---:|---:|---|
| MiniCPM-V-4.7-35B-A3B Q4_K_M (19.71 GiB) | qwen35moe | expert_major_packed v1 | 40 | 256 / 8 | 18.16 GiB | 76185600 | 2039808 | OK: 653 byte-identical (613 resident + 40 expert regions) |
| Qwen3.5-35B-A3B Q4_K_M (20.50 GiB) | qwen35moe | expert_major_packed v1 | 40 | 256 / 8 | 18.12 GiB | 76021760 | 1900544 | OK: 653 byte-identical (613 + 40) |
| Qwen3.6-35B-A3B Q4_K_M (19.13 GiB) | qwen35moe | expert_major_packed v1 | 40 | 256 / 8 | 16.88 GiB | 70778880 | 1769472 | OK: 653 byte-identical (613 + 40) |

#### 4. Correctness

- **LES vs `base_plain`**: generated text sha256 is byte-identical for all 3 cases across all 3 models (MiniCPM + Qwen3.5 + Qwen3.6).
- **`base_cuda`**: identical sha on case1; diverges on case2/case3 (greedy tie-break from GPU vs CPU floating-point reduction order; consistent within its own 3 rounds). Not a LES issue.
- All runs `rc=0`; one Qwen3.6 case3 les round hit a transient local CLI HTTP stream error, was discarded and re-run to keep 3 valid rounds per cell.

#### 5. Limitations / caveats

1. **Windows CPU only.** No LES CUDA path in this branch (awaiting the L3 cache work); Linux/macOS were not touched. So the PR's direct result is against `base_plain` (official CPU mmap baseline).
2. **`base_cuda` is not apples-to-apples with the Mac Track D result.** On this machine the official moe-cache runs with a 4096 MiB cache on a 8 GB RTX 5060 (Mac used 4800 MiB on 16 GB unified memory). It is faster than LES CPU on both prefill and decode (e.g. case3 106.5 / 14.5 vs 69.6 / 4.4 t/s), but it occupies ~6.2 GiB VRAM. On Windows LES currently trades peak speed for zero VRAM and a lower RAM working set (-1.0 to -2.6 GiB wset vs mmap baseline).
3. **LES decode is below the CPU mmap baseline on Windows** (Task 1 0.68–0.84x; Task 3 0.36–0.86x; Mac was 1.04–1.12x). Not yet explained; candidates being tested: `LLAMA_MOE_DIRECT_IO=1` forces unbuffered reads during decode too (page-cache bypass, whereas the auto policy would use page cache for decode), the 128-token decode includes cold decode-window warmup, and the machine has 16 GiB RAM for a 19–20.5 GiB model. I'll post an update once the decode investigation completes.
4. **Memory metrics.** Windows `PeakWorkingSet64` / `PeakPagefileUsage` are not directly comparable to macOS `phys_footprint`. LES has lower peak working set but ~6.5–7.1 GiB higher peak commit (pagefile) than the mmap baseline because the decode window + slot bank are private allocations (decode window 80+8 slots/layer × 40 layers = 6225 MiB + prefill bank).
5. **Noise.** `base_cuda` case3 r3 ran while a VPN client was active (55.5 t/s vs r1/r2 123.4/106.5); medians are reported. An earlier Task 3 preliminary run overlapped with another local AI job and was discarded and fully re-collected.
