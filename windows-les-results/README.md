# Windows CPU LES benchmark & verification results

Reference archive for PR [#43](https://github.com/tc-mb/llama.cpp/pull/43) (`feat/windows-overlapped-io` @ `33d5d05`, based on `feat/support-les` @ `0e22214`). This branch is **not** intended for merge; it only mirrors the markdown reports, raw JSONL data, scripts and conversion logs from the Windows test machine so the author can inspect/reproduce.

## Contents

| path | description |
|---|---|
| `RESULTS_WINDOWS_task1.md` | Task 1: MiniCPM-V-4.7-35B-A3B 3-arm matrix (LES / official CPU mmap / official moe-cache CUDA), paired ratios, memory, sha256, decode investigation summary |
| `RESULTS_WINDOWS_task3.md` | Task 3: Qwen3.5-35B-A3B & Qwen3.6-35B-A3B Windows CPU LES vs baseline, pack/verify/probe summary |
| `RESULTS_WINDOWS_decode.md` | Follow-up investigation of the Windows LES decode regression (`-n 256/192`, direct vs buffered I/O, lookahead/window/resident knobs, stderr timing analysis) |
| `raw/` | Per-round raw results as JSONL (each line has command, rc, prefill/decode tokens & t/s, peak working set/pagefile MiB, text sha256) |
| `logs/` | `pack`, `verify`, `probe` output for all 3 models |
| `scripts/` | `run_bench.py`, `run_matrix.py`, `decode_probe.py` (drivers), `make_report*.py` (report generators), `make_case3.py`, `case1/2/3.txt` |
| `pr_comment_windows_results.md`, `pr_comment_decode_followup.md` | Text of the two PR comments (mirrored in the PR discussion) |

## Environment

- Windows 11 (10.0.26300), AMD Ryzen 9 8940HX (16C/32T), 16 GiB DDR5, RTX 5060 Laptop 8 GB, NVMe SSD
- MSVC 19.44 Release CPU build (`GGML_NATIVE=ON`)
- Models (Q4_K_M, `qwen35moe` arch): MiniCPM-V-4.7-35B-A3B, Qwen3.5-35B-A3B, Qwen3.6-35B-A3B. Model path placeholders below: `MODEL_DIR`, original GGUF `ORIG`, packed `LES`.

## Builds

- LES: this PR's branch (`D:\ai工作区\llama-les`, commit `33d5d05`), `build_quick_les.bat` / `build.ps1`
- CPU baseline: official `15dd768f9` CPU build (`D:\ai工作区\llama-les-base\build`)
- CUDA baseline: official `15dd768f9` CUDA build (`D:\ai工作区\llama-les-base\build-cuda`)

## Pack / verify / probe (same official converter for all 3 models)

```powershell
python tools\moe\convert_les_gguf.py pack   --model ORIG --out LES
python tools\moe\convert_les_gguf.py verify --model ORIG --packed LES
python tools\moe\convert_les_gguf.py probe  --packed LES
```

Expected output (see `logs/`):
- `pack`: `arch=qwen35moe resident_tensors=613 layers=40`, expert_bytes 18.16 / 18.12 / 16.88 GiB
- `verify`: `OK: 653 byte-identical (613 resident tensors + 40 expert regions)`
- `probe`: `layout=expert_major_packed`, 40 layers, 256 experts / top-8, bytes_per_slot_total 76185600 / 76021760 / 70778880

## Benchmark commands (per round; 1 warmup not counted + 3 measured rounds, alternating order)

Common flags: `-n 128 --ignore-eos --temp 0 -s 42 --fit off -b 512 -ub 512 --perf -lv 4 -st`, `-nr` in every arm.

- **LES**: `llama-cli -m LES -f caseN.txt -c <4096|4096|8192> -t 16 -tb 16 -ngl 0 -nr --moe-slot-bank 256 --moe-decode-window 80 --moe-prefill-resident 32` + common flags; env `LLAMA_MOE_DIRECT_IO=1`
- **base_plain**: official CPU build, original GGUF: `... -t 16 -tb 16 -ngl 0 -nr` + common flags
- **base_cuda**: official CUDA build, original GGUF: `... -ngl 99 -t 4 -tb 4 -nr -cmoe --moe-cache-mib 4096 --moe-cache-cpu-share 0` + common flags; env `LLAMA_MOE_CACHE_DIRECT_IO=1`

Notes:
- `base_cuda` uses the official moe-cache path because `-cmoe` requires a GPU backend; 4096 MiB cache was chosen to fit the 8 GB laptop GPU (Mac `RESULTS_1225.md` used 4800 MiB on unified memory).
- case1/2/3 are 207/69/4124 prefill tokens on `qwen35moe`. The local `case3` prompt was rebuilt to match the 4124-token count in the Mac report (`scripts/make_case3.py`; the source Chinese docs are local to the test machine, the resulting `case3.txt` is included).
- Task 1 MiniCPM case3 was re-run with the 4124-token prompt (`raw/results_matrix_task1.jsonl` contains the final combined data). Task 3 Qwen3.5/Qwen3.6 used the original 3092-token `case3.txt`.

## Raw result files

- `raw/results_matrix_task1.jsonl` — Task 1 final data: 3 arms × 3 cases, warmup + 3 measured rounds (including 4124-token case3)
- `raw/results_task3_qwen35.jsonl`, `raw/results_task3_qwen36.jsonl` — Task 3: les vs base_plain, 3 cases, warmup + 3 measured rounds
- `raw/results_decode_probe_d1.jsonl`, `raw/results_decode_probe_d3.jsonl` — decode follow-up (`-n 256` / `-n 192`, case1)

## Scope: what was done vs not done

Done on Windows CPU:
- Task 1: Windows CPU LES benchmark; official `15dd768f9` moe-cache comparison (CUDA backend, 4096 MiB cache); reproduction of `RESULTS_1225.md`'s 3 cases with Windows `PeakWorkingSet64` / `PeakPagefileUsage` (and NVML GPU delta for the CUDA arm); Windows `llama-moe-slot.cpp` OVERLAPPED parallel read / direct-buffered I/O adaptation submitted as PR #43; decode regression investigated and documented.
- Task 3: pack → verify → probe for all three `qwen35moe` models (MiniCPM-V-4.7 / Qwen3.5 / Qwen3.6 35B-A3B); sha256 output correctness (LES == base_plain on all 3 models × 3 cases; base_cuda differs on case2/3 due to GPU vs CPU float reduction order, consistent within itself); Windows CPU original vs LES benchmark for all three models.

Not done / out of scope:
- Windows CUDA LES (needs the upcoming L3 cache design); only the official CUDA moe-cache baseline was measured.
- Linux (no environment); macOS (not re-benchmarked, the Mac `RESULTS_1225.md` numbers are used as reference only).
- Multi-platform/Linux/CUDA benchmarks beyond the single Windows CPU machine above.
