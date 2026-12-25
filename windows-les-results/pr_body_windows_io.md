## Summary

Windows adaptation for the LES expert reader in `src/llama-moe-slot.cpp` (on top of `feat/support-les` @ 0e22214):

- **Lock-free positional reads**: replaced the serialized `_lseeki64` + `_read` (guarded by a global `io_mutex`) with `ReadFile` + `OVERLAPPED` on `FILE_FLAG_OVERLAPPED` handles, so the reader-pool threads overlap expert reads without sharing a file pointer.
- **Phase policy `LLAMA_MOE_DIRECT_IO`** (`auto` / `1` / `0`, falls back to `LLAMA_MOE_F_NOCACHE` when unset), mirroring the macOS `F_NOCACHE` auto policy: prefill streams through direct I/O (`FILE_FLAG_NO_BUFFERING`), decode reads through the page cache.
- **Direct I/O path**: each file keeps a buffered handle and an unbuffered handle; direct reads use a sector-aligned per-thread staging buffer (alignment refined via `FileStorageInfo`, 4096 fallback), then scatter into the slot tensors.
- Short reads are detected and reported as errors; the overlapped event is reused per reader thread.

No changes to non-Windows code paths (`preadv` / `F_NOCACHE` logic untouched).

## Validation (Windows 11, Ryzen 9 8940HX 16C/32T, 16 GiB, NVMe, MSVC Release CPU)

- Built with `build.ps1` (MSVC 19.44, `GGML_NATIVE=ON`).
- Correctness: for `case1/case2/case3` on MiniCPM-V-4.7-35B-A3B-Q4_K_M the generated text sha256 of the LES arm is byte-identical to the official CPU baseline (`15dd768f9`).
- Performance (median of 3 measured rounds, 1 warmup, `-n 128 --temp 0 -s 42 -b 512 -ub 512 --perf -lv 4 -st`, `-t 16 -tb 16`, `LLAMA_MOE_DIRECT_IO=1`):

| case (tokens) | LES prefill t/s | CPU baseline prefill t/s | speedup |
|---|---:|---:|---:|
| case1 (207) | 39.91 | 26.77 | 1.49x |
| case2 (69) | 18.15 | 11.48 | 1.58x |
| case3 (4124) | 69.61 | 35.92 | 1.94x |

Peak working set is ~1.6–1.9 GiB lower than the CPU baseline (slot bank instead of the full mmap working set). Decode throughput stays slightly below the CPU baseline (0.68x–0.84x), which is a separate LES decode-path issue and not changed by this PR.

## Full results, decode follow-up and reproduction

- **Full validation summary (Task 1 3-arm + Task 3 Qwen3.5/Qwen3.6 + pack/verify/probe + sha256)**: [comment #1](https://github.com/tc-mb/llama.cpp/pull/43#issuecomment-8073055580)
- **Decode regression follow-up (Windows CPU, `-n 256/192`, direct vs buffered I/O, knob sweep, timing analysis)**: [comment #2](https://github.com/tc-mb/llama.cpp/pull/43#issuecomment-8073586018)
- **Reports, raw JSONL data, scripts, prompts and pack/verify/probe logs**: branch [`windows-les-results`](https://github.com/zhipeng-chen-d/llama.cpp/tree/windows-les-results/windows-les-results) in my fork (reference archive only, not for merge). See its `README.md` for the exact commands and environment.

Scope of this validation: Windows CPU only. Done: Windows CPU LES vs official CPU mmap baseline, official `15dd768f9` moe-cache comparison (CUDA build, 4096 MiB cache because `-cmoe` needs a GPU backend and the laptop GPU has 8 GB), Windows `PeakWorkingSet64`/`PeakPagefileUsage` metrics, this PR's OVERLAPPED read adaptation, decode regression investigation. Not done: Windows CUDA LES (waiting for the upcoming L3 cache design), Linux/macOS re-benchmarks.
