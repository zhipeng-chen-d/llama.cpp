### Decode regression follow-up (Windows CPU)

Update on the limitation noted above. I ran a focused investigation on MiniCPM-V-4.7-35B-A3B `.les.gguf`, case1, `-t 16 -tb 16 -ngl 0` (1 warmup + 2 measured rounds each; full details/raw logs are in my local `RESULTS_WINDOWS_decode.md`):

**Not the direct I/O setting, not the 128-token window**

| config (`-n 256`) | decode t/s (r1, r2) | median | prefill median t/s | peak pagefile MiB |
|---|---|---:|---:|---:|
| les, `LLAMA_MOE_DIRECT_IO=1` (direct) | 5.68, 5.43 | **5.55** | 37.20 | 8228.3 |
| les, `LLAMA_MOE_DIRECT_IO` unset (auto: decode page cache) | 4.89, 4.71 | 4.80 | 37.99 | 8210.7 |
| base_plain (official CPU mmap) | 7.08, 7.72 | 7.40 | 26.84 | 979.8 |

- Extending decode from 128 to 256 tokens does not close the ratio gap (~0.75x); the cold decode-window warm-up only explains a few percent.
- Buffered page-cache decode (`auto`) is actually **slower** than direct I/O on this 16 GiB machine (`model > RAM`), so `LLAMA_MOE_DIRECT_IO=1` is the best variant for decode as well as prefill.

**Knob sweep (`-n 192`, case1)**

| config | prefill med t/s | decode med t/s | peak pagefile MiB |
|---|---:|---:|---:|
| default (window 80 + K=8, resident 32, lookahead on) | 41.17 | **6.19** | 8228.1 |
| `LLAMA_MOE_LOOKAHEAD_PREFETCH=0` | 30.60 | 6.33 | 7627.0 |
| `--moe-prefill-resident 0` | 39.03 | 6.05 | 8228.1 |
| `--moe-decode-window 64` | 40.02 | 5.79 | 7063.5 |
| base_plain | 28.46 | **7.56** | 979.6 |

Turning lookahead prefetch off gains ~2% decode but costs ~30% prefill; shrinking the window saves ~1.2 GiB commit but costs ~9% decode; enlarging the window (96 / 112) is not viable on this 16 GiB machine with ~6 GiB desktop usage (pagefile 9.4 / 10.6 GiB, ~80 MiB free RAM, page thrash -> 4.85 / 1.68 t/s warmup, not a clean measurement).

**Where the gap comes from (stderr logs)**

- Steady-state decode still has `miss=22–37` experts per token (42–68 MiB/token out of 320 requests/token), read synchronously inside `process()` / `install_pending` on the decode critical path: `pmgmt` ≈ **27 ms/token** (sampled `pread_wall=23–53 ms`, `pread_sum=42–98 ms`).
- Decode time: LES 161 ms/token (6.19 t/s) vs base_plain 132 ms/token (7.56 t/s) → gap ≈ 29 ms/token. Excluding the synchronous read wait, LES non-I/O time ≈ 134 ms/token ≈ base_plain compute. **Compute is at parity; the decode gap is the expert-read latency.**
- `lookahead-prefetch` (single worker, read=8) performed 3430 reads over 256 tokens (~13/token) vs ~35 misses/token; `skipped=1494` (previous job still running), so prefetch only hides about a third of the misses.

**Conclusion**: the Windows CPU decode gap is the slot-bank miss-read latency on the decode critical path (the mmap baseline hides its page-cache faults behind compute threads), not the overlapped I/O adaptation in this PR. Closing it further would need a design-level change (e.g. overlapping decode miss reads with compute via deeper/multi-worker prefetch instead of per-layer synchronous `install_pending`), which is outside this PR's scope. This PR's result remains prefill 1.49–1.94x with lower peak working set on Windows CPU.
