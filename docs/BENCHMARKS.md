# Benchmarks

All results come from one GMKtec EVO-X2 (Ryzen AI Max+ 395, Radeon 8060S `gfx1151`, 40 CUs, 128 GB LPDDR5X-8000) with default clocks (`dpm=auto`, `EPP=balance_performance`) unless a row says otherwise.

Before comparing numbers:

- **The kernels were built with a patched compiler.** Use the [`htr/gfx1151` HRX branch](https://github.com/hstolte11-collab/hrx-system/tree/htr/gfx1151) to reproduce them.
- **Speculative decoding depends on the text.** Code gains the most. Creative prose ran slightly slower than decoding without a draft.
- **Prefill uses the default shortened tail** (`ced_tail=256`), which is an approximation. `DSV41_CED_TAIL=0` runs all 40 layers over the whole prompt.
- **Results are for a warmed-up machine.** Right after a cold load the SSD can be far slower; see [First requests after a cold start](#first-requests-after-a-cold-start).

The charts in the main README are drawn from the [version 0.0.7](#version-007--3125-bpw-k3plus-ssd-streamed--165-bpw-waves-12a24) tables by [`assets/charts.py`](../assets/charts.py).

## Version 0.0.7 — 3.125 bpw (`K3Plus` SSD-streamed) & 1.65 bpw (Waves 12A–24)

Measured on 2026-12-29 on one GMKtec EVO-X2 (AMD Strix Halo `gfx1151`, 40 CUs, 128 GB LPDDR5X-8000, default clocks, 2× Gen4 NVMe `O_DIRECT` striping at `13.05 GB/s`, Engram ON, 1M context `--ctx-size 1048576`, `SwapDelta <= 0`, `MemAvailable >= 5.0 GiB`, all `488` kernels across `27` `.hsaco` files audited at Wave32 with `0` spills / `0` private scratch).

### 3.125 bpw all-hit kernel ceiling & DSpark-5 (`1M` ctx, `20–103 GiB` UMA cache)

Waves 21C–22D add zero-copy full-graph DSpark tree chains, 4-way K-split `t16_soa_k{12,16,20}_ks4` + `dual_t16_soa_k{16,20}_ks4` dense decode (`lm_head` `225 GB/s`), vectorized `b128/b64` `woa8` stores, zero-MOV VOPD `v_dual_dot2acc_f32_bf16` `k_bf16_gemv_mt_ks2_f32`, 8-wave parallel `b128` `k3p_soa_moe_dedup8` epilogue, and bit-exact `k_router_topk` (all verified bit-exact `cos = 1.00000000, max_abs = 0.0`):

| Metric | Latency | Throughput / Notes |
|---|---:|---|
| Undrafted decode `T = 1` (all-hit ceiling, `pos=64`, Wave 23D-2) | **`39.27 ms`** | **`25.50 tok/s`** (`-1.1 ms` vs W22E via SOA `eng_wkv`, YOCO `comp_kv_unpack` cache, Pure-Loom Wave32 mHC/QKV-RoPE/Split-K) |
| Speculative verify `T = 2` (all-hit) | **`52.45–52.51 ms`** | `19.04–19.07 steps/s` (`-1.85 ms` vs W21C) |
| Speculative verify `T = 4` (all-hit) | **`65.85–66.03 ms`** | `15.15–15.19 steps/s` (`-1.69 ms` vs W21C) |
| Speculative verify `T = 6` (all-hit, `pos=4096`, Wave 23D-2) | **`75.66 ms`** | **`13.22 steps/s`** (`-2.25 ms` vs W22E) |
| Speculative verify `T = 8` (all-hit) | **`90.28–90.38 ms`** | `11.07 steps/s` (`-0.91 ms` vs W21C) |
| DSpark-5 `draft_tree_chain` (`K = 5`) | **`4.96–4.99 ms`** | **`-0.65 ms` (`-11.6%`)** vs W20C: full-graph chain + `dual_t16_k16_ks4` + VOPD BF16 router + 128-row Q4 Markov v2 |

### 3.125 bpw live HTTP same-domain C++20 multi-turn (`100–103 GiB` UMA cache, `DSpark-5`)

Wave 22A captures exact `128`-boundary `win40 + DSpark` prefix-cache snapshots inside `commit_tree_path` & `run_spec_verify` (verified bit-exact across all `5.375 MiB`: `diff_main = 0, diff_ds = 0`), delivering **100% saved-window multi-turn prefix resume in `0.8–2.6 ms`** (cutting multi-turn TTFT by **`-42%`** to **`1.66–2.32 s`** and cutting inter-turn prefill misses `~50%`). Wave 22E calibrates `streaming_verify_latency_ms` / `kDraftMs` to measured Wave 22 latencies, lifting 5-turn C++20 live decode **`25.05 -> 25.85 tok/s (+3.2%)`** (GPU-only **`57.6 -> 63.2 tok/s (+9.7%)`**, Turn 5 **`29.65 tok/s`**, `avg_toks/avg_T = 3.73/4.39`, `-7.7%` fewer verify steps):

| Session | Cache Hit Rate | Misses / tok | GPU-Only Decode | End-to-End Decode |
|---|---:|---:|---:|---:|
| **12-turn C++20 coding** (`thinking=False`, 10 healthy turns / 5,000 tok, `103.3 GiB`) | **`96.2%`** (`95.8–96.9%`) | **`7.4`** (`6.6–8.3`) | **`54.3 tok/s`** avg (**`74.69 tok/s`** peak) | **`29.5 tok/s`** avg (**`35.35 tok/s`** peak) |
| **16-turn C++20 coding** (`thinking=False`, 12 healthy turns / 6,000 tok, `103.3 GiB`) | **`95.9%`** (`95.1–96.7%`) | **`8.3`** (`7.0–10.0`) | **`63.7 tok/s`** avg (**`70.7 tok/s`** peak) | **`28.0 tok/s`** avg (**`31.18 tok/s`** peak) |
| **5-turn C++20 coding** (Wave 22E `CAL_LAT` vs `OLD_LAT`, `100 GiB`, `320` tok/turn) | **`95.0–96.1%`** | **`7.4`** (Turn 5) | **`63.2 tok/s`** avg (**`78.81 tok/s`** peak) | **`25.85 tok/s`** avg (**`29.65 tok/s`** Turn 5; `1.66–2.65 s` TTFT) |
| **4-turn C++20 coding** (Wave 22A settled T4, `100%` saved-window resume) | **`98.8%`** (settled `ema_mpt`) | **`2.81`** (settled `ema_mpt`) | — | **`32.71 tok/s`** (`1.47 s` TTFT vs `2.53 s` pre-W22A) |
| **6-turn C++20 coding** (`thinking=True`, 5 healthy turns / 3,500 tok, `103.3 GiB`) | **`96.2%`** (`95.7–97.1%`) | **`8.1`** (`7.1–8.9`) | **`50.3 tok/s`** avg (**`57.97 tok/s`** peak) | **`26.6 tok/s`** avg (**`29.30 tok/s`** peak) |
| **6-turn production `Dsv41Scheduler`** (Wave 24 real-router look-ahead `Probe A` vs `OFF`, `~100 GiB`) | **`96.3%`** (Turn 6) | **`-7.0%` misses** (`15,321 -> 14,246`) | — | **`25.55–29.03 tok/s`** warm turns (`+4.0%` wall on 4-turn `V5` `16.96s -> 16.31s` @ `64.6%` prec, `-10.0%` SSD blk `T=1`, bit-exact FNV-1a) |

### 3.125 bpw Layer-First Super-Block prefill (`1M` ctx, `92 GiB` UMA cache, `ub=2048`, `ring=32`)

Waves 21A–22E combine 1-pass `woa8`, `{dlc=1}`/`v_permlanex16`/vec `dense_f16`, zero-spill `dsv41_idx_loom` (`3.23×` faster), NT `b128` `k3p_scatter_add`, MALL-LRU (`nt=False`) + `b64` `k3p_moe_f16` (`-99 to -106 ms`), and `EXP14_PREFILL=1` (`dsv41_prefill` VGPR reduction, `-41 ms`, all bit-exact `cos = 1.00000000, max_abs = 0.0`):

| Prompt Length | Mode | Elapsed Time | Prefill Speed |
|---:|---|---:|---:|
| `7,062` tok | Warm cache | `6.55–6.68 s` | **`1,056.7–1,078.6 tok/s`** (`-106 ms` ABBA via W22D `nt=False`) |
| `24,662` tok | Cold NVMe | `22.42 s` | **`1,100.1 tok/s`** |
| `24,662` tok | Warm cache | **`16.56–16.85 s`** | **`1,463.6–1,489.3 tok/s`** (`-140 ms` vs W21D, `+31.5%` vs W18) |

### 1.65 bpw zero-regression verification & speedup (`1M` ctx, Engram ON)

All Wave 21A–23D-2 dense/MoE/indexer/prefill/DSpark/Pure-Loom optimizations carry over directly to `1.65 bpw` with zero regression (`htr_w11_moe.loom` and `htr_w11_rht128.loom` hot kernels untouched; `PF4K/PF16K/T1/T6 cos = 1.00000000, max_abs = 0.0`):

| Metric (`1.65 bpw`, `1M` ctx) | `v0.0.6` (`f5534b5`) | Wave 22E | **`v0.0.7` (Waves 12A–24)** | Delta vs `v0.0.6` |
|---|---:|---:|---:|---:|
| Decode `B = 1` (`T = 1` / `BATCH_B1`) | `37.08 ms` (`26.97 tok/s`) | `36.30 ms` (`27.55 tok/s`) | **`35.31 ms` (`28.35 tok/s`)** / **`35.15 ms` (`28.50 tok/s`)** | **`-1.77 ms` (`+4.8%`)** |
| Verify `T = 4` (`verify_tree_slot`) | — | `52.44–52.68 ms` | **`52.44–52.68 ms`** | `-2.47 ms` vs W20C |
| Verify `T = 6` (`verify_tree_slot`) | `66.24 ms` | `61.77–61.78 ms` | **`59.01 ms`** | **`-7.23 ms` (`+10.9%`)** |
| DSpark-5 `draft_tree_chain` (`K = 5`) | — | `5.09–5.14 ms` | **`5.09–5.14 ms`** | **`-0.70 ms` (`-12.0%`)** vs W20C |
| Prefill `4,096` tok (`1M` ctx) | `3,529 ms` (`1,160.6 tok/s`) | `2,911–3,000 ms` | **`2,911–3,000 ms` (`1,365–1,407 tok/s`)** | **`+17.6–21.2%`** |
| Prefill `8,192` tok (`1M` ctx) | — | `5,877–5,895 ms` | **`5,877–5,895 ms` (`1,390–1,394 tok/s`)** | `-73 ms` vs W20C |
| Prefill `16,384` tok (`1M` ctx) | — | `11,465–11,504 ms` | **`11,465–11,504 ms` (`1,424–1,429 tok/s`)** | `-225 ms` vs W20C |

### 3-way comparison: `1.55`, `1.65`, and `3.125 bpw` live HTTP, batched decode & prefill (`v0.0.7`, `1M` ctx, Engram ON)

Measured on 2026-12-29 on `v0.0.7` (`-c 1048576 --engram-cache-mib 1024 --cache-disk-gb 0 --dspark-k 5`, default opt-in `DSV41_ENGRAM_DRAFT_PREFETCH=0`, `SwapDelta = 0.00–0.02 GiB`, `MemAvailable >= 7.3 GiB` during run / `116.2–117.6 GiB` post-run). Uses the exact `v0.0.6` prompt corpus (`512` tok single requests; `8 × 256` tok suites). The `3.125 bpw` column is best non-stalling rounds on **2× Gen4 NVMe (`3:5` `K3P v2` striping)** with `-np 1 --headroom-gb 8 -cram 0` (`101.4 GiB` UMA cache, zero prefix reuse, warm expert cache):

| Workload (HTTP end-to-end, prefill included) | `1.55 bpw` (`v0.0.7`) | `1.65 bpw` (`v0.0.7`) | `3.125 bpw` (`2× NVMe`) | vs `v0.0.6` (`1.55` / `1.65`) |
|---|---:|---:|---:|---:|
| Python code, greedy | **`55.9 tok/s`** (`9.16 s`) | **`57.2 tok/s`** (`8.95 s`) | **`33.7 tok/s`** (`15.19 s`) | `+5.3%` / **`+8.5%`** |
| Python code, temperature `1.0` | **`53.9 tok/s`** (`9.51 s`) | **`53.3 tok/s`** (`9.60 s`) | **`34.6 tok/s`** (`14.81 s`) | **`+12.0%`** / `+1.1%` |
| 8-prompt suite, greedy | **`48.0 tok/s`** (`42.71 s`) | **`46.2 tok/s`** (`43.05 s`) | **`21.4 tok/s`** (`95.74 s`) | **`+9.4%`** / **`+10.1%`** |
| 8-prompt suite, temperature `1.0` | **`44.3 tok/s`** (`45.75 s`) | **`44.8 tok/s`** (`45.69 s`) | **`21.8 tok/s`** (`94.02 s`) | `+6.5%` / **`+11.4%`** |
| Technical explanation, greedy | **`42.1 tok/s`** (`12.15 s`) | **`44.0 tok/s`** (`11.63 s`) | **`26.8 tok/s`** (`19.10 s`) | `+3.0%` / `-1.0%` |
| Reasoning, temperature `0.6` (`<think>`) | **`38.1 tok/s`** (`13.43 s`) | **`41.0 tok/s`** (`12.49 s`) | **`20.6 tok/s`** (`24.89 s`) | `-1.0%` / **`+14.5%`** |
| Creative prose, temperature `0.7` | **`29.8 tok/s`** (`17.19 s`) | **`28.4 tok/s`** (`18.01 s`) | **`17.5 tok/s`** (`29.18 s`) | **`+9.8%`** / **`+10.6%`** |
| No drafting (`B = 1` / `3.125` all-hit ceiling) | **`28.5 tok/s`** (`35.09 ms`) | **`27.8 tok/s`** (`35.98 ms`) | **`25.5 tok/s`** (`39.27 ms`) | `+2.3%` / `+1.6%` |

*(For reference on a single `~2.58 GB/s` DRAM-less Gen4 NVMe alone, `3.125 bpw` runs at `13.0–17.0 tok/s` Python, `12.5 tok/s` Technical explanation, `10.6–11.0 tok/s` 8-prompt suite, `9.5 tok/s` Reasoning, `8.6 tok/s` Prose, and `1,365 / 1,446 tok/s` prefill at `8K / 24.7K`.)*

Batched decode (`test_dsv41_batch_graph`, `512 MiB` Engram cache, no draft model; `B=16, 32` show steady-state GPU argmax) and `1M`-context real-text prefill (`1,024 MiB` Engram cache, `ced_tail=256`, `max_prefill_t=4096` for resident / `2048` Layer-First for `3.125 bpw` on 2× Gen4 NVMe):

| Test (`v0.0.7`, Engram ON) | `1.55 bpw` | `1.65 bpw` | `3.125 bpw` (`2× NVMe`) |
|---|---:|---:|---:|
| Decode, `1` sequence (`HrxGraph`) | **`35.09 ms` (`28.5 tok/s`)** | **`35.98 ms` (`27.8 tok/s`)** | **`39.27 ms` (`25.5 tok/s`, all-hit)** |
| Decode, `4` sequences (`SuperGraph`) | **`54.56 ms` (`73.3 tok/s`)** | **`55.27 ms` (`72.4 tok/s`)** | — *(single-slot)* |
| Decode, `8` sequences (`SuperGraph`) | **`76.89 ms` (`104.0 tok/s`)** | **`78.57 ms` (`101.8 tok/s`)** | — *(single-slot)* |
| Decode, `16` sequences (steady-state / 1-step `SuperGraph`) | **`112.31 ms` (`142.5 tok/s`)** / `134.3` | **`115.51 ms` (`138.5 tok/s`)** / `130.5` | — *(single-slot)* |
| Decode, `32` sequences (steady-state / 1-step `SuperGraph`) | **`180.76 ms` (`177.0 tok/s`)** / `161.5` | **`188.45 ms` (`169.8 tok/s`)** / `151.4` | — *(single-slot)* |
| Verify `T = 6` (`HrxGraph`) | **`60.44 ms`** | **`61.77 ms`** (`59.01 ms` W23D-2) | **`75.66 ms`** (`pos=4096`, all-hit) |
| Prefill, `512` tokens (`1M` ctx, real text) | **`709.7 ms` (`721 tok/s`)** | **`719.1 ms` (`712 tok/s`)** | **`837.3 ms` (`611.5 tok/s`)** |
| Prefill, `1,024` tokens (`1M` ctx, real text) | **`1,027.4 ms` (`997 tok/s`)** | **`1,038.2 ms` (`986 tok/s`)** | **`1,221.5 ms` (`838.3 tok/s`)** |
| Prefill, `2,048` tokens (`1M` ctx, real text) | **`1,711.9 ms` (`1,196 tok/s`)** | **`1,727.1 ms` (`1,186 tok/s`)** | **`1,844.2 ms` (`1,110.5 tok/s`)** |
| Prefill, `4,096` tokens (`1M` ctx, real text) | **`2,956.4 ms` (`1,385 tok/s`)** | **`2,977.4 ms` (`1,376 tok/s`)** | **`3,231.9 ms` (`1,267.4 tok/s`)** |
| Prefill, `8,192` tokens (`1M` ctx, real text) | **`5,792.1 ms` (`1,414 tok/s`)** | **`5,811.9 ms` (`1,410 tok/s`)** | **`5,849.1 ms` (`1,400.6 tok/s`)** |
| Prefill, `16,384` tokens (`1M` ctx, real text) | **`11,160.6 ms` (`1,468 tok/s`)** | **`11,207.9 ms` (`1,462 tok/s`)** | **`11,160.2 ms` (`1,468.1 tok/s`)** |
| Prefill, `24,662` tokens (`1M` ctx, real text) | — | — | **`16,600.3 ms` (`1,485.6 tok/s`)** |

## Version 0.0.6

Measured on 2026-12-26 with Engram on. **Every number is the best round**, out of 4 for 1.55 bpw and 3 for 1.65 bpw. The test SSD had slow spells: in the 34 requests that ran more than 30% below their best, its reads averaged 41 to 137 ms, against a median of 2 ms in the other 113. Those requests ran at 7 to 35 tok/s, so expect similar drops on a drive that stalls.

### HTTP server, one request at a time

Server flags: `--max-seq-len 1048576 --max-seqs 2 --max-prefill-t 2048 --engram-cache-mib 1024 --prefix-cache-mib 256 --kv-cache-gb 32 --dspark-k 5`. Speeds are end to end, prefill included. Above temperature 0 the text differs between rounds, so the best round also reflects text that was easier to draft.

| Workload | 1.55 bpw | 1.65 bpw |
|---|---:|---:|
| Python code, greedy | 53.1 tok/s | 52.7 tok/s |
| Python code, temperature 1.0 | 48.1 tok/s | 52.8 tok/s |
| 8-prompt suite, greedy | 43.8 tok/s | 42.0 tok/s |
| 8-prompt suite, temperature 1.0 | 41.6 tok/s | 40.2 tok/s |
| Technical explanation, greedy | 40.9 tok/s | 44.5 tok/s |
| Reasoning, temperature 0.6 | 38.5 tok/s | 35.8 tok/s |
| Creative prose, temperature 0.7 | 27.1 tok/s | 25.7 tok/s |
| No drafting (engine test, 1 sequence) | 27.9 tok/s | 27.3 tok/s |

Single requests generate up to 512 tokens; the suite is 8 prompts of up to 256 tokens each.

### Batched decode and prefill

`test_dsv41_batch_graph` and `bench_prefill_depths`, 512 MiB Engram cache, no draft model, `ced_tail=256`. The rows for 16 and 32 sequences pick the next token on the GPU.

| Test | 1.55 bpw | 1.65 bpw |
|---|---:|---:|
| Decode, 1 sequence | 35.9 ms (27.9 tok/s) | 36.6 ms (27.3 tok/s) |
| Decode, 4 sequences | 59.0 ms (67.8 tok/s) | 60.0 ms (66.6 tok/s) |
| Decode, 8 sequences | 81.9 ms (97.6 tok/s) | 83.8 ms (95.5 tok/s) |
| Decode, 16 sequences | 122.4 ms (130.8 tok/s) | 126.1 ms (126.9 tok/s) |
| Decode, 32 sequences | 197.4 ms (162.1 tok/s) | 210.7 ms (151.9 tok/s) |
| Prefill, 512 tokens | 772 ms (663 tok/s) | 827 ms (619 tok/s) |
| Prefill, 1,024 tokens | 1,166 ms (878 tok/s) | 1,193 ms (858 tok/s) |
| Prefill, 2,048 tokens | 1,901 ms (1,077 tok/s) | 1,913 ms (1,071 tok/s) |
| Prefill, 4,096 tokens | 3,349 ms (1,223 tok/s) | 3,467 ms (1,181 tok/s) |

## Short-prompt prefill, before and after (in 0.0.6)

Model: `DeepSeek-V4.1-Flash-1214-HTR-W1.1`. These are single-prompt FP16 engine timings, not HTTP latency or batched aggregate throughput. Engram and drafting are off, prefix reuse is absent, decoder tail remains 256, max prefill chunk is 4,096. The paired harness calls the release engine's `prefill_slot`, alternating the old and new paths in one process on the same text; it does not alter GPU submission. Each row is the median of 14 measured prompts after warmup. Do not compare these absolute rates with a different prompt corpus.

| Prompt tokens | Before ms | After ms | Before tok/s | After tok/s | Throughput gain |
|---:|---:|---:|---:|---:|---:|
| 64 | 332.7 | 251.2 | 192 | 255 | 32.4% |
| 100 | 472.1 | 355.2 | 212 | 282 | 32.9% |
| 128 | 500.9 | 399.1 | 256 | 321 | 25.5% |
| 200 | 686.3 | 547.6 | 291 | 365 | 25.3% |
| 256 | 765.3 | 613.6 | 335 | 417 | 24.7% |
| 384 | 833.2 | 718.1 | 461 | 535 | 16.0% |
| 512 | 914.4 | 808.8 | 560 | 633 | 13.1% |
| 600 | 988.7 | 889.5 | 607 | 675 | 11.2% |
| 1,024 | 1,227.6 | 1,137.4 | 834 | 900 | 7.9% |
| 1,536 | 1,595.1 | 1,495.6 | 963 | 1,027 | 6.7% |
| 2,048 | 1,912.2 | 1,819.5 | 1,071 | 1,126 | 5.1% |
| 4,096 | 3,150.7 | 3,066.8 | 1,300 | 1,336 | 2.7% |

Memory clock was 1,000 MHz for all 3,739 samples with GPU activity above 50%; maximum sampled temperature was 73°C. Host power settings were not changed.

What changed:
- Experts with 1–6 tokens use new FP16 dot-product kernels instead of padding to a 16-token matrix operation. Packed weights are loaded in contiguous stripes. On an isolated real layer, groups of one token improve from about 110 to 210 GB/s of effective weight reads; the advantage shrinks as groups grow.
- Dense matrices choose 32-, 64-, 128- or 256-token workgroups to avoid leaving most of the GPU idle. The smaller blocks reuse the same arithmetic and summation order.
- The batch path now uses the same fused inverse rotary/input transform as the single-prompt FP16 path, removing an extra BF16 rounding step. Short batched prompts match much more closely; this is not a claim that all full-model batch shapes are bit-identical.

Correctness:
- Old/new single-prompt logits matched byte for byte in all 150 comparisons at the tested lengths from 128 through 4,096 (15 per length, including warmup).
- The 64- and 100-token paths change rounding. On 58 real text prompts per length with Engram on and 17 known next tokens scored, loss changed by −0.0042 ± 0.0122 and −0.0022 ± 0.0080 respectively (paired approximate 95% intervals). No measurable degradation was found in that sample; it is not proof of universal quality equivalence.
- The new small-group MoE output has relative L2 error 0.001691 against FP64, and matches the large-group kernels byte for byte in the regression test. Dense block-size comparisons also have zero differing bytes.

A separate release-binary sweep using the synthetic token IDs from `bench_prefill_depths`, max chunk 11,264, gives FP16 about 316 / 753 / 747 / 949 / 1,201 / 1,567 tok/s at 100 / 512 / 600 / 1,024 / 2,048 / 11,264 tokens. This is a different workload, not the after column of the paired table. At 100 tokens FP16 is about 10% faster than INT8; at 11,264 it remains about 3% slower.

Short-prompt processing still does not reach long-prompt throughput. The measured 100-token prompts touched 85–106 experts per layer and read an estimated 24.6–29.2 GB of packed MoE weights across the model. That is a substantial fixed cost even when each expert sees only one or two tokens. These figures are observed routing counts, not a uniform-routing estimate.

Shortening the decoder tail to 128 was also tested, but is **not enabled**: it saves additional time by doing less model work and changes the output distribution. In the 58-prompt 512-token sample, loss was 1.3179 with tail 128 versus 1.3060 with tail 256 and 1.2961 with all layers. That tradeoff is separate from the kernel gains above.

## Short prompts prefilled together (in 0.0.6)

`DeepSeek-V4.1-Flash-1214-HTR-W1.1`, FP16. Engine timings use real text (synthetic tokens in `TEST 6D`), the best of 3 runs, Engram and drafting on, max prefill chunk 4,096. "Alone" runs the same prompts one after another.

| Prompts | Total tokens | Alone | Together | Gain |
|---|---:|---:|---:|---:|
| 16 x 35 tokens | 560 | 3,016 ms | 1,286 ms | 2.3x |
| 16 x 65 | 1,040 | 4,313 ms | 1,940 ms | 2.2x |
| 16 x 100 | 1,600 | 5,397 ms | 2,592 ms | 2.1x |
| 8 x 200 | 1,600 | 4,158 ms | 2,542 ms | 1.6x |
| 8 x 500 | 4,000 | 6,808 ms | 4,441 ms | 1.5x |
| 4 x 1,000 on average | 4,000 | 4,759 ms | 3,778 ms | 1.3x |
| 2 x 3,000 | 6,000 | 5,053 ms | 5,037 ms | 1.0x |

Through the HTTP server with the prefix cache on (`--max-seqs 8`), all chats sent at once, median of 3 rounds:

| Chats at once | Slowest first token, before | After |
|---|---:|---:|
| 8 very short questions | 1,813 ms | 599 ms |
| 8 with 8 lines of context | 2,537 ms | 1,087 ms |
| 8 with 30 lines of context | 4,093 ms | 2,340 ms |
| 1 with 30 lines of context | 514 ms | 512 ms |

## Decode attention, before and after (in 0.0.6)

Engine step times with about 600 tokens of history per chat, on `DeepSeek-V4.1-Flash-1214-HTR-W1.1`. Real text, Engram off, median of 30 steps, before and after on the same text. Drafting time is not included.

| Step | Before | After | Tokens per second, after |
|---|---:|---:|---:|
| 1 chat, 1 token | 37.1 ms | 36.9 ms | 27.1 |
| 2 chats, 1 token each | 54.5 ms | 48.2 ms | 41.5 |
| 4 chats, 1 token each | 78.9 ms | 69.0 ms | 58.0 |
| 8 chats, 1 token each | 120.2 ms | 103.1 ms | 77.6 |
| 1 chat, 6 drafted tokens | 77.6 ms | 72.8 ms | 82.4 checked |
| 4 chats, 6 drafted tokens each | 222.1 ms | 195.3 ms | 122.9 checked |

## 1.65 bpw, commit `f5534b5`

### HTTP server, one request at a time

Server flags: `--max-seq-len 1048576 --max-seqs 2 --engram-cache-mib 1024 --prefix-cache-mib 256 --kv-cache-gb 32 --dspark-k 5`. Speeds are end to end, prefill included. "Target-only" is decoding without a draft.

| Workload (`dsv41-loom-serve`, 1M ctx, Engram ON) | Prompt / Gen | Wall Speed (E2E) | vs. Target-Only `B=1` (`26.97 tok/s`) | Notes |
|---|---:|---:|---:|---|
| Python code generation *(LRU cache, greedy)* | `44` / `512` tok | `52.27 tok/s` | `1.94×` | Full 512 tok in `9.80 s` |
| 8-prompt × 256-tok suite *(greedy, cold prefills)* | `8` prompts / `2,048` tok | `39.84 tok/s` | `1.48×` | Full 2,048 tok across 8 domains in `51.41 s` |
| 8-prompt × 256-tok suite *(official `T=1.0`, `top_p=1.0`)* | `8` prompts / `2,048` tok | `37.53 tok/s` | `1.39×` | Official DeepSeek sampling, `0-TV` DICE (`54.56 s`) |
| Technical explanation *(x86-64 paging, greedy)* | `67` / `512` tok | `36.98 tok/s` | `1.37×` | Full 512 tok in `13.84 s` |
| Python code generation *(official `T=1.0`, `top_p=1.0`)* | `44` / `512` tok | `34.52 tok/s` | `1.28×` | `0-TV` exact DICE (`14.83 s`) |
| Reasoning / thinking *(`T=0.6`, `top_p=0.95`, `thinking=ON`)* | `61` / `512` tok | `33.77 tok/s` | `1.25×` | Math proof with full `<think>` chain (`15.16 s`) |
| Creative prose *(`T=0.7`, `top_p=0.95`, `0-TV` DICE)* | `37` / `512` tok | `25.33 tok/s` | `0.94×` | High-entropy sci-fi prose (`20.21 s`) |

### Batched decode and prefill

Engine test programs (`test_dsv41_batch_graph`, `bench_prefill_depths`), Engram on with a 512 MiB cache.

| Metric (same binary `f5534b5`, Engram ON) | `1.55 bpw` | `1.65 bpw` | Delta | Parity |
|---|---:|---:|---:|---|
| Packed target GPU weight slabs | `102.83 GiB` | `108.73 GiB` | `+5.90 GiB` | `80/80` pools Wave32-SoA (`0 B` extra RAM) |
| Cold 40L load + in-place SoA repack | `50.99 s` | `27.91 s` *(warm page cache)* | — | `k7_w13=738`, `k7_w2=1,319`, `k12_w2=1,504` |
| Decode `B = 1` (`HrxGraph`) | `35.91 ms` (`27.85 tok/s`) | `37.08 ms` (`26.97 tok/s`) | `-3.1%` | `min_cos = 1.000000`, `tok_match = YES` |
| Verify `T = 6` (`HrxGraph`) | `64.57 ms` | `66.24 ms` | `-2.5%` | `min_cos = 1.000000`, `tok_match = YES` |
| Decode `B = 4` (`SuperGraph`) | `58.02 ms` (`68.94 tok/s`) | `58.89 ms` (`67.92 tok/s`) | `-1.5%` | `min_cos = 1.000000` graph |
| Decode `B = 8` (`SuperGraph`) | `81.06 ms` (`98.69 tok/s`) | `82.96 ms` (`96.44 tok/s`) | `-2.3%` | `min_cos = 1.000000` graph |
| Decode `B = 16` steady-state | `116.66 ms` (`137.15 tok/s`) | `119.61 ms` (`133.77 tok/s`) | `-2.5%` | `0/16` GPU argmax mismatches |
| Decode `B = 32` steady-state GPU argmax | `195.94 ms` (`163.32 tok/s`) | `200.13 ms` (`159.89 tok/s`) | `-2.1%` | `0/32` GPU argmax mismatches |
| Prefill `T = 512` *(cold NVMe Engram ON)* | — | `841.8 ms` (`608.2 tok/s`) | — | `ced_tail=256`, `MemAvail = 8.31 GiB` |
| Prefill `T = 1024` *(cold NVMe Engram ON)* | — | `1,310.7 ms` (`781.3 tok/s`) | — | `ced_tail=256`, `MemAvail = 8.27 GiB` |
| Prefill `T = 2048` *(cold NVMe Engram ON)* | — | `1,952.9 ms` (`1,048.7 tok/s`) | — | `ced_tail=256`, `MemAvail = 8.21 GiB` |
| Prefill `T = 4096` *(cold NVMe Engram ON)* | — | `3,529.1 ms` (`1,160.6 tok/s`) | — | `ced_tail=256`, `MemAvail = 8.12 GiB` |

### First requests after a cold start

In a check on 2026-12-24, the server had just read about 120 GB from the SSD. The next prompts, about 2,700 to 2,900 uncached tokens each, went like this:

| Prompt | Time | Speed | Average SSD read latency |
|---|---:|---:|---:|
| 2,686 tokens, plus 30 generated | 81.7 s | | not recorded |
| 2,899 tokens | 16.2 s | 179 tok/s | 230 ms |
| 2,680 tokens | 2.5 s | 1,054 tok/s | 7.8 ms |
| 2,898 tokens | 2.7 s | 1,067 tok/s | 7.6 ms |

Engram reads tens of thousands of small rows per prompt, so prefill speed follows SSD latency until the drive settles. This was one run on one drive, not a controlled benchmark.

## 1.55 bpw, v0.0.1

Measured on AMD Strix Halo (`gfx1151`, 40 CU, 128 GB LPDDR5X-8000, GMKtec EVO-X2, host default `dpm=auto` + `EPP=balance_performance`) on `DeepSeek-V4.1-Flash-1214-HTR-1.55BPW`:

### Live HTTP Server (`v0.0.1`, `B = 1`, 1M ctx default, Engram ON + Deep-SAM + WMMA Adaptive Tree `T=6/T=8` + `0-TV` DICE)

End-to-end `/v1/chat/completions` SSE requests through `dsv41-loom-serve 0.0.1` at the shipped default 1M-context profile (`--max-seq-len 1048576 --max-seqs 2 --engram-dir <model_dir> --engram-meta build/engram_meta.bin --engram-cache-mib 2048 --dspark-k 5`, `--prefix-cache-mib 0 --no-kv-cache` for cold-prefill honesty) with the full 3-tier speculative stack active (Tier-1 `|DSML|` FSM → Tier-2 Deep-SAM suffix matcher up to `K=47` → Tier-3 DSpark-5 FullVocab BF16 WMMA Post-Markov Adaptive Tree `T=6/T=8` + `0-TV` DICE):

| Workload (`dsv41-loom-serve 0.0.1`, Engram ON) | Prompt / Gen | Wall Speed | Pure Decode | Draft Accept | Notes |
|---|---:|---:|---:|---:|---|
| Code refactor / edit *(Deep-SAM + Tree, greedy)* | `587` / `512` tok | `48.88 tok/s` | `54.39 tok/s` | `440 / 789` (`55.8%`) | Up to `67.60 tok/s` decode (`AL=7.53`) on 4-prompt multi-file edit suite |
| Python code generation *(LRU cache, greedy)* | `40` / `512` tok | `46.90 tok/s` | `48.56 tok/s` | `400 / 635` (`63.0%`) | `+26.0%` wall / `+26.8%` decode vs. `v0.0.0` (`37.23 / 38.30 tok/s`) |
| Python code generation *(official DeepSeek `T=1.0`, `top_p=1.0`)* | `40` / `512` tok | `39.92–44.13 tok/s` | `41.02–45.45 tok/s` | `385 / 746` (`51.6%`) | Official DeepSeek sampling, `0-TV` exact DICE |
| Reasoning / thinking *(`T=0.6`, `top_p=0.95`, `thinking=ON`)* | `65` / `512` tok | `34.80–38.52 tok/s` | `36.20–40.22 tok/s` | `357 / 872` (`40.9%`) | `+9%–21%` wall vs. `v0.0.0` (`31.86 tok/s`) |
| Technical explanation *(x86-64 virtual memory, greedy)* | `44` / `512` tok | `34.50 tok/s` | `35.44 tok/s` | `359 / 862` (`41.6%`) | `+11.9%` wall vs. `v0.0.0` (`30.83 / 31.66 tok/s`) |
| Creative prose *(`T=0.7`, `top_p=0.95`, `0-TV` DICE)* | `29` / `512` tok | `24.65 tok/s` | `24.94 tok/s` | `277 / 1185` (`23.4%`) | High-entropy fiction, exact `top_p`-matched DICE |

Controlled 8-prompt × 256-token Dynamic Tree-Shrink DP ABBA (Engram ON, LM4 W-TinyLFU, 85W steady-state STAPM, thermally guarded NVMe, single warm process):

| Tree Policy (same weights, lossless target verify) | Mean `T` | Greedy AL | Greedy Decode / E2E | `T=1.0` AL | `T=1.0` Decode / E2E | Draft Proposed (`G` / `S`) |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive Expand `T=6/T=8` (`DSV41_TREE_SHRINK=0`, warm ABBA repeat) | `6.32` | `3.460` | `42.67` / `40.09 tok/s` | `3.287` | `38.83` / `36.44 tok/s` | `3,322` / `3,371` |
| Dynamic Tree-Shrink DP `T ∈ {2..6}` (`scale=0.65`, shipped default) | `4.52` | `3.210` | `45.49` / `42.55 tok/s` (`+6.6%`) | `3.215`–`3.220` | `41.74–42.03` / `38.99–39.26 tok/s` (`+7.5%–14.2%`) | `2,312` / `2,631` (`-22%–30%`) |
| Shipped live production confirmation (`scale=0.65`, fresh unit restart) | `~4.5` | `3.210` | `43.91` / `41.12 tok/s` | `3.066` | `39.67` / `37.16 tok/s` | `2,312` / `2,680` |

*Measured live `gfx1151` MoE+Engram tree verify step latency (`ms/step`): `T=1: 47.63`, `T=2: 57.31`, `T=3: 62.43`, `T=4: 69.76`, `T=5: 76.67`, `T=6: 83.59`, `T=8: 92.85`.*

Controlled 9-prompt × 128-token Speculative Decode Ablation (Engram ON, warmed, identical prompts):

| Drafter Stack (same weights, zero weight mutation) | Greedy AL | Greedy tok/s | `T=1.0` AL | `T=1.0` tok/s |
|---|---:|---:|---:|---:|
| `v0.0.0` Stock FrSpec-16K Linear `K=5` | `3.029` | `33.69` | `2.789` | `31.17` |
| FullVocab BF16 Linear `K=5` + `tau=0.75` | `3.554` | `40.32` | `3.350` | `36.64` |
| `v0.0.1` WMMA Post-Markov Adaptive Tree `T=6/T=8` + Deep-SAM | `3.827–3.849` | `42.29–42.93` (`+27.4%`) | `3.459–3.502` | `37.70` (`+21.0%`) |

<details>
<summary>Earlier published <code>v0.0.0</code> live HTTP measurements (superseded)</summary>

| Workload (`dsv41-loom-serve 0.0.0`, Engram ON) | Prompt / Gen | Wall Speed | Pure Decode | Draft Accept | Speedup vs. Target-Only |
|---|---:|---:|---:|---:|---:|
| Code refactor / edit (high-overlap Deep-SAM `K≤47` + DSpark-5, greedy) | `578` / `561` tok | `59.47 tok/s` | `67.75 tok/s` | `511 / 806` (`63.4%`) | `~2.6×` *(68.48 dec w/ `--no-engram`)* |
| Python code generation (LRU cache, greedy) | `43` / `512` tok | `37.23 tok/s` | `38.30 tok/s` | `330 / 527` (`62.6%`) | `1.46×` *(vs. `25.51` base)* |
| Reasoning / thinking (`T=0.6`, `top_p=0.95`, `thinking=ON`) | `58` / `382` tok | `31.86 tok/s` | — | — | `1.36×` *(vs. `23.34` base)* |
| Technical explanation (virtual memory, greedy) | `49` / `512` tok | `30.83 tok/s` | `31.66 tok/s` | `262 / 439` (`59.7%`) | `1.35×` *(vs. `23.51` base)* |
| Creative prose (`T=0.7`, `top_p=0.95`, `0-TV` DICE) | `38` / `512` tok | `26.53 tok/s` | `27.06 tok/s` | `218 / 425` (`51.3%`) | `1.18×` *(vs. `23.17` base)* |

</details>

### Engine Microbenchmarks (`test_dsv41_batch_graph`, `--no-engram`)

Bare C++ engine loops (without scheduler / Deep-SAM / Adaptive PAV):

| Benchmark | Config | Latency | Throughput | Parity |
|---|---|---:|---:|---|
| Cold model load (40L, 106.2 GiB + DSpark 3.54 GiB) | `max_seqs=32`, `max_seq_len=32768` | `48.5 s` | — | — |
| Decode `B=1` (`HrxGraph` ON vs OFF) | `T=1`, `dspark=OFF` / `ON` | `37.8–39.8 ms/tok` | `25.1–26.4 tok/s` | `min_cos=1.000000`, `tok_match=YES` |
| Decode `B=1` raw DSpark-5 smoke (no Deep-SAM/PAV) | `K=5`, 28-tok prompt, `draft=5.3 ms` (`996 tok/s`), `verify=76.7 ms` | `35.4 ms/tok` eff. | `28.25 tok/s` (`1.12×`) | `self=OK`, `mean_acc=1.37` |
| Decode `B=4` (`SuperGraph` ON) | 4 concurrent slots | `67.5 ms/step` | `59.3 tok/s` agg. | `min_cos=0.9984` vs `B=1`, `1.0000` graph |
| Decode `B=8` (`SuperGraph` ON) | 8 concurrent slots | `95.6 ms/step` | `83.7 tok/s` agg. | `min_cos=0.9984` vs `B=1`, `1.0000` graph |
| Decode `B=16` steady-state (`SuperGraph` ON) | 16 concurrent slots | `126.4–130.3 ms/step` | `122.8–126.6 tok/s` agg. | `min_cos=0.9969` vs `B=1`, `0/16` argmax diff |
| Decode `B=32` steady-state (`SuperGraph` + GPU argmax) | 32 concurrent slots | `233.5–241.6 ms/step` | `132.5–137.0 tok/s` agg. | `min_cos=1.0000` graph, `0/32` argmax diff |

### Prefill (`bench_prefill_depths --no-engram`, `ced_tail=256`)

| Prompt Length | Host Default (`dpm=auto`, `EPP=balance_performance`) | External Host Boost (`tools/strix-halo-power.sh boost`) | Delta |
|---:|---:|---:|---:|
| `T=512` | `789.3 ms` (`648.7 tok/s`) | `738.7 ms` (`693.1 tok/s`) | `+6.8%` |
| `T=1024` | `1,176.5 ms` (`870.4 tok/s`) | `1,096.2 ms` (`934.1 tok/s`) | `+7.3%` |
| `T=2048` | `2,154.8 ms` (`950.5 tok/s`) | `2,073.0 ms` (`987.9 tok/s`) | `+3.9%` |
| `T=4096` | `3,754.9 ms` (`1,090.8 tok/s`) | `3,767.0 ms` (`1,087.3 tok/s`) | `-0.3%` |

Batched prefill (`prefill_batch_slots` vs serial `prefill_slot`, `min_cos=1.000000`, `tok_match=YES`):
- `B=8 × 35` (280 tok): `248.0 tok/s` (`2.27×` vs serial)
- `B=16 × 35` (560 tok): `296.8 tok/s` (`2.72×` vs serial)
- `B=16 × 65` (1,040 tok): `349.4 tok/s` (`2.35×` vs serial)
