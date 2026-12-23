# Changelog

The version lives in `VERSION` and `src/version.hpp`; releases are tagged `v<version>`.

## Unreleased (post-`0.0.1`)

- **Native `1.65 bpw` (`k4=7` + `k4=12`) Wave32-SoA MoE kernels & fail-fast loader (`kernels/htr_w11_moe.loom`, `src/dsv41_weights.cpp`, `src/htr_w11_kernels.hpp`, `Makefile`, `audit_isa.py`):**
  - Added fast bit-exact `n_load=2` trellis decoders for `k4=7` (`K1.75`, 21 ops) in `w13` + `w2` and `k4=12` (`K3.00`, 29 ops via `v_perm_b32`) in `w2` across all Wave32-SoA MoE kernels (`soa_moe_gemv_kswitch`, `soa_moe_dedup_kswitch`, `w1w3_c64/c128/c256/c256_w32_soa`, `qraw_c64/c128/c256_soa`, `t16_soa_iu8`, `m3_32x128_soa_iu8`).
  - Zero VGPR occupancy cliff regressions on `gfx1151` (`LOOM_TARGET_VGPR_CEILING=96 LOOM_RA_WIDE_FIRST=1`): `qraw_c128_soa=96V`, `qraw_c256_soa=92V`, `w1w3_c256_w32_soa=96V` (`28.5 KiB`), `soa_moe_gemv_kswitch=95V`, `soa_moe_dedup_kswitch=192V` (`0` spills, `0` scratch, `0` LDS overflow).
  - Replaced the silent `[SOA_MOE]` pool skip with authoritative `.meta` validation (`HTR_W11_K4_SOA_W13_MASK=0x0005F0`, `HTR_W11_K4_SOA_W2_MASK=0x0015F0`), fail-fast `std::runtime_error` on unsupported `k4`/OOB/unaligned pools, and a detailed `[SOA_MOE]` boot banner (`86/86` pools / `31,488` experts repacked in-place for `1.65 bpw`).
  - Switched `EmbedRowCache` to the lean `96 MiB` Top-8K hot-RAM + SSD-cache default (`-1.14 GiB` RAM vs full resident; `DSV41_EMBED_SSD_CACHE=0` to opt back in) and fixed two `kSlots` vs `tags_.size()` indexing bugs.
  - Upgraded `audit_isa.py` with `v_wmma_i32_16x16x16_iu8` `neg_lo/neg_hi` verification, hot MoE VGPR cliff enforcement (`<=96` / `<=192`), and non-zero exit on audit failure.
  - Verified full 1M-context × 2-slot `DeepSeek-V4.1-Flash-1214-HTR-1.65BPW` serving on 128 GB Strix Halo (`--engram-cache-mib 1024 --prefix-cache-mib 256 --kv-cache-dir /var/cache/dsv41-kv --kv-cache-gb 32`, `+3.19 GiB` `MemAvailable` free, `39.84 tok/s` Greedy E2E / `37.53 tok/s` `T=1.0` E2E on 8-prompt × 256-token suite, up to `52.27 tok/s` greedy Python codegen).

## 0.0.1 — 2026-12-23

Speculative decoding, Dynamic Tree-Shrink DP & LM4 W-TinyLFU Engram serving throughput release on AMD Strix Halo (`gfx1151`), zero weight mutation:

- **Dynamic Tree-Shrink DP (`src/dsv41_scheduler.cpp`, `src/dsv41_scheduler.hpp`, default ON):** Stops expanding low-confidence Post-Markov tree branches early (`T ∈ [DSV41_TREE_MIN_T .. DSV41_TREE_BUDGET]`, default `2..6`) whenever adding the next candidate node lowers expected tokens / verify latency on Strix Halo's live-measured 384-expert MoE + Engram latency curve (`47.63–83.59 ms/step` for `T=1..6`, calibration scale `DSV41_TREE_SHRINK_SCALE=0.65`). Cuts mean tree size from `6.32 → 4.52` (`-22%–30%` drafted tokens and proportional Engram NVMe read savings) and improves controlled 8-prompt × 256-token Engram-ON ABBA decode over fixed/adaptive `T=6/T=8` from **`42.67 → 45.49 tok/s` Greedy (`+6.6%`)** and **`36.82–38.83 → 41.74–42.03 tok/s` at official DeepSeek `T=1.0` (`+7.5%–14.2%`)**. Opt-out switch: `DSV41_TREE_SHRINK=0` reverts bit-exact to legacy `T=6/T=8` adaptive expansion. Added CPU unit tests in `tests/test_dsv41_server.cpp`.
- **LM4-packed (`144 B/row`) + W-TinyLFU default Engram cache (`src/engram.cpp`, `src/engram.hpp`):** Stores cached Engram rows in packed `LM4_G32_FP16` (`144 B/row` vs `512 B/row` BF16, `3.07×` capacity: `12.30M` vs `4.00M` rows at `2 GiB`) with a `1%` Window + `99%` Main + `4-bit` Count-Min Sketch W-TinyLFU admission filter (`60/40` L1/L14 split). Bitwise-identical BF16 dequant, scan-resistant hot-set retention (`98.82%` vs `0.00%` under adversarial longdoc scans; `41×`–`135×` fewer hot-replay NVMe reads in live `dsv41-loom-serve` A/B). Opt-out switches: `DSV41_ENGRAM_PACKED_LM4=0`, `DSV41_ENGRAM_CACHE_POLICY=lru`. Added `tests/test_engram_lru_bench.cpp` (`make tests`).

- **WMMA Tree Sparse Attention kernel (`kernels/dsv41_tree_attn.hip` -> `build/dsv41_tree_attn.hsaco`):** New RDNA 3.5 `B_K=32` WMMA MQA sparse tree attention kernel (`k_sparse_attn_mqa_wmma_tree`) sharing every SWA BF16 + NVFP4 K load across all 64 heads in LDS with fused in-register forward Q-RoPE (`w64=0`, `spills=0`, `priv=0`, `scratch_ops=0`; 160/160 exact greedy parity vs pure `T=1` autoregressive across the `WIN=128` sliding-window boundary).
- **1M-context tree verify support:** Added a compact 4 KiB per-step tree RoPE cos/sin table in `verify_tree_slot` so tree speculative verification works cleanly with table-free FP64-turns RoPE (`DSV41_ROPE_CW=1`) at full `1,048,576`-token context.
- **B=1 Tier-3 Post-Markov Adaptive Tree (`T=6`, escalating to `T=8` on uncertain forks):** New `Dsv41Scheduler::run_tree_verify` wired directly below Tier-2 Deep-SAM, expanding exact post-Markov token-conditioned tree frontiers (`DSV41_TREE_BUDGET=6`, `DSV41_ADAPTIVE_TREE=1`, `DSV41_ADAPTIVE_LOW_P=0.55`). Matches exact target `top_p`/`top_k`/`min_p` support during `0-TV` Philox-Gumbel DICE drafting.
- **Full-vocabulary BF16 DSpark drafting + draft temperature sharpening by default:** Eliminates the FrSpec-16K 23% OOV penalty by default (`DSV41_FRSPEC=1` to opt back in) and sharpens probabilistic draft proposals (`DSV41_DSPARK_TAU=0.75` tree / `0.80` linear) while preserving exact `0-TV` target distribution under `T > 0`.
- **Engram 60/40 L1/L14 LRU budget split (`src/engram.cpp`):** Splits `--engram-cache-mib` 60% L1 / 40% L14 by default (`DSV41_ENGRAM_L14_PCT`, default `40`), preventing sustained serving decode stalls on DRAM-less HMB NVMe SSDs where uncached L14 reads exceed the L0–L13 overlap window.
- **Parallel build fix (`audit_isa.py`):** Use per-process temporary files via `tempfile.NamedTemporaryFile` instead of a shared `/tmp/dev_elf_0.hsaco` path so `make -j8 all` is race-free.

## 0.0.0 — 2026-12-22

First explicitly versioned release of HTR-Loom-Serve-DeepSeek, the bare-host C++20 OpenAI-compatible serving engine for DeepSeek-V4.1-Flash-1214 HTR-W1.1 on AMD Strix Halo (`gfx1151`):

- `VERSION` file and `src/version.hpp` (`HTR_LOOM_SERVE_DSV_VERSION`); `dsv41-loom-serve --version` / `-V` and version in the startup banner.
- Checkpoint references (README, test/bench default model paths) point to the renamed Hugging Face repos: `hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW` (default), `-HTR-1.65BPW`, `-HTR-3.125BPW`.
- Shipped 1M-context default serving profile: `--max-seq-len 1048576`, `--max-seqs 2`, `--engram-cache-mib 2048` (2 GiB Engram/PLE LRU), `--prefix-cache-mib 2048` (2 GiB Block-128 KV prefix cache + bounded `WinKv` boundary LRU), **32 GiB NVMe Tier-2 `O_DIRECT` + `io_uring` persistent KV cache ON by default** (`--kv-cache-dir`, default `$XDG_CACHE_HOME/dsv41-kv` or `~/.cache/dsv41-kv`, `--kv-cache-gb 32`, `--no-kv-cache` to opt out, with automatic startup `O_DIRECT` probe + RAM-only fallback), `--dspark-k 5` + Deep-SAM, and DeepSeek-V4.1-Flash-1214 recommended sampling defaults (`temperature=1.0`, `top_p=1.0`, uncapped `max_tokens`).
- Dynamic indexer strip-chunking (`b_idx_scores <= 128 MiB`, `idx_strip=32` at 1M ctx), per-pool BMW slot stride fix for `slot >= 1`, and automatic table-free FP64-turns RoPE for `max_seq_len >= 128K` (saving ~2.5 GiB at 1M ctx).
- Wired `Dsv41PrefixCache` into `Dsv41Engine`, `Dsv41Scheduler`, and `/health` metrics (`prefix_cache_mib`, `prefix_cache_used_bytes`, `prefix_cache_pages`) with exact cold-vs-warm token parity.
