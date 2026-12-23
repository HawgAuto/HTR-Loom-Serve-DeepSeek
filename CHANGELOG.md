# Changelog

The version lives in `VERSION` and `src/version.hpp`; releases are tagged `v<version>`.

## Unreleased

- **LM4-packed (`144 B/row`) + W-TinyLFU default Engram cache (`src/engram.cpp`, `src/engram.hpp`):** Stores cached Engram rows in packed `LM4_G32_FP16` (`144 B/row` vs `512 B/row` BF16, `3.07×` capacity: `12.30M` vs `4.00M` rows at `2 GiB`) with a `1%` Window + `99%` Main + `4-bit` Count-Min Sketch W-TinyLFU admission filter (`60/40` L1/L14 split). Bitwise-identical BF16 dequant, scan-resistant hot-set retention (`98.82%` vs `0.00%` under adversarial longdoc scans; `41×`–`135×` fewer hot-replay NVMe reads in live `dsv41-loom-serve` A/B). Opt-out switches: `DSV41_ENGRAM_PACKED_LM4=0`, `DSV41_ENGRAM_CACHE_POLICY=lru`. Added `tests/test_engram_lru_bench.cpp` (`make tests`).

## 0.0.1 — 2026-12-22

Speculative decoding & serving throughput release (+21% to +27% live decode speedup on AMD Strix Halo `gfx1151`, zero weight mutation):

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
