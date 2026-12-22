# Changelog

The version lives in `VERSION` and `src/version.hpp`; releases are tagged `v<version>`.

## 0.0.0 — 2026-12-22

First explicitly versioned release of HTR-Loom-Serve-DeepSeek, the bare-host C++20 OpenAI-compatible serving engine for DeepSeek-V4.1-Flash-1214 HTR-W1.1 on AMD Strix Halo (`gfx1151`):

- `VERSION` file and `src/version.hpp` (`HTR_LOOM_SERVE_DSV_VERSION`); `dsv41-loom-serve --version` / `-V` and version in the startup banner.
- Checkpoint references (README, test/bench default model paths) point to the renamed Hugging Face repos: `hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW` (default), `-HTR-1.65BPW`, `-HTR-3.125BPW`.
- Shipped 1M-context default serving profile: `--max-seq-len 1048576`, `--max-seqs 2`, `--engram-cache-mib 2048` (2 GiB Engram/PLE LRU), `--prefix-cache-mib 2048` (2 GiB Block-128 KV prefix cache + bounded `WinKv` boundary LRU), **32 GiB NVMe Tier-2 `O_DIRECT` + `io_uring` persistent KV cache ON by default** (`--kv-cache-dir`, default `$XDG_CACHE_HOME/dsv41-kv` or `~/.cache/dsv41-kv`, `--kv-cache-gb 32`, `--no-kv-cache` to opt out, with automatic startup `O_DIRECT` probe + RAM-only fallback), `--dspark-k 5` + Deep-SAM, and DeepSeek-V4.1-Flash-1214 recommended sampling defaults (`temperature=1.0`, `top_p=1.0`, uncapped `max_tokens`).
- Dynamic indexer strip-chunking (`b_idx_scores <= 128 MiB`, `idx_strip=32` at 1M ctx), per-pool BMW slot stride fix for `slot >= 1`, and automatic table-free FP64-turns RoPE for `max_seq_len >= 128K` (saving ~2.5 GiB at 1M ctx).
- Wired `Dsv41PrefixCache` into `Dsv41Engine`, `Dsv41Scheduler`, and `/health` metrics (`prefix_cache_mib`, `prefix_cache_used_bytes`, `prefix_cache_pages`) with exact cold-vs-warm token parity.
