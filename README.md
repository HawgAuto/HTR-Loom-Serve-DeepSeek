# HTR Loom Serve — DeepSeek

**Version `0.0.0`** · [Releases](https://github.com/HawgAuto/HTR-Loom-Serve-DeepSeek/releases) · [Changelog](CHANGELOG.md)

Bare-host, native C++20 OpenAI-compatible serving engine for **DeepSeek-V4.1-Flash-1214 (HTR-W1.1 trellis-quantized)** on **AMD Strix Halo** (`gfx1151` RDNA 3.5 GPU + optional `XDNA2` `AIE2P` NPU + Zen 5 CPU, unified LPDDR5X).

No Docker, no PyTorch, no Python runtime in the serving path. The server binary links only `libhrx.so` (from [`ROCm/hrx-system`](https://github.com/ROCm/hrx-system)) plus `libc`/`libstdc++`/`libpthread`/`libm`. Core HTR-W1.1 trellis GEMV/WMMA, MoE, RHT-128, sparse attention, indexer, DSpark, and Gumbel-argmax GPU kernels are written in Loom Low-IR (`kernels/*.loom`) and compiled to `gfx1151` code objects with `loom-compile`, alongside two HIP utility modules (`kernels/dsv41_kernels_ops.hip` and `kernels/dsv41_attn_opt.hip`) compiled via `hipcc --genco`.

> Sibling engine to [`HawgAuto/HTR-Loom-Serve`](https://github.com/HawgAuto/HTR-Loom-Serve) (ERNIE-5.5) and [`HawgAuto/DeepStrix`](https://github.com/HawgAuto/DeepStrix) (unquantized NVMe-streaming DeepSeek-V4.1-Flash-1214).

## Highlights

- **Resident 106 GiB HTR-W1.1 serving on 128 GB Strix Halo:** 40 layers of DeepSeek-V4.1-Flash-1214 packed into Wave32-SoA weight slabs with in-place repack at load (~51 s cold load, ~1.5 GiB host RSS outside GPU BOs).
- **1M-context default serving profile:** Ships out of the box with `1,048,576`-token context (`--max-seq-len 1048576`), `2` concurrent slots (`--max-seqs 2`), `2 GiB` Engram/PLE LRU cache (`--engram-cache-mib 2048`), `2 GiB` Block-128 RAM KV prefix cache (`--prefix-cache-mib 2048`) backed by a **`32 GiB` NVMe Tier-2 `O_DIRECT` + `io_uring` persistent KV cache** (`--kv-cache-dir`, default `$XDG_CACHE_HOME/dsv41-kv` or `~/.cache/dsv41-kv`, `--kv-cache-gb 32`), `DSpark-5 + Deep-SAM`, automatic table-free FP64-turns RoPE (`>= 128K`), strip-chunked indexer (`b_idx_scores <= 128 MiB`), and [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) recommended sampling (`temperature=1.0`, `top_p=1.0`, uncapped `max_tokens` up to remaining context).
- **Full DeepSeek-V4.1 architecture support:** Multi-head Latent / Compressed KV (`cr=2` carry ring + sliding window), DeepSeek Sparse Attention (DSA) with Loom BF16 WMMA indexer + BMW block pruning, Sinkhorn-20 Manifold-Constrained Hyper-Connections (`mHC`), 384-expert top-6 MoE (`HTR-W1.1`), and SSD-backed `LM4_G32_FP16` **Engram** conditional memory via `io_uring` + LRU cache.
- **Continuous batching & HrxGraph decode:** 3-segment SuperGraph capture up to `B=32` (`max_seqs` up to 48) with on-GPU argmax and Philox-Gumbel sampling.
- **DSpark-5 speculative decoding + Dual-SAM suffix matcher:** 3-layer MTP draft model (`--dspark-k 5` by default; `0` to disable) with Adaptive PAV pruning, `T=6` graphed verify, exact KV rollback, and `0-TV` Dual-SAM suffix matching.
- **OpenAI- & Anthropic-compatible HTTP server:** `/v1/chat/completions`, `/v1/messages`, `/v1/completions`, `/v1/responses`, `/v1/models`, `/health`, `/metrics` (Prometheus), DSML tool-call FSM, `--think-budget`, and Block-128 BLAKE3 KV prefix caching with bounded `WinKv` boundary LRU.
- **Zero hidden privilege escalation:** The engine never invokes `sudo` or writes `/sys` power/DPM/EPP knobs. Optional host-level clock/EPP tuning is provided separately in `tools/strix-halo-power.sh`.

## Measured Performance

Measured on AMD Strix Halo (`gfx1151`, 40 CU, 128 GB LPDDR5X-8000, GMKtec EVO-X2, host default `dpm=auto` + `EPP=balance_performance`) on `DeepSeek-V4.1-Flash-1214-HTR-1.55BPW`:

### Live HTTP Server (`B = 1`, Engram ON + Deep-SAM + DSpark-5 + Adaptive PAV + 0-TV DICE)

End-to-end `/v1/chat/completions` requests through `dsv41-loom-serve` with the full 3-tier speculative stack active (Tier-1 `|DSML|` FSM → Tier-2 Deep-SAM suffix matcher up to `K=47` → Tier-3 DSpark-5 `K=5` + Adaptive PAV + `0-TV` DICE) and NVMe `lm4` Engram enabled (`--engram-dir <model_dir> --engram-meta build/engram_meta.bin --dspark-k 5`):

| Workload (`dsv41-loom-serve`, Engram ON) | Prompt / Gen | Wall Speed | Pure Decode | Draft Accept | Speedup vs. Target-Only |
|---|---:|---:|---:|---:|---:|
| **Code refactor / edit** (high-overlap Deep-SAM `K≤47` + DSpark-5, greedy) | `578` / `561` tok | **`59.47 tok/s`** | **`67.75 tok/s`** | `511 / 806` (`63.4%`) | **`~2.6×`** *(68.48 dec w/ `--no-engram`)* |
| **Python code generation** (LRU cache, greedy) | `43` / `512` tok | **`37.23 tok/s`** | **`38.30 tok/s`** | `330 / 527` (`62.6%`) | **`1.46×`** *(vs. `25.51` base)* |
| **Reasoning / thinking** (`T=0.6`, `top_p=0.95`, `thinking=ON`) | `58` / `382` tok | **`31.86 tok/s`** | — | — | **`1.36×`** *(vs. `23.34` base)* |
| **Technical explanation** (virtual memory, greedy) | `49` / `512` tok | **`30.83 tok/s`** | **`31.66 tok/s`** | `262 / 439` (`59.7%`) | **`1.35×`** *(vs. `23.51` base)* |
| **Creative prose** (`T=0.7`, `top_p=0.95`, `0-TV` DICE) | `38` / `512` tok | **`26.53 tok/s`** | **`27.06 tok/s`** | `218 / 425` (`51.3%`) | **`1.18×`** *(vs. `23.17` base)* |

### Engine Microbenchmarks (`test_dsv41_batch_graph`, `--no-engram`)

Bare C++ engine loops (without scheduler / Deep-SAM / Adaptive PAV):

| Benchmark | Config | Latency | Throughput | Parity |
|---|---|---:|---:|---|
| Cold model load (40L, 106.2 GiB + DSpark 3.54 GiB) | `max_seqs=32`, `max_seq_len=32768` | `48.5 s` | — | — |
| Decode `B=1` (`HrxGraph` ON vs OFF) | `T=1`, `dspark=OFF` / `ON` | `37.8–39.8 ms/tok` | **`25.1–26.4 tok/s`** | `min_cos=1.000000`, `tok_match=YES` |
| Decode `B=1` raw DSpark-5 smoke (no Deep-SAM/PAV) | `K=5`, 28-tok prompt, `draft=5.3 ms` (`996 tok/s`), `verify=76.7 ms` | `35.4 ms/tok` eff. | **`28.25 tok/s`** (`1.12×`) | `self=OK`, `mean_acc=1.37` |
| Decode `B=4` (`SuperGraph` ON) | 4 concurrent slots | `67.5 ms/step` | **`59.3 tok/s`** agg. | `min_cos=0.9984` vs `B=1`, `1.0000` graph |
| Decode `B=8` (`SuperGraph` ON) | 8 concurrent slots | `95.6 ms/step` | **`83.7 tok/s`** agg. | `min_cos=0.9984` vs `B=1`, `1.0000` graph |
| Decode `B=16` steady-state (`SuperGraph` ON) | 16 concurrent slots | `126.4–130.3 ms/step` | **`122.8–126.6 tok/s`** agg. | `min_cos=0.9969` vs `B=1`, `0/16` argmax diff |
| Decode `B=32` steady-state (`SuperGraph` + GPU argmax) | 32 concurrent slots | `233.5–241.6 ms/step` | **`132.5–137.0 tok/s`** agg. | `min_cos=1.0000` graph, `0/32` argmax diff |

### Prefill (`bench_prefill_depths --no-engram`, `ced_tail=256`)

| Prompt Length | Host Default (`dpm=auto`, `EPP=balance_performance`) | External Host Boost (`tools/strix-halo-power.sh boost`) | Delta |
|---:|---:|---:|---:|
| `T=512` | `789.3 ms` (**`648.7 tok/s`**) | `738.7 ms` (**`693.1 tok/s`**) | `+6.8%` |
| `T=1024` | `1,176.5 ms` (**`870.4 tok/s`**) | `1,096.2 ms` (**`934.1 tok/s`**) | `+7.3%` |
| `T=2048` | `2,154.8 ms` (**`950.5 tok/s`**) | `2,073.0 ms` (**`987.9 tok/s`**) | `+3.9%` |
| `T=4096` | `3,754.9 ms` (**`1,090.8 tok/s`**) | `3,767.0 ms` (**`1,087.3 tok/s`**) | `-0.3%` |

Batched prefill (`prefill_batch_slots` vs serial `prefill_slot`, `min_cos=1.000000`, `tok_match=YES`):
- `B=8 × 35` (280 tok): `248.0 tok/s` (`2.27×` vs serial)
- `B=16 × 35` (560 tok): `296.8 tok/s` (`2.72×` vs serial)
- `B=16 × 65` (1,040 tok): `349.4 tok/s` (`2.35×` vs serial)

## Build

Requirements:
- Linux on AMD Strix Halo (`gfx1151`, 128 GB unified RAM recommended for full 40L resident serving)
- Built [`ROCm/hrx-system`](https://github.com/ROCm/hrx-system) providing `libhrx.so`, `libhrx/include`, and `loom-compile`
- `g++` (C++20, AVX-512)
- `hipcc` + `clang-offload-bundler` (build-time only, to compile `kernels/dsv41_kernels_ops.hip` and `kernels/dsv41_attn_opt.hip` into standalone `.hsaco` objects; the server binary itself does **not** link HIP or ROCm runtime libraries)

```bash
make -j8 all HRX_ROOT=/path/to/hrx-system LOOM_COMP=/path/to/loom-compile
```

Optional build targets:
- `make -j8 hsaco` — compile all 19 `.loom` + 2 `.hip` GPU code objects into `build/`
- `make -j8 xdna` — compile optional XDNA2 NPU shared-expert `.xdna` binaries (`DSV41_ENABLE_NPU=1`)
- `make -j8 tests` — build kernel parity, prefill depth, and batch-graph test binaries
- `make -j8 tools` — build `build/convert_engram_fp8_to_lm4`

Set `AUDIT_ISA=0` if `llvm-objdump`/`llvm-readelf` are not installed on the build host (or let `audit_isa.py` skip automatically).

## Run

Download an HTR-W1.1 checkpoint of DeepSeek-V4.1-Flash-1214 (see [`HawgAuto/Deepseek-1214-HTR-vs-EXL3`](https://github.com/HawgAuto/Deepseek-1214-HTR-vs-EXL3) for KLD4 quality benchmarks across bitrates):

```bash
hf download hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW \
  --local-dir models/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW
```

If using Engram conditional memory, generate `build/engram_meta.bin` once from the model's `tokenizer.json`:

```bash
python3 tools/gen_engram_meta.py \
  --tokenizer models/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW/tokenizer.json \
  --out build/engram_meta.bin
```

Start the server with the shipped default profile (**1M context, `max_seqs=2`, `2 GiB` Engram LRU, `2 GiB` RAM + `32 GiB` NVMe Tier-2 persistent Block-128 KV prefix cache, `DSpark-5 + Deep-SAM`, DeepSeek sampling `temperature=1.0` / `top_p=1.0` / uncapped `max_tokens`**):

```bash
build/dsv41-loom-serve \
  --model models/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW \
  --kernels build \
  --engram-dir models/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW \
  --engram-meta build/engram_meta.bin \
  --host 0.0.0.0 \
  --port 8000
```

All default profile parameters can be overridden on the CLI (`--max-seq-len`, `--max-seqs`, `--engram-cache-mib`, `--prefix-cache-mib`, `--kv-cache-dir`, `--kv-cache-gb`, `--dspark-k`, `--think-budget`). The `32 GiB` NVMe Tier-2 persistent KV cache (`O_DIRECT` + `io_uring`, surviving restarts) defaults to `$XDG_CACHE_HOME/dsv41-kv` or `~/.cache/dsv41-kv` and falls back to RAM-only if the directory does not support `O_DIRECT`; pass `--no-kv-cache` or `--kv-cache-gb 0` to disable disk caching, `--prefix-cache-mib 0` to disable prefix caching entirely, `--no-engram` if you do not have the SSD `engram_ssd/` LM4 tables on disk, or `--dspark-k 0` to skip loading the 3.54 GiB draft model. (`--engram-dir` takes the checkpoint root directory containing `engram_ssd/`.)

At 1M context (`max_seq_len=1048576`, `max_seqs=2`), total GTT usage is `~109.1 GiB` (thanks to NVFP4 compressed KV `~0.96 GiB/slot`, automatic table-free FP64-turns RoPE saving `512 MiB`, and dynamic indexer strip-chunking `idx_strip=32` capping `b_idx_scores` at `128 MiB` inside the scratch arena), leaving `~5.5 GiB` available on a 128 GB Strix Halo host before the 2 GiB prefix cache fills. Verified on live HTTP traffic: `5,557`-token warm prefix cache hit achieves `5,248 / 5,557` (`94.4%`) cached tokens, `5,989 ms → 977 ms` (`6.1×` faster end-to-end wall time), and exact token-for-token greedy parity with cold prefill.

Check the build with `build/dsv41-loom-serve --version` (prints `dsv41-loom-serve 0.0.0`); the version is also shown in the startup banner.

Query via any OpenAI-compatible client at `http://localhost:8000/v1` (health check at `/health`, Prometheus metrics at `/metrics`).

### Optional Host Power Tuning

```bash
./tools/strix-halo-power.sh status   # inspect GPU DPM + CPU governor/EPP (no root)
sudo ./tools/strix-halo-power.sh boost  # dpm=high + EPP=power (+4-7% short prefill burst)
sudo ./tools/strix-halo-power.sh auto   # restore dpm=auto + EPP=balance_performance
```

## Key Flags & Environment Variables

- **Server CLI flags:** `--model`, `--kernels`, `--engram-dir`, `--engram-meta`, `--engram-cache-mib` (default `2048`), `--prefix-cache-mib` (default `2048`; `0`=off), `--kv-cache-dir DIR` (NVMe Tier-2 `O_DIRECT` + `io_uring` persistent KV cache, default `$XDG_CACHE_HOME/dsv41-kv` or `~/.cache/dsv41-kv`), `--kv-cache-gb N` (default `32`; `0`=off), `--no-kv-cache`, `--no-engram`, `--max-seqs <1..48>` (default `2`), `--max-seq-len` (default `1048576`), `--max-prefill-t` (default `2048`), `--dspark-k <0..5>` (default `5`), `--dspark-conf-thresh`, `--dspark-max-batch`, `--no-graph`, `--think-budget`, `--load-threads`, `--model-id`, `--host`, `--port`, `--version`.
- **Path & cache env vars:** `DSV41_MODEL_DIR` (or `HTR_MODEL_DIR`), `DSV41_KERNEL_DIR` (or `HTR_KERNEL_DIR`), `DSV41_PREFIX_CACHE_MIB`, `DSV41_KV_CACHE_DIR`, `DSV41_KV_CACHE_GB`, `DSV41_ROPE_CW` (auto `1` for `max_seq_len >= 131072`).
- **Runtime / debug switches:** `DSV41_ENABLE_NPU=1` (opt-in XDNA2 shared-expert offload), `DSV41_CED_TAIL` (compressed early-exit tail depth, `0` = full 40L exact), `DSV41_NO_DENSE_SK=1` (disable `T=1` split-K dense GEMV for strict `T=1` vs `T=6` reduction parity), `DSV41_NO_B1_FUSIONS=1`, `DSV41_NO_DSPARK_FAST_LOOM=1`.

## Tests

Set `DSV41_MODEL_DIR` to your checkpoint directory before running model-backed tests:

```bash
export DSV41_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW
build/test_dsv41_server "$DSV41_MODEL_DIR"        # CPU-only tokenizer, DSML FSM, sampler, suffix matcher
build/test_hrx_ops_abi                             # GPU kernel ABI + op smoke
build/test_dsv41_batch_graph --no-engram --dspark-k 5
build/bench_prefill_depths --no-engram --depths 512,1024,2048,4096
```

**Known numerical note (`TEST 3A`):** In `test_dsv41_batch_graph`, `verify_slot(T=6)` uses single-accumulator `m16_k` while `T=1` uses split-K `dense_sk` (`sk_wg=2/4/8`). On one synthetic token (`row=2`, `pos=8`), the 1-ULP FP32 summation-order difference flips one top-6 MoE expert boundary (`cos=0.9815` vs `0.985` warning floor, exact top-1 token match `344==344`, all other 5 rows `0.99916–0.99995`). Running with `DSV41_NO_DENSE_SK=1` brings `row=2` to `cos=0.9913` (`PASS > 0.990`).

## Layout

- `src/` — C++20 engine (`dsv41_engine`), HTR-W1.1 kernel dispatch (`htr_w11_kernels`), HRX context (`hrx_ctx`), ops dispatcher (`dsv41_ops_hrx`), weight loader (`dsv41_weights`), DSpark drafter (`dsv41_dspark`), Engram `io_uring` table engine (`engram`), NPU shared-expert bridge (`dsv41_npu_shared`), tokenizer, DSML tool-call FSM, prefix cache, scheduler, HTTP server
- `kernels/` — 19 Loom Low-IR GPU modules (`*.loom`), 2 HIP utility modules (`*.hip`), and 2 XDNA2 NPU modules (`kernels/xdna/*.loom`)
- `tools/` — Engram metadata generator (`gen_engram_meta.py`), FP8-to-LM4 Engram converter (`convert_engram_fp8_to_lm4.cpp`), concurrent HTTP load generator (`bench_concurrent_http.py`), optional host power helper (`strix-halo-power.sh`)
- `tests/` — FP64 reference generator, kernel parity, Engram, server CPU unit tests, prefill depth bench, batch/graph E2E suite
- `configs/` — device-pool profiles (`devices.strix-gpu.json`, `devices.strix-fullbox.json`)
- `docs/` — research lineage and references ([`docs/REFERENCES.md`](docs/REFERENCES.md))

## References & License

MIT License (see [`LICENSE`](LICENSE)). See [`docs/REFERENCES.md`](docs/REFERENCES.md) for research papers, quantization lineage, and open-source systems credited in this repository.
