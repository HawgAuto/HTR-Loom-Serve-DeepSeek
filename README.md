<img src="assets/hero.png" alt="HTR Loom Serve DeepSeek: a 549B-parameter MoE, served from one 128 GB mini PC" width="100%">

# HTR Loom Serve: DeepSeek

A C++20 inference server for [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on AMD Strix Halo. It keeps the full 549B-parameter MoE in the memory of one 128 GB machine, with up to 1M tokens of context, takes text and images, and serves OpenAI- and Anthropic-style APIs.

There is no Docker, PyTorch or Python in the serving path. The GPU kernels are written in [Loom](https://github.com/ROCm/hrx-system) and HIP for `gfx1151`, and the weights use [HTR](https://github.com/HawgAuto/HTR-HaloTrellis-Quantizer) trellis quantization.

[Quick start](#quick-start) · [Benchmarks](docs/BENCHMARKS.md) · [Configuration](docs/CONFIGURATION.md) · [Development](docs/DEVELOPMENT.md) · [Changelog](CHANGELOG.md)

## Performance

Version 0.0.7 on a GMKtec EVO-X2 (Ryzen AI Max+ 395, Radeon 8060S `gfx1151`, 128 GB LPDDR5X-8000, default clocks, 1M context, Engram on). All charts are generated directly from the verified `v0.0.7` tables in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) by [`assets/charts.py`](assets/charts.py).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/workloads-dark.svg">
  <img src="assets/workloads-light.svg" alt="Version 0.0.7 end-to-end tokens per second at 1.55 and 1.65 bpw: Python code, greedy, 55.9 and 57.2; Python code, temperature 1.0, 53.9 and 53.3; 8-prompt suite, greedy, 48.0 and 46.2; 8-prompt suite, temperature 1.0, 44.3 and 44.8; Technical explanation, greedy, 42.1 and 44.0; Reasoning, temperature 0.6, 38.1 and 41.0; Creative prose, temperature 0.7, 29.8 and 28.4; without drafting 28.5 and 27.8" width="100%">
</picture>

With DSpark-5 tree speculation and `0-TV` DICE, every tested workload beats undrafted decode (including creative prose), with structured code reaching `55.9–57.2 tok/s`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/scaling-dark.svg">
  <img src="assets/scaling-light.svg" alt="Version 0.0.7 batched decode at 1.55 bpw rises from 28.5 tokens per second for 1 sequence to 177.0 for 32 steady-state, and at 1.65 bpw from 27.8 to 169.8; 1M-context real-text prefill from 512 to 16,384 tokens rises from 721 to 1,468 at 1.55 bpw and from 712 to 1,462 at 1.65 bpw" width="100%">
</picture>

For near-lossless quality (`96.47%` QuantMark Fidelity, `0.0390` exact `fp64` KL), `3.125 bpw` (`208.1 GiB`) streams cold experts from 2× Gen4 NVMe through a `~100–103 GiB` UMA cache with zero swap:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/streaming-3125-dark.svg">
  <img src="assets/streaming-3125-light.svg" alt="Version 0.0.7 3.125 bpw SSD-streamed decode on 2x Gen4 NVMe: Settled C++20 coding 29.5 avg / 35.4 peak, Settled C++20 reasoning 26.6 avg / 29.3 peak, Unseen C++20 24.0, Unseen Python 21.4, Unseen prose 14.9, all-hit T=1 ceiling 25.5 tok/s; Layer-First Super-Block prefill reaches 1,268 at 4K, 1,083 at 7K, 1,296 at 16K, 1,100 cold and 1,489 tok/s warm at 24.7K" width="100%">
</picture>

[docs/BENCHMARKS.md](docs/BENCHMARKS.md) has the full tables and test conditions.

## Checkpoints

| Checkpoint | Weights in memory | Fits in 128 GB |
|---|---:|---|
| [1.55 bpw](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW) | 108.6 GiB | Yes, with more room for caches |
| [1.65 bpw](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.65BPW) | 114.5 GiB | Yes |
| [3.125 bpw](https://huggingface.co/hstolte/DeepSeek-V4.1-Flash-1214-HTR-3.125BPW) | 208.1 GiB | Yes, via 2-pool NVMe SSD expert streaming (`~95–105 GiB` UMA cache) |

Sizes include the draft model. The model cards have quality results.

## Quick start

### 1. Check the machine

You need:

- A Strix Halo machine with 128 GB of memory, running Linux, with little else using memory
- About 220 GB of free space on a fast NVMe drive
- glibc 2.38 or newer, such as Ubuntu 24.04. No ROCm install is needed

Linux must allow the GPU to use nearly all system memory. The test machine boots with:

```text
amdgpu.gttsize=126976 ttm.pages_limit=32505856
```

### 2. Get the server

```bash
curl -LO https://github.com/HawgAuto/HTR-Loom-Serve-DeepSeek/releases/download/v0.0.7/HTR-Loom-Serve-DeepSeek-v0.0.7-linux-x86_64-gfx1151.tar.gz
tar xf HTR-Loom-Serve-DeepSeek-v0.0.7-linux-x86_64-gfx1151.tar.gz
cd HTR-Loom-Serve-DeepSeek-v0.0.7-linux-x86_64-gfx1151
```

The package contains `dsv41-loom-serve`, `dsv41-repack-htr`, `libhrx.so`, all 27 GPU kernels (plus 2 optional NPU kernels), and the Engram metadata. To compile it yourself, see [Build from source](#build-from-source).

### 3. Download the model

```bash
hf download hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.65BPW \
  --exclude "hessians_dense/*" --local-dir models/htr-1.65bpw
```

Engram is the model's lookup memory, read from the SSD while it runs.

### 4. Run

```bash
build/dsv41-loom-serve --model models/htr-1.65bpw \
  --engram-cache-mib 1024 --prefix-cache-mib 256 \
  --host 127.0.0.1 --port 8000
```

Loading took between 34 seconds and just under 3 minutes in our checks, depending on the SSD. Then:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain unified memory in two sentences."}]}'
```

Check that `/health` shows `"engram_ready":true`. If the metadata file is missing, the server still starts and reports `ok`, but runs without Engram.

> [!WARNING]
> The server has no authentication and listens on all network interfaces unless you pass `--host`. Keep it on `127.0.0.1`, or put an authenticating proxy in front of it.

### Running 3.125 bpw (K3Plus SSD-streamed MoE)

`3.125 bpw` (`197.75 GiB` routed MoE) exceeds 128 GB unified memory, so `dsv41-loom-serve` automatically enables two-pool UMA caching (`~95–105 GiB`, EB-Hyp + `io_uring` `O_DIRECT` + Layer-First Super-Block prefill) when it detects `K3Plus` metadata. First repack the routed experts into Wave32-SoA stripes across 1 or 2 Gen4 NVMe drives:

```bash
build/dsv41-repack-htr \
  --model models/DeepSeek-V4.1-Flash-1214-HTR-3.125BPW \
  --packed-dirs /mnt/fast/k3p_pack,/home/user/k3p_pack \
  --stripe-weights 1,1 --threads 8 --verify

build/dsv41-loom-serve \
  -m models/DeepSeek-V4.1-Flash-1214-HTR-3.125BPW \
  --packed-dirs /mnt/fast/k3p_pack,/home/user/k3p_pack \
  -np 1 -c 32768 --headroom-gb 8 --dspark-k 5 \
  --load-hot-experts /var/cache/dsv41-k3p-hot.bin \
  --save-hot-experts /var/cache/dsv41-k3p-hot.bin \
  --host 127.0.0.1 --port 8000
```

Measured in **v0.0.7** on Strix Halo (1M context, 2× Gen4 NVMe, `K3P v2` intra-expert 2× NVMe striping at **12.87–13.05 GB/s** `O_DIRECT` + `ADAPT_LOG` EB-Hyp eviction + precision-gated real-router look-ahead `-7.0%` misses + Pure-Loom Wave32 mHC/QKV-RoPE/Split-K kernels + `dual_t16_soa_ks4`/VOPD BF16 GEMV + 8-wave `b128` `k3p_dedup8` + zero-copy full-graph DSpark-5 at **4.96–4.99 ms** + exact 128-boundary `win40+DSpark` saved-window prefix cache + calibrated streaming Tree-Shrink DP + MALL-LRU `EXP14` Layer-First Super-Block prefill): **29.5 tok/s** avg (**35.35 tok/s** peak; **54.3–63.2 tok/s** avg / **78.8 tok/s** peak GPU-only) on settled same-domain C++20 multi-turn coding (**26.6 tok/s** avg / **29.30 tok/s** peak with `<think>` reasoning, **96.2–98.8%** cache hit rate at `100–103 GiB` UMA cache, **100%** saved-window prefix resume in `0.8–2.6 ms`, `0` swap), **25.50 tok/s** (`39.27 ms`) warm `T=1` all-hit ceiling (**75.66 ms** `Verify T=6 @ 4K`), and **1,464–1,489 tok/s** warm (**1,100 tok/s** cold NVMe) Layer-First prefill at 24.7K (**1,060–1,079 tok/s** at 7.0K). These kernel and runtime improvements also lift `1.65 bpw` 1M-context prefill to **1,365–1,407 / 1,390–1,394 / 1,424–1,429 tok/s** (4K / 8K / 16K), `Decode T=1` to **35.31 ms** (**28.35 tok/s**, `+4.8%` vs v0.0.6), `BATCH_B1` to **35.15 ms** (**28.50 tok/s**), `Verify T=6` to **59.01 ms** (`+10.9%` vs v0.0.6), and `DSpark-5` to **5.09 ms**. NVMe KV prefix disk caching is opt-in (`--cache-disk-gb 0` default) to avoid unsolicited SSD wear, and requests can be inspected or cancelled via `GET /v1/requests` and `POST /v1/requests/{id}/cancel`.

## Build from source

You need `g++` with C++20, Bazel, `hipcc` and `clang-offload-bundler`.

Use the `htr/gfx1151` branch of HRX below. The server does not currently compile against the latest upstream HRX, and the branch has the compiler changes behind the published speeds.

```bash
git clone -b htr/gfx1151 https://github.com/hstolte11-collab/hrx-system.git
(cd hrx-system && bazel build //libhrx/src/libhrx:hrx //loom/src/loom/tools/loom-compile)

git clone https://github.com/HawgAuto/HTR-Loom-Serve-DeepSeek.git
cd HTR-Loom-Serve-DeepSeek
make -j8 all HRX_ROOT="$PWD/../hrx-system" \
  LOOM_COMP="$PWD/../hrx-system/bazel-bin/loom/src/loom/tools/loom-compile/loom-compile"
```

Then create the Engram metadata, once, after downloading the model:

```bash
python3 -m venv .venv && .venv/bin/pip install "tokenizers<1" numpy
.venv/bin/python tools/gen_engram_meta.py \
  --tokenizer models/htr-1.65bpw/tokenizer.json --output build/engram_meta.bin
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat, with streaming, tool calls and reasoning |
| `POST /v1/responses` | OpenAI Responses |
| `POST /v1/completions` | Text completion |
| `POST /v1/messages` | Anthropic Messages |
| `GET /v1/models` | Model list |
| `GET /v1/requests`, `POST /v1/requests/{id}/cancel` | Inspect or cancel active/queued requests |
| `GET /health`, `GET /metrics` | Status and Prometheus metrics (incl. cancellation & cache counters) |

### Streaming

Streamed tool calls arrive as they are written. The server sends a keep-alive after 10 seconds of silence, so clients do not time out on long prompts; change that with `--keep-alive-sec`.

### Images

Send pictures in chat, Responses or Anthropic Messages requests. A picture can be base64 data, a web link, or a path to a file on the server:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "/home/me/photo.jpg"}},
    {"type": "text", "text": "What is in this picture?"}]}]}'
```

JPEG, PNG, GIF and BMP work; WebP does not yet. Each picture uses up to 1,024 tokens. The vision model takes no memory until a request has a picture, then loads for that request (926 MiB). Pass `--vision-resident` to keep it loaded. Web links need `curl` on the server.

## How it works

- **Weights:** 384 experts per layer, stored at 1 to 3 bits per weight and decoded by the GPU kernels as they run.
- **Drafting:** a small draft model proposes a tree of tokens and the main model checks them in one pass. A second matcher drafts from repeated text, which helps with code edits.
- **Engram:** 103 GiB of lookup tables stay on the SSD, with recently used rows cached in RAM.
- **Prefix cache:** repeated prompt prefixes are reused from RAM, or from disk after a restart.

## Limitations

- It runs this one model family, on `gfx1151` only.
- Long prompts use an approximation by default: only the last 256 tokens go through the upper 20 layers. Set `DSV41_CED_TAIL=0` for exact prefill, which is slower.
- The first prompts after a cold start can be very slow while the SSD settles. In one check, a 2,686-token prompt took 82 seconds; similar prompts a few minutes later took under 3.
- At 1M context, 1.65 bpw leaves only about 3 GiB of memory free.

## Credits and license

[MIT](LICENSE). [docs/REFERENCES.md](docs/REFERENCES.md) credits the papers and projects this builds on. Related: [HTR Loom Serve](https://github.com/HawgAuto/HTR-Loom-Serve) for ERNIE-5.5 and [DeepStrix](https://github.com/HawgAuto/DeepStrix) for unquantized weights streamed from NVMe.
