# Configuration

`build/dsv41-loom-serve --help` lists every flag. Flags override environment variables. Legacy flag names from earlier releases remain accepted.

## Core server flags

| Flag | Default | Meaning |
|---|---|---|
| `-m, --model DIR` | `DSV41_MODEL_DIR` or `HTR_MODEL_DIR` | Checkpoint directory |
| `-a, --alias ID` | `deepseek-v4.1-flash` | Model name reported by the API (legacy: `--model-id`) |
| `--host`, `--port` | `0.0.0.0`, `8000` | Listen address. There is no authentication; use `127.0.0.1` unless something in front handles access |
| `-np, --parallel N` | `2` | Concurrent sequences, `1` to `48` (legacy: `--max-seqs`). More slots need a shorter context |
| `-c, --ctx-size N` | `1048576` | Context length (legacy: `--max-seq-len`) |
| `-ub, --ubatch-size N` | `11264` | Largest prefill micro-chunk (legacy: `--max-prefill-t`) |
| `-b, --batch-size N` | `16384` | Layer-First streaming prefill super-block tokens |
| `-to, --timeout SEC` | `0` | Per-request wall-clock generation timeout in seconds (`0` = off) |
| `--keep-alive-sec S` | `10` | Longest silence during a request before the server sends a keep-alive (`0` turns them off) |
| `--kernels DIR` | `build` | Directory with the compiled `.hsaco` files |
| `--load-threads N` | `8` | Weight loader threads |
| `-V, --version` | | Print version and exit |

## KV & Engram caching

| Flag | Default | Meaning |
|---|---|---|
| `-cram, --cache-ram MiB` | `2048` | RAM Block-128 KV prefix cache size in MiB; `0` turns prefix caching off (legacy: `--prefix-cache-mib`) |
| `--cache-disk-gb GiB` | `0` (off) | Opt-in NVMe Tier-2 persistent KV prefix cache capacity in GiB (legacy: `--kv-cache-gb`) |
| `--cache-disk-dir DIR` | `$XDG_CACHE_HOME/dsv41-kv` or `~/.cache/dsv41-kv` | Persistent KV cache directory; needs `O_DIRECT` (legacy: `--kv-cache-dir`) |
| `--no-cache-disk` | | Explicitly disable NVMe Tier-2 persistent KV cache (legacy: `--no-kv-cache`) |
| `--engram-dir DIR` | same as `--model` | Directory containing `engram_ssd/` |
| `--engram-meta PATH` | `build/engram_meta.bin` | File written by `tools/gen_engram_meta.py`. If missing, the server starts with Engram off |
| `--engram-cache-mib N` | `2048` | RAM cache for Engram rows |
| `--no-engram` | | Run without the Engram tables |

## SSD-streamed MoE (`3.125 bpw` / `K3Plus`)

| Flag | Default | Meaning |
|---|---|---|
| `--moe-streaming MODE` | `auto` | MoE streaming mode: `auto`, `on`, or `off` (`auto` activates on `K3Plus` / `3.125 bpw`) |
| `--expert-cache-gb F` | `0` (auto) | Expert UMA cache budget in GiB (`0` = `MemAvailable - headroom`) |
| `--headroom-gb F` | `6.0` | Host OS + scratch UMA headroom in GiB (`8.0` recommended for zero-swap headroom) |
| `--pool-a-frac F` | `0.57` | Pool A (`K3/K3`, 25 layers) byte share of the expert cache |
| `--packed-dirs D0,D1` | | Comma-separated `1..8` Wave32-SoA stripe directories created by `build/dsv41-repack-htr` |
| `--io-qd N` | `64` | `io_uring` `O_DIRECT` queue depth |
| `--load-hot-experts PATH` | | Preload a saved hot-expert list on startup |
| `--save-hot-experts PATH` | | Save the hottest experts on clean shutdown |
| `--spec-shed` / `--no-spec-shed` | on | Dynamically throttle DSpark on cold MoE miss bursts |
| `--spec-miss-budget N` | `24` | Average misses/token threshold for DSpark shedding |
| `--crystal-moe-prefetch PATH` | | Optional CMP2 Crystal `C_moe_prefetch` binary (async NVMe-idle staging prefetch) |
| `--ced-tail N` | `128` | CED `L20..L39` decoder tail tokens (`0` = full 40 layers) |

## Speculation, vision & misc

| Flag | Default | Meaning |
|---|---|---|
| `--dspark-k K` | `5` | Draft length, `0` to `5`. Three or four chats use at most `3`. `0` skips loading the `3.5 GiB` draft model |
| `--dspark-max-batch N` | `4` | Largest batch that uses the draft model (`0` = off) |
| `--dspark-conf-thresh F` | off | Drop draft tokens below this confidence, from `0` to `1` |
| `--think-budget N` | `0` | Reasoning token cap: negative is off, `0` is automatic, positive is explicit |
| `--vision-resident` | | Keep the `926 MiB` vision model loaded (default: loaded on demand via `O_DIRECT`). `DSV41_VISION_RESIDENT=1` does the same |
| `--vision-max-tokens N` | `1024` | Maximum visual tokens per image (`64..4096`) |
| `--no-graph` | | Disable captured decode graphs |

Requests that set no sampling parameters use `temperature=1.0`, `top_p=1.0`, and no output limit other than the remaining context.

## Environment variables

These are the most useful runtime switches. The source reads additional switches for kernel benchmarking and diagnostics.

| Variable | Default | Meaning |
|---|---|---|
| `DSV41_CED_TAIL` | `256` (resident) / `128` (streamed) | Prompt tokens that run through the upper 20 layers during prefill. `0` runs all 40 layers (exact, slower) |
| `DSV41_TREE_BUDGET` | `6` | Largest draft tree, in tokens (`0` uses a single draft sequence) |
| `DSV41_TREE_SHRINK` | `1` | Only check drafted tokens that are worth their verify time |
| `DSV41_TREE_MIN_T` | `2` | Smallest tree when shrinking |
| `DSV41_TREE_SHRINK_SCALE` | `0.65` | Calibration for the shrink decision |
| `DSV41_ADAPTIVE_TREE` | `1` | With `DSV41_TREE_SHRINK=0`, grow to `8` tokens at uncertain points |
| `DSV41_ADAPTIVE_LOW_P` | `0.55` | Probability that counts as uncertain for the setting above |
| `DSV41_DSPARK_TAU` | `0.75` tree, `0.80` linear | Draft sampling temperature |
| `DSV41_FRSPEC` | `0` | `1` drafts from a reduced 16K vocabulary |
| `DSV41_DEEP_SAM` | on | `0` turns off drafting from repeated text |
| `DSV41_NO_ROUTER_LOOKAHEAD` | `0` | `1` disables precision-gated real-router look-ahead prefetch in `3.125 bpw` streaming mode |
| `DSV41_LA_PROBE` | `A` | Real-router look-ahead probe point (`A` default; optional `B1` or `B2`) |
| `DSV41_PRED_MAX_INFLIGHT` | `2` (2× NVMe) / `1` (1× NVMe) | Maximum concurrent speculative expert reads in `HtrExpertCache` |
| `DSV41_MISS_TIMELINE` | `0` | `1` prints per-stage NVMe miss timeline breakdowns on shutdown |
| `DSV41_ENGRAM_PACKED_LM4` | `1` | Keep cached rows packed (144 bytes, not 512) |
| `DSV41_ENGRAM_CACHE_POLICY` | `wtinylfu` | `lru` uses a plain LRU cache |
| `DSV41_ENGRAM_L14_PCT` | `40` | Share of the Engram cache given to layer 14 |
| `DSV41_ENGRAM_DRAFT_PREFETCH` | `0` | `1` prefetches Engram rows for speculative draft tokens (opt-in; off by default to avoid extra random NVMe reads on high-entropy prompts) |
| `DSV41_ENABLE_NPU` | `0` | `1` runs shared experts on the XDNA2 NPU during prefill. About `4–5%` faster on 2K-token prompts, but uses INT8 so output can differ from the GPU |
| `DSV41_NPU_SH_MIN_T` | `512` | Shortest prefill sent to the NPU |
| `DSV41_NPU_KEEP_AWAKE_S` | `30` | Seconds to keep the NPU awake after the last request (`0` leaves it to the driver) |
| `DSV41_EMBED_SSD_CACHE` | `1` | `0` keeps the whole embedding table in RAM (about `1.1 GiB` more) |
| `DSV41_ROPE_CW` | `1` from 128K context | Compute rotary embeddings without a lookup table |
| `DSV41_NO_DENSE_SK` | `0` | `1` makes single-token and batched verify use the same summation order |
| `DSV41_IU8_WMMA` | `0` | `1` runs prefill with the INT8 kernels: about `3%` faster over 2K tokens, with `7–12×` higher per-layer rounding error |
| `DSV41_IU8_MOE`, `DSV41_IU8_DENSE` | follow `DSV41_IU8_WMMA` | Same choice for the MoE or dense layers alone |
| `DSV41_NO_COMP_BF16` | `0` | `1` turns off the faster long-prompt attention kernel (identical output) |
| `DSV41_PROFILE` | `0` | Print timing details |

`DSV41_MODEL_DIR`, `DSV41_KERNEL_DIR`, `DSV41_PREFIX_CACHE_MIB`, `DSV41_KV_CACHE_DIR`, `DSV41_KV_CACHE_GB`, and `DSV41_THINK_BUDGET` match the flags of the same name.

## Clocks

The server never changes system settings. An optional script does, and needs root for everything except `status`:

```bash
./tools/strix-halo-power.sh status
sudo ./tools/strix-halo-power.sh boost   # faster short prefills
sudo ./tools/strix-halo-power.sh auto    # back to defaults
```
