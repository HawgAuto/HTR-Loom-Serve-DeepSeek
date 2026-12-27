# Configuration

`build/dsv41-loom-serve --help` lists every flag. Flags override environment variables.

## Server flags

| Flag | Default | Meaning |
|---|---|---|
| `--model DIR` | `DSV41_MODEL_DIR` or `HTR_MODEL_DIR` | Checkpoint directory |
| `--kernels DIR` | `build` | Directory with the compiled `.hsaco` files |
| `--host`, `--port` | `0.0.0.0`, `8000` | Listen address. There is no authentication; use `127.0.0.1` unless something in front handles access |
| `--max-seq-len N` | `1048576` | Context length |
| `--max-seqs N` | `2` | Concurrent sequences, 1 to 48. More slots need a shorter context |
| `--max-prefill-t N` | `11264` | Largest prefill chunk |
| `--engram-dir DIR` | same as `--model` | Directory containing `engram_ssd/` |
| `--engram-meta PATH` | `build/engram_meta.bin` | File written by `tools/gen_engram_meta.py`. If it is missing, the server starts with Engram off |
| `--engram-cache-mib N` | `2048` | RAM cache for Engram rows |
| `--no-engram` | | Run without the Engram tables |
| `--prefix-cache-mib N` | `2048` | RAM prefix cache; `0` turns prefix caching off |
| `--kv-cache-dir DIR` | `$XDG_CACHE_HOME/dsv41-kv` or `~/.cache/dsv41-kv` | Prefix cache on disk, kept across restarts. Needs `O_DIRECT`; otherwise the server uses RAM only |
| `--kv-cache-gb N` | `32` | Disk cache size; `0` or `--no-kv-cache` turns it off |
| `--dspark-k K` | `5` | Draft length, 0 to 5. Three or four chats use at most 3. `0` skips loading the 3.5 GiB draft model |
| `--dspark-max-batch N` | `4` | Largest batch that uses the draft model |
| `--dspark-conf-thresh F` | off | Drop draft tokens below this confidence, from 0 to 1. With several chats, this replaces the automatic choice |
| `--think-budget N` | `0` | Reasoning token cap: negative is off, `0` is automatic |
| `--vision-resident` | | Keep the 926 MiB vision model loaded. By default it loads for each request with images. `DSV41_VISION_RESIDENT=1` does the same |
| `--no-graph` | | Disable captured decode graphs |
| `--load-threads N` | `8` | Weight loader threads |
| `--keep-alive-sec S` | `10` | Longest silence during a request before the server sends a keep-alive. `0` turns them off |
| `--model-id ID` | `deepseek-v4.1-flash` | Model name reported by the API |

Requests that set no sampling parameters use `temperature=1.0`, `top_p=1.0`, and no output limit other than the remaining context.

## Environment variables

These are the useful ones. The source reads many more switches for kernel debugging.

| Variable | Default | Meaning |
|---|---|---|
| `DSV41_CED_TAIL` | `256` | Prompt tokens that run through the upper 20 layers during prefill. `0` runs all of them: exact, but slower |
| `DSV41_TREE_BUDGET` | `6` | Largest draft tree, in tokens. `0` uses a single draft sequence |
| `DSV41_TREE_SHRINK` | `1` | Only check drafted tokens that are worth their verify time |
| `DSV41_TREE_MIN_T` | `2` | Smallest tree when shrinking |
| `DSV41_TREE_SHRINK_SCALE` | `0.65` | Calibration for the shrink decision |
| `DSV41_ADAPTIVE_TREE` | `1` | With `DSV41_TREE_SHRINK=0`, grow to 8 tokens at uncertain points |
| `DSV41_ADAPTIVE_LOW_P` | `0.55` | Probability that counts as uncertain for the setting above |
| `DSV41_DSPARK_TAU` | `0.75` tree, `0.80` linear | Draft sampling temperature |
| `DSV41_FRSPEC` | `0` | `1` drafts from a reduced 16K vocabulary |
| `DSV41_DEEP_SAM` | on | `0` turns off drafting from repeated text |
| `DSV41_ENGRAM_PACKED_LM4` | `1` | Keep cached rows packed (144 bytes, not 512) |
| `DSV41_ENGRAM_CACHE_POLICY` | `wtinylfu` | `lru` uses a plain LRU cache |
| `DSV41_ENGRAM_L14_PCT` | `40` | Share of the Engram cache given to layer 14 |
| `DSV41_ENABLE_NPU` | `0` | `1` runs shared experts on the XDNA2 NPU during prefill (the release package includes the NPU kernels; source builds need `make xdna`). About 4-5% faster on 2K-token prompts, but it uses INT8, so the output can differ from the GPU's. The same prompt can also give different text after an idle spell, because the GPU does this work while the NPU wakes up |
| `DSV41_NPU_SH_MIN_T` | `512` | Shortest prefill sent to the NPU |
| `DSV41_NPU_KEEP_AWAKE_S` | `30` | Seconds to keep the NPU awake after the last request. `0` leaves it to the driver, and prompts then wait for the NPU to wake up |
| `DSV41_EMBED_SSD_CACHE` | `1` | `0` keeps the whole embedding table in RAM (about 1.1 GiB more) |
| `DSV41_ROPE_CW` | `1` from 128K context | Compute rotary embeddings without a lookup table |
| `DSV41_NO_DENSE_SK` | `0` | `1` makes single-token and batched verify use the same summation order |
| `DSV41_IU8_WMMA` | `0` | `1` runs prefill with the INT8 kernels: about 3% faster on prompts over 2K tokens, and slower under 1K, with 7 to 12 times the rounding error per layer |
| `DSV41_IU8_MOE`, `DSV41_IU8_DENSE` | follow `DSV41_IU8_WMMA` | The same choice for the MoE layers or the dense layers alone |
| `DSV41_NO_COMP_BF16` | `0` | `1` turns off the faster long-prompt attention kernel. The output is identical |
| `DSV41_PROFILE` | `0` | Print timing details |

`DSV41_MODEL_DIR`, `DSV41_KERNEL_DIR`, `DSV41_PREFIX_CACHE_MIB`, `DSV41_KV_CACHE_DIR`, `DSV41_KV_CACHE_GB` and `DSV41_THINK_BUDGET` match the flags of the same name.

## Clocks

The server never changes system settings. An optional script does, and needs root for everything except `status`:

```bash
./tools/strix-halo-power.sh status
sudo ./tools/strix-halo-power.sh boost   # faster short prefills
sudo ./tools/strix-halo-power.sh auto    # back to defaults
```
