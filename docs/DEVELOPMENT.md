# Development

## Build targets

| Target | Builds |
|---|---|
| `make all` | GPU kernels and the server |
| `make hsaco` | GPU kernels only: 20 Loom and 4 HIP modules |
| `make server` | `build/dsv41-loom-serve` |
| `make xdna` | Optional NPU binaries |
| `make tests` | Tests and benchmarks |
| `make tools` | Engram FP8-to-LM4 converter |
| `make dist` | Release tarball in `dist/`; needs `build/engram_meta.bin` |

Each kernel build runs `audit_isa.py`, which reports spills, scratch use and register counts. Set `AUDIT_ISA=0` to skip it.

## Tests

```bash
export DSV41_MODEL_DIR=/path/to/checkpoint
build/test_dsv41_server "$DSV41_MODEL_DIR"     # CPU only: tokenizer, tool-call parser, sampler, suffix matcher
build/test_hrx_ops_abi                         # GPU kernel interface
build/test_dsv41_vision "$DSV41_MODEL_DIR" build out.bin photo.jpg   # vision model on the GPU
build/test_dsv41_batch_graph --no-engram --dspark-k 5   # 6C-6F: prompts must get identical logits alone and prefilled together
build/test_dsv41_batch_graph --no-engram --dspark-k 5 --max-seqs 8 --max-seq-len 1048576   # large contexts have no RoPE tables
build/test_dsv41_indexer                   # needs only the GPU kernels, no model
build/test_dsv41_verify_batch              # drafting and draft checks, together and alone, must agree
DSV41_NO_FUSED_VERIFY_BATCH=1 build/test_dsv41_verify_batch   # same, for the path used above 16,384 tokens
build/bench_decode "$DSV41_MODEL_DIR" prompt.ids 256 1 greedy -   # token IDs in a text file; no draft model
build/bench_prefill_depths --no-engram --depths 512,1024,2048,4096
```

`TEST 3A` checks the last six tokens of eight text passages (`tests/verify_passages.hpp`) together and one at a time. The two use different kernels, so they round differently, and a rounding difference can swap two experts with nearly equal router scores. A token may therefore agree with the plain decode run or any of eight whose history has a few bits flipped. The mean KL against the plain run must also stay under 0.001; losing a single history entry pushes it over. `TEST 3A-LAYER` feeds both paths the same input at every layer and holds each layer to a tight limit.

## Changing kernels

Most `.loom` files are written by scripts in `tools/kernelgen/`. Change the script and regenerate; edits made directly to a generated file are lost the next time it runs.

```bash
python3 tools/kernelgen/generate.py           # rewrite kernels/
python3 tools/kernelgen/generate.py --check   # compare only
```

Five kernels have no generator and are edited directly: `b1_fusions_w6`, `b1_ring4_stream`, `dsv41_idx_loom`, `dsv41_mqa_short_t1k` and `dsv41_w6_graph_utils`. For the rest, `--check` should report that every kernel matches.

## Layout

| Path | Contents |
|---|---|
| `src/dsv41_engine.*`, `src/dsv41_scheduler.*` | Model execution, batching, speculative decoding |
| `src/dsv41_http_server.*`, `src/dsml_fsm.hpp` | HTTP API and tool-call parsing |
| `src/dsv41_weights.*`, `src/htr_w11_kernels.*` | Checkpoint loading and HTR kernel dispatch |
| `src/dsv41_vision.*` | Image decoding and the vision model |
| `src/dsv41_dspark.*`, `src/dual_sam.hpp` | Draft model and repeated-text matcher |
| `src/engram.*`, `src/prefix_cache.*` | Engram tables on SSD; prefix cache in RAM and on disk |
| `src/hrx_ctx.*`, `src/dsv41_ops_hrx.*` | HRX runtime wrapper and GPU dispatch |
| `kernels/` | Loom and HIP GPU kernels; NPU kernels in `kernels/xdna/` |
| `tools/`, `tests/` | Metadata generator, converter, load generator, clock script; tests and benchmarks |
