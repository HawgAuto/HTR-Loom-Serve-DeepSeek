# Development

## Build targets

| Target | Builds |
|---|---|
| `make all` | GPU kernels and the server |
| `make hsaco` | GPU kernels only: 19 Loom and 4 HIP modules |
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
build/test_dsv41_batch_graph --no-engram --dspark-k 5
build/test_dsv41_indexer                   # needs only the GPU kernels, no model
build/test_dsv41_verify_batch              # drafted tokens checked together and alone must agree
DSV41_NO_FUSED_VERIFY_BATCH=1 build/test_dsv41_verify_batch   # same, for the path used above 16,384 tokens
build/bench_decode "$DSV41_MODEL_DIR" prompt.ids 256 1 greedy -   # token IDs in a text file; no draft model
build/bench_prefill_depths --no-engram --depths 512,1024,2048,4096
```

Known numerical note (`TEST 3A`): In `test_dsv41_batch_graph`, `verify_slot(T=6)` uses single-accumulator `m16_k` while `T=1` uses split-K `dense_sk` (`sk_wg=2/4/8`). On one synthetic token (`row=2`, `pos=8`), the 1-ULP FP32 summation-order difference flips one top-6 MoE expert boundary (`cos=0.9815` vs `0.985` warning floor, exact top-1 token match `344==344`, all other 5 rows `0.99916–0.99995`). Running with `DSV41_NO_DENSE_SK=1` brings `row=2` to `cos=0.9913` (`PASS > 0.990`).

## Changing kernels

Most `.loom` files are written by scripts in `tools/kernelgen/`. Change the script and regenerate; edits made directly to a generated file are lost the next time it runs.

```bash
python3 tools/kernelgen/generate.py           # rewrite kernels/
python3 tools/kernelgen/generate.py --check   # compare only
```

Six kernels have no generator and are edited directly: `b1_fusions_w6`, `b1_ring4_stream`, `dsv41_idx_loom`, `dsv41_mqa_short_t1k`, `dsv41_w6_graph_utils` and `w13_c64_i8epi`. `--check` lists `htr_w11_dense`: the generator has since gained shorter decoders for some bit widths, which measured no faster, so the published file is the older, tested one.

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
