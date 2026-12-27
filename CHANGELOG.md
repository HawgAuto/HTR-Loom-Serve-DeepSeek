# Changelog

The version lives in `VERSION` and `src/version.hpp`; releases are tagged `v<version>`.

## 0.0.6 — 2026-12-26

- **Prefill runs in FP16 by default:** new FP16 kernels for the MoE and dense layers replace INT8. Against an FP64 reference, each layer's error drops from 1.1-2.0% to about 0.17%. Speed is within 3% of INT8 on long prompts, and about 10% faster at 100 tokens. `DSV41_IU8_WMMA=1` brings INT8 back.
- **Faster short prompts:** about 33% faster at 64-100 tokens, 25% at 128-256, 12% at 512-600, 8% at 1,024 and 5% at 2,048. Output is bit-identical from 128 tokens up; shorter prompts round slightly differently, with the same accuracy.
  - On a short prompt most experts get only a few tokens. New MoE kernels handle experts with up to 6 tokens at up to twice the speed.
  - Dense layers now split their work to fill the GPU. Small matrices used to leave most of it idle.
- **Short prompts that arrive together are prefilled together:** 16 prompts of 65 tokens take 1.8 s instead of 4.6 s. Before, prompts under 128 tokens always ran one after another, and prompts of any length ran layers 20-39 one at a time.
  - It now also happens with the prefix cache on, for new prompts under 384 tokens. With 8 short chats at once, the slowest first token came down from 1.8 s to 0.6 s. The first chat in such a group waits for the whole group.
  - Each prompt gets the same answer, bit for bit, as when it runs alone. The exception is prompts over 256 tokens with drafting off, where the last layer rounds slightly differently. Prompts under 32 tokens still run on their own.
  - Prompts of 32-127 tokens round slightly differently than in 0.0.5.
- **Faster decode with several chats, and faster draft checks:** steps are 13% faster with two chats, 14% with four and 17% with eight. Checking six drafted tokens is 7% faster for one chat and 14% for four. All chats now go through attention in one GPU launch. Short draft checks and prompts of 2-15 tokens now store attention weights in BF16, which raises that step's error against FP64 from 0.166% to 0.18%. Near-tied tokens can come out differently than in 0.0.5.
- **Fewer wasted draft checks with 2-4 chats:** the server used to check three drafted tokens for every chat, even when the draft model expected them to be wrong. It now checks only the ones worth their time. Decode is 6-9% faster with two chats. With four it is 6% faster at temperature 0 and unchanged at 0.7.
  - The draft model's confidence was a raw score for some requests and a probability for others. It is now always a probability, so `--dspark-conf-thresh` takes a value from 0 to 1.
  - The step times behind the decision, also used for a single chat, were out of date and have been measured again.
- **Drafting for all chats at once:** with 2-4 chats, the draft model used to run once per chat. Now one pass covers them all, which takes about 12 ms instead of 27 for four chats. With the fix below, decode is 10-16% faster with two chats and 10-19% with four, on top of the gain above.
  - Two chats now get up to five drafts each instead of three.
- **Fixed drafts that were rejected for no reason:** at a temperature above 0 with no `top_p` or `top_k`, which is the default, drafts for 2-4 chats were picked with different random numbers than the final check uses. Answers were still correct, only slower. The same bug affected single chats when `DSV41_TREE_BUDGET=0`.
- **Faster `top_p`:** filtering one token's candidates takes 0.12 ms instead of 0.72, with the same result.
- **Faster steps of 9 to 15 tokens:** 2-4% faster. Router scores and four dense layers fell back to slower kernels at these sizes.
- **Tests:** `TEST 3A` now uses eight real-text passages and also limits the mean KL. Its old six-token prompt had two experts tied almost exactly, so rounding alone could fail it. `test_dsv41_verify_batch` now covers sequences with different numbers of drafts, drafting together, and whether the GPU picks the same token as the sampler.
- **Faster long-prompt attention, on by default:** same output, bit for bit. It also no longer risks reading an earlier prompt's history when two prompts have the same length (only possible before with `DSV41_USE_COMP_BF16=1`, which is gone).
- **The optional NPU no longer slows down the first prompt after a pause:** the NPU goes to sleep after a few idle seconds and takes 0.1-0.15 s to wake. With `DSV41_ENABLE_NPU=1`, that made a 2,048-token prompt about 2% slower than using the GPU alone. The server now wakes the NPU when a request arrives, lets the GPU do the work until it is ready, and keeps it awake for 30 seconds after the last request (`DSV41_NPU_KEEP_AWAKE_S`).
  - The NPU is still off by default. It makes 2,048-token prompts about 4-5% faster, but it uses INT8 and can change the output: at temperature 0, three of five test prompts gave different text than on the GPU.
  - The NPU kernels come in a separate download, the release package ending in `-npu`. To use them, start the server with `DSV41_ENABLE_NPU=1`.
- **Fixed a crash at large contexts with drafting off:** with `--max-seq-len` of 131072 or more and `--dspark-k 0`, two or more chats at once stopped the server. Decoding several chats read RoPE tables that are not built at that size.
  - At these context sizes, prompts that arrive together are still prefilled one after another.
- **Fixed tool-call markup showing up as text:** when a reply hit its token limit inside a tool call, requests without streaming got the raw `<｜DSML｜ calls>` block as text, and lost any complete calls before it. Streaming did the same if the reply stopped before the tool's name.
  - Complete calls are now kept. Without streaming, the unfinished one is left out; streaming still sends the arguments written so far.
  - The finish reason is `length` or `max_tokens`, not `tool_calls`. `/v1/responses` without streaming reports `incomplete`.
- **Prefill work reaches the GPU sooner:** submitting it in small groups makes prefill 4-10% faster in both formats, with identical output.

## 0.0.5 — 2026-12-24

- **Chats running together no longer mix up their context:** with drafting on and two to four requests generating at once, many layers used the last request's choice of which earlier context to read for every request. Prompts over about 512 tokens could get wrong facts or numbers, at any temperature. Versions 0.0.2 to 0.0.4 have this bug. 0.0.4 listed it as a wording change at temperature 0, which understated it.
- **Better drafts for long chats running together:** when one of them is past 16,384 tokens, the draft model was fed another request's data. This only cost speed.
- **Keep-alives:** the server now sends one after 10 seconds of silence, for the whole request: in the queue, during prefill, and while generating. Streams get an SSE comment, or a `ping` event on `/v1/messages`. Replies that are not streamed get blank lines before the JSON. Before, only `/v1/messages` streams had them, and only until the first token. Change the interval with `--keep-alive-sec`.
  - Once a keep-alive has gone out on a reply that is not streamed, the status is already 200, so a later failure is reported as an `error` object in the body.
- **Streamed tool calls:** the call's name is sent as soon as it is known, and text arguments follow as they are written. Numbers, lists and objects are sent when complete. Before, the whole call arrived at the end.
- **`/v1/responses` streaming** now includes tool calls, which were missing, and the output items in `response.completed`.
- **Cut-off tool calls** now report `length` or `max_tokens` when the token limit stops generation inside a call.
- **Tests:** added `test_dsv41_verify_batch`, and keep-alive and tool-call streaming tests in `test_dsv41_server`.

## 0.0.4 — 2026-12-24

- **Repeatable prefill:** the same prompt could give different answers from run to run, on INT8 and FP16. Long prompts pick which earlier compressed entries each token reads, and two kernels in that step were wrong:
  - `dsv41_indexer_scores_bf16_wmma_v2_loom` wrote scores four at a time and skipped a group that ran past the end. When the entry count was not a multiple of four, the newest one to three entries kept whatever was in memory. This could happen on any prompt over 1,024 tokens, in every earlier release.
  - `dsv41_indexer_topk_causal_loom`, used above 8,192 entries, returned its picks in a different order on each run. The server now uses `k_indexer_topk_causal` at every length. It keeps a fixed order and was faster in the kernel test. The old kernel is gone.
- **Results no longer depend on the chunk size:** chunks under 128 tokens use the FP16 kernels and larger ones INT8, so a short last chunk changed precision partway through a prompt. A longer prompt is no longer cut that way. This applies to single requests, batches, image prompts, and prompts that arrive while others are generating.
- **Batched prefill:** `prefill_step` runs slices of several prompts in one pass, from any position, and prefilling prompts together gives the same first token and next-token odds as prefilling them alone. The server uses it when prompts arrive together and the prefix cache is off.
- **INT8-off fix:** prefill with `DSV41_IU8_WMMA=0` works again, and MoE scratch buffers are sized for the whole prefill chunk.
- **Tests:** added `test_dsv41_indexer`, which checks both kernels against the CPU.
- **Known issue, not new:** with drafting on, temperature 0 does not always pick the model's top token, so wording can change when several requests run at once. For plain greedy output, use `--dspark-k 0` with `DSV41_DEEP_SAM=0`.

## 0.0.3 — 2026-12-24

- **Image input:** chat, Responses and Anthropic Messages requests accept pictures as base64 data, web links or local file paths. It runs DeepSeek's own vision model on the GPU, loaded only while a request needs it.
- **Kernel generators:** `tools/kernelgen/` holds the Python scripts that write 13 of the 19 Loom kernels. `generate.py --check` reports any kernel that no longer matches its generator.
- **Sampling fix:** GPU sampling ignored the temperature when a batch held a single sequence. The server samples a lone request on the CPU, so this could only affect a token when a batch shrank to one mid-step.
- **Tests:** added `bench_decode` and `test_dsv41_vision`.

## 0.0.2 — 2026-12-24

- **Prebuilt package:** `make dist` builds a self-contained Linux tarball for `gfx1151` with the server, `libhrx.so`, the GPU kernels and the Engram metadata. No compiler, Bazel, HIP or Python is needed to run it.
- **Repeatable single-token decode:** fixed a race in `dsv41_mhc_post_t1_loom_bf16` and `_f32`. Each workgroup updates the residual state in place, and one wave could overwrite a channel before another had read it. About 10% of single-token decode steps gave slightly different logits when repeated, which could change greedy output. With the fix, 0 of 6,000 repeated steps differed, at the same speed.
- **Test fix:** `test_htr_w11_perf` no longer page-faults on undersized MoE plan buffers.

- **Docs and cleanup:** rewrote the README and moved benchmarks, configuration and development notes into `docs/`. The build instructions now use the `htr/gfx1151` HRX branch, because the server does not compile against current upstream HRX. `tools/gen_engram_meta.py` now explains that it needs `tokenizers<1`. Removed unused `src/http_server.*` and `configs/`, and tidied comments; the compiled kernel code is identical when built with the same compilers.

- **Sub-2048 cold prefill, XDNA2 NPU Wave32-SoA compatibility, `DSW2` prefix-cache DSpark restore, and CED concurrent prefill (`src/dsv41_weights.cpp`, `src/engram.cpp`, `src/engram.hpp`, `src/dsv41_npu_shared.cpp`, `src/htr_w11_kernels.cpp`, `src/dsv41_dspark.cpp`, `src/dsv41_dspark.hpp`, `src/dsv41_engine.cpp`, `src/dsv41_engine.hpp`, `src/dsv41_scheduler.cpp`):**
  - `EmbedRowCache` (`src/dsv41_weights.cpp`): added `POSIX_FADV_RANDOM` on `embed.weight` (eliminating 4 MiB sequential kernel readahead storms ahead of Engram `io_uring` bursts) plus lock-free Top-8K hot lookup, collision-free deduplicated 8-thread `pread`, and parallel 4x HC replication (`38.9 ms -> 2.6 ms` at `T=2000`, bit-exact, `0 B` extra RAM).
  - `EngramReader` (`src/engram.cpp`, `src/engram.hpp`): tuned default `io_uring` queue depth `256 -> 128` so 8 sub-rings stay within NVMe `nr_requests` without blk-mq tag contention, and enabled 8-thread reads starting at `>= 2,048` ops (`T >= 128`).
  - `Dsv41NpuSharedExpert` (`src/dsv41_npu_shared.cpp`): added `unrepack_wave32_soa_to_aos()` bounce unpack during XDNA2 NPU shared-expert weight packing so `DSV41_ENABLE_NPU=1` works cleanly alongside GPU `SOA_DENSE` (`sh` encoder latency `55.7 -> 9.9 ms` at `T=1024`, `79.9 -> 14.5 ms` at `T=1536`, `112.1 -> 22.7 ms` at `T=2000`; default `DSV41_NPU_SH_MIN_T=512`). Cold standalone `1.65 bpw` prefill (`0%` Engram hit, `ced_tail=256`) reaches `1,020 tok/s` (`T=2000`) on GPU-only and `1,015–1,073 tok/s` (`T=1536`) / `1,082–1,083 tok/s` (`T=2000`) with `DSV41_ENABLE_NPU=1`.
  - Dense prefill (`src/htr_w11_kernels.cpp`, `src/dsv41_engine.cpp`): enabled `t64_soa` IU8 dense path for `T = 33..127` (`-39.6 ms` at `T=64`; opt-out `DSV41_T64_DENSE=0`) and single-pass `wq_b` when `b_htr_sx_` fits `T * QLR`.
  - Prefix cache + DSpark (`src/dsv41_dspark.{hpp,cpp}`, `src/dsv41_engine.{hpp,cpp}`, `src/dsv41_scheduler.cpp`): checkpoint and restore DSpark's 3-layer sliding-window KV ring alongside 40-layer `WinKvSnapshot` in RAM and NVMe Tier-2 (`DSW2` header, backward-compatible with `DSW1`), enabling `>= 1`-token suffix prefix hits (`36.9 ms` RAM hit at `suffix=1`, `2.54 ms` NVMe Tier-2 restore).
  - Concurrent serving & batched verify (`src/dsv41_engine.{hpp,cpp}`, `src/dsv41_scheduler.cpp`): wired CED-compressed (`L00..L19` + `L20` compressor + final `ced_tail`) chunked prefill inside `step_mixed_yoco()`, single-pass ragged `verify_batch()`, async GPU D2D sliding-window verify backup, and deferred post-verify DSpark seeding.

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
