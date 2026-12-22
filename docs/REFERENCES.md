# Research & References

`HTR-Loom-Serve-DeepSeek` is a bare-host C++20 and Loom Low-IR serving engine for **DeepSeek-V4.1-Flash-1214 (HTR-W1.1)** on **AMD Strix Halo** (`gfx1151` GPU + optional `XDNA2` `AIE2P` NPU + Zen 5 CPU). This page tracks the published research papers, hardware manuals, and open-source systems incorporated or credited here.

For the underlying HTR trellis quantization codec, calibration pipeline, and quantizer bibliography (`QTIP`, `QuIP#`, `CurveTQ`, `MaCa`, `MoEQuant`), see [`HawgAuto/HTR-HaloTrellis-Quantizer`](https://github.com/HawgAuto/HTR-HaloTrellis-Quantizer) and [`HawgAuto/Deepseek-1214-HTR-vs-EXL3`](https://github.com/HawgAuto/Deepseek-1214-HTR-vs-EXL3).

---

## 1. DeepSeek-V4.1 Architecture & Serving Primitives

| Method / Component | Source | Link | Role in `HTR-Loom-Serve-DeepSeek` |
|---|---|---|---|
| **DeepSeek-V4.1-Flash-1214** | DeepSeek-AI | [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Target 40-layer sparse-MoE architecture (`384` routed experts top-6, `5120` hidden, `64×512` MLA/compressed KV with `cr=2` carry ring, DSA sparse indexer, Sinkhorn-20 `mHC`, Engram conditional memory, 3-layer MTP). |
| **Sinkhorn Manifold-Constrained Hyper-Connections (`mHC`)** | R. Sinkhorn (1964) | Ann. Math. Stat. 1964 | Fused 4-stream doubly-stochastic residual mixing (`kernels/dsv41_prefill.loom`, `kernels/dsv41_kernels_ops.hip`). |
| **FlashAttention-2 (Online Softmax Tiling)** | T. Dao (ICLR 2024) | [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) | Tiled online-softmax MQA/DSA attention kernels (`kernels/dsv41_prefill.loom`, `kernels/dsv41_attn_b1.loom`, `kernels/dsv41_attn_b2_ragged.loom`, `kernels/dsv41_mqa_short_t1k.loom`). |
| **Radix / Block-Aligned Prefix Caching** | L. Zheng et al., *SGLang* (NeurIPS 2024) | [arXiv:2312.07104](https://arxiv.org/abs/2312.07104) | Motivates BLAKE3 prefix KV snapshotting across sessions (`src/prefix_cache.{hpp,cpp}`). |

---

## 2. Speculative Decoding & Suffix Matching

| Method / Component | Source | Link | Role in `HTR-Loom-Serve-DeepSeek` |
|---|---|---|---|
| **Speculative Decoding (`0-TV` Exact Rejection Sampling)** | Y. Leviathan et al. (ICML 2023); C. Chen et al. | [arXiv:2211.17192](https://arxiv.org/abs/2211.17192) · [arXiv:2302.01318](https://arxiv.org/abs/2302.01318) | Exact lossless rejection sampling & residual resampling in `src/sampler.{hpp,cpp}` and `src/dsv41_scheduler.cpp`. |
| **DSpark Multi-Token Drafting (`K=1..5`)** | `HawgAuto/HTR-Loom-Serve` & DeepSeek MTP heads | [HawgAuto/HTR-Loom-Serve](https://github.com/HawgAuto/HTR-Loom-Serve) | 3-layer MTP draft execution, confidence pruning, and `T=6` graphed verify with exact KV rollback (`src/dsv41_dspark.{hpp,cpp}`, `kernels/dsv41_dspark_fast.loom`). |
| **Dual-SAM (Bounded Reverse-Chain Suffix Matcher)** | ALDRISE Engine (`Aldrise/aldrise-qwen4-spark`, Apache-2.0); *SAM-Decoding* / *SuffixDecoding* | [Aldrise/aldrise-qwen4-spark](https://github.com/Aldrise/aldrise-qwen4-spark) · [arXiv:2411.10666](https://arxiv.org/abs/2411.10666) · [arXiv:2411.04975](https://arxiv.org/abs/2411.04975) | Bounded intrusive suffix matcher (`src/dual_sam.hpp`) with exact `0-TV` verification for repetitive code/JSON/multi-turn outputs. |

---

## 3. Quantization, RDNA 3.5 (`gfx1151`) & XDNA2 (`AIE2P`) Systems Lineage

| Method / Component | Source | Link | Role in `HTR-Loom-Serve-DeepSeek` |
|---|---|---|---|
| **HTR-W1.1 Trellis Codec (`rdna24`, `k4=4..20`)** | `HawgAuto/HTR-HaloTrellis-Quantizer`; built on **QTIP** (NeurIPS 2024), **QuIP#** (ICML 2024), & **CurveTQ** | [HTR-HaloTrellis-Quantizer](https://github.com/HawgAuto/HTR-HaloTrellis-Quantizer) · [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) · [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) | Wave32-SoA variable-bitrate trellis layouts, RHT-128 incoherence transforms, and `gfx1151` GEMV/WMMA decode & prefill kernels (`kernels/htr_w11_{rht128,dense,moe}.loom`, `src/htr_w11_kernels.{hpp,cpp}`). |
| **HRX / Loom Low-IR Runtime & Compiler** | AMD ROCm `hrx-system` (`libhrx.so`, `loom-compile`) | [ROCm/hrx-system](https://github.com/ROCm/hrx-system) | Bare-host unified GPU (`amdgpu://0`) + NPU (`xdna://0`) runtime (`src/hrx_ctx.{hpp,cpp}`) and Low-IR compiler for all `.loom` kernels. |
| **DeepStrix HIP Utility Kernel Lineage** | `HawgAuto/DeepStrix` | [HawgAuto/DeepStrix](https://github.com/HawgAuto/DeepStrix) | Source lineage for `kernels/dsv41_kernels_ops.hip` and XDNA2 shared-expert `.loom` kernels (`kernels/xdna/`). |
| **Halogen & CIRU Strix Halo Kernel Patterns** | `peonist-ai/halogen-flash-server`; `ciru-ai` | [halogen-flash-server](https://github.com/peonist-ai/halogen-flash-server) · [ciru-ai](https://github.com/ciru-ai) | Inspired fused `gate+up` SwiGLU MoE prefill, Wave32-SoA layouts, and RDNA 3.5 bandwidth/cache scheduling patterns. |
| **ExLlamaV3 / EXL3 & `exlr8`** | `turboderp-org/exllamav3`, `kindlingai/exlr8` | [exllamav3](https://github.com/turboderp-org/exllamav3) · [exlr8](https://github.com/kindlingai/exlr8) | Foundational trellis quantization and low-bit kernel co-design lineage inherited through HTR. |
