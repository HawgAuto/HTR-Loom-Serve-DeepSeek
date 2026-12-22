# Changelog

The version lives in `VERSION` and `src/version.hpp`; releases are tagged `v<version>`.

## 0.0.0 — 2026-12-22

First explicitly versioned release of HTR-Loom-Serve-DeepSeek, the bare-host C++20 OpenAI-compatible serving engine for DeepSeek-V4.1-Flash-1214 HTR-W1.1 on AMD Strix Halo (`gfx1151`). Code is the published `main` as of commit `2f3a08c`, plus version metadata:

- `VERSION` file and `src/version.hpp` (`HTR_LOOM_SERVE_DSV_VERSION`).
- `dsv41-loom-serve --version` / `-V`; the version is printed in the startup banner.
- Checkpoint references (README, test/bench default model paths) point to the renamed Hugging Face repos: `hstolte/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW` (default), `-HTR-1.65BPW`, `-HTR-3.125BPW`.
- No engine, kernel or API behavior changes.
