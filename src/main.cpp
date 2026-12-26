#include "dsv41_engine.hpp"
#include "dsv41_http_server.hpp"
#include "dsv41_scheduler.hpp"
#include "dsv41_tokenizer.hpp"
#include "version.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {

std::atomic<bool> g_stop{false};

void on_signal(int) {
  g_stop.store(true);
}

std::string default_kv_cache_dir() {
  if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
    return std::string(xdg) + "/dsv41-kv";
  }
  if (const char* home = std::getenv("HOME"); home && *home) {
    return std::string(home) + "/.cache/dsv41-kv";
  }
  return ".dsv41-kv";
}

void print_usage(const char* prog) {
  std::printf(
      "Usage: %s [options]\n"
      "  --model DIR             Model directory (or set DSV41_MODEL_DIR / HTR_MODEL_DIR)\n"
      "  --engram-dir DIR        Directory containing engram_ssd/ (default: same as --model)\n"
      "  --engram-meta PATH      Engram metadata binary (default: build/engram_meta.bin)\n"
      "  --engram-cache-mib N    Engram row cache size in MiB (default: 2048)\n"
      "  --prefix-cache-mib N    Block-128 KV prefix cache size in MiB (default: 2048; 0=off)\n"
      "  --kv-cache-dir DIR      NVMe Tier-2 persistent KV cache directory (default: $XDG_CACHE_HOME/dsv41-kv or ~/.cache/dsv41-kv)\n"
      "  --kv-cache-gb N         NVMe Tier-2 KV cache capacity in GiB (default: 32; 0=off)\n"
      "  --no-kv-cache           Disable NVMe Tier-2 persistent KV cache (RAM-only)\n"
      "  --vision-resident       Keep the 926 MiB vision tower loaded (default: load it per image request)\n"
      "  --kernels DIR           Kernel .hsaco directory (default: build)\n"
      "  --host ADDR             HTTP bind host (default: 0.0.0.0)\n"
      "  --port PORT             HTTP bind port (default: 8000)\n"
      "  --max-seqs N            Max concurrent sequences 1..48 (default: 2)\n"
      "  --max-seq-len N         Max context length (default: 1048576)\n"
      "  --max-prefill-t N       Max prefill chunk size (default: 11264)\n"
      "  --dspark-k K            DSpark draft length 0..5 (default: 5)\n"
      "  --dspark-conf-thresh F  DSpark confidence prune threshold (default: -1e9 = off)\n"
      "  --dspark-max-batch N    Max batch size using DSpark 0..48 (default: 4; 0=off)\n"
      "  --no-graph              Disable HrxGraph decode capture\n"
      "  --no-engram             Disable Engram memory tables\n"
      "  --think-budget N        Thinking token cap (<0 off, 0 auto, >0 explicit)\n"
      "  --load-threads N        Weight loader threads (default: 8)\n"
      "  --keep-alive-sec S      Longest silence before a keep-alive is sent; 0 = off (default: 10)\n"
      "  --model-id ID           API model id (default: deepseek-v4.1-flash)\n"
      "  --version, -V           Print version and exit\n"
      "  --help                  Show this message\n",
      prog);
}

}  // namespace

int main(int argc, char** argv) {
  dsv41::Dsv41EngineOptions opts;
  opts.max_seqs = 2;
  opts.max_seq_len = 1048576;
  opts.max_prefill_t = 11264;
  opts.engram_lru_mib = 2048;
  opts.dspark_k = 5;
  std::string host = "0.0.0.0";
  std::string model_id = "deepseek-v4.1-flash";
  int port = 8000;
  int think_budget = 0;
  size_t prefix_cache_mib = 2048;
  std::string kv_cache_dir = default_kv_cache_dir();
  size_t kv_cache_gb = 32;
  double keep_alive_sec = 10.0;

  if (const char* e = std::getenv("DSV41_VISION_RESIDENT"); e && *e) {
    opts.vision_resident = (std::atoi(e) != 0);
  }
  if (const char* e = std::getenv("DSV41_THINK_BUDGET"); e && *e) {
    think_budget = std::atoi(e);
  }
  if (const char* e = std::getenv("DSV41_PREFIX_CACHE_MIB"); e && *e) {
    prefix_cache_mib = static_cast<size_t>(std::strtoull(e, nullptr, 10));
  }
  if (const char* e = std::getenv("DSV41_KV_CACHE_DIR"); e != nullptr) {
    kv_cache_dir = e;
  }
  if (const char* e = std::getenv("DSV41_KV_CACHE_GB"); e && *e) {
    kv_cache_gb = static_cast<size_t>(std::strtoull(e, nullptr, 10));
  }

  for (int i = 1; i < argc; ++i) {
    auto arg = [&](const char* flag) { return std::strcmp(argv[i], flag) == 0 && i + 1 < argc; };
    if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
      print_usage(argv[0]);
      return 0;
    } else if (std::strcmp(argv[i], "--version") == 0 || std::strcmp(argv[i], "-V") == 0) {
      std::printf("dsv41-loom-serve %s (HTR-Loom-Serve-DeepSeek)\n", HTR_LOOM_SERVE_DSV_VERSION);
      return 0;
    } else if (arg("--model")) {
      opts.model_dir = argv[++i];
    } else if (arg("--engram-dir")) {
      opts.engram_dir = argv[++i];
    } else if (arg("--engram-meta")) {
      opts.engram_meta_bin = argv[++i];
    } else if (arg("--engram-cache-mib")) {
      opts.engram_lru_mib = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (arg("--prefix-cache-mib")) {
      prefix_cache_mib = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (arg("--kv-cache-dir")) {
      kv_cache_dir = argv[++i];
    } else if (arg("--kv-cache-gb")) {
      kv_cache_gb = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (std::strcmp(argv[i], "--no-kv-cache") == 0) {
      kv_cache_gb = 0;
      kv_cache_dir.clear();
    } else if (std::strcmp(argv[i], "--vision-resident") == 0) {
      opts.vision_resident = true;
    } else if (arg("--kernels")) {
      opts.kernel_dir = argv[++i];
    } else if (arg("--host")) {
      host = argv[++i];
    } else if (arg("--port")) {
      port = std::atoi(argv[++i]);
    } else if (arg("--max-seqs")) {
      opts.max_seqs = std::max(1, std::min(48, std::atoi(argv[++i])));
    } else if (arg("--max-seq-len")) {
      opts.max_seq_len = std::max(128, std::atoi(argv[++i]));
    } else if (arg("--max-prefill-t")) {
      opts.max_prefill_t = std::max(16, std::atoi(argv[++i]));
    } else if (arg("--dspark-k")) {
      opts.dspark_k = std::max(0, std::min(5, std::atoi(argv[++i])));
    } else if (arg("--dspark-layers")) {
      const int nl = std::max(1, std::min(3, std::atoi(argv[++i])));
      setenv("DSV41_DSPARK_LAYERS", std::to_string(nl).c_str(), 1);
    } else if (arg("--prefill-chunk-t")) {
      const int ct = std::max(64, std::min(4096, std::atoi(argv[++i])));
      setenv("DSV41_PREFILL_CHUNK_T", std::to_string(ct).c_str(), 1);
    } else if (arg("--dspark-conf-thresh")) {
      const char* val = argv[++i];
      char* end = nullptr;
      const float f = std::strtof(val, &end);
      if (end == val || *end != '\0' || !std::isfinite(f)) {
        std::fprintf(stderr, "Invalid --dspark-conf-thresh value: %s\n", val);
        return 1;
      }
      setenv("DSV41_DSPARK_CONF_THRESH", val, 1);
    } else if (arg("--dspark-max-batch")) {
      const char* val = argv[++i];
      char* end = nullptr;
      const long v = std::strtol(val, &end, 10);
      if (end == val || *end != '\0') {
        std::fprintf(stderr, "Invalid --dspark-max-batch value: %s\n", val);
        return 1;
      }
      const long clamped = std::max(0L, std::min(48L, v));
      setenv("DSV41_DSPARK_MAX_BATCH", std::to_string(clamped).c_str(), 1);
    } else if (std::strcmp(argv[i], "--no-graph") == 0) {
      opts.use_graph = false;
    } else if (std::strcmp(argv[i], "--no-engram") == 0) {
      opts.enable_engram = false;
    } else if (arg("--think-budget")) {
      think_budget = std::atoi(argv[++i]);
    } else if (arg("--load-threads")) {
      opts.load_threads = std::max(1, std::atoi(argv[++i]));
    } else if (arg("--keep-alive-sec")) {
      keep_alive_sec = std::clamp(std::atof(argv[++i]), 0.0, 3600.0);
    } else if (arg("--model-id")) {
      model_id = argv[++i];
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      print_usage(argv[0]);
      return 1;
    }
  }

  if (opts.model_dir.empty()) {
    std::fprintf(stderr, "Error: --model DIR is required (or set DSV41_MODEL_DIR / HTR_MODEL_DIR).\n");
    print_usage(argv[0]);
    return 1;
  }

  std::printf("=== dsv41-loom-serve %s (DeepSeek-V4.1-Flash HTR-W1.1, HRX + native .loom gfx1151) ===\n",
              HTR_LOOM_SERVE_DSV_VERSION);

  dsv41::Dsv41Tokenizer tokenizer;
  std::string tok_err;
  auto t_tok0 = std::chrono::steady_clock::now();
  if (!tokenizer.load(opts.model_dir, &tok_err)) {
    std::fprintf(stderr, "Failed to load tokenizer from %s: %s\n", opts.model_dir.c_str(), tok_err.c_str());
    return 1;
  }
  double tok_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tok0).count();
  std::printf("[INIT] Tokenizer loaded (vocab=%d, %.1f ms)\n", tokenizer.vocab_size(), tok_ms);

  htr::HrxOptions hopts;
  const char* en_npu = std::getenv("DSV41_ENABLE_NPU");
  hopts.enable_npu = (en_npu && *en_npu && std::atoi(en_npu) != 0);
  auto ctx = [&]() {
    try {
      return htr::HrxContext::create(hopts);
    } catch (const std::exception& e) {
      if (!hopts.enable_npu) throw;
      std::fprintf(stderr, "[WARN] NPU init failed (%s); falling back to GPU-only\n", e.what());
      hopts.enable_npu = false;
      return htr::HrxContext::create(hopts);
    }
  }();
  std::printf("[INIT] GPU=%s arch=%s cu=%u mem=%.1f GiB\n",
              ctx.gpu_name().c_str(), ctx.gpu_arch().c_str(),
              ctx.compute_units(), ctx.total_memory_bytes() / (1024.0 * 1024.0 * 1024.0));

  dsv41::Dsv41Engine engine;
  auto t_eng0 = std::chrono::steady_clock::now();
  engine.init(ctx, opts);
  double eng_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_eng0).count();
  std::printf("[INIT] Engine ready in %.2f s | layers=%d max_seqs=%d max_seq_len=%d dspark=%s graph=%s engram=%s\n",
              eng_s, engine.weights().loaded_layers(), engine.max_seqs(), engine.max_seq_len(),
              engine.dspark_ready() ? "ON" : "OFF",
              engine.graph_enabled() ? "ON" : "OFF",
              engine.engram_ready() ? "ON" : "OFF");

  dsv41::Dsv41Scheduler scheduler(engine, tokenizer, opts.max_seqs);
  scheduler.set_think_budget(think_budget);
  if (prefix_cache_mib > 0) {
    scheduler.configure_prefix_cache(prefix_cache_mib);
    if (!kv_cache_dir.empty() && kv_cache_gb > 0) {
      if (!scheduler.configure_kv_disk_cache(kv_cache_dir, kv_cache_gb)) {
        std::fprintf(stderr, "[WARN] Failed to enable NVMe Tier-2 KV cache at %s; continuing RAM-only.\n",
                     kv_cache_dir.c_str());
      }
    }
  }
  scheduler.start();

  dsv41::Dsv41HttpServer server(
      tokenizer, model_id,
      [&](const dsv41::GenerationRequest& req, const dsv41::TokenEmitFn& emit) {
        return scheduler.generate(req, emit);
      },
      [&]() { return scheduler.health(); });
  server.set_context_limit(opts.max_seq_len);
  server.set_on_request([&]() { scheduler.note_request(); });
  server.set_think_budget(think_budget);
  server.set_keepalive_ms(static_cast<int>(keep_alive_sec * 1000.0));

  if (!server.start(host, port)) {
    std::fprintf(stderr, "Failed to bind HTTP server on %s:%d\n", host.c_str(), port);
    scheduler.stop();
    return 1;
  }

  std::printf("Serving OpenAI + Anthropic APIs on http://%s:%d (Ctrl+C to stop)\n",
              host.c_str(), server.port());
  std::printf("  POST /v1/chat/completions   (OpenAI SSE + non-streaming)\n");
  std::printf("  POST /v1/messages           (Anthropic SSE + non-streaming)\n");
  std::printf("  GET  /v1/models | /health | /metrics\n");

  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  while (!g_stop.load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  server.stop();
  scheduler.stop();
  return 0;
}
