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
#include <sstream>
#include <string>
#include <thread>
#include <vector>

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

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  size_t start = 0;
  while (start < s.size()) {
    size_t comma = s.find(',', start);
    if (comma == std::string::npos) comma = s.size();
    if (comma > start) out.push_back(s.substr(start, comma - start));
    start = comma + 1;
  }
  return out;
}

std::string escape_json_str(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", c);
      out += buf;
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  return out;
}

void print_usage(const char* prog) {
  std::printf(
      "Usage: %s [options]\n"
      "\nCore Server:\n"
      "  -m,  --model DIR            Model directory (or set DSV41_MODEL_DIR / HTR_MODEL_DIR)\n"
      "  -a,  --alias ID             API model id (default: deepseek-v4.1-flash; legacy: --model-id)\n"
      "       --host ADDR            HTTP bind host (default: 0.0.0.0)\n"
      "       --port PORT            HTTP bind port (default: 8000)\n"
      "  -np, --parallel N           Max concurrent sequences 1..48 (default: 2; legacy: --max-seqs)\n"
      "  -c,  --ctx-size N           Max context length (default: 1048576; legacy: --max-seq-len)\n"
      "  -ub, --ubatch-size N        Max prefill micro-chunk tokens (default: 11264; legacy: --max-prefill-t)\n"
      "  -b,  --batch-size N         Layer-First streaming prefill super-block tokens (default: 16384)\n"
      "  -to, --timeout SEC          Per-request wall-clock generation timeout in seconds; 0 = off (default: 0)\n"
      "       --keep-alive-sec S     Longest silence before a keep-alive is sent; 0 = off (default: 10)\n"
      "       --kernels DIR          Kernel .hsaco directory (default: build)\n"
      "       --load-threads N       Weight loader threads (default: 8)\n"
      "\nKV & Engram Caching:\n"
      "  -cram, --cache-ram MiB      RAM Block-128 KV prefix cache size in MiB (default: 2048; 0=off; legacy: --prefix-cache-mib)\n"
      "       --cache-disk-gb GiB    NVMe Tier-2 persistent KV cache capacity in GiB (default: 0=off; legacy: --kv-cache-gb)\n"
      "       --cache-disk-dir DIR   NVMe Tier-2 persistent KV cache directory (legacy: --kv-cache-dir)\n"
      "       --no-cache-disk        Disable NVMe Tier-2 persistent KV cache (legacy: --no-kv-cache)\n"
      "       --engram-dir DIR       Directory containing engram_ssd/ (default: same as --model)\n"
      "       --engram-meta PATH     Engram metadata binary (default: build/engram_meta.bin)\n"
      "       --engram-cache-mib N   Engram row cache size in MiB (default: 2048)\n"
      "       --no-engram            Disable Engram memory tables\n"
      "\nSSD-Streamed MoE (3.125 bpw / K3Plus):\n"
      "       --moe-streaming MODE   MoE streaming mode: auto | on | off (default: auto)\n"
      "       --expert-cache-gb F    Expert UMA cache budget in GiB (default: 0 = auto MemAvailable - headroom)\n"
      "       --headroom-gb F        Host OS + scratch UMA headroom in GiB (default: 6.0)\n"
      "       --pool-a-frac F        Pool A (K3/K3, 25L) byte share of expert cache (default: 0.55)\n"
      "       --packed-dirs D0,D1    Comma-separated 1..8 stripe dirs created by dsv41-repack-htr\n"
      "       --io-qd N              io_uring O_DIRECT queue depth (default: 64)\n"
      "       --load-hot-experts P   Preload saved hot-expert list on startup\n"
      "       --save-hot-experts P   Save top hot experts on clean shutdown\n"
      "       --spec-shed            Dynamically throttle DSpark on cold MoE miss bursts (default: on)\n"
      "       --no-spec-shed         Disable DSpark miss-burst shedding\n"
      "       --spec-miss-budget N   Avg misses/tok threshold for DSpark shedding (default: 24)\n"
      "       --crystal-moe-prefetch P Optional CMP2 Crystal C_moe_prefetch binary (async staging prefetch)\n"
      "       --ced-tail N           CED L20..L39 decoder tail tokens (default: 128; 0=full 40L)\n"
      "\nSpeculation, Vision & Misc:\n"
      "       --dspark-k K           DSpark draft length 0..5 (default: 5)\n"
      "       --dspark-conf-thresh F DSpark confidence prune threshold (default: -1e9 = off)\n"
      "       --dspark-max-batch N   Max batch size using DSpark 0..48 (default: 4; 0=off)\n"
      "       --no-graph             Disable HrxGraph decode capture\n"
      "       --think-budget N       Thinking token cap (<0 off, 0 auto, >0 explicit)\n"
      "       --vision-resident      Keep the 926 MiB vision tower loaded (default: on-demand)\n"
      "       --vision-max-tokens N  Max visual tokens per image 64..4096 (default: 1024)\n"
      "  -V,  --version              Print version and exit\n"
      "  -h,  --help                 Show this message\n",
      prog);
}

}  // namespace

int main(int argc, char** argv) {
  dsv41::Dsv41EngineOptions opts;
  opts.max_seqs = 2;
  opts.max_seq_len = 1048576;
  opts.max_prefill_t = 11264;
  opts.super_chunk_t = 32768;
  opts.engram_lru_mib = 2048;
  opts.dspark_k = 5;
  opts.vision_max_tokens = 1024;
  std::string host = "0.0.0.0";
  std::string model_id = "deepseek-v4.1-flash";
  int port = 8000;
  int think_budget = 0;
  size_t prefix_cache_mib = 2048;
  std::string kv_cache_dir = default_kv_cache_dir();
  size_t kv_cache_gb = 0; // §3.8: opt-in by default (0 = no unwanted SSD KV writes!)
  double keep_alive_sec = 10.0;
  int request_timeout_sec = 0;

  if (const char* e = std::getenv("DSV41_VISION_RESIDENT"); e && *e) {
    opts.vision_resident = (std::atoi(e) != 0);
  }
  if (const char* e = std::getenv("DSV41_VISION_MAX_TOKENS"); e && *e) {
    opts.vision_max_tokens = std::clamp(std::atoi(e), 64, 4096);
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
    auto arg = [&](const char* f1, const char* f2 = nullptr, const char* f3 = nullptr) {
      if (i + 1 >= argc) return false;
      if (std::strcmp(argv[i], f1) == 0) return true;
      if (f2 && std::strcmp(argv[i], f2) == 0) return true;
      if (f3 && std::strcmp(argv[i], f3) == 0) return true;
      return false;
    };
    auto flag = [&](const char* f1, const char* f2 = nullptr) {
      if (std::strcmp(argv[i], f1) == 0) return true;
      if (f2 && std::strcmp(argv[i], f2) == 0) return true;
      return false;
    };

    if (flag("--help", "-h")) {
      print_usage(argv[0]);
      return 0;
    } else if (flag("--version", "-V")) {
      std::printf("dsv41-loom-serve %s (HTR-Loom-Serve-DeepSeek)\n", HTR_LOOM_SERVE_DSV_VERSION);
      return 0;
    } else if (arg("-m", "--model")) {
      opts.model_dir = argv[++i];
    } else if (arg("-a", "--alias", "--model-id")) {
      model_id = argv[++i];
    } else if (arg("--engram-dir")) {
      opts.engram_dir = argv[++i];
    } else if (arg("--engram-meta")) {
      opts.engram_meta_bin = argv[++i];
    } else if (arg("--engram-cache-mib")) {
      opts.engram_lru_mib = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (arg("-cram", "--cache-ram", "--prefix-cache-mib")) {
      prefix_cache_mib = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (arg("--cache-disk-dir", "--kv-cache-dir")) {
      kv_cache_dir = argv[++i];
    } else if (arg("--cache-disk-gb", "--kv-cache-gb")) {
      kv_cache_gb = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
    } else if (flag("--no-cache-disk", "--no-kv-cache")) {
      kv_cache_gb = 0;
    } else if (flag("--vision-resident")) {
      opts.vision_resident = true;
    } else if (arg("--vision-max-tokens")) {
      opts.vision_max_tokens = std::clamp(std::atoi(argv[++i]), 64, 4096);
    } else if (arg("--kernels")) {
      opts.kernel_dir = argv[++i];
    } else if (arg("--host")) {
      host = argv[++i];
    } else if (arg("--port")) {
      port = std::atoi(argv[++i]);
    } else if (arg("-np", "--parallel", "--max-seqs")) {
      opts.max_seqs = std::clamp(std::atoi(argv[++i]), 1, 48);
    } else if (arg("-c", "--ctx-size", "--max-seq-len")) {
      opts.max_seq_len = std::max(512, std::atoi(argv[++i]));
    } else if (arg("-ub", "--ubatch-size", "--max-prefill-t")) {
      opts.max_prefill_t = std::max(128, std::atoi(argv[++i]));
    } else if (arg("-b", "--batch-size")) {
      opts.super_chunk_t = std::max(1024, std::atoi(argv[++i]));
    } else if (arg("-to", "--timeout")) {
      request_timeout_sec = std::clamp(std::atoi(argv[++i]), 0, 86400);
    } else if (arg("--moe-streaming")) {
      opts.moe_streaming_mode = argv[++i];
    } else if (arg("--expert-cache-gb")) {
      opts.expert_cache_gb = std::max(0.0, std::atof(argv[++i]));
    } else if (arg("--headroom-gb")) {
      opts.headroom_gb = std::max(2.0, std::atof(argv[++i]));
    } else if (arg("--pool-a-frac")) {
      opts.pool_a_frac = std::clamp(static_cast<float>(std::atof(argv[++i])), 0.25f, 0.85f);
    } else if (arg("--packed-dirs")) {
      opts.packed_dirs = split_csv(argv[++i]);
    } else if (arg("--io-qd")) {
      opts.io_qd = std::clamp(std::atoi(argv[++i]), 16, 128);
    } else if (arg("--load-hot-experts")) {
      opts.load_hot_experts = argv[++i];
    } else if (arg("--save-hot-experts")) {
      opts.save_hot_experts = argv[++i];
    } else if (flag("--spec-shed")) {
      opts.spec_shed = true;
    } else if (flag("--no-spec-shed")) {
      opts.spec_shed = false;
    } else if (arg("--spec-miss-budget")) {
      opts.spec_miss_budget = std::max(1, std::atoi(argv[++i]));
    } else if (arg("--crystal-moe-prefetch")) {
      opts.crystal_moe_prefetch_bin = argv[++i];
    } else if (arg("--ced-tail")) {
      opts.ced_tail = std::clamp(std::atoi(argv[++i]), 0, dsv41::Dsv41Engine::kMaxCedTail);
    } else if (arg("--dspark-k")) {
      opts.dspark_k = std::clamp(std::atoi(argv[++i]), 0, 5);
    } else if (arg("--dspark-conf-thresh")) {
      const char* val = argv[++i];
      char* end = nullptr;
      const double v = std::strtod(val, &end);
      if (end == val || *end != '\0' || !std::isfinite(v)) {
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
    } else if (flag("--no-graph")) {
      opts.use_graph = false;
    } else if (flag("--no-engram")) {
      opts.enable_engram = false;
    } else if (arg("--think-budget")) {
      think_budget = std::atoi(argv[++i]);
    } else if (arg("--load-threads")) {
      opts.load_threads = std::max(1, std::atoi(argv[++i]));
    } else if (arg("--keep-alive-sec")) {
      keep_alive_sec = std::clamp(std::atof(argv[++i]), 0.0, 3600.0);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      print_usage(argv[0]);
      return 1;
    }
  }

  if (opts.model_dir.empty()) {
    std::fprintf(stderr, "Error: -m/--model DIR is required (or set DSV41_MODEL_DIR / HTR_MODEL_DIR).\n");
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
  FILE* route_trace_fp = nullptr;
  if (const char* rtp = std::getenv("DSV41_DUMP_ROUTE_TRACE"); rtp && *rtp) {
    route_trace_fp = std::fopen(rtp, "wb");
    if (route_trace_fp) {
      static std::mutex rt_mu;
      engine.set_routing_trace_cb([route_trace_fp](int layer, int T, const int32_t* topk) {
        std::lock_guard<std::mutex> lk(rt_mu);
        int32_t hdr[2] = {layer, T};
        std::fwrite(hdr, sizeof(int32_t), 2, route_trace_fp);
        std::fwrite(topk, sizeof(int32_t), static_cast<size_t>(T) * dsv41::Config::TOP_K, route_trace_fp);
      });
      std::printf("[INIT] Routing trace dump enabled -> %s\n", rtp);
    }
  }
  double eng_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_eng0).count();
  std::printf("[INIT] Engine ready in %.2f s | layers=%d parallel=%d ctx=%d dspark=%s graph=%s engram=%s streaming=%s disk_kv=%zuGiB\n",
              eng_s, engine.weights().loaded_layers(), engine.max_seqs(), engine.max_seq_len(),
              engine.dspark_ready() ? "ON" : "OFF",
              engine.graph_enabled() ? "ON" : "OFF",
              engine.engram_ready() ? "ON" : "OFF",
              engine.moe_streaming() ? "ON" : "OFF",
              kv_cache_gb);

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
  server.set_request_timeout_ms(request_timeout_sec * 1000);
  server.set_list_requests_fn([&]() {
    const auto list = scheduler.list_requests();
    std::ostringstream os;
    os << "{\"object\":\"list\",\"data\":[";
    for (size_t i = 0; i < list.size(); ++i) {
      if (i > 0) os << ',';
      os << "{\"id\":\"" << escape_json_str(list[i].id)
         << "\",\"state\":\"" << list[i].state
         << "\",\"prompt_tokens\":" << list[i].prompt_tokens
         << ",\"completion_tokens\":" << list[i].completion_tokens
         << ",\"elapsed_ms\":" << list[i].elapsed_ms << "}";
    }
    os << "]}";
    return os.str();
  });
  server.set_cancel_request_fn([&](const std::string& req_id) {
    return scheduler.cancel_request(req_id);
  });

  if (!server.start(host, port)) {
    std::fprintf(stderr, "Failed to bind HTTP server on %s:%d\n", host.c_str(), port);
    scheduler.stop();
    return 1;
  }

  std::printf("Serving OpenAI + Anthropic APIs on http://%s:%d (Ctrl+C to stop)\n",
              host.c_str(), server.port());
  std::printf("  POST /v1/chat/completions   (OpenAI SSE + non-streaming)\n");
  std::printf("  POST /v1/messages           (Anthropic SSE + non-streaming)\n");
  std::printf("  GET  /v1/requests | POST /v1/requests/{id}/cancel\n");
  std::printf("  GET  /v1/models | /health | /metrics\n");

  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  while (!g_stop.load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  server.stop();
  scheduler.stop();
  engine.save_hot_experts_now();
  return 0;
}
