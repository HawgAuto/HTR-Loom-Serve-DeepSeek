#pragma once

// Process-wide serving counters exposed on GET /metrics (Prometheus text format).
// Names follow the loom_serve_* family already understood by the EVO monitor.
// Counters are monotonic; gauges (active/queued) go up and down.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>

namespace htr {

struct ServeMetrics {
  std::atomic<uint64_t> requests_total{0};
  std::atomic<uint64_t> requests_finished_stop{0};
  std::atomic<uint64_t> requests_finished_length{0};
  std::atomic<uint64_t> requests_finished_abort{0};
  std::atomic<uint64_t> requests_cancelled_disconnect{0};
  std::atomic<uint64_t> requests_cancelled_explicit{0};
  std::atomic<uint64_t> requests_cancelled_timeout{0};
  std::atomic<uint64_t> requests_cancelled_queued{0};
  std::atomic<uint64_t> input_tokens{0};        // all prompt tokens, including prefix-cache hits
  std::atomic<uint64_t> prefill_computed{0};    // prompt tokens actually prefilled (excludes cache hits)
  std::atomic<uint64_t> prefix_cached{0};       // prompt tokens restored from the prefix cache
  std::atomic<uint64_t> output_tokens{0};       // generated tokens, counted as they are emitted
  std::atomic<uint64_t> prefill_ns{0};
  std::atomic<uint64_t> decode_ns{0};           // advanced on every emitted token
  std::atomic<uint64_t> draft_proposed{0};
  std::atomic<uint64_t> draft_accepted{0};
  std::atomic<int64_t> active{0};
  std::atomic<int64_t> queued{0};

  static ServeMetrics& get() {
    static ServeMetrics m;
    return m;
  }

  void note_draft(int proposed, int accepted) {
    if (proposed <= 0) return;
    draft_proposed.fetch_add(static_cast<uint64_t>(proposed), std::memory_order_relaxed);
    draft_accepted.fetch_add(static_cast<uint64_t>(accepted < 0 ? 0 : accepted), std::memory_order_relaxed);
  }

  std::string render(const std::string& model_id) const {
    auto u = [](const std::atomic<uint64_t>& a) { return static_cast<unsigned long long>(a.load(std::memory_order_relaxed)); };
    auto sec = [](const std::atomic<uint64_t>& a) { return static_cast<double>(a.load(std::memory_order_relaxed)) / 1e9; };
    const std::string lbl;  // scalar series stay label-free (matches hrx-loom and the EVO monitor parser)
    std::string out;
    char buf[256];
    auto line = [&](const char* help, const char* type, const char* name, const std::string& labels, const std::string& value) {
      out += std::string("# HELP ") + name + " " + help + "\n# TYPE " + name + " " + type + "\n";
      out += std::string(name) + labels + " " + value + "\n";
    };
    auto ull = [&](unsigned long long v) { std::snprintf(buf, sizeof buf, "%llu", v); return std::string(buf); };
    auto dbl = [&](double v) { std::snprintf(buf, sizeof buf, "%.6f", v); return std::string(buf); };
    line("Requests received.", "counter", "loom_serve_server_requests_total", lbl, ull(u(requests_total)));
    line("Prompt tokens received, including prefix-cache hits.", "counter", "loom_serve_server_input_tokens_total", lbl, ull(u(input_tokens)));
    line("Prompt tokens prefilled on the GPU (excludes prefix-cache hits).", "counter", "loom_serve_server_prefill_computed_tokens_total", lbl, ull(u(prefill_computed)));
    line("Prompt tokens restored from the prefix cache.", "counter", "loom_serve_server_prefix_cached_tokens_total", lbl, ull(u(prefix_cached)));
    line("Generated tokens.", "counter", "loom_serve_server_output_tokens_total", lbl, ull(u(output_tokens)));
    line("Seconds spent in prompt prefill.", "counter", "loom_serve_server_prefill_seconds_total", lbl, dbl(sec(prefill_ns)));
    line("Seconds spent in decode.", "counter", "loom_serve_server_decode_seconds_total", lbl, dbl(sec(decode_ns)));
    line("Requests currently generating.", "gauge", "loom_serve_model_active_requests", lbl, std::to_string(active.load()));
    line("Requests waiting for a sequence slot.", "gauge", "loom_serve_model_queued_requests", lbl, std::to_string(queued.load()));
    out += "# HELP loom_serve_server_finished_requests_total Finished requests by reason.\n# TYPE loom_serve_server_finished_requests_total counter\n";
    out += "loom_serve_server_finished_requests_total{model=\"" + model_id + "\",reason=\"stop\"} " + ull(u(requests_finished_stop)) + "\n";
    out += "loom_serve_server_finished_requests_total{model=\"" + model_id + "\",reason=\"length\"} " + ull(u(requests_finished_length)) + "\n";
    out += "loom_serve_server_finished_requests_total{model=\"" + model_id + "\",reason=\"abort\"} " + ull(u(requests_finished_abort)) + "\n";
    out += "# HELP loom_serve_server_cancelled_requests_total Cancelled/aborted requests by cause.\n# TYPE loom_serve_server_cancelled_requests_total counter\n";
    out += "loom_serve_server_cancelled_requests_total{model=\"" + model_id + "\",reason=\"disconnect\"} " + ull(u(requests_cancelled_disconnect)) + "\n";
    out += "loom_serve_server_cancelled_requests_total{model=\"" + model_id + "\",reason=\"explicit\"} " + ull(u(requests_cancelled_explicit)) + "\n";
    out += "loom_serve_server_cancelled_requests_total{model=\"" + model_id + "\",reason=\"timeout\"} " + ull(u(requests_cancelled_timeout)) + "\n";
    out += "loom_serve_server_cancelled_requests_total{model=\"" + model_id + "\",reason=\"queued\"} " + ull(u(requests_cancelled_queued)) + "\n";
    out += "# HELP loom_serve_draft_tokens_total DSpark speculative draft tokens.\n# TYPE loom_serve_draft_tokens_total counter\n";
    out += "loom_serve_draft_tokens_total{model=\"" + model_id + "\",field=\"draft_proposed_tokens\"} " + ull(u(draft_proposed)) + "\n";
    out += "loom_serve_draft_tokens_total{model=\"" + model_id + "\",field=\"draft_accepted_inputs\"} " + ull(u(draft_accepted)) + "\n";
    return out;
  }
};

}  // namespace htr
