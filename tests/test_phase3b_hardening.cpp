// Phase 3B Hardening & §3.7.5 Verification Test (CPU-only):
//  1. Tokenizer tool_result image block -> exact control token ID (129264), NOT BPE text!
//  2. Runtime Dsv41Vision::set_max_image_tokens() clamping & readback
//  3. X-Request-Id + GET /v1/requests + POST /v1/requests/{id}/cancel (200 & 404)
//  4. Per-request wall-clock timeout (-to / --timeout -> cancel_reason == 3)
//  5. Client TCP disconnect detection (-> cancel_reason == 1)
//  6. GET /metrics exports granular disconnect/explicit/timeout/queued cancel counters
#include "dsv41_http_server.hpp"
#include "dsv41_scheduler.hpp"
#include "dsv41_tokenizer.hpp"
#include "dsv41_vision.hpp"
#include "serve_metrics.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <netinet/in.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace dsv41;

namespace {

int connect_local(int port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) throw std::runtime_error("socket failed");
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    throw std::runtime_error("connect failed");
  }
  return fd;
}

std::string http_roundtrip(int port, const std::string& raw_req) {
  int fd = connect_local(port);
  size_t sent = 0;
  while (sent < raw_req.size()) {
    ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
    if (n <= 0) { ::close(fd); throw std::runtime_error("send failed"); }
    sent += static_cast<size_t>(n);
  }
  std::string resp;
  char buf[4096];
  for (;;) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    resp.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  return resp;
}

}  // namespace

int main() try {
  const std::string model_dir = "/mnt/fast/models/DeepSeek-V4.1-Flash-1214-HTR-W1.1-1.65bpw";
  Dsv41Tokenizer tok;
  std::string err;
  if (!tok.load(model_dir, &err)) throw std::runtime_error("tok load: " + err);

  // 1. Verify tool_result with image block emits control token image_id() (129264), NOT text BPE!
  {
    Json msgs;
    std::string jerr;
    if (!json_parse(
            R"([{"role":"user","content":[{"type":"tool_result","tool_use_id":"call_1","content":[{"type":"text","text":"screenshot:"},{"type":"image","source":{"type":"base64","data":"AAAA"}}]}]}])",
            msgs, &jerr)) {
      throw std::runtime_error("json parse: " + jerr);
    }
    ChatRenderOptions ropts;
    ropts.enable_thinking = false;
    auto ids = tok.encode_chat_json(msgs, Json{}, ropts);
    int img_count = 0;
    for (int32_t id : ids) {
      if (id == tok.image_id()) img_count++;
    }
    if (img_count != 1) {
      throw std::runtime_error("GATE 1 FAIL: expected 1 image control token (129264) in tool_result, got " + std::to_string(img_count));
    }
    std::printf("[PASS] tool_result image block emits exact control token %d (1x)\n", tok.image_id());
  }

  // 2. Verify runtime --vision-max-tokens setter/getter & clamping
  {
    Dsv41Vision::set_max_image_tokens(2048);
    if (Dsv41Vision::max_image_tokens() != 2048) throw std::runtime_error("vision_max_tokens != 2048");
    Dsv41Vision::set_max_image_tokens(99999);
    if (Dsv41Vision::max_image_tokens() != 4096) throw std::runtime_error("vision_max_tokens clamp high failed");
    Dsv41Vision::set_max_image_tokens(1024);
    if (Dsv41Vision::max_image_tokens() != 1024) throw std::runtime_error("vision_max_tokens reset failed");
    std::printf("[PASS] Dsv41Vision::set_max_image_tokens runtime config & clamping\n");
  }

  // 3-6. Mock HTTP server testing X-Request-Id, GET /v1/requests, POST /v1/requests/{id}/cancel, timeout, disconnect, /metrics
  struct ActiveEntry {
    std::atomic<bool>* cancelled = nullptr;
    std::atomic<int>* reason = nullptr;
  };
  std::mutex reg_mu;
  std::unordered_map<std::string, ActiveEntry> reg;
  std::atomic<int> last_cancel_reason{0};
  std::atomic<bool> req_entered{false};

  Dsv41HttpServer srv(
      tok, "test-model",
      [&](const GenerationRequest& req, const TokenEmitFn& emit) -> GenerationStats {
        {
          std::lock_guard<std::mutex> lk(reg_mu);
          reg[req.request_id] = {req.cancelled, req.cancel_reason};
        }
        req_entered.store(true, std::memory_order_release);
        GenerationStats st;
        st.prompt_tokens = static_cast<int>(req.prompt_ids.size());
        for (int i = 0; i < 200; ++i) {
          if (req.cancelled && req.cancelled->load(std::memory_order_acquire)) {
            int cr = req.cancel_reason ? req.cancel_reason->load(std::memory_order_acquire) : 0;
            last_cancel_reason.store(cr, std::memory_order_release);
            auto& sm = htr::ServeMetrics::get();
            sm.requests_finished_abort.fetch_add(1, std::memory_order_relaxed);
            if (cr == 2) sm.requests_cancelled_explicit.fetch_add(1, std::memory_order_relaxed);
            else if (cr == 3) sm.requests_cancelled_timeout.fetch_add(1, std::memory_order_relaxed);
            else sm.requests_cancelled_disconnect.fetch_add(1, std::memory_order_relaxed);
            st.finish_reason = "abort";
            break;
          }
          if (i == 0) emit(100);
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        {
          std::lock_guard<std::mutex> lk(reg_mu);
          reg.erase(req.request_id);
        }
        return st;
      });
  srv.set_keepalive_ms(0);
  srv.set_list_requests_fn([&]() {
    std::lock_guard<std::mutex> lk(reg_mu);
    std::string out = "{\"object\":\"list\",\"data\":[";
    bool first = true;
    for (const auto& kv : reg) {
      if (!first) out += ",";
      first = false;
      out += "{\"id\":\"" + kv.first + "\",\"state\":\"decode\"}";
    }
    out += "]}";
    return out;
  });
  srv.set_cancel_request_fn([&](const std::string& id) {
    std::lock_guard<std::mutex> lk(reg_mu);
    auto it = reg.find(id);
    if (it == reg.end()) return false;
    if (it->second.reason) {
      int exp = 0;
      it->second.reason->compare_exchange_strong(exp, 2, std::memory_order_acq_rel);
    }
    if (it->second.cancelled) it->second.cancelled->store(true, std::memory_order_release);
    return true;
  });

  if (!srv.start("127.0.0.1", 0)) throw std::runtime_error("server start failed");
  const int port = srv.port();

  // 3. Explicit cancel via X-Request-Id + GET /v1/requests + POST /v1/requests/{id}/cancel
  {
    req_entered.store(false);
    last_cancel_reason.store(0);
    std::string body = R"({"model":"test-model","messages":[{"role":"user","content":"hi"}],"max_tokens":100,"stream":true})";
    std::string raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: test-cancel-42\r\n"
                      "Content-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;
    std::thread client([&]() { (void)http_roundtrip(port, raw); });

    for (int i = 0; i < 100 && !req_entered.load(std::memory_order_acquire); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!req_entered.load()) throw std::runtime_error("request did not enter gen_fn");

    auto list_r = http_roundtrip(port, "GET /v1/requests HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    if (list_r.find("test-cancel-42") == std::string::npos) {
      throw std::runtime_error("GET /v1/requests missing test-cancel-42: " + list_r);
    }
    auto cancel_r = http_roundtrip(port, "POST /v1/requests/test-cancel-42/cancel HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    if (cancel_r.find("200 OK") == std::string::npos || cancel_r.find("cancelling") == std::string::npos) {
      throw std::runtime_error("POST cancel failed: " + cancel_r);
    }
    auto cancel_404 = http_roundtrip(port, "POST /v1/requests/does-not-exist/cancel HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    if (cancel_404.find("404 Not Found") == std::string::npos) {
      throw std::runtime_error("expected 404 for unknown request id: " + cancel_404);
    }
    client.join();
    if (last_cancel_reason.load() != 2) {
      throw std::runtime_error("expected cancel_reason=2 (explicit), got " + std::to_string(last_cancel_reason.load()));
    }
    std::printf("[PASS] X-Request-Id + GET /v1/requests + POST /v1/requests/{id}/cancel (200 & 404)\n");
  }

  // 4. Per-request wall-clock timeout (-to / --timeout)
  {
    srv.set_request_timeout_ms(250);
    req_entered.store(false);
    last_cancel_reason.store(0);
    std::string body = R"({"model":"test-model","messages":[{"role":"user","content":"hi"}],"max_tokens":100,"stream":true})";
    std::string raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: test-timeout-1\r\n"
                      "Content-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;
    auto t0 = std::chrono::steady_clock::now();
    (void)http_roundtrip(port, raw);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    srv.set_request_timeout_ms(0);
    if (last_cancel_reason.load() != 3 || ms > 2000.0) {
      throw std::runtime_error("timeout gate failed: reason=" + std::to_string(last_cancel_reason.load()) +
                               " ms=" + std::to_string(ms));
    }
    std::printf("[PASS] Per-request timeout aborted cleanly in %.0f ms (cancel_reason=3)\n", ms);
  }

  // 5. Client disconnect detection
  {
    req_entered.store(false);
    last_cancel_reason.store(0);
    std::string body = R"({"model":"test-model","messages":[{"role":"user","content":"hi"}],"max_tokens":100,"stream":true})";
    std::string raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: test-disc-1\r\n"
                      "Content-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;
    int fd = connect_local(port);
    ::send(fd, raw.data(), raw.size(), 0);
    for (int i = 0; i < 100 && !req_entered.load(std::memory_order_acquire); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ::close(fd); // abrupt client disconnect!
    for (int i = 0; i < 150 && last_cancel_reason.load(std::memory_order_acquire) == 0; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (last_cancel_reason.load() != 1) {
      throw std::runtime_error("disconnect gate failed: reason=" + std::to_string(last_cancel_reason.load()));
    }
    std::printf("[PASS] Client disconnect detected & cancelled cleanly (cancel_reason=1)\n");
  }

  // 6. Verify /metrics exposes all 4 granular cancel counters
  {
    auto m = http_roundtrip(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    for (const char* r : {"reason=\"disconnect\"", "reason=\"explicit\"", "reason=\"timeout\"", "reason=\"queued\""}) {
      if (m.find(r) == std::string::npos) {
        throw std::runtime_error(std::string("/metrics missing ") + r);
      }
    }
    std::printf("[PASS] GET /metrics exports granular disconnect/explicit/timeout/queued counters\n");
  }

  srv.stop();
  std::printf("[ALL PHASE 3B HARDENING GATES PASSED]\n");
  return 0;
} catch (const std::exception& ex) {
  std::fprintf(stderr, "[test_phase3b_hardening] FAILED: %s\n", ex.what());
  return 1;
}
