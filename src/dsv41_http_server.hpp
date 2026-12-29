#pragma once

#include "dsv41_scheduler.hpp"
#include "dsv41_tokenizer.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace dsv41 {

struct OpenAiChatRequest {
  std::string model;
  std::string rendered_prompt;
  GenerationRequest gen;
  bool include_usage = false;
  bool started_in_think = true;
  bool context_overflow = false;
};

struct OpenAiCompletionRequest {
  std::string model;
  std::string prompt_text;
  GenerationRequest gen;
  bool include_usage = false;
  bool echo = false;
  bool context_overflow = false;
};

struct AnthropicMessagesRequest {
  std::string model;
  std::string rendered_prompt;
  GenerationRequest gen;
  bool started_in_think = true;
  bool context_overflow = false;
};

// Pure CPU incremental HTTP/1.1 Transfer-Encoding: chunked decoder (O(N), zero false match).
enum class ChunkedStatus : uint8_t {
  NeedMore = 0,
  Complete = 1,
  Error = 2,
};

struct ChunkedBodyDecoder {
  static constexpr size_t kDefaultMaxBytes = 64 * 1024 * 1024;
  static constexpr size_t kMaxLineBytes = 16 * 1024;
  static constexpr size_t kMaxTrailerBytes = 64 * 1024;

  enum class State : uint8_t {
    Size = 0,
    SizeLF,
    Data,
    DataCR,
    DataLF,
    TrailerStart,
    TrailerLine,
    TrailerLF,
    Done,
    Error,
  };

  size_t max_bytes = kDefaultMaxBytes;
  size_t decoded_bytes = 0;
  size_t line_bytes = 0;
  size_t trailer_bytes = 0;
  size_t chunk_remaining = 0;
  size_t trailer_line_len = 0;
  bool has_size_digit = false;
  bool in_ext = false;
  bool in_ows = false;
  State state = State::Size;

  void reset(size_t max_bytes_limit = kDefaultMaxBytes);
  ChunkedStatus feed(std::string_view input, std::string& out, size_t* consumed = nullptr);
};

bool decode_chunked_body(std::string_view raw,
                         std::string& out,
                         size_t max_bytes = ChunkedBodyDecoder::kDefaultMaxBytes);

// Pure CPU request parsers & response/SSE serializers (unit-testable without sockets/GPU).
bool parse_openai_chat_request(const Dsv41Tokenizer& tok,
                               std::string_view body,
                               const std::string& default_model,
                               int default_think_budget,
                               int64_t context_limit,
                               OpenAiChatRequest& out,
                               std::string* err = nullptr);

std::string format_openai_chat_response(const std::string& id,
                                        int64_t created,
                                        const std::string& model,
                                        const ParsedAssistantOutput& parsed,
                                        const GenerationStats& stats);

std::string format_openai_sse_chunk(const std::string& id,
                                    int64_t created,
                                    const std::string& model,
                                    const Json& delta,
                                    const char* finish_reason = nullptr,
                                    const GenerationStats* usage = nullptr);

bool parse_openai_completion_request(const Dsv41Tokenizer& tok,
                                     std::string_view body,
                                     const std::string& default_model,
                                     int64_t context_limit,
                                     OpenAiCompletionRequest& out,
                                     std::string* err = nullptr);

std::string format_openai_completion_response(const std::string& id,
                                              int64_t created,
                                              const std::string& model,
                                              const std::string& text,
                                              const GenerationStats& stats);

bool parse_anthropic_messages_request(const Dsv41Tokenizer& tok,
                                      std::string_view body,
                                      const std::string& default_model,
                                      int default_think_budget,
                                      int64_t context_limit,
                                      AnthropicMessagesRequest& out,
                                      std::string* err = nullptr);

std::string format_anthropic_messages_response(const std::string& id,
                                               const std::string& model,
                                               const ParsedAssistantOutput& parsed,
                                               const GenerationStats& stats);

std::string format_anthropic_sse_event(std::string_view event_name, const Json& payload);

using HealthFn = std::function<HealthSnapshot()>;

// Multi-threaded POSIX-socket HTTP/1.1 server supporting:
//   - POST /v1/chat/completions  (OpenAI streaming SSE + non-streaming)
//   - POST /v1/completions       (OpenAI legacy completions SSE + non-streaming)
//   - POST /v1/responses         (OpenAI Responses API adapter)
//   - POST /v1/messages          (Anthropic streaming SSE + non-streaming, Claude Code compatible)
//   - POST /v1/messages/count_tokens
//   - POST /tokenize, /detokenize
//   - GET  /v1/models, /v1/models/{id}
//   - GET/HEAD /health, /v1/health, /healthz, /ready
//   - GET  /metrics              (Prometheus text format)
class Dsv41HttpServer {
 public:
  Dsv41HttpServer(const Dsv41Tokenizer& tokenizer,
                  std::string model_id,
                  GenerateFn gen_fn,
                  HealthFn health_fn = {});
  // Called as soon as a POST has been read, before parsing. Set before start().
  void set_on_request(std::function<void()> fn) { on_request_ = std::move(fn); }
  ~Dsv41HttpServer();

  Dsv41HttpServer(const Dsv41HttpServer&) = delete;
  Dsv41HttpServer& operator=(const Dsv41HttpServer&) = delete;

  static constexpr size_t kMaxActiveConns = 64;
  static constexpr int kSocketTimeoutSec = 30;

  void set_context_limit(int64_t tokens) { context_limit_ = tokens; }
  void set_think_budget(int budget) { default_think_budget_ = budget; }
  // Longest silence during a request before the server sends a keep-alive. 0 turns them off.
  void set_keepalive_ms(int ms) { keepalive_ms_ = ms; }
  void set_request_timeout_ms(int ms) { request_timeout_ms_ = ms; }
  void set_list_requests_fn(std::function<std::string()> fn) { list_requests_fn_ = std::move(fn); }
  void set_cancel_request_fn(std::function<bool(const std::string&)> fn) { cancel_request_fn_ = std::move(fn); }
  void set_max_connections(size_t max_conns) { max_conns_ = (max_conns > 0) ? max_conns : 1; }

  bool start(const std::string& host, int port);
  void stop();
  int port() const { return bound_port_; }
  bool is_running() const { return running_.load(); }

 private:
  // One request being generated. The watch thread cancels it if the client leaves and sends keep-alives while it
  // is quiet. Handlers must send through send() or respond() so the two threads never mix their output.
  class ClientLink {
   public:
    enum class Kind : uint8_t { Json, OpenAiSse, AnthropicSse };
    ClientLink(Dsv41HttpServer& srv, int fd, std::atomic<bool>& cancelled, Kind kind,
               std::atomic<int>* cancel_reason = nullptr);
    ~ClientLink() { close(); }
    ClientLink(const ClientLink&) = delete;
    ClientLink& operator=(const ClientLink&) = delete;

    bool send(std::string_view data);
    // Sends a whole JSON reply. If keep-alives already started a 200 response, only the body can still be sent;
    // `must_close` is then set because the connection close marks its end.
    void respond(int status, const char* reason, std::string_view json, bool keep_alive, bool& must_close);
    void close();  // stops watching

   private:
    friend class Dsv41HttpServer;
    void send_keepalive(std::chrono::steady_clock::time_point now);

    Dsv41HttpServer& srv_;
    const int fd_;
    std::atomic<bool>& cancelled_;
    std::atomic<int>* cancel_reason_ = nullptr;
    const Kind kind_;
    std::mutex send_mu_;
    std::chrono::steady_clock::time_point started_;
    std::chrono::steady_clock::time_point last_send_;
    bool json_started_ = false;
    bool open_ = true;
  };

  void accept_loop();
  void worker_loop();
  void disconnect_watch_loop();
  void handle_client(int fd);
  void handle_openai_chat(int fd, const std::string& body, bool keep_alive, bool& sse_started, const std::string& hdr_req_id);
  void handle_openai_completions(int fd, const std::string& body, bool keep_alive, bool& sse_started, const std::string& hdr_req_id);
  void handle_openai_responses(int fd, const std::string& body, bool keep_alive, bool& sse_started, const std::string& hdr_req_id);
  void handle_anthropic_messages(int fd, const std::string& body, bool keep_alive, bool& sse_started, const std::string& hdr_req_id);
  void handle_list_requests(int fd, bool keep_alive);
  void handle_cancel_request(int fd, const std::string& req_id, bool keep_alive);
  bool prepare_images(GenerationRequest& gen, std::string& err) const;
  void handle_anthropic_count_tokens(int fd, const std::string& body, bool keep_alive);
  void handle_tokenize(int fd, const std::string& body, bool keep_alive);
  void handle_detokenize(int fd, const std::string& body, bool keep_alive);
  void handle_models(int fd, bool keep_alive);
  void handle_model_detail(int fd, std::string_view req_id, bool keep_alive);
  void handle_health(int fd, bool head_only, bool keep_alive);
  void handle_ready(int fd, bool head_only, bool keep_alive);
  void handle_metrics(int fd, bool keep_alive);

  const Dsv41Tokenizer& tok_;
  std::string model_id_;
  GenerateFn gen_fn_;
  HealthFn health_fn_;
  std::function<void()> on_request_;
  int64_t context_limit_ = 0;
  int default_think_budget_ = 0;
  size_t max_conns_ = kMaxActiveConns;
  int keepalive_ms_ = 10000;
  int request_timeout_ms_ = 0;
  std::function<std::string()> list_requests_fn_;
  std::function<bool(const std::string&)> cancel_request_fn_;

  std::atomic<int> listen_fd_{-1};
  int bound_port_ = 0;
  std::atomic<bool> running_{false};
  std::thread accept_thread_;

  std::mutex conn_mu_;
  std::condition_variable conn_cv_;
  std::deque<int> conn_queue_;
  std::vector<int> active_fds_;
  size_t active_conns_ = 0;
  size_t idle_workers_ = 0;
  std::vector<std::thread> workers_;

  std::mutex watch_mu_;
  std::condition_variable watch_cv_;
  std::vector<ClientLink*> links_;  // guarded by watch_mu_
  std::thread watch_thread_;

  std::atomic<uint64_t> req_seq_{1};
};

}  // namespace dsv41
