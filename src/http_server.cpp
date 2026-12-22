#include "http_server.hpp"
#include "serve_metrics.hpp"
#include "tool_calls.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace htr {

namespace {

bool send_all(int fd, const char* data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    sent += static_cast<size_t>(n);
  }
  return true;
}

bool send_str(int fd, const std::string& s) {
  return send_all(fd, s.data(), s.size());
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

// Minimal zero-dependency JSON parser for OpenAI request bodies.
struct MiniJson {
  const char* p;
  const char* end;

  void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
  bool ch(char c) { ws(); if (p < end && *p == c) { ++p; return true; } return false; }

  static void append_utf8(std::string& o, uint32_t cp) {
    if (cp <= 0x7Fu) o.push_back(static_cast<char>(cp));
    else if (cp <= 0x7FFu) { o.push_back(static_cast<char>(0xC0u | (cp >> 6))); o.push_back(static_cast<char>(0x80u | (cp & 0x3Fu))); }
    else if (cp <= 0xFFFFu) { o.push_back(static_cast<char>(0xE0u | (cp >> 12))); o.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu))); o.push_back(static_cast<char>(0x80u | (cp & 0x3Fu))); }
    else { o.push_back(static_cast<char>(0xF0u | (cp >> 18))); o.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu))); o.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu))); o.push_back(static_cast<char>(0x80u | (cp & 0x3Fu))); }
  }

  bool str(std::string& out) {
    ws();
    if (p >= end || *p != '"') return false;
    ++p;
    out.clear();
    while (p < end) {
      char c = *p++;
      if (c == '"') return true;
      if (c == '\\' && p < end) {
        char e = *p++;
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (p + 4 > end) return false;
            char hex[5] = {p[0], p[1], p[2], p[3], 0};
            p += 4;
            uint32_t cp = static_cast<uint32_t>(std::strtoul(hex, nullptr, 16));
            append_utf8(out, cp);
            break;
          }
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }

  bool num(double& out) {
    ws();
    if (p >= end) return false;
    char* ep = nullptr;
    std::string tmp(p, std::min<size_t>(64, static_cast<size_t>(end - p)));
    out = std::strtod(tmp.c_str(), &ep);
    if (ep == tmp.c_str()) return false;
    p += static_cast<size_t>(ep - tmp.c_str());
    return true;
  }

  bool boolean(bool& out) {
    ws();
    if (p + 4 <= end && std::memcmp(p, "true", 4) == 0) { p += 4; out = true; return true; }
    if (p + 5 <= end && std::memcmp(p, "false", 5) == 0) { p += 5; out = false; return true; }
    return false;
  }

  bool skip() {
    ws();
    if (p >= end) return false;
    if (*p == '"') { std::string s; return str(s); }
    if (*p == '{') {
      ++p; ws();
      if (p < end && *p == '}') { ++p; return true; }
      std::string k;
      while (p < end) {
        if (!str(k) || !ch(':') || !skip()) return false;
        if (ch(',')) continue;
        return ch('}');
      }
      return false;
    }
    if (*p == '[') {
      ++p; ws();
      if (p < end && *p == ']') { ++p; return true; }
      while (p < end) {
        if (!skip()) return false;
        if (ch(',')) continue;
        return ch(']');
      }
      return false;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') ++p;
    return true;
  }
};

void send_json_response(int fd, int status, const char* status_text, const std::string& json) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << json.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << json;
  send_str(fd, oss.str());
}

void send_sse_headers(int fd) {
  const char* hdr =
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: text/event-stream\r\n"
      "Cache-Control: no-cache\r\n"
      "Connection: close\r\n\r\n";
  send_all(fd, hdr, std::strlen(hdr));
}

int64_t unix_now() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

}  // namespace

OpenAiHttpServer::OpenAiHttpServer(const ErnieTokenizer& tokenizer, std::string model_id,
                                   GenerateFn gen_fn)
    : tok_(tokenizer), model_id_(std::move(model_id)), gen_fn_(std::move(gen_fn)) {}

OpenAiHttpServer::~OpenAiHttpServer() { stop(); }

bool OpenAiHttpServer::start(const std::string& host, int port) {
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) return false;
  int one = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (host.empty() || host == "0.0.0.0") {
    addr.sin_addr.s_addr = INADDR_ANY;
  } else {
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
  }
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  if (::listen(listen_fd_, 64) < 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }
  socklen_t len = sizeof(addr);
  if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
    bound_port_ = ntohs(addr.sin_port);
  }
  running_.store(true);
  accept_thread_ = std::thread(&OpenAiHttpServer::accept_loop, this);
  return true;
}

void OpenAiHttpServer::stop() {
  if (!running_.exchange(false)) return;
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (accept_thread_.joinable()) accept_thread_.join();
}

void OpenAiHttpServer::accept_loop() {
  while (running_.load()) {
    sockaddr_in caddr{};
    socklen_t clen = sizeof(caddr);
    int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&caddr), &clen);
    if (cfd < 0) {
      if (!running_.load()) break;
      continue;
    }
    int one = 1;
    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::thread(&OpenAiHttpServer::handle_client, this, cfd).detach();
  }
}

void OpenAiHttpServer::handle_client(int fd) {
  std::string req;
  req.reserve(4096);
  char buf[4096];
  size_t header_end = std::string::npos;
  size_t content_len = 0;

  while (true) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    req.append(buf, static_cast<size_t>(n));
    if (header_end == std::string::npos) {
      header_end = req.find("\r\n\r\n");
      if (header_end != std::string::npos) {
        std::string hdrs = req.substr(0, header_end);
        // Case-insensitive Content-Length search
        std::string low = hdrs;
        std::transform(low.begin(), low.end(), low.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        size_t cl = low.find("content-length:");
        if (cl != std::string::npos) {
          content_len = std::strtoull(low.c_str() + cl + 15, nullptr, 10);
        }
      }
    }
    if (header_end != std::string::npos && req.size() >= header_end + 4 + content_len) break;
  }

  if (header_end == std::string::npos) {
    ::close(fd);
    return;
  }

  size_t line_end = req.find("\r\n");
  std::string req_line = req.substr(0, line_end);
  std::string method, path;
  {
    std::istringstream iss(req_line);
    iss >> method >> path;
  }
  std::string body = req.substr(header_end + 4, content_len);

  // Debug audit hook: dump the raw request body when HTR_DUMP_DIR is set (wire-format forensics).
  if (const char* dump_dir = std::getenv("HTR_DUMP_DIR"); dump_dir && !body.empty()) {
    static std::atomic<uint64_t> dump_seq{0};
    std::string path = std::string(dump_dir) + "/req-" + std::to_string(unix_now()) + "-" +
                       std::to_string(dump_seq.fetch_add(1)) + ".json";
    if (FILE* f = std::fopen(path.c_str(), "wb")) {
      std::fwrite(body.data(), 1, body.size(), f);
      std::fclose(f);
    }
  }

  if (method == "GET" && path == "/health") {
    send_json_response(fd, 200, "OK", "{\"status\":\"ok\"}");
  } else if (method == "GET" && path == "/metrics") {
    const std::string m = ServeMetrics::get().render(json_escape(model_id_));
    const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: " +
                             std::to_string(m.size()) + "\r\nConnection: close\r\n\r\n" + m;
    send_str(fd, resp);
  } else if (method == "GET" && path == "/v1/models") {
    std::string j = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_id_) +
                    "\",\"object\":\"model\",\"owned_by\":\"htr-loom-serve\"}]}";
    send_json_response(fd, 200, "OK", j);
  } else if (method == "POST" && path == "/v1/chat/completions") {
    handle_chat_completions(fd, body);
  } else if (method == "POST" && path == "/v1/completions") {
    handle_completions(fd, body);
  } else {
    send_json_response(fd, 404, "Not Found", "{\"error\":\"not found\"}");
  }
  ::close(fd);
}

void OpenAiHttpServer::handle_chat_completions(int fd, const std::string& body) {
  JsonValue req;
  if (!json_parse(body, req, nullptr) || !req.is_object()) {
    send_json_response(fd, 400, "Bad Request", "{\"error\":\"invalid json\"}");
    return;
  }
  ParsedChatRequest parsed;
  std::string perr;
  if (!parse_chat_request(req, parsed, perr)) {
    send_json_response(fd, 400, "Bad Request",
                       "{\"error\":{\"message\":\"" + json_escape(perr) + "\",\"type\":\"invalid_request_error\"}}");
    return;
  }
  const std::vector<ChatMessage>& messages = parsed.messages;
  const ChatRenderOptions& ropts = parsed.ropts;

  GenerationRequest greq;
  greq.max_tokens = 0;  // sentinel: client omitted it -> resolved from context after prompt encode
  greq.temperature = 1.0f;  // Baidu generation_config.json defaults (override per request)
  greq.top_p = 0.95f;
  greq.enable_thinking = ropts.enable_thinking;
  // Min-think policy (HTR_MIN_THINK=1, or per request "min_think": true|false). ERNIE-5.5 often
  // closes </ernie:think> as its very first token on large agent prompts (~75-80% on a 30k Hermes
  // turn 1, measured 2026-12-11); with nothing to preserve, the history turns think-less and every
  // later turn copies that. Masking the close tag (and turn/call terminators) on the first token
  // only makes the model start its own reasoning; it may still close it at any later token.
  // Off by default (vLLM-HTR does not do this); see the Obsidian note
  // "ERNIE-5.5 HTR Loom Serve - Reasoning Policy Options".
  {
    static const bool env_min_think = [] {
      const char* e = std::getenv("HTR_MIN_THINK");
      return e && std::atoi(e) != 0;
    }();
    bool min_think = env_min_think;
    if (const JsonValue* mt = req.get("min_think"); mt && mt->type == JsonValue::Type::Bool) min_think = mt->b;
    if (min_think && ropts.enable_thinking) {
      greq.first_token_ban = {tok_.think_end_id(), tok_.im_end_id(), tok_.eos_id(), tok_.tool_call_id()};
    }
  }
  auto num = [&](const char* k, double& v) {
    const JsonValue* x = req.get(k);
    if (!x || x->type != JsonValue::Type::Number) return false;
    v = std::strtod(x->s.c_str(), nullptr);
    return true;
  };
  double v = 0.0;
  if (num("max_tokens", v) || num("max_completion_tokens", v)) greq.max_tokens = std::max(1, static_cast<int>(v));
  if (num("temperature", v)) greq.temperature = static_cast<float>(v);
  if (num("top_p", v)) greq.top_p = static_cast<float>(v);
  if (num("top_k", v)) greq.top_k = std::max(0, static_cast<int>(v));
  if (num("seed", v)) greq.seed = static_cast<uint64_t>(std::max(0.0, v));
  if (num("conf_trunc_thresh", v)) greq.conf_trunc_thresh = static_cast<float>(std::max(0.0, v));
  int req_think_budget = default_think_budget_;
  {
    static const int env_tb = [] {
      const char* e = std::getenv("HTR_THINK_BUDGET");
      return (e && *e) ? std::atoi(e) : 0;
    }();
    if (default_think_budget_ == 0 && env_tb != 0) req_think_budget = env_tb;
    if (num("think_budget", v)) req_think_budget = static_cast<int>(v);
    if (const JsonValue* th = req.get("thinking"); th && th->type == JsonValue::Type::Object) {
      if (const JsonValue* bt = th->get("budget_tokens"); bt && bt->type == JsonValue::Type::Number) {
        int bti = static_cast<int>(std::strtod(bt->s.c_str(), nullptr));
        if (bti > 0) req_think_budget = bti;
      }
    }
  }
  if (const JsonValue* st = req.get("stream"); st && st->type == JsonValue::Type::Bool) greq.stream = st->b;

  greq.prompt_ids = tok_.encode_chat(messages, ropts);
  if (greq.max_tokens <= 0) {
    const int64_t used = static_cast<int64_t>(greq.prompt_ids.size());
    // Remaining context, matching vLLM. The engine stops at max_seq_len (finish=length), so an
    // uncapped budget cannot write past the KV bound; HTR_DEFAULT_MAX_TOKENS adds an optional ceiling.
    static const int64_t cap = [] {
      const char* e = std::getenv("HTR_DEFAULT_MAX_TOKENS");
      return e ? std::atoll(e) : static_cast<int64_t>(0);  // 0 = uncapped: model decides (EOS or context limit)
    }();
    const int64_t remaining = context_limit_ > 0 ? std::max<int64_t>(1, context_limit_ - used) : 4096;
    greq.max_tokens = static_cast<int>(std::min(remaining, cap > 0 ? cap : remaining));
    if (std::getenv("HTR_TRACE_GEN")) std::fprintf(stderr, "[req] default max_tokens=%d (prompt=%lld ctx_limit=%lld)\n",
                                 greq.max_tokens, static_cast<long long>(used), static_cast<long long>(context_limit_));
  }
  greq.think_budget = compute_think_budget_limit(ropts.enable_thinking, req_think_budget, greq.max_tokens);
  const int64_t created = unix_now();
  const std::string cid = "chatcmpl-" + std::to_string(created);

  // Output state machine: <think> reasoning </think> content [<ernie:tool_call> ... </ernie:tool_call>] <im_end>
  enum class Mode { Think, Content, Call, Done };
  Mode mode = ropts.enable_thinking ? Mode::Think : Mode::Content;
  bool call_seen = false, call_closed = false;
  std::string call_text;
  const bool trace_gen_ = std::getenv("HTR_TRACE_GEN") != nullptr;
  auto on_token = [&](int32_t tid, std::string& reasoning_piece, std::string& content_piece) -> bool {
    const bool keep = [&]() -> bool {
    if (tid == tok_.im_end_id() || tid == tok_.eos_id()) return false;
    if (tid == tok_.think_start_id()) { if (mode != Mode::Call && mode != Mode::Done) mode = Mode::Think; return true; }
    if (tid == tok_.think_end_id()) { if (mode == Mode::Think) mode = Mode::Content; return true; }
    if (tid == tok_.tool_call_id() && mode == Mode::Content) { mode = Mode::Call; call_seen = true; return true; }
    if (tid == tok_.tool_call_end_id() && mode == Mode::Call) { mode = Mode::Done; call_closed = true; return true; }
    if (mode == Mode::Call) { call_text += tok_.decode_token(tid, false); return true; }
    if (mode == Mode::Done) return true;
    std::string piece = tok_.decode_token(tid, true);
    if (mode == Mode::Think) reasoning_piece += piece;
    else content_piece += piece;
    return true;
    }();
    if (trace_gen_) std::fprintf(stderr, "[gen] tid=%d mode=%d keep=%d r=%zu c=%zu call=%zu\n", tid, static_cast<int>(mode),
                                 static_cast<int>(keep), reasoning_piece.size(), content_piece.size(), call_text.size());
    return keep;
  };
  auto finish_calls = [&](std::vector<ParsedToolCall>& calls, std::string& fallback_content) {
    if (!(call_seen && call_closed)) return;
    std::string err;
    if (!parse_tool_call_block(call_text, parsed.tools, calls, err) || calls.empty()) {
      calls.clear();
      fallback_content = "<ernie:tool_call>" + call_text + "</ernie:tool_call>";  // surface unparsable output as text
    }
  };
  auto calls_json = [&](const std::vector<ParsedToolCall>& calls) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
      if (i) out += ",";
      out += "{\"index\":" + std::to_string(i) + ",\"id\":\"" + calls[i].id + "\",\"type\":\"function\",\"function\":{\"name\":\"" +
             json_escape(calls[i].name) + "\",\"arguments\":\"" + json_escape(calls[i].arguments_json) + "\"}}";
    }
    return out + "]";
  };

  if (greq.stream) {
    send_sse_headers(fd);
    const std::string head = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                             std::to_string(created) + ",\"model\":\"" + json_escape(model_id_) + "\",\"choices\":[{\"index\":0,\"delta\":";
    auto stats = gen_fn_(greq, [&](int32_t tid) -> bool {
      std::string rp, cp;
      if (!on_token(tid, rp, cp)) return false;
      if (!rp.empty() && !send_str(fd, head + "{\"reasoning_content\":\"" + json_escape(rp) + "\"},\"finish_reason\":null}]}\n\n")) return false;
      if (!cp.empty() && !send_str(fd, head + "{\"content\":\"" + json_escape(cp) + "\"},\"finish_reason\":null}]}\n\n")) return false;
      return true;
    });
    std::vector<ParsedToolCall> calls;
    std::string fallback;
    finish_calls(calls, fallback);
    if (!fallback.empty()) send_str(fd, head + "{\"content\":\"" + json_escape(fallback) + "\"},\"finish_reason\":null}]}\n\n");
    if (!calls.empty()) send_str(fd, head + "{\"tool_calls\":" + calls_json(calls) + "},\"finish_reason\":null}]}\n\n");
    const std::string finish = calls.empty() ? stats.finish_reason : "tool_calls";
    std::string tail = head + "{},\"finish_reason\":\"" + finish + "\"}],\"usage\":{\"prompt_tokens\":" +
                       std::to_string(stats.prompt_tokens) + ",\"completion_tokens\":" +
                       std::to_string(stats.completion_tokens) + ",\"total_tokens\":" +
                       std::to_string(stats.prompt_tokens + stats.completion_tokens) + "}}\n\ndata: [DONE]\n\n";
    send_str(fd, tail);
  } else {
    std::string reasoning, content;
    auto stats = gen_fn_(greq, [&](int32_t tid) -> bool { return on_token(tid, reasoning, content); });
    std::vector<ParsedToolCall> calls;
    std::string fallback;
    finish_calls(calls, fallback);
    content += fallback;
    const std::string finish = calls.empty() ? stats.finish_reason : "tool_calls";
    std::ostringstream oss;
    oss << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\",\"created\":" << created
        << ",\"model\":\"" << json_escape(model_id_) << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
    if (content.empty() && !calls.empty()) oss << "null";
    else oss << "\"" << json_escape(content) << "\"";
    if (!reasoning.empty()) oss << ",\"reasoning_content\":\"" << json_escape(reasoning) << "\"";
    if (!calls.empty()) oss << ",\"tool_calls\":" << calls_json(calls);
    oss << "},\"finish_reason\":\"" << finish << "\"}],\"usage\":{\"prompt_tokens\":"
        << stats.prompt_tokens << ",\"completion_tokens\":" << stats.completion_tokens
        << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "}}";
    send_json_response(fd, 200, "OK", oss.str());
  }
}

void OpenAiHttpServer::handle_completions(int fd, const std::string& body) {
  std::string prompt;
  GenerationRequest greq;
  greq.temperature = 1.0f;  // Baidu generation_config.json defaults (override per request)
  greq.top_p = 0.95f;
  MiniJson j{body.data(), body.data() + body.size()};
  if (!j.ch('{')) {
    send_json_response(fd, 400, "Bad Request", "{\"error\":\"invalid json\"}");
    return;
  }
  std::string key;
  while (j.p < j.end) {
    if (j.ch('}')) break;
    if (!j.str(key) || !j.ch(':')) break;
    if (key == "prompt") j.str(prompt);
    else if (key == "max_tokens") { double v = 128; if (j.num(v)) greq.max_tokens = std::max(1, static_cast<int>(v)); }
    else if (key == "temperature") { double v = 1.0; if (j.num(v)) greq.temperature = static_cast<float>(v); }
    else if (key == "top_p") { double v = 0.95; if (j.num(v)) greq.top_p = static_cast<float>(v); }
    else if (key == "top_k") { double v = 0.0; if (j.num(v)) greq.top_k = std::max(0, static_cast<int>(v)); }
    else if (key == "seed") { double v = 0.0; if (j.num(v)) greq.seed = static_cast<uint64_t>(std::max(0.0, v)); }
    else if (key == "conf_trunc_thresh") { double v = 0.0; if (j.num(v)) greq.conf_trunc_thresh = static_cast<float>(std::max(0.0, v)); }
    else if (key == "stream") j.boolean(greq.stream);
    else j.skip();
    j.ch(',');
  }
  greq.prompt_ids = tok_.encode(prompt);
  const int64_t created = unix_now();
  const std::string cid = "cmpl-" + std::to_string(created);

  std::string text;
  auto stats = gen_fn_(greq, [&](int32_t tid) -> bool {
    if (tid == tok_.im_end_id() || tid == tok_.eos_id()) return false;
    text += tok_.decode_token(tid, false);
    return true;
  });
  std::ostringstream oss;
  oss << "{\"id\":\"" << cid << "\",\"object\":\"text_completion\",\"created\":" << created
      << ",\"model\":\"" << json_escape(model_id_) << "\",\"choices\":[{\"index\":0,\"text\":\""
      << json_escape(text) << "\",\"finish_reason\":\"" << stats.finish_reason
      << "\"}],\"usage\":{\"prompt_tokens\":" << stats.prompt_tokens
      << ",\"completion_tokens\":" << stats.completion_tokens
      << ",\"total_tokens\":" << (stats.prompt_tokens + stats.completion_tokens) << "}}";
  send_json_response(fd, 200, "OK", oss.str());
}

}  // namespace htr
