#include "dsv41_http_server.hpp"

#include "serve_metrics.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <type_traits>

namespace dsv41 {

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

inline void append_i64_into(std::string& out, int64_t v) {
  char buf[32];
  auto res = std::to_chars(buf, buf + sizeof(buf), v);
  out.append(buf, static_cast<size_t>(res.ptr - buf));
}

inline void append_json_escaped_into(std::string& out, std::string_view s) {
  static constexpr char kHex[] = "0123456789abcdef";
  const char* data = s.data();
  const size_t n = s.size();
  size_t run_start = 0;
  for (size_t i = 0; i < n; ++i) {
    const unsigned char c = static_cast<unsigned char>(data[i]);
    if (c >= 0x20 && c != '"' && c != '\\') continue;
    if (i > run_start) out.append(data + run_start, i - run_start);
    switch (c) {
      case '"':  out.append("\\\"", 2); break;
      case '\\': out.append("\\\\", 2); break;
      case '\b': out.append("\\b", 2); break;
      case '\f': out.append("\\f", 2); break;
      case '\n': out.append("\\n", 2); break;
      case '\r': out.append("\\r", 2); break;
      case '\t': out.append("\\t", 2); break;
      default: {
        char esc[6] = {'\\', 'u', '0', '0', kHex[(c >> 4) & 0xF], kHex[c & 0xF]};
        out.append(esc, 6);
        break;
      }
    }
    run_start = i + 1;
  }
  if (n > run_start) out.append(data + run_start, n - run_start);
}

inline void append_json_quoted_into(std::string& out, std::string_view s) {
  out.push_back('"');
  append_json_escaped_into(out, s);
  out.push_back('"');
}

void append_json_compact_into(std::string& out, const Json& v) {
  switch (v.type) {
    case Json::Type::Null:
      out.append("null", 4);
      break;
    case Json::Type::Bool:
      if (v.b) out.append("true", 4);
      else out.append("false", 5);
      break;
    case Json::Type::Int:
      append_i64_into(out, v.i);
      break;
    case Json::Type::Double:
      if (!std::isfinite(v.d)) {
        out.append("null", 4);
      } else {
        char buf[64];
        int len = std::snprintf(buf, sizeof(buf), "%.17g", v.d);
        if (len > 0) out.append(buf, static_cast<size_t>(len));
      }
      break;
    case Json::Type::String:
      append_json_quoted_into(out, v.s);
      break;
    case Json::Type::Array:
      out.push_back('[');
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i) out.push_back(',');
        append_json_compact_into(out, v.arr[i]);
      }
      out.push_back(']');
      break;
    case Json::Type::Object:
      out.push_back('{');
      for (size_t i = 0; i < v.obj.size(); ++i) {
        if (i) out.push_back(',');
        append_json_quoted_into(out, v.obj[i].first);
        out.push_back(':');
        append_json_compact_into(out, v.obj[i].second);
      }
      out.push_back('}');
      break;
  }
}

template <size_t N>
inline void append_lit(std::string& out, const char (&lit)[N]) {
  out.append(lit, N - 1);
}

void append_openai_sse_prefix(std::string& out,
                              std::string_view id,
                              int64_t created,
                              std::string_view model) {
  append_lit(out, "data: {\"id\":");
  append_json_quoted_into(out, id);
  append_lit(out, ",\"object\":\"chat.completion.chunk\",\"created\":");
  append_i64_into(out, created);
  append_lit(out, ",\"model\":");
  append_json_quoted_into(out, model);
  append_lit(out, ",\"choices\":[{\"index\":0,\"delta\":");
}

template <typename T>
inline void attach_cancel_flag(T& req, std::atomic<bool>* flag) {
  if constexpr (requires { req.cancelled = flag; }) {
    req.cancelled = flag;
  } else {
    (void)req;
    (void)flag;
  }
}

template <typename T>
inline int64_t get_cached_tokens(const T& stats) {
  if constexpr (requires { stats.cached_tokens; }) {
    return static_cast<int64_t>(stats.cached_tokens);
  } else {
    (void)stats;
    return 0;
  }
}

template <typename T>
inline int64_t get_reasoning_tokens(const T& stats) {
  if constexpr (requires { stats.reasoning_tokens; }) {
    return static_cast<int64_t>(stats.reasoning_tokens);
  } else {
    (void)stats;
    return 0;
  }
}

// Returns 0=Auto, 1=None, 2=Required, 3=Named.
int parse_tool_choice_spec(const Json& root,
                           bool is_anthropic,
                           std::string& forced_name,
                           bool& parallel_calls) {
  int mode = 0;
  forced_name.clear();
  if (const Json* ptc = root.find("parallel_tool_calls"); ptc && ptc->is_bool()) {
    parallel_calls = ptc->b;
  }
  const Json* tc = root.find("tool_choice");
  if (!tc) return mode;
  if (tc->is_string()) {
    if (tc->s == "none") mode = 1;
    else if (tc->s == "required" || tc->s == "any") mode = 2;
    else mode = 0;
  } else if (tc->is_object()) {
    if (const Json* dp = tc->find("disable_parallel_tool_use"); dp && dp->is_bool()) {
      if (dp->b) parallel_calls = false;
    }
    const Json* ty = tc->find("type");
    std::string t = (ty && ty->is_string()) ? ty->s : "";
    if (t == "none") {
      mode = 1;
    } else if (t == "any" || t == "required") {
      mode = 2;
    } else if (t == "tool" || (is_anthropic && tc->find("name"))) {
      if (const Json* nm = tc->find("name"); nm && nm->is_string() && !nm->s.empty()) {
        mode = 3;
        forced_name = nm->s;
      } else {
        mode = 2;
      }
    } else if (t == "function") {
      if (const Json* fn = tc->find("function"); fn && fn->is_object()) {
        if (const Json* nm = fn->find("name"); nm && nm->is_string() && !nm->s.empty()) {
          mode = 3;
          forced_name = nm->s;
        }
      }
    }
  }
  return mode;
}

template <typename ReqT>
void apply_extended_sampling_params(ReqT& gen,
                                    const Json& root,
                                    bool is_anthropic,
                                    int tc_mode,
                                    const std::string& forced_tool_name,
                                    bool parallel_tool_calls) {
  if (const Json* sd = root.find("seed"); sd && sd->is_number()) {
    gen.seed = static_cast<uint64_t>(sd->as_int(0));
    if constexpr (requires { gen.has_seed; }) {
      gen.has_seed = true;
    }
  }
  if constexpr (requires { gen.min_p; }) {
    if (const Json* mp = root.find("min_p"); mp && mp->is_number()) {
      gen.min_p = std::clamp(static_cast<float>(mp->as_double(0.0)), 0.0f, 1.0f);
    }
  }
  if constexpr (requires { gen.repetition_penalty; }) {
    if (const Json* rp = root.find("repetition_penalty"); rp && rp->is_number()) {
      gen.repetition_penalty = std::max(0.0f, static_cast<float>(rp->as_double(1.0)));
    }
  }
  if constexpr (requires { gen.frequency_penalty; }) {
    if (const Json* fp = root.find("frequency_penalty"); fp && fp->is_number()) {
      gen.frequency_penalty = static_cast<float>(fp->as_double(0.0));
    }
  }
  if constexpr (requires { gen.presence_penalty; }) {
    if (const Json* pp = root.find("presence_penalty"); pp && pp->is_number()) {
      gen.presence_penalty = static_cast<float>(pp->as_double(0.0));
    }
  }
  if constexpr (requires { gen.logit_bias; }) {
    if (const Json* lb = root.find("logit_bias"); lb && lb->is_object()) {
      gen.logit_bias.clear();
      gen.logit_bias.reserve(lb->obj.size());
      for (const auto& kv : lb->obj) {
        if (!kv.second.is_number()) continue;
        int32_t tid = -1;
        auto [ptr, ec] = std::from_chars(kv.first.data(), kv.first.data() + kv.first.size(), tid);
        if (ec == std::errc{} && ptr == kv.first.data() + kv.first.size() && tid >= 0) {
          gen.logit_bias.emplace_back(tid, static_cast<float>(kv.second.as_double(0.0)));
        }
      }
    }
  }
  if constexpr (requires { gen.logprobs; }) {
    if (const Json* lp = root.find("logprobs"); lp && lp->is_bool()) {
      gen.logprobs = lp->b;
    }
  }
  if constexpr (requires { gen.top_logprobs; }) {
    if (const Json* tlp = root.find("top_logprobs"); tlp && tlp->is_number()) {
      gen.top_logprobs = std::clamp(static_cast<int>(tlp->as_int(0)), 0, 20);
      if constexpr (requires { gen.logprobs; }) {
        if (gen.top_logprobs > 0) gen.logprobs = true;
      }
    }
  }
  if (const Json* stids = root.find("stop_token_ids"); stids && stids->is_array()) {
    for (const Json& v : stids->arr) {
      if (v.is_int() && v.i >= 0) gen.stop_token_ids.push_back(static_cast<int32_t>(v.i));
    }
  }
  if constexpr (requires { gen.ignore_eos; }) {
    if (const Json* ie = root.find("ignore_eos"); ie && ie->is_bool()) {
      gen.ignore_eos = ie->b;
    }
  }
  if constexpr (requires { gen.min_tokens; }) {
    if (const Json* mt = root.find("min_tokens"); mt && mt->is_number()) {
      gen.min_tokens = std::max(0, static_cast<int>(mt->as_int(0)));
    }
  }
  if constexpr (requires { gen.tool_choice; }) {
    gen.tool_choice = static_cast<std::decay_t<decltype(gen.tool_choice)>>(tc_mode);
  }
  if constexpr (requires { gen.forced_tool_name; }) {
    gen.forced_tool_name = forced_tool_name;
  }
  if constexpr (requires { gen.parallel_tool_calls; }) {
    gen.parallel_tool_calls = parallel_tool_calls;
  }
  (void)is_anthropic;
}

template <typename ReqT>
void apply_dsml_tools(ReqT& gen, const Dsv41Tokenizer& tok, const Json& tools) {
  if constexpr (requires { gen.dsml_tools; }) {
    if (tools.is_array() && !tools.arr.empty()) {
      gen.dsml_tools = tok.build_dsml_tool_specs(tools);
    }
  } else {
    (void)gen;
    (void)tok;
    (void)tools;
  }
}

void trim_trailing_newlines_before_tool_calls(StreamingOutputParser::Chunk& ch) {
  if (ch.tool_calls.empty() || ch.content_delta.empty()) return;
  while (!ch.content_delta.empty() &&
         (ch.content_delta.back() == '\n' || ch.content_delta.back() == '\r')) {
    ch.content_delta.pop_back();
  }
}

inline int hex_digit_value(unsigned char c) {
  if (c >= '0' && c <= '9') return static_cast<int>(c - '0');
  if (c >= 'a' && c <= 'f') return static_cast<int>(10 + (c - 'a'));
  if (c >= 'A' && c <= 'F') return static_cast<int>(10 + (c - 'A'));
  return -1;
}

bool client_socket_disconnected(int fd) {
  if (fd < 0) return true;
  struct pollfd pfd{};
  pfd.fd = fd;
#ifdef POLLRDHUP
  pfd.events = POLLIN | POLLRDHUP;
  constexpr short kHupMask = POLLHUP | POLLERR | POLLNVAL | POLLRDHUP;
#else
  pfd.events = POLLIN;
  constexpr short kHupMask = POLLHUP | POLLERR | POLLNVAL;
#endif
  int pr = ::poll(&pfd, 1, 0);
  if (pr < 0) return errno != EINTR;
  if (pfd.revents & kHupMask) return true;
  if (pfd.revents & POLLIN) {
    char b = 0;
    ssize_t r = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (r == 0) return true;
    if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
  }
  return false;
}

bool strip_matched_stop_string(std::string& text,
                               const std::vector<std::string>& stop_strings,
                               size_t last_tok_len) {
  if (stop_strings.empty() || text.empty()) return false;
  size_t max_stop = 0;
  for (const auto& s : stop_strings) {
    if (s.size() > max_stop) max_stop = s.size();
  }
  if (max_stop == 0) return false;
  const size_t window = max_stop + std::max<size_t>(last_tok_len, 16);
  const size_t from = (text.size() > window) ? (text.size() - window) : 0;
  size_t best = std::string::npos;
  for (const auto& s : stop_strings) {
    if (s.empty()) continue;
    const size_t pos = text.find(s, from);
    if (pos != std::string::npos && pos < best) best = pos;
  }
  if (best == std::string::npos) return false;
  text.resize(best);
  return true;
}

class StopStringHoldback {
 public:
  explicit StopStringHoldback(const std::vector<std::string>& stops) : stops_(stops) {
    for (const auto& s : stops_) {
      if (s.size() > max_stop_) max_stop_ = s.size();
    }
    enabled_ = (max_stop_ > 0);
    if (enabled_) pending_.reserve(max_stop_ + 64);
  }

  bool enabled() const { return enabled_; }
  bool hit() const { return hit_; }

  // Returns false once a stop string has matched.
  bool push(std::string_view piece, std::string& out) {
    out.clear();
    if (!enabled_) {
      out.assign(piece);
      return true;
    }
    if (hit_) return false;
    pending_.append(piece);
    size_t best = std::string::npos;
    for (const auto& s : stops_) {
      if (s.empty()) continue;
      const size_t pos = pending_.find(s);
      if (pos != std::string::npos && pos < best) best = pos;
    }
    if (best != std::string::npos) {
      out.assign(pending_, 0, best);
      pending_.clear();
      hit_ = true;
      return false;
    }
    const size_t hold = longest_prefix_suffix(pending_);
    const size_t emit_n = pending_.size() - hold;
    if (emit_n > 0) {
      out.assign(pending_, 0, emit_n);
      pending_.erase(0, emit_n);
    }
    return true;
  }

  std::string flush() {
    if (!enabled_ || hit_ || pending_.empty()) return {};
    std::string out;
    out.swap(pending_);
    return out;
  }

 private:
  size_t longest_prefix_suffix(std::string_view text) const {
    const size_t max_len = std::min(text.size(), max_stop_ > 0 ? max_stop_ - 1 : 0);
    for (size_t len = max_len; len > 0; --len) {
      const std::string_view suf = text.substr(text.size() - len, len);
      for (const auto& s : stops_) {
        if (s.size() > len && std::string_view(s).substr(0, len) == suf) return len;
      }
    }
    return 0;
  }

  const std::vector<std::string>& stops_;
  size_t max_stop_ = 0;
  bool enabled_ = false;
  bool hit_ = false;
  std::string pending_;
};

template <typename ParserT, typename EmitFn>
bool push_token_to_parser(ParserT& parser,
                          Utf8StreamDecoder& utf8,
                          StopStringHoldback& stop_hb,
                          std::string& emit_text,
                          const Dsv41Tokenizer& tok,
                          int32_t tok_id,
                          EmitFn&& emit_chunk) {
  if constexpr (requires {
                  parser.in_think();
                  parser.close_think_now();
                  parser.at_start_outside_think();
                  parser.enter_think_now();
                }) {
    if (tok_id == tok.think_end_id() && parser.in_think()) {
      StreamingOutputParser::Chunk ch;
      if (std::string tail = utf8.flush(); !tail.empty()) {
        if (!stop_hb.push(tail, emit_text)) {
          if (!emit_text.empty() && !emit_chunk(parser.push(emit_text))) return false;
          return false;
        }
        if (!emit_text.empty()) ch = parser.push(emit_text);
      }
      auto closed = parser.close_think_now();
      ch.reasoning_delta += closed.reasoning_delta;
      ch.content_delta += closed.content_delta;
      ch.tool_calls.insert(ch.tool_calls.end(), closed.tool_calls.begin(), closed.tool_calls.end());
      return emit_chunk(ch);
    }
    if (tok_id == tok.think_start_id() && parser.at_start_outside_think()) {
      parser.enter_think_now();
      return true;
    }
  }
  std::string valid = utf8.push(tok.decode_token_bytes(tok_id, false));
  if (valid.empty()) return true;
  bool keep_going = stop_hb.push(valid, emit_text);
  if (!emit_text.empty() && !emit_chunk(parser.push(emit_text))) return false;
  return keep_going;
}

void append_openai_sse_usage(std::string& out, const GenerationStats& usage) {
  append_lit(out, ",\"usage\":{\"prompt_tokens\":");
  append_i64_into(out, usage.prompt_tokens);
  append_lit(out, ",\"completion_tokens\":");
  append_i64_into(out, usage.completion_tokens);
  append_lit(out, ",\"total_tokens\":");
  append_i64_into(out, static_cast<int64_t>(usage.prompt_tokens) +
                           static_cast<int64_t>(usage.completion_tokens));
  append_lit(out, ",\"prompt_tokens_details\":{\"cached_tokens\":");
  append_i64_into(out, get_cached_tokens(usage));
  out.push_back('}');
  const int64_t rt = get_reasoning_tokens(usage);
  if (rt > 0) {
    append_lit(out, ",\"completion_tokens_details\":{\"reasoning_tokens\":");
    append_i64_into(out, rt);
    out.push_back('}');
  }
  out.push_back('}');
}

bool send_str(int fd, std::string_view s) {
  return send_all(fd, s.data(), s.size());
}

constexpr std::string_view kSseHeaders =
    "HTTP/1.1 200 OK\r\n"
    "Content-Type: text/event-stream; charset=utf-8\r\n"
    "Cache-Control: no-cache\r\n"
    "X-Accel-Buffering: no\r\n"
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Headers: *\r\n"
    "Connection: close\r\n\r\n";

void send_http_response(int fd, int status, const char* reason,
                        const char* content_type, std::string_view body,
                        bool keep_alive = false, bool head_only = false) {
  std::string resp;
  resp.reserve(256 + std::strlen(reason) + std::strlen(content_type) + (head_only ? 0 : body.size()));
  append_lit(resp, "HTTP/1.1 ");
  append_i64_into(resp, status);
  resp.push_back(' ');
  resp.append(reason);
  append_lit(resp, "\r\nContent-Type: ");
  resp.append(content_type);
  append_lit(resp, "\r\nContent-Length: ");
  append_i64_into(resp, static_cast<int64_t>(body.size()));
  append_lit(resp,
             "\r\nAccess-Control-Allow-Origin: *\r\n"
             "Access-Control-Allow-Headers: *\r\n"
             "Access-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\n");
  if (keep_alive) {
    append_lit(resp, "Connection: keep-alive\r\nKeep-Alive: timeout=30, max=100\r\n\r\n");
  } else {
    append_lit(resp, "Connection: close\r\n\r\n");
  }
  if (!head_only) resp.append(body);
  (void)send_str(fd, resp);
}

std::string json_error_body(std::string_view msg, const char* err_type,
                            bool anthropic_style = false, const char* code = nullptr) {
  Json root = Json::make_object();
  if (anthropic_style) root.set("type", Json::make_string("error"));
  Json e = Json::make_object();
  e.set("type", Json::make_string(err_type));
  e.set("message", Json::make_string(std::string(msg)));
  if (code && *code) e.set("code", Json::make_string(code));
  root.set("error", std::move(e));
  return json_dump(root);
}

void send_json_error(int fd, int status, const char* reason,
                     std::string_view msg, const char* err_type = "invalid_request_error",
                     bool anthropic_style = false, const char* code = nullptr,
                     bool keep_alive = false) {
  send_http_response(fd, status, reason, "application/json",
                     json_error_body(msg, err_type, anthropic_style, code), keep_alive);
}

inline unsigned char ascii_lower(char c) {
  const unsigned char u = static_cast<unsigned char>(c);
  return (u >= 'A' && u <= 'Z') ? static_cast<unsigned char>(u + ('a' - 'A')) : u;
}

bool ascii_iequals(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
  }
  return true;
}

bool ascii_contains_ci(std::string_view hay, std::string_view needle) {
  if (needle.empty()) return true;
  if (hay.size() < needle.size()) return false;
  const size_t limit = hay.size() - needle.size();
  for (size_t i = 0; i <= limit; ++i) {
    size_t j = 0;
    while (j < needle.size() && ascii_lower(hay[i + j]) == ascii_lower(needle[j])) ++j;
    if (j == needle.size()) return true;
  }
  return false;
}

bool parse_size_decimal(std::string_view s, size_t& out) {
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
  if (s.empty()) return false;
  auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), out);
  return ec == std::errc{} && ptr == s.data() + s.size();
}

int64_t now_unix_sec() {
  using namespace std::chrono;
  return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

int resolve_max_tokens(int requested, int prompt_len, int64_t context_limit) {
  int max_tok = requested;
  if (max_tok <= 0) {
    max_tok = (context_limit > 0)
                  ? static_cast<int>(std::max<int64_t>(1, context_limit - prompt_len))
                  : 4096;
  }
  if (context_limit > 0 && prompt_len + max_tok > context_limit) {
    max_tok = static_cast<int>(std::max<int64_t>(1, context_limit - prompt_len));
  }
  return max_tok;
}

enum class ReadReqStatus : uint8_t {
  Ok = 0,
  Error = 1,
  PayloadTooLarge = 2,
};

ReadReqStatus read_http_request(int fd,
                                std::string& method,
                                std::string& path,
                                std::string& body,
                                bool& keep_alive,
                                std::string* out_req_id = nullptr) {
  if (out_req_id) out_req_id->clear();
  keep_alive = false;
  constexpr size_t kMaxReqBytes = ChunkedBodyDecoder::kDefaultMaxBytes;
  constexpr size_t kMaxHeaderBytes = 256 * 1024;
  std::string buf;
  buf.reserve(8192);
  char tmp[16384];
  size_t hdr_end = std::string::npos;
  size_t scan_from = 0;

  while (hdr_end == std::string::npos) {
    ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) { if (n < 0 && errno == EINTR) continue; return ReadReqStatus::Error; }
    buf.append(tmp, static_cast<size_t>(n));
    hdr_end = buf.find("\r\n\r\n", scan_from);
    if (hdr_end == std::string::npos && buf.size() > kMaxHeaderBytes) {
      return ReadReqStatus::PayloadTooLarge;
    }
    scan_from = (buf.size() > 3) ? (buf.size() - 3) : 0;
  }

  std::string_view hdr_view(buf.data(), hdr_end);
  size_t req_line_end = hdr_view.find("\r\n");
  std::string_view req_line = (req_line_end == std::string_view::npos)
                                  ? hdr_view
                                  : hdr_view.substr(0, req_line_end);
  size_t sp1 = req_line.find(' ');
  if (sp1 == std::string_view::npos) return ReadReqStatus::Error;
  size_t sp2 = req_line.find(' ', sp1 + 1);
  if (sp2 == std::string_view::npos) return ReadReqStatus::Error;
  method = std::string(req_line.substr(0, sp1));
  path = std::string(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
  std::string_view http_ver = req_line.substr(sp2 + 1);
  if (size_t qpos = path.find('?'); qpos != std::string::npos) path.resize(qpos);
  // HTTP/1.1 defaults to persistent connections; HTTP/1.0 defaults to close.
  keep_alive = (http_ver.find("1.1") != std::string_view::npos);

  size_t content_length = 0;
  bool has_content_length = false;
  bool is_chunked = false, expect_100 = false;
  size_t line_pos = (req_line_end == std::string_view::npos) ? hdr_view.size() : req_line_end + 2;
  while (line_pos < hdr_view.size()) {
    size_t next = hdr_view.find("\r\n", line_pos);
    std::string_view line = (next == std::string_view::npos)
                                ? hdr_view.substr(line_pos)
                                : hdr_view.substr(line_pos, next - line_pos);
    if (size_t colon = line.find(':'); colon != std::string_view::npos) {
      std::string_view k = line.substr(0, colon);
      size_t vs = colon + 1;
      while (vs < line.size() && (line[vs] == ' ' || line[vs] == '\t')) ++vs;
      std::string_view v = line.substr(vs);
      if (ascii_iequals(k, "content-length")) {
        size_t parsed_len = 0;
        if (!parse_size_decimal(v, parsed_len)) return ReadReqStatus::Error;
        content_length = parsed_len;
        has_content_length = true;
      } else if (ascii_iequals(k, "transfer-encoding") && ascii_contains_ci(v, "chunked")) {
        is_chunked = true;
      } else if (ascii_iequals(k, "expect") && ascii_contains_ci(v, "100-continue")) {
        expect_100 = true;
      } else if (ascii_iequals(k, "connection")) {
        if (ascii_contains_ci(v, "close")) keep_alive = false;
        else if (ascii_contains_ci(v, "keep-alive")) keep_alive = true;
      } else if (out_req_id && ascii_iequals(k, "x-request-id")) {
        size_t ve = v.size();
        while (ve > 0 && (v[ve - 1] == ' ' || v[ve - 1] == '\t')) --ve;
        if (ve > 0 && ve <= 128) out_req_id->assign(v.data(), ve);
      }
    }
    if (next == std::string_view::npos) break;
    line_pos = next + 2;
  }
  (void)has_content_length;

  if (expect_100) {
    static constexpr const char* kCont = "HTTP/1.1 100 Continue\r\n\r\n";
    (void)send_all(fd, kCont, std::strlen(kCont));
  }

  const size_t body_off = hdr_end + 4;
  if (is_chunked) {
    body.clear();
    ChunkedBodyDecoder dec;
    dec.reset(kMaxReqBytes);
    ChunkedStatus st = dec.feed(std::string_view(buf).substr(body_off), body);
    std::string().swap(buf);  // Free header buffer immediately; stream chunks directly into body.
    while (st == ChunkedStatus::NeedMore) {
      ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
      if (n <= 0) { if (n < 0 && errno == EINTR) continue; return ReadReqStatus::Error; }
      st = dec.feed(std::string_view(tmp, static_cast<size_t>(n)), body);
    }
    if (st == ChunkedStatus::Complete) return ReadReqStatus::Ok;
    return (dec.decoded_bytes >= kMaxReqBytes || dec.chunk_remaining > kMaxReqBytes)
               ? ReadReqStatus::PayloadTooLarge
               : ReadReqStatus::Error;
  }

  if (content_length > kMaxReqBytes) return ReadReqStatus::PayloadTooLarge;
  const size_t have = buf.size() - body_off;
  if (have >= content_length) {
    buf.erase(0, body_off);
    buf.resize(content_length);
    body = std::move(buf);
    return ReadReqStatus::Ok;
  }
  // Shift headers out and reuse `buf` directly so peak HTTP RAM stays 1x.
  buf.erase(0, body_off);
  buf.resize(content_length);
  size_t got = have;
  while (got < content_length) {
    ssize_t n = ::recv(fd, buf.data() + got, content_length - got, 0);
    if (n <= 0) { if (n < 0 && errno == EINTR) continue; return ReadReqStatus::Error; }
    got += static_cast<size_t>(n);
  }
  body = std::move(buf);
  return ReadReqStatus::Ok;
}

const char* openai_finish_reason(const ParsedAssistantOutput& parsed, const GenerationStats& stats) {
  if (!parsed.tool_calls.empty() && !parsed.cut_off) return "tool_calls";
  return (stats.finish_reason == "length") ? "length" : "stop";
}

const char* anthropic_stop_reason(const ParsedAssistantOutput& parsed, const GenerationStats& stats) {
  if (!parsed.tool_calls.empty() && !parsed.cut_off) return "tool_use";
  return (stats.finish_reason == "length") ? "max_tokens" : "end_turn";
}

}  // namespace

void ChunkedBodyDecoder::reset(size_t max_bytes_limit) {
  max_bytes = max_bytes_limit;
  decoded_bytes = 0;
  line_bytes = 0;
  trailer_bytes = 0;
  chunk_remaining = 0;
  trailer_line_len = 0;
  has_size_digit = false;
  in_ext = false;
  in_ows = false;
  state = State::Size;
}

ChunkedStatus ChunkedBodyDecoder::feed(std::string_view input, std::string& out, size_t* consumed) {
  if (consumed) *consumed = 0;
  if (state == State::Done) return ChunkedStatus::Complete;
  if (state == State::Error) return ChunkedStatus::Error;

  const char* data = input.data();
  const size_t n = input.size();
  size_t i = 0;

  auto fail = [&]() -> ChunkedStatus {
    state = State::Error;
    if (consumed) *consumed = i;
    return ChunkedStatus::Error;
  };

  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(data[i]);
    switch (state) {
      case State::Size: {
        if (++line_bytes > kMaxLineBytes) return fail();
        if (in_ext) {
          if (c == '\r') {
            state = State::SizeLF;
          } else if (c == '\n') {
            return fail();
          }
          ++i;
          break;
        }
        if (c == ';') {
          if (!has_size_digit) return fail();
          in_ext = true;
          ++i;
          break;
        }
        if (c == ' ' || c == '\t') {
          if (!has_size_digit) return fail();
          in_ows = true;
          ++i;
          break;
        }
        if (c == '\r') {
          if (!has_size_digit) return fail();
          state = State::SizeLF;
          ++i;
          break;
        }
        if (in_ows) return fail();
        const int d = hex_digit_value(c);
        if (d < 0) return fail();
        if (chunk_remaining > (max_bytes / 16)) return fail();
        const size_t next = (chunk_remaining << 4) | static_cast<size_t>(d);
        if (next > max_bytes || next < chunk_remaining) return fail();
        chunk_remaining = next;
        has_size_digit = true;
        ++i;
        break;
      }
      case State::SizeLF:
        if (c != '\n') return fail();
        ++i;
        line_bytes = 0;
        has_size_digit = false;
        in_ext = false;
        in_ows = false;
        if (chunk_remaining == 0) {
          trailer_line_len = 0;
          state = State::TrailerStart;
        } else {
          if (chunk_remaining > max_bytes - decoded_bytes) return fail();
          state = State::Data;
        }
        break;
      case State::Data: {
        const size_t take = std::min(chunk_remaining, n - i);
        if (take > max_bytes - decoded_bytes) return fail();
        out.append(data + i, take);
        decoded_bytes += take;
        chunk_remaining -= take;
        i += take;
        if (chunk_remaining == 0) state = State::DataCR;
        break;
      }
      case State::DataCR:
        if (c != '\r') return fail();
        ++i;
        state = State::DataLF;
        break;
      case State::DataLF:
        if (c != '\n') return fail();
        ++i;
        state = State::Size;
        break;
      case State::TrailerStart:
        if (c == '\r') {
          trailer_line_len = 0;
          ++i;
          state = State::TrailerLF;
        } else if (c == '\n') {
          return fail();
        } else {
          if (++trailer_bytes > kMaxTrailerBytes) return fail();
          trailer_line_len = 1;
          line_bytes = 1;
          ++i;
          state = State::TrailerLine;
        }
        break;
      case State::TrailerLine:
        if (c == '\r') {
          ++i;
          state = State::TrailerLF;
        } else if (c == '\n') {
          return fail();
        } else {
          if (++line_bytes > kMaxLineBytes) return fail();
          if (++trailer_bytes > kMaxTrailerBytes) return fail();
          ++trailer_line_len;
          ++i;
        }
        break;
      case State::TrailerLF:
        if (c != '\n') return fail();
        ++i;
        if (trailer_line_len == 0) {
          state = State::Done;
          if (consumed) *consumed = i;
          return ChunkedStatus::Complete;
        }
        trailer_line_len = 0;
        line_bytes = 0;
        state = State::TrailerStart;
        break;
      case State::Done:
        if (consumed) *consumed = i;
        return ChunkedStatus::Complete;
      case State::Error:
        if (consumed) *consumed = i;
        return ChunkedStatus::Error;
    }
  }
  if (consumed) *consumed = i;
  return ChunkedStatus::NeedMore;
}

bool decode_chunked_body(std::string_view raw, std::string& out, size_t max_bytes) {
  out.clear();
  ChunkedBodyDecoder dec;
  dec.reset(max_bytes);
  return dec.feed(raw, out) == ChunkedStatus::Complete;
}

// Image parts in reading order, which is the order their placeholders appear in the rendered prompt.
// Covers OpenAI image_url, Anthropic image/source, and images inside tool results.
static void collect_images(const Json& blocks, std::vector<VisionImageSource>& out) {
  if (!blocks.is_array()) return;
  auto str = [](const Json* o, const char* key) {
    const Json* v = o && o->is_object() ? o->find(key) : nullptr;
    return v && v->is_string() ? v->s : std::string();
  };
  for (const Json& b : blocks.arr) {
    const std::string type = str(&b, "type");
    if (type == "tool_result") {
      if (const Json* c = b.find("content")) collect_images(*c, out);
    } else if (type == "image" || type == "image_url") {
      VisionImageSource src;
      const Json* iu = b.find("image_url");
      const Json* so = b.find("source");
      src.base64_data = so ? str(so, "data") : str(&b, "data");
      src.url = iu ? (iu->is_string() ? iu->s : str(iu, "url")) : so ? str(so, "url") : str(&b, "url");
      out.push_back(std::move(src));
    }
  }
}

bool parse_openai_chat_request(const Dsv41Tokenizer& tok,
                               std::string_view body,
                               const std::string& default_model,
                               int default_think_budget,
                               int64_t context_limit,
                               OpenAiChatRequest& out,
                               std::string* err) {
  Json root;
  if (!json_parse(body, root, err)) return false;
  if (!root.is_object()) {
    if (err) *err = "request body must be a JSON object";
    return false;
  }
  const Json* messages = root.find("messages");
  if (!messages || !messages->is_array()) {
    if (err) *err = "missing or invalid 'messages' array";
    return false;
  }

  out = OpenAiChatRequest{};
  out.model = (root.find("model") && root.find("model")->is_string()) ? root.find("model")->s : default_model;
  out.gen.temperature = 1.0f;
  out.gen.top_p = 1.0f;
  out.gen.top_k = 0;

  if (const Json* t = root.find("temperature"); t && t->is_number()) {
    out.gen.temperature = std::max(0.0f, static_cast<float>(t->as_double(1.0)));
  }
  if (const Json* tp = root.find("top_p"); tp && tp->is_number()) {
    out.gen.top_p = std::clamp(static_cast<float>(tp->as_double(1.0)), 0.0f, 1.0f);
  }
  if (const Json* tk = root.find("top_k"); tk && tk->is_number()) {
    out.gen.top_k = std::max(0, static_cast<int>(tk->as_int(0)));
  }
  if (const Json* sd = root.find("seed"); sd && sd->is_number()) {
    out.gen.seed = static_cast<uint64_t>(sd->as_int(0));
  }
  if (const Json* st = root.find("stream"); st && st->is_bool()) out.gen.stream = st->b;
  if (const Json* so = root.find("stream_options"); so && so->is_object()) {
    if (const Json* iu = so->find("include_usage"); iu && iu->is_bool()) out.include_usage = iu->b;
  }
  if (const Json* sp = root.find("stop")) {
    if (sp->is_string() && !sp->s.empty()) out.gen.stop_strings.push_back(sp->s);
    else if (sp->is_array()) {
      for (const Json& s : sp->arr) if (s.is_string() && !s.s.empty()) out.gen.stop_strings.push_back(s.s);
    }
  }

  ChatRenderOptions ropts;
  ropts.add_generation_prompt = true;
  if (const Json* tm = root.find("thinking_mode"); tm && tm->is_string()) ropts.thinking_mode = tm->s;
  if (const Json* th = root.find("thinking")) {
    if (th->is_bool()) { ropts.has_enable_thinking = true; ropts.enable_thinking = th->b; }
    else if (th->is_object()) {
      if (const Json* ty = th->find("type"); ty && ty->is_string()) {
        ropts.has_enable_thinking = true;
        ropts.enable_thinking = (ty->s != "disabled");
      }
      if (const Json* bt = th->find("budget_tokens"); bt && bt->is_number()) {
        out.gen.think_budget = static_cast<int>(bt->as_int(0));
      }
    }
  }
  if (const Json* et = root.find("enable_thinking"); et && et->is_bool()) {
    ropts.has_enable_thinking = true;
    ropts.enable_thinking = et->b;
  }
  if (const Json* dt = root.find("drop_thinking"); dt && dt->is_bool()) ropts.drop_thinking = dt->b;
  if (const Json* re = root.find("reasoning_effort")) {
    if (re->is_string()) ropts.reasoning_effort = re->s;
    else if (re->is_int()) ropts.reasoning_effort_int = static_cast<int>(re->i);
  }
  if (const Json* ckw = root.find("chat_template_kwargs"); ckw && ckw->is_object()) {
    if (const Json* et = ckw->find("enable_thinking"); et && et->is_bool()) {
      ropts.has_enable_thinking = true;
      ropts.enable_thinking = et->b;
    }
    if (const Json* th = ckw->find("thinking"); th && th->is_bool()) {
      ropts.has_enable_thinking = true;
      ropts.enable_thinking = th->b;
    }
    if (const Json* dt = ckw->find("drop_thinking"); dt && dt->is_bool()) ropts.drop_thinking = dt->b;
    if (const Json* tm = ckw->find("thinking_mode"); tm && tm->is_string()) ropts.thinking_mode = tm->s;
    if (const Json* re = ckw->find("reasoning_effort")) {
      if (re->is_string()) ropts.reasoning_effort = re->s;
      else if (re->is_int()) ropts.reasoning_effort_int = static_cast<int>(re->i);
    }
  }

  std::string forced_tool_name;
  bool parallel_calls = true;
  const int tc_mode = parse_tool_choice_spec(root, /*is_anthropic=*/false, forced_tool_name, parallel_calls);
  apply_extended_sampling_params(out.gen, root, /*is_anthropic=*/false, tc_mode, forced_tool_name, parallel_calls);

  Json tools = Json::make_array();
  if (tc_mode != 1) {
    if (const Json* tj = root.find("tools"); tj && tj->is_array()) tools = *tj;
  }
  apply_dsml_tools(out.gen, tok, tools);

  // Forward top-level OpenAI response_format into the leading system message so the template renders it.
  const Json* rf = root.find("response_format");
  const bool has_rf = (rf && rf->is_object());
  if (has_rf) {
    Json msgs_copy = *messages;
    bool attached = false;
    if (!msgs_copy.arr.empty() && msgs_copy.arr[0].is_object()) {
      const Json* r0 = msgs_copy.arr[0].find("role");
      if (r0 && r0->is_string() && r0->s == "system") {
        msgs_copy.arr[0].set("response_format", *rf);
        attached = true;
      }
    }
    if (!attached) {
      Json sys = Json::make_object();
      sys.set("role", Json::make_string("system"));
      sys.set("content", Json::make_string(""));
      sys.set("response_format", *rf);
      msgs_copy.arr.insert(msgs_copy.arr.begin(), std::move(sys));
    }
    out.rendered_prompt = tok.render_chat_json(msgs_copy, tools, ropts);
  } else {
    out.rendered_prompt = tok.render_chat_json(*messages, tools, ropts);
  }
  out.gen.prompt_ids = tok.encode(out.rendered_prompt, false);
  if (messages->is_array()) {
    for (const Json& msg : messages->arr) {
      if (const Json* c = msg.is_object() ? msg.find("content") : nullptr) collect_images(*c, out.gen.image_sources);
    }
  }
  if (out.gen.prompt_ids.empty()) {
    if (err) *err = "rendered prompt is empty";
    return false;
  }
  if (context_limit > 0 && static_cast<int64_t>(out.gen.prompt_ids.size()) >= context_limit) {
    out.context_overflow = true;
    if (err) {
      *err = "prompt length (" + std::to_string(out.gen.prompt_ids.size()) +
             ") exceeds context limit (" + std::to_string(context_limit) + ")";
    }
    return false;
  }

  // Derive started_in_think directly from the encoded prompt tail to stay synced with scheduler.
  out.started_in_think = !out.gen.prompt_ids.empty() &&
                         out.gen.prompt_ids.back() == tok.think_start_id();
  out.gen.enable_thinking = out.started_in_think;
  if (out.gen.think_budget == 0) out.gen.think_budget = default_think_budget;

  int req_max = 0;
  if (const Json* mt = root.find("max_tokens"); mt && mt->is_number()) req_max = static_cast<int>(mt->as_int(0));
  else if (const Json* mct = root.find("max_completion_tokens"); mct && mct->is_number()) {
    req_max = static_cast<int>(mct->as_int(0));
  }
  out.gen.max_tokens = resolve_max_tokens(req_max, static_cast<int>(out.gen.prompt_ids.size()), context_limit);
  return true;
}

bool parse_openai_completion_request(const Dsv41Tokenizer& tok,
                                     std::string_view body,
                                     const std::string& default_model,
                                     int64_t context_limit,
                                     OpenAiCompletionRequest& out,
                                     std::string* err) {
  Json root;
  if (!json_parse(body, root, err)) return false;
  if (!root.is_object()) {
    if (err) *err = "request body must be a JSON object";
    return false;
  }
  const Json* prompt = root.find("prompt");
  if (!prompt) {
    if (err) *err = "missing 'prompt' field";
    return false;
  }
  out = OpenAiCompletionRequest{};
  out.model = (root.find("model") && root.find("model")->is_string()) ? root.find("model")->s : default_model;
  if (prompt->is_string()) {
    out.prompt_text = prompt->s;
  } else if (prompt->is_array() && !prompt->arr.empty() && prompt->arr[0].is_string()) {
    out.prompt_text = prompt->arr[0].s;
  } else {
    if (err) *err = "invalid 'prompt' (expected string or non-empty array of strings)";
    return false;
  }

  out.gen.temperature = 1.0f;
  out.gen.top_p = 1.0f;
  out.gen.top_k = 0;
  out.gen.enable_thinking = false;
  if (const Json* t = root.find("temperature"); t && t->is_number()) {
    out.gen.temperature = std::max(0.0f, static_cast<float>(t->as_double(1.0)));
  }
  if (const Json* tp = root.find("top_p"); tp && tp->is_number()) {
    out.gen.top_p = std::clamp(static_cast<float>(tp->as_double(1.0)), 0.0f, 1.0f);
  }
  if (const Json* tk = root.find("top_k"); tk && tk->is_number()) {
    out.gen.top_k = std::max(0, static_cast<int>(tk->as_int(0)));
  }
  if (const Json* st = root.find("stream"); st && st->is_bool()) out.gen.stream = st->b;
  if (const Json* ec = root.find("echo"); ec && ec->is_bool()) out.echo = ec->b;
  if (const Json* so = root.find("stream_options"); so && so->is_object()) {
    if (const Json* iu = so->find("include_usage"); iu && iu->is_bool()) out.include_usage = iu->b;
  }
  if (const Json* sp = root.find("stop")) {
    if (sp->is_string() && !sp->s.empty()) out.gen.stop_strings.push_back(sp->s);
    else if (sp->is_array()) {
      for (const Json& s : sp->arr) if (s.is_string() && !s.s.empty()) out.gen.stop_strings.push_back(s.s);
    }
  }
  apply_extended_sampling_params(out.gen, root, /*is_anthropic=*/false, 0, "", true);

  out.gen.prompt_ids = tok.encode(out.prompt_text, /*add_bos=*/true);
  if (out.gen.prompt_ids.empty()) {
    if (err) *err = "encoded prompt is empty";
    return false;
  }
  if (context_limit > 0 && static_cast<int64_t>(out.gen.prompt_ids.size()) >= context_limit) {
    out.context_overflow = true;
    if (err) {
      *err = "prompt length (" + std::to_string(out.gen.prompt_ids.size()) +
             ") exceeds context limit (" + std::to_string(context_limit) + ")";
    }
    return false;
  }
  int req_max = 16;
  if (const Json* mt = root.find("max_tokens"); mt && mt->is_number()) req_max = static_cast<int>(mt->as_int(16));
  out.gen.max_tokens = resolve_max_tokens(req_max, static_cast<int>(out.gen.prompt_ids.size()), context_limit);
  return true;
}

std::string format_openai_completion_response(const std::string& id,
                                              int64_t created,
                                              const std::string& model,
                                              const std::string& text,
                                              const GenerationStats& stats) {
  Json choice = Json::make_object();
  choice.set("index", Json::make_int(0));
  choice.set("text", Json::make_string(text));
  choice.set("logprobs", Json::make_null());
  choice.set("finish_reason", Json::make_string(stats.finish_reason == "length" ? "length" : "stop"));
  Json choices = Json::make_array();
  choices.push(std::move(choice));

  Json usage = Json::make_object();
  usage.set("prompt_tokens", Json::make_int(stats.prompt_tokens));
  usage.set("completion_tokens", Json::make_int(stats.completion_tokens));
  usage.set("total_tokens", Json::make_int(stats.prompt_tokens + stats.completion_tokens));
  Json ptd = Json::make_object();
  ptd.set("cached_tokens", Json::make_int(get_cached_tokens(stats)));
  usage.set("prompt_tokens_details", std::move(ptd));

  Json root = Json::make_object();
  root.set("id", Json::make_string(id));
  root.set("object", Json::make_string("text_completion"));
  root.set("created", Json::make_int(created));
  root.set("model", Json::make_string(model));
  root.set("choices", std::move(choices));
  root.set("usage", std::move(usage));
  return json_dump(root);
}

std::string format_openai_chat_response(const std::string& id,
                                        int64_t created,
                                        const std::string& model,
                                        const ParsedAssistantOutput& parsed,
                                        const GenerationStats& stats) {
  Json msg = Json::make_object();
  msg.set("role", Json::make_string("assistant"));
  if (!parsed.tool_calls.empty() && parsed.content.empty()) msg.set("content", Json::make_null());
  else msg.set("content", Json::make_string(parsed.content));
  if (!parsed.reasoning_content.empty()) msg.set("reasoning_content", Json::make_string(parsed.reasoning_content));
  if (!parsed.tool_calls.empty()) {
    Json tcs = Json::make_array();
    for (const auto& tc : parsed.tool_calls) {
      Json fn = Json::make_object();
      fn.set("name", Json::make_string(tc.name));
      fn.set("arguments", Json::make_string(tc.arguments_json));
      Json item = Json::make_object();
      item.set("id", Json::make_string(tc.id));
      item.set("type", Json::make_string("function"));
      item.set("function", std::move(fn));
      tcs.push(std::move(item));
    }
    msg.set("tool_calls", std::move(tcs));
  }
  Json choice = Json::make_object();
  choice.set("index", Json::make_int(0));
  choice.set("message", std::move(msg));
  choice.set("finish_reason", Json::make_string(openai_finish_reason(parsed, stats)));
  Json choices = Json::make_array();
  choices.push(std::move(choice));

  Json usage = Json::make_object();
  usage.set("prompt_tokens", Json::make_int(stats.prompt_tokens));
  usage.set("completion_tokens", Json::make_int(stats.completion_tokens));
  usage.set("total_tokens", Json::make_int(stats.prompt_tokens + stats.completion_tokens));
  Json ptd = Json::make_object();
  ptd.set("cached_tokens", Json::make_int(get_cached_tokens(stats)));
  usage.set("prompt_tokens_details", std::move(ptd));
  const int64_t rt = get_reasoning_tokens(stats);
  if (rt > 0) {
    Json ctd = Json::make_object();
    ctd.set("reasoning_tokens", Json::make_int(rt));
    usage.set("completion_tokens_details", std::move(ctd));
  }

  Json root = Json::make_object();
  root.set("id", Json::make_string(id));
  root.set("object", Json::make_string("chat.completion"));
  root.set("created", Json::make_int(created));
  root.set("model", Json::make_string(model));
  root.set("choices", std::move(choices));
  root.set("usage", std::move(usage));
  return json_dump(root);
}

std::string format_openai_sse_chunk(const std::string& id,
                                    int64_t created,
                                    const std::string& model,
                                    const Json& delta,
                                    const char* finish_reason,
                                    const GenerationStats* usage) {
  std::string out;
  out.reserve(192 + id.size() + model.size() + (usage ? 64 : 0));
  append_openai_sse_prefix(out, id, created, model);
  append_json_compact_into(out, delta);
  append_lit(out, ",\"finish_reason\":");
  if (finish_reason) append_json_quoted_into(out, finish_reason);
  else append_lit(out, "null");
  append_lit(out, "}]");
  if (usage) append_openai_sse_usage(out, *usage);
  append_lit(out, "}\n\n");
  return out;
}

bool parse_anthropic_messages_request(const Dsv41Tokenizer& tok,
                                      std::string_view body,
                                      const std::string& default_model,
                                      int default_think_budget,
                                      int64_t context_limit,
                                      AnthropicMessagesRequest& out,
                                      std::string* err) {
  Json root;
  if (!json_parse(body, root, err)) return false;
  if (!root.is_object()) {
    if (err) *err = "request body must be a JSON object";
    return false;
  }
  const Json* messages = root.find("messages");
  if (!messages || !messages->is_array()) {
    if (err) *err = "missing or invalid 'messages' array";
    return false;
  }

  out = AnthropicMessagesRequest{};
  out.model = (root.find("model") && root.find("model")->is_string()) ? root.find("model")->s : default_model;
  out.gen.temperature = 1.0f;
  out.gen.top_p = 1.0f;
  if (const Json* t = root.find("temperature"); t && t->is_number()) {
    out.gen.temperature = std::max(0.0f, static_cast<float>(t->as_double(1.0)));
  }
  if (const Json* tp = root.find("top_p"); tp && tp->is_number()) {
    out.gen.top_p = std::clamp(static_cast<float>(tp->as_double(1.0)), 0.0f, 1.0f);
  }
  if (const Json* tk = root.find("top_k"); tk && tk->is_number()) {
    out.gen.top_k = std::max(0, static_cast<int>(tk->as_int(0)));
  }
  if (const Json* st = root.find("stream"); st && st->is_bool()) out.gen.stream = st->b;
  if (const Json* ss = root.find("stop_sequences"); ss && ss->is_array()) {
    for (const Json& s : ss->arr) if (s.is_string() && !s.s.empty()) out.gen.stop_strings.push_back(s.s);
  }

  ChatRenderOptions ropts;
  ropts.add_generation_prompt = true;
  if (const Json* th = root.find("thinking"); th && th->is_object()) {
    if (const Json* ty = th->find("type"); ty && ty->is_string()) {
      ropts.has_enable_thinking = true;
      ropts.enable_thinking = (ty->s != "disabled");
    }
    if (const Json* bt = th->find("budget_tokens"); bt && bt->is_number()) {
      out.gen.think_budget = static_cast<int>(bt->as_int(0));
    }
  }

  std::vector<ChatMessage> msgs;
  if (const Json* sys = root.find("system")) {
    ChatMessage sm;
    sm.role = "system";
    if (sys->is_string()) sm.content = sys->s;
    else if (sys->is_array()) { sm.has_content_blocks = true; sm.content_blocks = *sys; }
    msgs.push_back(std::move(sm));
  }

  for (const Json& mj : messages->arr) {
    if (!mj.is_object()) continue;
    const Json* role_j = mj.find("role");
    std::string role = (role_j && role_j->is_string()) ? role_j->s : "user";
    const Json* content = mj.find("content");
    if (!content) continue;
    if (content->is_string()) {
      ChatMessage m;
      m.role = role;
      m.content = content->s;
      msgs.push_back(std::move(m));
      continue;
    }
    if (!content->is_array()) continue;
    if (role == "assistant") {
      ChatMessage m;
      m.role = "assistant";
      for (const Json& b : content->arr) {
        if (!b.is_object()) continue;
        const Json* ty = b.find("type");
        std::string t = (ty && ty->is_string()) ? ty->s : "";
        if (t == "thinking") {
          if (const Json* th = b.find("thinking"); th && th->is_string()) m.reasoning_content += th->s;
        } else if (t == "text") {
          if (const Json* tx = b.find("text"); tx && tx->is_string()) {
            if (!m.content.empty()) m.content += "\n\n";
            m.content += tx->s;
          }
        } else if (t == "tool_use") {
          ChatToolCall tc;
          if (const Json* id = b.find("id"); id && id->is_string()) tc.id = id->s;
          if (const Json* nm = b.find("name"); nm && nm->is_string()) tc.name = nm->s;
          if (const Json* in = b.find("input")) tc.arguments = *in;
          else tc.arguments = Json::make_object();
          m.tool_calls.push_back(std::move(tc));
        }
      }
      msgs.push_back(std::move(m));
    } else {
      ChatMessage m;
      m.role = "user";
      m.has_content_blocks = true;
      m.content_blocks = Json::make_array();
      for (const Json& b : content->arr) if (b.is_object()) m.content_blocks.push(b);
      msgs.push_back(std::move(m));
    }
  }

  std::string forced_tool_name;
  bool parallel_calls = true;
  const int tc_mode = parse_tool_choice_spec(root, /*is_anthropic=*/true, forced_tool_name, parallel_calls);
  apply_extended_sampling_params(out.gen, root, /*is_anthropic=*/true, tc_mode, forced_tool_name, parallel_calls);

  Json tools = Json::make_array();
  if (tc_mode != 1) {
    if (const Json* tj = root.find("tools"); tj && tj->is_array()) {
      for (const Json& t : tj->arr) {
        if (!t.is_object()) continue;
        if (t.find("function")) { tools.push(t); continue; }
        Json fn = Json::make_object();
        if (const Json* nm = t.find("name")) fn.set("name", *nm);
        if (const Json* ds = t.find("description")) fn.set("description", *ds);
        if (const Json* sc = t.find("input_schema")) fn.set("parameters", *sc);
        Json wrap = Json::make_object();
        wrap.set("type", Json::make_string("function"));
        wrap.set("function", std::move(fn));
        tools.push(std::move(wrap));
      }
    }
  }
  apply_dsml_tools(out.gen, tok, tools);

  out.rendered_prompt = tok.render_chat(msgs, tools, ropts);
  out.gen.prompt_ids = tok.encode(out.rendered_prompt, false);
  for (const auto& m : msgs) collect_images(m.content_blocks, out.gen.image_sources);
  if (out.gen.prompt_ids.empty()) {
    if (err) *err = "rendered prompt is empty";
    return false;
  }
  if (context_limit > 0 && static_cast<int64_t>(out.gen.prompt_ids.size()) >= context_limit) {
    out.context_overflow = true;
    if (err) {
      *err = "prompt length (" + std::to_string(out.gen.prompt_ids.size()) +
             ") exceeds context limit (" + std::to_string(context_limit) + ")";
    }
    return false;
  }

  out.started_in_think = !out.gen.prompt_ids.empty() &&
                         out.gen.prompt_ids.back() == tok.think_start_id();
  out.gen.enable_thinking = out.started_in_think;
  if (out.gen.think_budget == 0) out.gen.think_budget = default_think_budget;

  int req_max = 0;
  if (const Json* mt = root.find("max_tokens"); mt && mt->is_number()) req_max = static_cast<int>(mt->as_int(0));
  out.gen.max_tokens = resolve_max_tokens(req_max, static_cast<int>(out.gen.prompt_ids.size()), context_limit);
  return true;
}

std::string format_anthropic_messages_response(const std::string& id,
                                               const std::string& model,
                                               const ParsedAssistantOutput& parsed,
                                               const GenerationStats& stats) {
  Json blocks = Json::make_array();
  if (!parsed.reasoning_content.empty()) {
    Json b = Json::make_object();
    b.set("type", Json::make_string("thinking"));
    b.set("thinking", Json::make_string(parsed.reasoning_content));
    b.set("signature", Json::make_string(""));
    blocks.push(std::move(b));
  }
  if (!parsed.content.empty() || (parsed.reasoning_content.empty() && parsed.tool_calls.empty())) {
    Json b = Json::make_object();
    b.set("type", Json::make_string("text"));
    b.set("text", Json::make_string(parsed.content));
    blocks.push(std::move(b));
  }
  for (const auto& tc : parsed.tool_calls) {
    Json b = Json::make_object();
    b.set("type", Json::make_string("tool_use"));
    b.set("id", Json::make_string(tc.id));
    b.set("name", Json::make_string(tc.name));
    Json input = Json::make_object();
    if (!json_parse(tc.arguments_json, input) || !input.is_object()) {
      input = Json::make_object();
    }
    b.set("input", std::move(input));
    blocks.push(std::move(b));
  }
  Json usage = Json::make_object();
  usage.set("input_tokens", Json::make_int(stats.prompt_tokens));
  usage.set("output_tokens", Json::make_int(stats.completion_tokens));
  usage.set("cache_read_input_tokens", Json::make_int(get_cached_tokens(stats)));

  Json root = Json::make_object();
  root.set("id", Json::make_string(id));
  root.set("type", Json::make_string("message"));
  root.set("role", Json::make_string("assistant"));
  root.set("model", Json::make_string(model));
  root.set("content", std::move(blocks));
  root.set("stop_reason", Json::make_string(anthropic_stop_reason(parsed, stats)));
  root.set("stop_sequence", Json::make_null());
  root.set("usage", std::move(usage));
  return json_dump(root);
}

std::string format_anthropic_sse_event(std::string_view event_name, const Json& payload) {
  std::string out;
  out.reserve(128 + event_name.size());
  out.append("event: ", 7);
  out.append(event_name.data(), event_name.size());
  out.append("\ndata: ", 7);
  append_json_compact_into(out, payload);
  out.append("\n\n", 2);
  return out;
}

Dsv41HttpServer::Dsv41HttpServer(const Dsv41Tokenizer& tokenizer,
                                 std::string model_id,
                                 GenerateFn gen_fn,
                                 HealthFn health_fn)
    : tok_(tokenizer),
      model_id_(std::move(model_id)),
      gen_fn_(std::move(gen_fn)),
      health_fn_(std::move(health_fn)) {}

Dsv41HttpServer::~Dsv41HttpServer() { stop(); }

bool Dsv41HttpServer::start(const std::string& host, int port) {
  if (running_.load()) return true;
  int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (lfd < 0) return false;
  int opt = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
  ::setsockopt(lfd, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (host.empty() || host == "0.0.0.0") addr.sin_addr.s_addr = INADDR_ANY;
  else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
    ::close(lfd);
    return false;
  }
  if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
      ::listen(lfd, 128) < 0) {
    ::close(lfd);
    return false;
  }
  sockaddr_in bound{};
  socklen_t blen = sizeof(bound);
  bound_port_ = (::getsockname(lfd, reinterpret_cast<sockaddr*>(&bound), &blen) == 0)
                    ? ntohs(bound.sin_port) : port;
  listen_fd_.store(lfd, std::memory_order_release);
  running_.store(true, std::memory_order_release);
  accept_thread_ = std::thread(&Dsv41HttpServer::accept_loop, this);
  watch_thread_ = std::thread(&Dsv41HttpServer::disconnect_watch_loop, this);
  return true;
}

void Dsv41HttpServer::stop() {
  {
    std::lock_guard<std::mutex> lk(conn_mu_);
    if (!running_.exchange(false, std::memory_order_acq_rel)) return;
  }
  const int lfd = listen_fd_.load(std::memory_order_acquire);
  if (lfd >= 0) {
    ::shutdown(lfd, SHUT_RDWR);
  }
  if (accept_thread_.joinable()) accept_thread_.join();
  const int lfd_close = listen_fd_.exchange(-1, std::memory_order_acq_rel);
  if (lfd_close >= 0) {
    ::close(lfd_close);
  }

  std::vector<std::thread> to_join;
  {
    std::unique_lock<std::mutex> lk(conn_mu_);
    // Close any queued connections that have not started executing yet.
    while (!conn_queue_.empty()) {
      int fd = conn_queue_.front();
      conn_queue_.pop_front();
      auto it = std::find(active_fds_.begin(), active_fds_.end(), fd);
      if (it != active_fds_.end()) {
        *it = active_fds_.back();
        active_fds_.pop_back();
      }
      --active_conns_;
      ::close(fd);
    }
    // Wake blocked recv()/send() and prefill disconnect watchers on active connections.
    for (int fd : active_fds_) {
      ::shutdown(fd, SHUT_RDWR);
    }
    conn_cv_.notify_all();
    conn_cv_.wait(lk, [&]() { return active_conns_ == 0; });
    to_join.swap(workers_);
    idle_workers_ = 0;
  }
  for (auto& w : to_join) {
    if (w.joinable()) w.join();
  }

  watch_cv_.notify_all();
  if (watch_thread_.joinable()) watch_thread_.join();
}

void Dsv41HttpServer::accept_loop() {
  static constexpr std::string_view kBusyBody =
      "{\"error\":{\"type\":\"server_busy\",\"message\":\"too many concurrent connections\"}}";
  static const std::string kBusyResp =
      "HTTP/1.1 503 Service Unavailable\r\n"
      "Content-Type: application/json\r\n"
      "Content-Length: " + std::to_string(kBusyBody.size()) +
      "\r\nRetry-After: 1\r\n"
      "Connection: close\r\n\r\n" + std::string(kBusyBody);

  while (running_.load(std::memory_order_acquire)) {
    const int lfd = listen_fd_.load(std::memory_order_acquire);
    if (lfd < 0) break;
    sockaddr_in caddr{};
    socklen_t clen = sizeof(caddr);
    int cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&caddr), &clen);
    if (cfd < 0) {
      if (errno == EINTR && running_.load(std::memory_order_acquire)) continue;
      break;
    }
    int one = 1;
    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    ::setsockopt(cfd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
    timeval tv{};
    tv.tv_sec = kSocketTimeoutSec;
    tv.tv_usec = 0;
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    bool rejected_busy = false;
    bool rejected_stop = false;
    {
      std::lock_guard<std::mutex> lk(conn_mu_);
      if (!running_.load(std::memory_order_acquire)) {
        rejected_stop = true;
      } else if (active_conns_ >= max_conns_) {
        rejected_busy = true;
      } else {
        ++active_conns_;
        active_fds_.push_back(cfd);
        conn_queue_.push_back(cfd);
        if (idle_workers_ == 0 && workers_.size() < max_conns_) {
          workers_.emplace_back(&Dsv41HttpServer::worker_loop, this);
        }
      }
    }
    if (rejected_stop) {
      ::close(cfd);
      break;
    }
    if (rejected_busy) {
      (void)::send(cfd, kBusyResp.data(), kBusyResp.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
      ::close(cfd);
      continue;
    }
    conn_cv_.notify_one();
  }
}

void Dsv41HttpServer::worker_loop() {
  while (true) {
    int cfd = -1;
    {
      std::unique_lock<std::mutex> lk(conn_mu_);
      ++idle_workers_;
      conn_cv_.wait(lk, [&]() { return !conn_queue_.empty() || !running_.load(std::memory_order_acquire); });
      --idle_workers_;
      if (conn_queue_.empty()) break;
      cfd = conn_queue_.front();
      conn_queue_.pop_front();
    }

    handle_client(cfd);

    {
      std::lock_guard<std::mutex> lk(conn_mu_);
      auto it = std::find(active_fds_.begin(), active_fds_.end(), cfd);
      if (it != active_fds_.end()) {
        *it = active_fds_.back();
        active_fds_.pop_back();
      }
      --active_conns_;
      if (active_conns_ == 0) conn_cv_.notify_all();
    }
    ::close(cfd);
  }
}

Dsv41HttpServer::ClientLink::ClientLink(Dsv41HttpServer& srv, int fd, std::atomic<bool>& cancelled, Kind kind,
                                        std::atomic<int>* cancel_reason)
    : srv_(srv), fd_(fd), cancelled_(cancelled), cancel_reason_(cancel_reason), kind_(kind),
      started_(std::chrono::steady_clock::now()), last_send_(started_) {
  {
    std::lock_guard<std::mutex> lk(srv_.watch_mu_);
    srv_.links_.push_back(this);
  }
  srv_.watch_cv_.notify_one();
}

void Dsv41HttpServer::ClientLink::close() {
  if (!open_) return;
  open_ = false;
  std::lock_guard<std::mutex> lk(srv_.watch_mu_);
  std::erase(srv_.links_, this);
}

bool Dsv41HttpServer::ClientLink::send(std::string_view data) {
  std::lock_guard<std::mutex> lk(send_mu_);
  last_send_ = std::chrono::steady_clock::now();
  return send_str(fd_, data);
}

void Dsv41HttpServer::ClientLink::respond(int status, const char* reason, std::string_view json,
                                          bool keep_alive, bool& must_close) {
  close();
  if (json_started_) {
    must_close = true;
    (void)send_str(fd_, json);
  } else {
    send_http_response(fd_, status, reason, "application/json", json, keep_alive);
  }
}

void Dsv41HttpServer::ClientLink::send_keepalive(std::chrono::steady_clock::time_point now) {
  // SSE clients skip comment lines, and JSON parsers skip leading blank lines.
  static constexpr std::string_view kSseComment = ": keep-alive\n\n";
  static constexpr std::string_view kAnthropicPing = "event: ping\ndata: {\"type\":\"ping\"}\n\n";
  static constexpr std::string_view kJsonStart =
      "HTTP/1.1 200 OK\r\n"
      "Content-Type: application/json\r\n"
      "Access-Control-Allow-Origin: *\r\n"
      "Connection: close\r\n\r\n\n";
  std::unique_lock<std::mutex> lk(send_mu_, std::try_to_lock);
  if (!lk.owns_lock() || now - last_send_ < std::chrono::milliseconds(srv_.keepalive_ms_)) return;
  std::string_view msg = kSseComment;
  if (kind_ == Kind::AnthropicSse) msg = kAnthropicPing;
  else if (kind_ == Kind::Json) msg = json_started_ ? std::string_view("\n") : kJsonStart;
  // Never wait here: one slow client would hold up everyone's keep-alives. A full socket needs none anyway.
  const ssize_t n = ::send(fd_, msg.data(), msg.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
  last_send_ = now;
  if (n < 0) {
    if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) cancelled_.store(true, std::memory_order_release);
    return;
  }
  if (kind_ == Kind::Json) json_started_ = true;
  if (static_cast<size_t>(n) < msg.size() && !send_str(fd_, msg.substr(static_cast<size_t>(n)))) {
    cancelled_.store(true, std::memory_order_release);
  }
}

void Dsv41HttpServer::disconnect_watch_loop() {
  std::unique_lock<std::mutex> lk(watch_mu_);
  while (true) {
    if (links_.empty()) {
      watch_cv_.wait(lk, [&]() { return !links_.empty() || !running_.load(std::memory_order_acquire); });
    } else {
      watch_cv_.wait_for(lk, std::chrono::milliseconds(50));
    }
    if (!running_.load(std::memory_order_acquire) && links_.empty()) break;
    // Links stay valid here: close() needs watch_mu_ before a handler can destroy one.
    const auto now = std::chrono::steady_clock::now();
    for (ClientLink* link : links_) {
      if (link->cancelled_.load(std::memory_order_relaxed)) continue;
      if (client_socket_disconnected(link->fd_)) {
        if (link->cancel_reason_) {
          int exp = 0; link->cancel_reason_->compare_exchange_strong(exp, 1, std::memory_order_acq_rel);
        }
        link->cancelled_.store(true, std::memory_order_release);
      } else if (request_timeout_ms_ > 0 &&
                 std::chrono::duration_cast<std::chrono::milliseconds>(now - link->started_).count() >= request_timeout_ms_) {
        if (link->cancel_reason_) {
          int exp = 0; link->cancel_reason_->compare_exchange_strong(exp, 3, std::memory_order_acq_rel);
        }
        link->cancelled_.store(true, std::memory_order_release);
      } else if (keepalive_ms_ > 0) link->send_keepalive(now);
    }
  }
}

void Dsv41HttpServer::handle_client(int fd) {
  constexpr int kMaxKeepAliveReqs = 100;
  for (int req_i = 0; req_i < kMaxKeepAliveReqs && running_.load(std::memory_order_acquire); ++req_i) {
    std::string method, path, body, hdr_req_id;
    bool keep_alive = false;
    const ReadReqStatus rs = read_http_request(fd, method, path, body, keep_alive, &hdr_req_id);
    if (rs == ReadReqStatus::PayloadTooLarge) {
      send_json_error(fd, 413, "Payload Too Large", "request body exceeds maximum allowed size");
      return;
    }
    if (rs != ReadReqStatus::Ok) return;
    if (method == "POST" && on_request_) on_request_();

    const bool anthropic_path = (path.rfind("/v1/messages", 0) == 0 || path.rfind("/messages", 0) == 0);
    const bool is_head = (method == "HEAD");
    bool did_sse = false;
    try {
      if (method == "OPTIONS") {
        send_http_response(fd, 204, "No Content", "text/plain", "", keep_alive);
      } else if ((method == "GET" || is_head) &&
                 (path == "/health" || path == "/v1/health" || path == "/healthz")) {
        handle_health(fd, is_head, keep_alive);
      } else if ((method == "GET" || is_head) && path == "/ready") {
        handle_ready(fd, is_head, keep_alive);
      } else if (method == "GET" && path == "/metrics") {
        handle_metrics(fd, keep_alive);
      } else if (method == "GET" && (path == "/v1/requests" || path == "/requests")) {
        handle_list_requests(fd, keep_alive);
      } else if (method == "POST" &&
                 ((path.rfind("/v1/requests/", 0) == 0 || path.rfind("/requests/", 0) == 0) &&
                  path.size() > 7 && path.compare(path.size() - 7, 7, "/cancel") == 0)) {
        const size_t pfx = (path.rfind("/v1/requests/", 0) == 0) ? 13 : 10;
        const std::string cid = path.substr(pfx, path.size() - pfx - 7);
        handle_cancel_request(fd, cid, keep_alive);
      } else if (method == "GET" && (path == "/v1/models" || path == "/models")) {
        handle_models(fd, keep_alive);
      } else if (method == "GET" &&
                 (path.rfind("/v1/models/", 0) == 0 || path.rfind("/models/", 0) == 0)) {
        const size_t prefix = (path.rfind("/v1/models/", 0) == 0) ? 11 : 8;
        handle_model_detail(fd, std::string_view(path).substr(prefix), keep_alive);
      } else if (method == "POST" && (path == "/tokenize" || path == "/v1/tokenize")) {
        handle_tokenize(fd, body, keep_alive);
      } else if (method == "POST" && (path == "/detokenize" || path == "/v1/detokenize")) {
        handle_detokenize(fd, body, keep_alive);
      } else if (method == "POST" &&
                 (path == "/v1/messages/count_tokens" || path == "/messages/count_tokens")) {
        handle_anthropic_count_tokens(fd, body, keep_alive);
      } else if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
        handle_openai_chat(fd, body, keep_alive, did_sse, hdr_req_id);
      } else if (method == "POST" && (path == "/v1/completions" || path == "/completions")) {
        handle_openai_completions(fd, body, keep_alive, did_sse, hdr_req_id);
      } else if (method == "POST" && (path == "/v1/responses" || path == "/responses")) {
        handle_openai_responses(fd, body, keep_alive, did_sse, hdr_req_id);
      } else if (method == "POST" && (path == "/v1/messages" || path == "/messages")) {
        handle_anthropic_messages(fd, body, keep_alive, did_sse, hdr_req_id);
      } else {
        send_json_error(fd, 404, "Not Found", "unknown endpoint: " + path,
                        "not_found_error", anthropic_path, nullptr, keep_alive);
      }
    } catch (const std::exception& e) {
      std::fprintf(stderr, "[dsv41-http] unhandled exception on %s %s: %s\n",
                   method.c_str(), path.c_str(), e.what());
      if (!did_sse) {
        send_json_error(fd, 500, "Internal Server Error", e.what(),
                        "internal_server_error", anthropic_path);
      }
      return;
    } catch (...) {
      std::fprintf(stderr, "[dsv41-http] unhandled unknown exception on %s %s\n",
                   method.c_str(), path.c_str());
      if (!did_sse) {
        send_json_error(fd, 500, "Internal Server Error", "internal server error",
                        "internal_server_error", anthropic_path);
      }
      return;
    }
    if (!keep_alive || did_sse) return;
  }
}

void Dsv41HttpServer::handle_models(int fd, bool keep_alive) {
  Json model = Json::make_object();
  model.set("id", Json::make_string(model_id_));
  model.set("object", Json::make_string("model"));
  model.set("created", Json::make_int(now_unix_sec()));
  model.set("owned_by", Json::make_string("dsv41-loom-serve"));
  if (context_limit_ > 0) model.set("max_model_len", Json::make_int(context_limit_));
  Json data = Json::make_array();
  data.push(std::move(model));
  Json root = Json::make_object();
  root.set("object", Json::make_string("list"));
  root.set("data", std::move(data));
  send_http_response(fd, 200, "OK", "application/json", json_dump(root), keep_alive);
}

void Dsv41HttpServer::handle_model_detail(int fd, std::string_view req_id, bool keep_alive) {
  if (req_id != model_id_) {
    send_json_error(fd, 404, "Not Found", "model not found: " + std::string(req_id),
                    "not_found_error", false, "model_not_found", keep_alive);
    return;
  }
  Json model = Json::make_object();
  model.set("id", Json::make_string(model_id_));
  model.set("object", Json::make_string("model"));
  model.set("created", Json::make_int(now_unix_sec()));
  model.set("owned_by", Json::make_string("dsv41-loom-serve"));
  if (context_limit_ > 0) model.set("max_model_len", Json::make_int(context_limit_));
  send_http_response(fd, 200, "OK", "application/json", json_dump(model), keep_alive);
}

void Dsv41HttpServer::handle_health(int fd, bool head_only, bool keep_alive) {
  Json root = Json::make_object();
  root.set("status", Json::make_string("ok"));
  root.set("model", Json::make_string(model_id_));
  if (health_fn_) {
    HealthSnapshot h = health_fn_();
    root.set("active", Json::make_int(h.active));
    root.set("queued", Json::make_int(h.queued));
    root.set("max_seqs", Json::make_int(h.max_seqs));
    root.set("max_seq_len", Json::make_int(h.max_seq_len));
    root.set("dspark_k", Json::make_int(h.dspark_k));
    root.set("dspark_ready", Json::make_bool(h.dspark_ready));
    root.set("graph_enabled", Json::make_bool(h.graph_enabled));
    root.set("engram_ready", Json::make_bool(h.engram_ready));
    root.set("engram_lru_hits", Json::make_int(static_cast<int64_t>(h.engram_lru_hits)));
    root.set("engram_lru_misses", Json::make_int(static_cast<int64_t>(h.engram_lru_misses)));
    root.set("engram_draft_prefetches", Json::make_int(static_cast<int64_t>(h.engram_draft_prefetches)));
    if (h.moe_streaming) {
      root.set("expert_cache_hits", Json::make_int(static_cast<int64_t>(h.expert_cache_hits)));
      root.set("expert_cache_misses", Json::make_int(static_cast<int64_t>(h.expert_cache_misses)));
      root.set("expert_cache_blocked_ms", Json::make_double(h.expert_cache_blocked_ms));
    }
    root.set("crystal_draft_ready", Json::make_bool(h.crystal_draft_ready));
    root.set("crystal_draft_calls", Json::make_int(static_cast<int64_t>(h.crystal_draft_calls)));
    root.set("crystal_draft_mean_us", Json::make_int(static_cast<int64_t>(h.crystal_draft_mean_us)));
    root.set("crystal_mode_b1_extensions", Json::make_int(static_cast<int64_t>(h.crystal_mode_b1_extensions)));
    root.set("crystal_mode_b2_grafts", Json::make_int(static_cast<int64_t>(h.crystal_mode_b2_grafts)));
    root.set("crystal_mode_b2_nodes_added", Json::make_int(static_cast<int64_t>(h.crystal_mode_b2_nodes_added)));
    root.set("vision_ready", Json::make_bool(h.vision_ready));
    root.set("vision_resident", Json::make_bool(h.vision_resident));
    root.set("prefix_cache_mib", Json::make_int(static_cast<int64_t>(h.prefix_cache_mib)));
    root.set("prefix_cache_used_bytes", Json::make_int(static_cast<int64_t>(h.prefix_cache_used_bytes)));
    root.set("prefix_cache_pages", Json::make_int(static_cast<int64_t>(h.prefix_cache_pages)));
    if (!h.kv_cache_dir.empty() && h.kv_cache_max_bytes > 0) {
      root.set("kv_cache_dir", Json::make_string(h.kv_cache_dir));
      root.set("kv_cache_max_bytes", Json::make_int(static_cast<int64_t>(h.kv_cache_max_bytes)));
      root.set("kv_cache_used_bytes", Json::make_int(static_cast<int64_t>(h.kv_cache_used_bytes)));
      root.set("kv_cache_entries", Json::make_int(static_cast<int64_t>(h.kv_cache_entries)));
      root.set("kv_cache_disk_hits", Json::make_int(static_cast<int64_t>(h.kv_cache_disk_hits)));
      root.set("kv_cache_disk_saves", Json::make_int(static_cast<int64_t>(h.kv_cache_disk_saves)));
    }
  }
  send_http_response(fd, 200, "OK", "application/json", json_dump(root), keep_alive, head_only);
}

void Dsv41HttpServer::handle_ready(int fd, bool head_only, bool keep_alive) {
  const bool ready = running_.load(std::memory_order_acquire);
  Json root = Json::make_object();
  root.set("status", Json::make_string(ready ? "ready" : "not_ready"));
  root.set("model", Json::make_string(model_id_));
  send_http_response(fd, ready ? 200 : 503, ready ? "OK" : "Service Unavailable",
                     "application/json", json_dump(root), keep_alive, head_only);
}

void Dsv41HttpServer::handle_metrics(int fd, bool keep_alive) {
  send_http_response(fd, 200, "OK", "text/plain; version=0.0.4; charset=utf-8",
                     htr::ServeMetrics::get().render(model_id_), keep_alive);
}

void Dsv41HttpServer::handle_tokenize(int fd, const std::string& body, bool keep_alive) {
  Json root;
  std::string err;
  if (!json_parse(body, root, &err) || !root.is_object()) {
    send_json_error(fd, 400, "Bad Request", err.empty() ? "invalid JSON object" : err,
                    "invalid_request_error", false, nullptr, keep_alive);
    return;
  }
  const Json* text = root.find("content");
  if (!text) text = root.find("prompt");
  if (!text || !text->is_string()) {
    send_json_error(fd, 400, "Bad Request", "missing string 'content' or 'prompt'",
                    "invalid_request_error", false, nullptr, keep_alive);
    return;
  }
  bool add_bos = false;
  if (const Json* ab = root.find("add_special_tokens"); ab && ab->is_bool()) add_bos = ab->b;
  if (const Json* ab2 = root.find("add_bos"); ab2 && ab2->is_bool()) add_bos = ab2->b;
  auto ids = tok_.encode(text->s, add_bos);
  Json arr = Json::make_array();
  for (int32_t id : ids) arr.push(Json::make_int(id));
  Json resp = Json::make_object();
  resp.set("tokens", std::move(arr));
  resp.set("count", Json::make_int(static_cast<int64_t>(ids.size())));
  send_http_response(fd, 200, "OK", "application/json", json_dump(resp), keep_alive);
}

void Dsv41HttpServer::handle_detokenize(int fd, const std::string& body, bool keep_alive) {
  Json root;
  std::string err;
  if (!json_parse(body, root, &err) || !root.is_object()) {
    send_json_error(fd, 400, "Bad Request", err.empty() ? "invalid JSON object" : err,
                    "invalid_request_error", false, nullptr, keep_alive);
    return;
  }
  const Json* arr = root.find("tokens");
  if (!arr || !arr->is_array()) {
    send_json_error(fd, 400, "Bad Request", "missing 'tokens' array",
                    "invalid_request_error", false, nullptr, keep_alive);
    return;
  }
  std::vector<int32_t> ids;
  ids.reserve(arr->arr.size());
  for (const Json& v : arr->arr) {
    if (!v.is_int()) {
      send_json_error(fd, 400, "Bad Request", "'tokens' must contain integers",
                      "invalid_request_error", false, nullptr, keep_alive);
      return;
    }
    ids.push_back(static_cast<int32_t>(v.i));
  }
  bool skip_special = false;
  if (const Json* ss = root.find("skip_special_tokens"); ss && ss->is_bool()) skip_special = ss->b;
  Json resp = Json::make_object();
  resp.set("content", Json::make_string(tok_.decode(ids, skip_special)));
  send_http_response(fd, 200, "OK", "application/json", json_dump(resp), keep_alive);
}

// Fetches and decodes a request's images here, on the connection's own thread, so a slow link or a
// bad file never blocks generation for other requests. Returns false with a message for a 400.
bool Dsv41HttpServer::prepare_images(GenerationRequest& gen, std::string& err) const {
  if (gen.image_sources.empty()) return true;
  if (!health_fn_ || !health_fn_().vision_ready) {
    err = "this server was started without image support (unquantized/vision.safetensors or dsv41_vision.hsaco is missing)";
    return false;
  }
  const auto placeholders = std::count(gen.prompt_ids.begin(), gen.prompt_ids.end(), Config::IMAGE_TOKEN_ID);
  if (placeholders != static_cast<std::ptrdiff_t>(gen.image_sources.size())) {
    err = "could not match " + std::to_string(gen.image_sources.size()) + " images to " +
          std::to_string(placeholders) + " places in the prompt";
    return false;
  }
  try {
    gen.image_patches.reserve(gen.image_sources.size());
    for (const auto& src : gen.image_sources) gen.image_patches.push_back(Dsv41Vision::preprocess_source(src));
  } catch (const std::exception& e) {
    err = "image " + std::to_string(gen.image_patches.size() + 1) + ": " + e.what();
    return false;
  }
  gen.image_sources.clear();
  return true;
}

void Dsv41HttpServer::handle_anthropic_count_tokens(int fd, const std::string& body, bool keep_alive) {
  AnthropicMessagesRequest req;
  std::string err;
  if (!parse_anthropic_messages_request(tok_, body, model_id_, default_think_budget_, context_limit_, req, &err)) {
    send_json_error(fd, 400, "Bad Request", err, "invalid_request_error",
                    /*anthropic_style=*/true, nullptr, keep_alive);
    return;
  }
  if (!prepare_images(req.gen, err)) {
    send_json_error(fd, 400, "Bad Request", err, "invalid_request_error",
                    /*anthropic_style=*/true, nullptr, keep_alive);
    return;
  }
  size_t n_tokens = req.gen.prompt_ids.size();
  for (const auto& p : req.gen.image_patches) n_tokens += p.token_types.size() - 1;  // placeholder -> image span
  Json resp = Json::make_object();
  resp.set("input_tokens", Json::make_int(static_cast<int64_t>(n_tokens)));
  send_http_response(fd, 200, "OK", "application/json", json_dump(resp), keep_alive);
}

void Dsv41HttpServer::handle_openai_chat(int fd, const std::string& body, bool keep_alive, bool& sse_started, const std::string& hdr_req_id) {
  OpenAiChatRequest req;
  std::string err;
  if (!parse_openai_chat_request(tok_, body, model_id_, default_think_budget_, context_limit_, req, &err)) {
    send_json_error(fd, 400, "Bad Request", err, "invalid_request_error",
                    /*anthropic_style=*/false,
                    req.context_overflow ? "context_length_exceeded" : nullptr,
                    keep_alive);
    return;
  }
  if (!prepare_images(req.gen, err)) {
    send_json_error(fd, 400, "Bad Request", err, "invalid_request_error",
                    /*anthropic_style=*/false, nullptr, keep_alive);
    return;
  }
  const std::string id = !hdr_req_id.empty() ? hdr_req_id : ("chatcmpl-" + std::to_string(req_seq_.fetch_add(1, std::memory_order_relaxed)));
  const int64_t created = now_unix_sec();
  std::atomic<bool> cancelled{false};
  std::atomic<int> cancel_reason{0};
  attach_cancel_flag(req.gen, &cancelled);
  req.gen.request_id = id;
  req.gen.cancel_reason = &cancel_reason;


  if (!req.gen.stream) {
    ClientLink link(*this, fd, cancelled, ClientLink::Kind::Json, &cancel_reason);
    std::string raw_out;
    size_t last_tok_len = 0;
    GenerationStats stats;
    try {
      stats = gen_fn_(req.gen, [&](int32_t tok_id) {
        std::string piece = tok_.decode_token_bytes(tok_id, false);
        last_tok_len = piece.size();
        raw_out += piece;
        return !cancelled.load(std::memory_order_relaxed);
      });
    } catch (const std::exception& e) {
      std::fprintf(stderr, "[dsv41-http] gen_fn exception on chat: %s\n", e.what());
      link.respond(500, "Internal Server Error", json_error_body(e.what(), "internal_server_error"), false, sse_started);
      return;
    } catch (...) {
      std::fprintf(stderr, "[dsv41-http] unknown gen_fn exception on chat\n");
      link.respond(500, "Internal Server Error", json_error_body("generation failed", "internal_server_error"), false, sse_started);
      return;
    }
    if (cancelled.load(std::memory_order_relaxed)) return;
    if (!req.gen.stop_strings.empty() && stats.finish_reason == "stop") {
      (void)strip_matched_stop_string(raw_out, req.gen.stop_strings, last_tok_len);
    }
    link.respond(200, "OK",
                 format_openai_chat_response(id, created, req.model,
                                                   parse_assistant_output(raw_out, req.started_in_think), stats),
                       keep_alive, sse_started);
    return;
  }
  std::string sse_prefix;
  sse_prefix.reserve(128 + id.size() + req.model.size());
  append_openai_sse_prefix(sse_prefix, id, created, req.model);
  ClientLink link(*this, fd, cancelled, ClientLink::Kind::OpenAiSse, &cancel_reason);
  std::string sse_buf;
  sse_buf.reserve(kSseHeaders.size() + sse_prefix.size() + 256);
  auto append_delta_kv = [&](const char* key_json, size_t key_len, std::string_view val) {
    sse_buf.append(sse_prefix);
    sse_buf.append(key_json, key_len);
    append_json_escaped_into(sse_buf, val);
    append_lit(sse_buf, "\"},\"finish_reason\":null}]}\n\n");
  };

  // Coalesce HTTP SSE headers and initial role chunk into a single syscall.
  sse_started = true;
  sse_buf.append(kSseHeaders);
  sse_buf.append(sse_prefix);
  append_lit(sse_buf, "{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");
  if (!link.send(sse_buf)) return;

  Utf8StreamDecoder utf8;
  StopStringHoldback stop_hb(req.gen.stop_strings);
  StreamingOutputParser parser(req.started_in_think);
  auto emit_chunk = [&](StreamingOutputParser::Chunk ch) -> bool {
    trim_trailing_newlines_before_tool_calls(ch);
    if (ch.empty()) {
      return true;
    }
    sse_buf.clear();
    if (!ch.reasoning_delta.empty()) {
      static constexpr char kKey[] = "{\"reasoning_content\":\"";
      append_delta_kv(kKey, sizeof(kKey) - 1, ch.reasoning_delta);
    }
    if (!ch.content_delta.empty()) {
      static constexpr char kKey[] = "{\"content\":\"";
      append_delta_kv(kKey, sizeof(kKey) - 1, ch.content_delta);
    }
    for (const auto& tc : ch.tool_calls) {
      if (!tc.begin && tc.args.empty()) continue;
      sse_buf.append(sse_prefix);
      append_lit(sse_buf, "{\"tool_calls\":[{\"index\":");
      append_i64_into(sse_buf, tc.index);
      if (tc.begin) {
        append_lit(sse_buf, ",\"id\":");
        append_json_quoted_into(sse_buf, tc.id);
        append_lit(sse_buf, ",\"type\":\"function\",\"function\":{\"name\":");
        append_json_quoted_into(sse_buf, tc.name);
        append_lit(sse_buf, ",\"arguments\":");
      } else {
        append_lit(sse_buf, ",\"function\":{\"arguments\":");
      }
      append_json_quoted_into(sse_buf, tc.args);
      append_lit(sse_buf, "}}]},\"finish_reason\":null}]}\n\n");
    }
    return link.send(sse_buf);
  };
  std::string emit_text;
  GenerationStats stats;
  try {
    stats = gen_fn_(req.gen, [&](int32_t tok_id) {
      return push_token_to_parser(parser, utf8, stop_hb, emit_text, tok_, tok_id, emit_chunk);
    });
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[dsv41-http] gen_fn exception on chat SSE: %s\n", e.what());
    return;
  } catch (...) {
    std::fprintf(stderr, "[dsv41-http] unknown gen_fn exception on chat SSE\n");
    return;
  }
  if (cancelled.load(std::memory_order_relaxed)) return;
  if (!stop_hb.hit()) {
    if (std::string tail = utf8.flush(); !tail.empty()) {
      (void)stop_hb.push(tail, emit_text);
      if (!emit_text.empty()) (void)emit_chunk(parser.push(emit_text));
    }
    if (!stop_hb.hit()) {
      if (std::string rem = stop_hb.flush(); !rem.empty()) {
        (void)emit_chunk(parser.push(rem));
      }
    }
  }
  (void)emit_chunk(parser.finish());
  const bool is_len = !stop_hb.hit() && (stats.finish_reason == "length");
  const char* fin = parser.finished_tool_calls() ? "tool_calls" : (is_len ? "length" : "stop");
  sse_buf.clear();
  sse_buf.append(sse_prefix);
  append_lit(sse_buf, "{},\"finish_reason\":");
  append_json_quoted_into(sse_buf, fin);
  append_lit(sse_buf, "}]}\n\n");
  if (req.include_usage) {
    // OpenAI spec: trailing choices: [] chunk carrying usage stats.
    append_lit(sse_buf, "data: {\"id\":");
    append_json_quoted_into(sse_buf, id);
    append_lit(sse_buf, ",\"object\":\"chat.completion.chunk\",\"created\":");
    append_i64_into(sse_buf, created);
    append_lit(sse_buf, ",\"model\":");
    append_json_quoted_into(sse_buf, req.model);
    append_lit(sse_buf, ",\"choices\":[]");
    append_openai_sse_usage(sse_buf, stats);
    append_lit(sse_buf, "}\n\n");
  }
  append_lit(sse_buf, "data: [DONE]\n\n");
  (void)link.send(sse_buf);
}

void Dsv41HttpServer::handle_openai_completions(int fd, const std::string& body, bool keep_alive, bool& sse_started, const std::string& hdr_req_id) {
  OpenAiCompletionRequest req;
  std::string err;
  if (!parse_openai_completion_request(tok_, body, model_id_, context_limit_, req, &err)) {
    send_json_error(fd, 400, "Bad Request", err, "invalid_request_error",
                    false, req.context_overflow ? "context_length_exceeded" : nullptr, keep_alive);
    return;
  }
  const std::string id = !hdr_req_id.empty() ? hdr_req_id : ("cmpl-" + std::to_string(req_seq_.fetch_add(1, std::memory_order_relaxed)));
  const int64_t created = now_unix_sec();
  std::atomic<bool> cancelled{false};
  std::atomic<int> cancel_reason{0};
  attach_cancel_flag(req.gen, &cancelled);
  req.gen.request_id = id;
  req.gen.cancel_reason = &cancel_reason;


  if (!req.gen.stream) {
    ClientLink link(*this, fd, cancelled, ClientLink::Kind::Json, &cancel_reason);
    std::string raw_out = req.echo ? req.prompt_text : std::string{};
    size_t last_tok_len = 0;
    GenerationStats stats;
    try {
      stats = gen_fn_(req.gen, [&](int32_t tok_id) {
        std::string piece = tok_.decode_token_bytes(tok_id, false);
        last_tok_len = piece.size();
        raw_out += piece;
        return !cancelled.load(std::memory_order_relaxed);
      });
    } catch (const std::exception& e) {
      std::fprintf(stderr, "[dsv41-http] gen_fn exception on completions: %s\n", e.what());
      link.respond(500, "Internal Server Error", json_error_body(e.what(), "internal_server_error"), false, sse_started);
      return;
    } catch (...) {
      std::fprintf(stderr, "[dsv41-http] unknown gen_fn exception on completions\n");
      link.respond(500, "Internal Server Error", json_error_body("generation failed", "internal_server_error"), false, sse_started);
      return;
    }
    if (cancelled.load(std::memory_order_relaxed)) return;
    if (!req.gen.stop_strings.empty() && stats.finish_reason == "stop") {
      (void)strip_matched_stop_string(raw_out, req.gen.stop_strings, last_tok_len);
    }
    link.respond(200, "OK",
                 format_openai_completion_response(id, created, req.model, raw_out, stats),
                       keep_alive, sse_started);
    return;
  }

  ClientLink link(*this, fd, cancelled, ClientLink::Kind::OpenAiSse, &cancel_reason);
  std::string sse_buf;
  sse_buf.reserve(kSseHeaders.size() + 256);
  sse_started = true;
  sse_buf.append(kSseHeaders);
  if (!link.send(sse_buf)) return;

  auto emit_text_chunk = [&](std::string_view text, const char* fin) -> bool {
    sse_buf.clear();
    append_lit(sse_buf, "data: {\"id\":");
    append_json_quoted_into(sse_buf, id);
    append_lit(sse_buf, ",\"object\":\"text_completion\",\"created\":");
    append_i64_into(sse_buf, created);
    append_lit(sse_buf, ",\"model\":");
    append_json_quoted_into(sse_buf, req.model);
    append_lit(sse_buf, ",\"choices\":[{\"index\":0,\"text\":");
    append_json_quoted_into(sse_buf, text);
    append_lit(sse_buf, ",\"logprobs\":null,\"finish_reason\":");
    if (fin) append_json_quoted_into(sse_buf, fin);
    else append_lit(sse_buf, "null");
    append_lit(sse_buf, "}]}\n\n");
    return link.send(sse_buf);
  };
  if (req.echo && !req.prompt_text.empty()) {
    if (!emit_text_chunk(req.prompt_text, nullptr)) return;
  }

  Utf8StreamDecoder utf8;
  StopStringHoldback stop_hb(req.gen.stop_strings);
  std::string emit_text;
  GenerationStats stats;
  try {
    stats = gen_fn_(req.gen, [&](int32_t tok_id) {
      std::string valid = utf8.push(tok_.decode_token_bytes(tok_id, false));
      if (valid.empty()) return true;
      bool keep_going = stop_hb.push(valid, emit_text);
      if (!emit_text.empty() && !emit_text_chunk(emit_text, nullptr)) return false;
      return keep_going;
    });
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[dsv41-http] gen_fn exception on completions SSE: %s\n", e.what());
    return;
  } catch (...) {
    std::fprintf(stderr, "[dsv41-http] unknown gen_fn exception on completions SSE\n");
    return;
  }
  if (cancelled.load(std::memory_order_relaxed)) return;
  if (!stop_hb.hit()) {
    if (std::string tail = utf8.flush(); !tail.empty()) {
      (void)stop_hb.push(tail, emit_text);
      if (!emit_text.empty()) (void)emit_text_chunk(emit_text, nullptr);
    }
    if (!stop_hb.hit()) {
      if (std::string rem = stop_hb.flush(); !rem.empty()) {
        (void)emit_text_chunk(rem, nullptr);
      }
    }
  }
  const bool is_len = !stop_hb.hit() && (stats.finish_reason == "length");
  (void)emit_text_chunk("", is_len ? "length" : "stop");
  sse_buf.clear();
  if (req.include_usage) {
    append_lit(sse_buf, "data: {\"id\":");
    append_json_quoted_into(sse_buf, id);
    append_lit(sse_buf, ",\"object\":\"text_completion\",\"created\":");
    append_i64_into(sse_buf, created);
    append_lit(sse_buf, ",\"model\":");
    append_json_quoted_into(sse_buf, req.model);
    append_lit(sse_buf, ",\"choices\":[]");
    append_openai_sse_usage(sse_buf, stats);
    append_lit(sse_buf, "}\n\n");
  }
  append_lit(sse_buf, "data: [DONE]\n\n");
  (void)link.send(sse_buf);
}

void Dsv41HttpServer::handle_openai_responses(int fd, const std::string& body, bool keep_alive, bool& sse_started, const std::string& hdr_req_id) {
  Json root;
  std::string err;
  if (!json_parse(body, root, &err) || !root.is_object()) {
    send_json_error(fd, 400, "Bad Request", err.empty() ? "invalid JSON object" : err,
                    "invalid_request_error", false, nullptr, keep_alive);
    return;
  }
  // Translate Responses API payload into OpenAI Chat Completions payload.
  Json chat = Json::make_object();
  if (const Json* m = root.find("model")) chat.set("model", *m);
  if (const Json* t = root.find("temperature")) chat.set("temperature", *t);
  if (const Json* tp = root.find("top_p")) chat.set("top_p", *tp);
  if (const Json* sd = root.find("seed")) chat.set("seed", *sd);
  if (const Json* mot = root.find("max_output_tokens")) chat.set("max_completion_tokens", *mot);
  if (const Json* tools = root.find("tools")) chat.set("tools", *tools);
  if (const Json* tc = root.find("tool_choice")) chat.set("tool_choice", *tc);
  if (const Json* ptc = root.find("parallel_tool_calls")) chat.set("parallel_tool_calls", *ptc);
  if (const Json* re = root.find("reasoning"); re && re->is_object()) {
    if (const Json* ef = re->find("effort")) chat.set("reasoning_effort", *ef);
  }
  if (const Json* tx = root.find("text"); tx && tx->is_object()) {
    if (const Json* fmt = tx->find("format"); fmt && fmt->is_object()) {
      chat.set("response_format", *fmt);
    }
  }
  Json msgs = Json::make_array();
  if (const Json* ins = root.find("instructions"); ins && ins->is_string() && !ins->s.empty()) {
    Json sys = Json::make_object();
    sys.set("role", Json::make_string("system"));
    sys.set("content", Json::make_string(ins->s));
    msgs.push(std::move(sys));
  }
  const Json* inp = root.find("input");
  if (!inp) {
    send_json_error(fd, 400, "Bad Request", "missing 'input' field",
                    "invalid_request_error", false, nullptr, keep_alive);
    return;
  }
  if (inp->is_string()) {
    Json u = Json::make_object();
    u.set("role", Json::make_string("user"));
    u.set("content", Json::make_string(inp->s));
    msgs.push(std::move(u));
  } else if (inp->is_array()) {
    for (const Json& item : inp->arr) {
      if (!item.is_object()) continue;
      if (item.find("role")) {
        // Responses content parts -> chat content parts.
        Json m = item;
        if (Json* c = m.find_mut("content"); c && c->is_array()) {
          for (Json& part : c->arr) {
            const Json* ty = part.is_object() ? part.find("type") : nullptr;
            if (!ty || !ty->is_string()) continue;
            if (ty->s == "input_text" || ty->s == "output_text") part.set("type", Json::make_string("text"));
            else if (ty->s == "input_image") part.set("type", Json::make_string("image_url"));
          }
        }
        msgs.push(std::move(m));
      } else if (const Json* tx = item.find("text"); tx && tx->is_string()) {
        Json u = Json::make_object();
        u.set("role", Json::make_string("user"));
        u.set("content", Json::make_string(tx->s));
        msgs.push(std::move(u));
      }
    }
  } else {
    send_json_error(fd, 400, "Bad Request", "'input' must be string or array",
                    "invalid_request_error", false, nullptr, keep_alive);
    return;
  }
  chat.set("messages", std::move(msgs));
  const bool want_stream = (root.find("stream") && root.find("stream")->is_bool() && root.find("stream")->b);
  chat.set("stream", Json::make_bool(false));

  OpenAiChatRequest req;
  if (!parse_openai_chat_request(tok_, json_dump(chat), model_id_, default_think_budget_, context_limit_, req, &err)) {
    send_json_error(fd, 400, "Bad Request", err, "invalid_request_error",
                    false, req.context_overflow ? "context_length_exceeded" : nullptr, keep_alive);
    return;
  }
  req.gen.stream = want_stream;
  if (!prepare_images(req.gen, err)) {
    send_json_error(fd, 400, "Bad Request", err, "invalid_request_error",
                    /*anthropic_style=*/false, nullptr, keep_alive);
    return;
  }
  const std::string id = !hdr_req_id.empty() ? hdr_req_id : ("resp_" + std::to_string(req_seq_.fetch_add(1, std::memory_order_relaxed)));
  const int64_t created = now_unix_sec();
  std::atomic<bool> cancelled{false};
  std::atomic<int> cancel_reason{0};
  attach_cancel_flag(req.gen, &cancelled);
  req.gen.request_id = id;
  req.gen.cancel_reason = &cancel_reason;


  auto build_usage = [](const GenerationStats& st) {
    Json usage = Json::make_object();
    usage.set("input_tokens", Json::make_int(st.prompt_tokens));
    usage.set("output_tokens", Json::make_int(st.completion_tokens));
    usage.set("total_tokens", Json::make_int(st.prompt_tokens + st.completion_tokens));
    Json itd = Json::make_object();
    itd.set("cached_tokens", Json::make_int(get_cached_tokens(st)));
    usage.set("input_tokens_details", std::move(itd));
    Json otd = Json::make_object();
    otd.set("reasoning_tokens", Json::make_int(get_reasoning_tokens(st)));
    usage.set("output_tokens_details", std::move(otd));
    return usage;
  };

  if (!want_stream) {
    ClientLink link(*this, fd, cancelled, ClientLink::Kind::Json, &cancel_reason);
    std::string raw_out;
    size_t last_tok_len = 0;
    GenerationStats stats;
    try {
      stats = gen_fn_(req.gen, [&](int32_t tok_id) {
        std::string piece = tok_.decode_token_bytes(tok_id, false);
        last_tok_len = piece.size();
        raw_out += piece;
        return !cancelled.load(std::memory_order_relaxed);
      });
    } catch (const std::exception& e) {
      link.respond(500, "Internal Server Error", json_error_body(e.what(), "internal_server_error"), false, sse_started);
      return;
    } catch (...) {
      link.respond(500, "Internal Server Error", json_error_body("generation failed", "internal_server_error"), false, sse_started);
      return;
    }
    if (cancelled.load(std::memory_order_relaxed)) return;
    if (!req.gen.stop_strings.empty() && stats.finish_reason == "stop") {
      (void)strip_matched_stop_string(raw_out, req.gen.stop_strings, last_tok_len);
    }
    ParsedAssistantOutput parsed = parse_assistant_output(raw_out, req.started_in_think);
    Json output = Json::make_array();
    if (!parsed.content.empty() || parsed.tool_calls.empty()) {
      Json part = Json::make_object();
      part.set("type", Json::make_string("output_text"));
      part.set("text", Json::make_string(parsed.content));
      Json parts = Json::make_array();
      parts.push(std::move(part));
      Json msg = Json::make_object();
      msg.set("type", Json::make_string("message"));
      msg.set("role", Json::make_string("assistant"));
      msg.set("status", Json::make_string("completed"));
      msg.set("content", std::move(parts));
      output.push(std::move(msg));
    }
    for (const auto& tc : parsed.tool_calls) {
      Json fc = Json::make_object();
      fc.set("type", Json::make_string("function_call"));
      fc.set("call_id", Json::make_string(tc.id));
      fc.set("name", Json::make_string(tc.name));
      fc.set("arguments", Json::make_string(tc.arguments_json));
      output.push(std::move(fc));
    }
    Json resp = Json::make_object();
    resp.set("id", Json::make_string(id));
    resp.set("object", Json::make_string("response"));
    resp.set("created_at", Json::make_int(created));
    resp.set("status", Json::make_string(parsed.cut_off ? "incomplete" : "completed"));
    if (parsed.cut_off && stats.finish_reason == "length") {
      Json why = Json::make_object();
      why.set("reason", Json::make_string("max_output_tokens"));
      resp.set("incomplete_details", std::move(why));
    }
    resp.set("model", Json::make_string(req.model));
    resp.set("output", std::move(output));
    resp.set("usage", build_usage(stats));
    link.respond(200, "OK", json_dump(resp), keep_alive, sse_started);
    return;
  }

  ClientLink link(*this, fd, cancelled, ClientLink::Kind::OpenAiSse, &cancel_reason);
  std::string sse_buf;
  sse_buf.reserve(kSseHeaders.size() + 256);
  sse_started = true;
  sse_buf.append(kSseHeaders);
  append_lit(sse_buf, "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":");
  append_json_quoted_into(sse_buf, id);
  append_lit(sse_buf, ",\"object\":\"response\",\"created_at\":");
  append_i64_into(sse_buf, created);
  append_lit(sse_buf, ",\"status\":\"in_progress\",\"model\":");
  append_json_quoted_into(sse_buf, req.model);
  append_lit(sse_buf, "}}\n\n");
  if (!link.send(sse_buf)) return;

  Utf8StreamDecoder utf8;
  StopStringHoldback stop_hb(req.gen.stop_strings);
  StreamingOutputParser parser(req.started_in_think);
  std::string emit_text;
  // Items finished so far, in the order they were streamed. response.completed repeats them.
  Json output = Json::make_array();
  bool msg_open = false;
  std::string msg_text;
  ParsedToolCall call;
  auto str = [](std::string_view v) { return Json::make_string(std::string(v)); };
  auto item_id = [&](const char* kind) { return kind + id + "_" + std::to_string(output.arr.size()); };
  auto event = [&](const char* type, std::initializer_list<std::pair<const char*, Json>> fields) {
    Json e = Json::make_object();
    e.set("type", Json::make_string(type));
    e.set("output_index", Json::make_int(static_cast<int64_t>(output.arr.size())));
    for (const auto& f : fields) e.set(f.first, f.second);
    sse_buf += format_anthropic_sse_event(type, e);
  };
  auto text_part = [&](const std::string& text) {
    Json part = Json::make_object();
    part.set("type", str("output_text"));
    part.set("text", str(text));
    part.set("annotations", Json::make_array());
    return part;
  };
  auto message_item = [&](const char* status) {
    Json m = Json::make_object();
    m.set("type", str("message"));
    m.set("id", str(item_id("msg_")));
    m.set("role", str("assistant"));
    m.set("status", str(status));
    Json parts = Json::make_array();
    if (!msg_text.empty()) parts.push(text_part(msg_text));
    m.set("content", std::move(parts));
    return m;
  };
  auto call_item = [&](const char* status) {
    Json c = Json::make_object();
    c.set("type", str("function_call"));
    c.set("id", str(item_id("fc_")));
    c.set("call_id", str(call.id));
    c.set("name", str(call.name));
    c.set("arguments", str(call.arguments_json));
    c.set("status", str(status));
    return c;
  };
  auto close_message = [&]() {
    if (!msg_open) return;
    const Json mid = str(item_id("msg_"));
    event("response.output_text.done", {{"item_id", mid}, {"content_index", Json::make_int(0)}, {"text", str(msg_text)}});
    event("response.content_part.done", {{"item_id", mid}, {"content_index", Json::make_int(0)}, {"part", text_part(msg_text)}});
    Json item = message_item("completed");
    event("response.output_item.done", {{"item", item}});
    output.push(std::move(item));
    msg_text.clear();
    msg_open = false;
  };
  auto emit_chunk = [&](StreamingOutputParser::Chunk ch) -> bool {
    trim_trailing_newlines_before_tool_calls(ch);
    if (ch.empty()) return true;
    sse_buf.clear();
    if (!ch.reasoning_delta.empty()) {
      append_lit(sse_buf, "event: response.reasoning_summary_text.delta\ndata: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":");
      append_json_quoted_into(sse_buf, ch.reasoning_delta);
      append_lit(sse_buf, "}\n\n");
    }
    if (!ch.content_delta.empty()) {
      const Json mid = str(item_id("msg_"));
      if (!msg_open) {
        event("response.output_item.added", {{"item", message_item("in_progress")}});
        event("response.content_part.added", {{"item_id", mid}, {"content_index", Json::make_int(0)}, {"part", text_part("")}});
        msg_open = true;
      }
      msg_text += ch.content_delta;
      event("response.output_text.delta", {{"item_id", mid}, {"content_index", Json::make_int(0)}, {"delta", str(ch.content_delta)}});
    }
    for (auto& tc : ch.tool_calls) {
      if (tc.begin) {
        close_message();
        call = {std::move(tc.id), std::move(tc.name), ""};
        event("response.output_item.added", {{"item", call_item("in_progress")}});
      }
      const Json cid = str(item_id("fc_"));
      if (!tc.args.empty()) {
        call.arguments_json += tc.args;
        event("response.function_call_arguments.delta", {{"item_id", cid}, {"delta", str(tc.args)}});
      }
      if (tc.end) {
        event("response.function_call_arguments.done", {{"item_id", cid}, {"arguments", str(call.arguments_json)}});
        Json item = call_item(parser.cut_off() ? "incomplete" : "completed");
        event("response.output_item.done", {{"item", item}});
        output.push(std::move(item));
      }
    }
    return sse_buf.empty() ? true : link.send(sse_buf);
  };
  GenerationStats stats;
  try {
    stats = gen_fn_(req.gen, [&](int32_t tok_id) {
      return push_token_to_parser(parser, utf8, stop_hb, emit_text, tok_, tok_id, emit_chunk);
    });
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[dsv41-http] gen_fn exception on responses SSE: %s\n", e.what());
    return;
  } catch (...) {
    return;
  }
  if (cancelled.load(std::memory_order_relaxed)) return;
  if (!stop_hb.hit()) {
    if (std::string tail = utf8.flush(); !tail.empty()) {
      (void)stop_hb.push(tail, emit_text);
      if (!emit_text.empty()) (void)emit_chunk(parser.push(emit_text));
    }
    if (!stop_hb.hit()) {
      if (std::string rem = stop_hb.flush(); !rem.empty()) (void)emit_chunk(parser.push(rem));
    }
  }
  (void)emit_chunk(parser.finish());
  sse_buf.clear();
  close_message();
  Json done = Json::make_object();
  done.set("type", Json::make_string("response.completed"));
  Json r = Json::make_object();
  r.set("id", Json::make_string(id));
  r.set("object", Json::make_string("response"));
  r.set("status", Json::make_string("completed"));
  r.set("model", Json::make_string(req.model));
  r.set("output", std::move(output));
  r.set("usage", build_usage(stats));
  done.set("response", std::move(r));
  append_lit(sse_buf, "event: response.completed\ndata: ");
  append_json_compact_into(sse_buf, done);
  append_lit(sse_buf, "\n\n");
  (void)link.send(sse_buf);
}

void Dsv41HttpServer::handle_anthropic_messages(int fd, const std::string& body, bool keep_alive, bool& sse_started, const std::string& hdr_req_id) {
  AnthropicMessagesRequest req;
  std::string err;
  if (!parse_anthropic_messages_request(tok_, body, model_id_, default_think_budget_, context_limit_, req, &err)) {
    send_json_error(fd, 400, "Bad Request", err, "invalid_request_error",
                    /*anthropic_style=*/true, nullptr, keep_alive);
    return;
  }
  if (!prepare_images(req.gen, err)) {
    send_json_error(fd, 400, "Bad Request", err, "invalid_request_error",
                    /*anthropic_style=*/true, nullptr, keep_alive);
    return;
  }
  const std::string id = !hdr_req_id.empty() ? hdr_req_id : ("msg_" + std::to_string(req_seq_.fetch_add(1, std::memory_order_relaxed)));
  std::atomic<bool> cancelled{false};
  std::atomic<int> cancel_reason{0};
  attach_cancel_flag(req.gen, &cancelled);
  req.gen.request_id = id;
  req.gen.cancel_reason = &cancel_reason;


  if (!req.gen.stream) {
    ClientLink link(*this, fd, cancelled, ClientLink::Kind::Json, &cancel_reason);
    std::string raw_out;
    size_t last_tok_len = 0;
    GenerationStats stats;
    try {
      stats = gen_fn_(req.gen, [&](int32_t tok_id) {
        std::string piece = tok_.decode_token_bytes(tok_id, false);
        last_tok_len = piece.size();
        raw_out += piece;
        return !cancelled.load(std::memory_order_relaxed);
      });
    } catch (const std::exception& e) {
      std::fprintf(stderr, "[dsv41-http] gen_fn exception on anthropic: %s\n", e.what());
      link.respond(500, "Internal Server Error", json_error_body(e.what(), "api_error", true), false, sse_started);
      return;
    } catch (...) {
      std::fprintf(stderr, "[dsv41-http] unknown gen_fn exception on anthropic\n");
      link.respond(500, "Internal Server Error", json_error_body("generation failed", "api_error", true), false, sse_started);
      return;
    }
    if (cancelled.load(std::memory_order_relaxed)) return;
    if (!req.gen.stop_strings.empty() && stats.finish_reason == "stop") {
      (void)strip_matched_stop_string(raw_out, req.gen.stop_strings, last_tok_len);
    }
    link.respond(200, "OK",
                 format_anthropic_messages_response(id, req.model,
                                                          parse_assistant_output(raw_out, req.started_in_think), stats),
                       keep_alive, sse_started);
    return;
  }
  ClientLink link(*this, fd, cancelled, ClientLink::Kind::AnthropicSse, &cancel_reason);
  std::string sse_buf;
  sse_buf.reserve(kSseHeaders.size() + 360 + id.size() + req.model.size());
  {
    // Coalesce HTTP SSE headers and message_start into a single syscall.
    sse_started = true;
    sse_buf.append(kSseHeaders);
    append_lit(sse_buf, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":");
    append_json_quoted_into(sse_buf, id);
    append_lit(sse_buf, ",\"type\":\"message\",\"role\":\"assistant\",\"model\":");
    append_json_quoted_into(sse_buf, req.model);
    append_lit(sse_buf, ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":");
    append_i64_into(sse_buf, static_cast<int64_t>(req.gen.prompt_ids.size()));
    append_lit(sse_buf, ",\"cache_read_input_tokens\":0,\"output_tokens\":0}}}\n\n");
    if (!link.send(sse_buf)) return;
  }
  Utf8StreamDecoder utf8;
  StopStringHoldback stop_hb(req.gen.stop_strings);
  StreamingOutputParser parser(req.started_in_think);
  int block_idx = 0;
  std::string_view open_type;
  auto append_close_block = [&]() {
    if (open_type.empty()) return;
    if (open_type == "thinking") {
      append_lit(sse_buf, "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":");
      append_i64_into(sse_buf, block_idx);
      append_lit(sse_buf, ",\"delta\":{\"type\":\"signature_delta\",\"signature\":\"\"}}\n\n");
    }
    append_lit(sse_buf, "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":");
    append_i64_into(sse_buf, block_idx++);
    append_lit(sse_buf, "}\n\n");
    open_type = {};
  };
  auto append_ensure_block = [&](std::string_view bt) {
    if (open_type == bt) return;
    append_close_block();
    const bool is_think = (bt == "thinking");
    append_lit(sse_buf, "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":");
    append_i64_into(sse_buf, block_idx);
    if (is_think) append_lit(sse_buf, ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n");
    else append_lit(sse_buf, ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n");
    open_type = bt;
  };
  auto append_block_delta = [&](std::string_view delta_hdr, std::string_view val) {
    append_lit(sse_buf, "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":");
    append_i64_into(sse_buf, block_idx);
    sse_buf.append(delta_hdr);
    append_json_escaped_into(sse_buf, val);
    append_lit(sse_buf, "\"}}\n\n");
  };
  auto emit_chunk = [&](StreamingOutputParser::Chunk ch) -> bool {
    trim_trailing_newlines_before_tool_calls(ch);
    if (ch.empty()) {
      return true;
    }
    sse_buf.clear();
    if (!ch.reasoning_delta.empty()) {
      append_ensure_block("thinking");
      append_block_delta(",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"", ch.reasoning_delta);
    }
    if (!ch.content_delta.empty()) {
      append_ensure_block("text");
      append_block_delta(",\"delta\":{\"type\":\"text_delta\",\"text\":\"", ch.content_delta);
    }
    for (const auto& tc : ch.tool_calls) {
      if (tc.begin) {
        append_close_block();
        append_lit(sse_buf, "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":");
        append_i64_into(sse_buf, block_idx);
        append_lit(sse_buf, ",\"content_block\":{\"type\":\"tool_use\",\"id\":");
        append_json_quoted_into(sse_buf, tc.id);
        append_lit(sse_buf, ",\"name\":");
        append_json_quoted_into(sse_buf, tc.name);
        append_lit(sse_buf, ",\"input\":{}}}\n\n");
        open_type = "tool_use";
      }
      if (!tc.args.empty()) {
        append_block_delta(",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"", tc.args);
      }
      if (tc.end) append_close_block();
    }
    return link.send(sse_buf);
  };
  std::string emit_text;
  GenerationStats stats;
  try {
    stats = gen_fn_(req.gen, [&](int32_t tok_id) {
      return push_token_to_parser(parser, utf8, stop_hb, emit_text, tok_, tok_id, emit_chunk);
    });
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[dsv41-http] gen_fn exception on anthropic SSE: %s\n", e.what());
    return;
  } catch (...) {
    std::fprintf(stderr, "[dsv41-http] unknown gen_fn exception on anthropic SSE\n");
    return;
  }
  if (cancelled.load(std::memory_order_relaxed)) return;
  if (!stop_hb.hit()) {
    if (std::string tail = utf8.flush(); !tail.empty()) {
      (void)stop_hb.push(tail, emit_text);
      if (!emit_text.empty()) (void)emit_chunk(parser.push(emit_text));
    }
    if (!stop_hb.hit()) {
      if (std::string rem = stop_hb.flush(); !rem.empty()) {
        (void)emit_chunk(parser.push(rem));
      }
    }
  }
  (void)emit_chunk(parser.finish());

  const bool is_len = !stop_hb.hit() && (stats.finish_reason == "length");
  const char* sr = parser.finished_tool_calls() ? "tool_use" : (is_len ? "max_tokens" : "end_turn");
  sse_buf.clear();
  append_close_block();
  append_lit(sse_buf, "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":");
  append_json_quoted_into(sse_buf, sr);
  append_lit(sse_buf, ",\"stop_sequence\":null},\"usage\":{\"output_tokens\":");
  append_i64_into(sse_buf, stats.completion_tokens);
  append_lit(sse_buf, ",\"cache_read_input_tokens\":");
  append_i64_into(sse_buf, get_cached_tokens(stats));
  append_lit(sse_buf, "}}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
  (void)link.send(sse_buf);
}


void Dsv41HttpServer::handle_list_requests(int fd, bool keep_alive) {
  std::string body = list_requests_fn_ ? list_requests_fn_() : std::string("{\"object\":\"list\",\"data\":[]}");
  send_http_response(fd, 200, "OK", "application/json", body, keep_alive);
}

void Dsv41HttpServer::handle_cancel_request(int fd, const std::string& req_id, bool keep_alive) {
  if (req_id.empty() || !cancel_request_fn_) {
    send_json_error(fd, 404, "Not Found", "request cancellation not available");
    return;
  }
  const bool found = cancel_request_fn_(req_id);
  if (!found) {
    send_json_error(fd, 404, "Not Found", "request not found");
    return;
  }
  std::string body = "{\"id\":"; append_json_quoted_into(body, req_id); body += ",\"status\":\"cancelling\"}";
  send_http_response(fd, 200, "OK", "application/json", body, keep_alive);
}

}  // namespace dsv41
