#include "dsv41_http_server.hpp"
#include "dsv41_scheduler.hpp"
#include "dsv41_tokenizer.hpp"
#include "dual_sam.hpp"
#include "serve_metrics.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <random>
#include <sstream>
#include <thread>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name, const std::string& detail = {}) {
  if (cond) {
    ++g_pass;
    std::printf("  [PASS] %s\n", name);
  } else {
    ++g_fail;
    std::printf("  [FAIL] %s%s%s\n", name, detail.empty() ? "" : ": ", detail.c_str());
  }
}

std::string http_request(int port, const std::string& method, const std::string& path,
                         const std::string& body = {}) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return {};
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return {};
  }
  std::ostringstream req;
  req << method << " " << path << " HTTP/1.1\r\n"
      << "Host: 127.0.0.1:" << port << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << body;
  std::string s = req.str();
  (void)::send(fd, s.data(), s.size(), 0);
  std::string resp;
  char buf[4096];
  ssize_t n;
  while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) resp.append(buf, static_cast<size_t>(n));
  ::close(fd);
  return resp;
}

std::string http_body(const std::string& resp) {
  size_t p = resp.find("\r\n\r\n");
  return (p == std::string::npos) ? std::string{} : resp.substr(p + 4);
}

void test_tokenizer_vs_python(const dsv41::Dsv41Tokenizer& tok, const std::string& ref_json_path) {
  std::ifstream ifs(ref_json_path);
  if (!ifs) {
    check(false, "load python reference json", "missing " + ref_json_path);
    return;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  dsv41::Json ref;
  std::string err;
  check(dsv41::json_parse(oss.str(), ref, &err), "parse python reference json", err);

  const dsv41::Json* encode_cases = ref.find("encode_cases");
  int exact = 0, total = 0;
  if (encode_cases && encode_cases->is_array()) {
    for (const auto& c : encode_cases->arr) {
      ++total;
      const std::string name = c.find("name")->as_string();
      const std::string text = c.find("text")->as_string();
      const dsv41::Json* want_j = c.find("ids");
      std::vector<int32_t> want;
      for (const auto& id : want_j->arr) want.push_back(static_cast<int32_t>(id.as_int()));
      std::vector<int32_t> got = tok.encode(text, false);
      bool ok = (got == want);
      if (!ok) {
        std::ostringstream d;
        d << "got len=" << got.size() << " want len=" << want.size();
        for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
          if (got[i] != want[i]) {
            d << " first diff @" << i << " got=" << got[i] << " (" << tok.id_to_token(got[i])
              << ") want=" << want[i] << " (" << tok.id_to_token(want[i]) << ")";
            break;
          }
        }
        check(false, ("encode:" + name).c_str(), d.str());
      } else {
        ++exact;
        check(true, ("encode:" + name).c_str());
      }
      // Decode round-trip check
      std::string dec = tok.decode(got, false);
      check(dec == text, ("decode_rt:" + name).c_str(),
            dec == text ? "" : ("mismatch decoded len=" + std::to_string(dec.size()) + " vs " + std::to_string(text.size())));
    }
  }
  std::printf("  [INFO] Tokenizer exact match: %d/%d\n", exact, total);

  const dsv41::Json* chat_cases = ref.find("chat_cases");
  int c_exact = 0, c_total = 0;
  if (chat_cases && chat_cases->is_array()) {
    for (const auto& c : chat_cases->arr) {
      ++c_total;
      const std::string name = c.find("name")->as_string();
      const dsv41::Json* msgs = c.find("messages");
      const dsv41::Json* tools = c.find("tools");
      const std::string want = c.find("rendered")->as_string();
      dsv41::ChatRenderOptions opts;
      opts.add_generation_prompt = true;
      if (const auto* et = c.find("enable_thinking"); et && et->is_bool()) {
        opts.has_enable_thinking = true;
        opts.enable_thinking = et->b;
      }
      if (const auto* re = c.find("reasoning_effort"); re && re->is_string()) {
        opts.reasoning_effort = re->s;
      }
      dsv41::Json empty_tools = dsv41::Json::make_array();
      std::string got = tok.render_chat_json(*msgs, (tools && tools->is_array()) ? *tools : empty_tools, opts);
      bool ok = (got == want);
      if (ok) ++c_exact;
      std::string detail;
      if (!ok) {
        size_t pos = 0;
        while (pos < got.size() && pos < want.size() && got[pos] == want[pos]) ++pos;
        detail = "diff @" + std::to_string(pos) + " got=[" + got.substr(pos, 40) + "] want=[" + want.substr(pos, 40) + "]";
      }
      check(ok, ("render_chat:" + name).c_str(), detail);
    }
  }
  std::printf("  [INFO] Chat template exact match: %d/%d\n", c_exact, c_total);
}

struct Joined {
  std::string text;
  std::vector<dsv41::ParsedToolCall> calls;
  int ended = 0;
  size_t arg_pieces = 0;
  bool finished = false;
};

// Streams `raw` in pieces of `step` bytes and joins the result.
Joined stream_join(const std::string& raw, size_t step) {
  Joined j;
  dsv41::StreamingOutputParser sp(false);
  dsv41::Utf8StreamDecoder u8;
  auto take = [&](const dsv41::StreamingOutputParser::Chunk& ch) {
    j.text += ch.content_delta;
    for (const auto& d : ch.tool_calls) {
      if (d.begin) j.calls.push_back({d.id, d.name, ""});
      j.calls.at(static_cast<size_t>(d.index)).arguments_json += d.args;
      j.arg_pieces += !d.args.empty();
      j.ended += d.end;
    }
  };
  for (size_t i = 0; i < raw.size(); i += step) take(sp.push(u8.push(std::string_view(raw).substr(i, step))));
  take(sp.finish());
  j.finished = sp.finished_tool_calls();
  return j;
}

void test_tool_call_streaming() {
  const std::string P = "<｜DSML｜ parameter name=", PC = "</｜DSML｜ parameter>\n";
  const std::string I = "<｜DSML｜ invoke name=", IC = "</｜DSML｜ invoke>\n";
  const std::string C = "<｜DSML｜ calls>\n", CC = "</｜DSML｜ calls>";
  const std::string file = "int main() {\n\tputs(\"héllo </b> \\\\ 🚀 <｜DSML｜ x\");\n}\n";
  const std::string calls =
      C + I + "\"write\">\n" + P + "\"path\" string=\"true\">/tmp/a.c" + PC + P + "\"text\" string=\"true\">" + file + PC +
      P + "\"empty\" string=\"true\">" + PC + P + "\"edits\" string=\"false\">[{\"a\": 1.5}, null, \"x\"]" + PC +
      P + "\"bad\" string=\"false\">{oops" + PC + IC + I + "\"list\">\n" + IC +
      I + "\"n\">" + P + "\"k\" string=\"false\"> 3 " + PC + IC + CC;
  const auto want = dsv41::parse_assistant_output("Hi" + calls, false);
  check(want.tool_calls.size() == 3, "tool_stream_reference");
  bool same = true;
  for (size_t step = 1; step <= calls.size() + 2; ++step) {
    const Joined j = stream_join("Hi" + calls, step);
    bool ok = j.text == "Hi" && j.finished && j.ended == 3 && j.calls.size() == want.tool_calls.size();
    for (size_t c = 0; ok && c < j.calls.size(); ++c) {
      ok = j.calls[c].name == want.tool_calls[c].name && j.calls[c].arguments_json == want.tool_calls[c].arguments_json;
    }
    if (!ok) { same = false; std::printf("  step %zu differs\n", step); break; }
  }
  check(same, "tool_stream_same_as_whole_at_every_split");
  check(stream_join(calls, 4).arg_pieces > 15, "tool_stream_arrives_in_pieces");

  const Joined cut = stream_join(C + I + "\"write\">" + P + "\"text\" string=\"true\">half a fi", 3);
  check(cut.calls.size() == 1 && cut.ended == 1 && !cut.finished && cut.text.empty() &&
            cut.calls[0].arguments_json == "{\"text\":\"half a fi", "tool_stream_cut_off");
  // Wherever the output stops, no markup may show up as text, and only complete calls may be returned.
  const std::string two = "Hi" + C + I + "\"a\">\n" + P + "\"k\" string=\"true\">v" + PC + IC + I + "\"b\">\n" + IC + CC;
  const size_t end_a = two.find(IC) + IC.size() - 1, end_b = two.rfind(IC) + IC.size() - 1;
  const size_t start_b = two.rfind(I) + std::string("<｜DSML｜").size();
  bool clean = true;
  for (size_t n = 2; n <= two.size(); ++n) {
    if ((static_cast<unsigned char>(two[n]) & 0xC0) == 0x80) continue;  // inside a UTF-8 character
    const auto whole = dsv41::parse_assistant_output(two.substr(0, n), false);
    const Joined s = stream_join(two.substr(0, n), 5);
    const size_t calls_done = (n >= end_a) + (n >= end_b);
    const bool in_tag = n < 2 + std::string("<｜DSML｜").size();  // "<" or "<｜" can still be ordinary text
    const bool half = !in_tag && (n < end_a || (n >= start_b && n < end_b));
    const bool ok = whole.tool_calls.size() == calls_done && whole.cut_off == half && s.finished == (calls_done > 0 && !half) &&
                    (in_tag || (whole.content == "Hi" && s.text == "Hi"));
    if (!ok) {
      clean = false;
      std::printf("  cut at %zu: calls=%zu cut_off=%d content=[%s] stream=[%s] finished=%d\n", n, whole.tool_calls.size(), whole.cut_off,
                  whole.content.c_str(), s.text.c_str(), s.finished);
    }
  }
  check(clean, "tool_call_cut_off_at_every_byte");
  check(dsv41::parse_assistant_output("a <", false).content == "a <" && stream_join("a <", 1).text == "a <", "lone_bracket_is_text");
  check(dsv41::parse_assistant_output(C + "just text", false).content == C + "just text", "unclosed_block_without_call_is_text");
  const std::string junk = C + "nothing here " + CC + " after";
  check(stream_join(junk, 2).text == junk && !stream_join(junk, 2).finished, "tool_stream_no_calls_is_text");
}

void test_think_dsml_utf8(const dsv41::Dsv41Tokenizer& tok) {
  std::string raw =
      "Let me check the weather.</think>Sure!\n\n"
      "<｜DSML｜ calls>\n"
      "<｜DSML｜ invoke name=\"get_weather\">\n"
      "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n"
      "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n"
      "<｜DSML｜ parameter name=\"metric\" string=\"false\">true</｜DSML｜ parameter>\n"
      "</｜DSML｜ invoke>\n"
      "</｜DSML｜ calls>";

  auto p = dsv41::parse_assistant_output(raw, /*started_in_think=*/true);
  check(p.reasoning_content == "Let me check the weather.", "parse_think_reasoning");
  check(p.content == "Sure!", "parse_think_content", "got=[" + p.content + "]");
  check(p.tool_calls.size() == 1, "parse_dsml_count");
  if (p.tool_calls.size() == 1) {
    check(p.tool_calls[0].name == "get_weather", "parse_dsml_name");
    dsv41::Json args;
    check(dsv41::json_parse(p.tool_calls[0].arguments_json, args), "parse_dsml_args_json");
    check(args.find("city") && args.find("city")->as_string() == "Paris", "parse_dsml_str_arg");
    check(args.find("days") && args.find("days")->as_int() == 3, "parse_dsml_int_arg");
    check(args.find("metric") && args.find("metric")->as_bool(false) == true, "parse_dsml_bool_arg");
  }

  // Streaming split byte-by-byte / small chunks (verifies tag holdback + UTF-8 safety)
  dsv41::StreamingOutputParser sp(/*started_in_think=*/true);
  dsv41::Utf8StreamDecoder u8;
  std::string sr, sc;
  std::vector<dsv41::ToolCallDelta> stcs;
  std::string raw_utf8 = "思考中…你好</think>答复 🚀\n\n"
                         "<｜DSML｜ calls>\n"
                         "<｜DSML｜ invoke name=\"ping\">\n"
                         "<｜DSML｜ parameter name=\"host\" string=\"true\">localhost</｜DSML｜ parameter>\n"
                         "</｜DSML｜ invoke>\n</｜DSML｜ calls>";
  for (size_t i = 0; i < raw_utf8.size(); i += 3) {
    std::string valid = u8.push(std::string_view(raw_utf8).substr(i, std::min<size_t>(3, raw_utf8.size() - i)));
    if (!valid.empty()) {
      auto ch = sp.push(valid);
      sr += ch.reasoning_delta;
      sc += ch.content_delta;
      stcs.insert(stcs.end(), ch.tool_calls.begin(), ch.tool_calls.end());
    }
  }
  if (std::string tail = u8.flush(); !tail.empty()) {
    auto ch = sp.push(tail);
    sr += ch.reasoning_delta;
    sc += ch.content_delta;
    stcs.insert(stcs.end(), ch.tool_calls.begin(), ch.tool_calls.end());
  }
  auto fin = sp.finish();
  sr += fin.reasoning_delta;
  sc += fin.content_delta;
  stcs.insert(stcs.end(), fin.tool_calls.begin(), fin.tool_calls.end());
  check(sr == "思考中…你好", "stream_reasoning_utf8", "got=[" + sr + "]");
  check(sc == "答复 🚀\n\n", "stream_content_utf8", "got=[" + sc + "]");
  std::string sargs;
  for (const auto& d : stcs) sargs += d.args;
  check(!stcs.empty() && stcs[0].begin && stcs[0].name == "ping" && stcs.back().end &&
            sargs == R"({"host":"localhost"})", "stream_dsml_tool_call", sargs);
  test_tool_call_streaming();

  // DSML FSM spec builder sanity
  dsv41::Json tools;
  dsv41::json_parse(R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}])", tools);
  auto specs = tok.build_dsml_tool_specs(tools);
  check(specs.size() == 1 && specs[0].params.size() == 2 && specs[0].params[0].required && specs[0].params[0].is_string && !specs[0].params[1].is_string,
        "build_dsml_tool_specs");
}

size_t count_of(const std::string& s, const std::string& what) {
  size_t n = 0;
  for (size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + what.size())) ++n;
  return n;
}

// A slow mock engine: 350 ms of prefill, a tool call, and a 350 ms stall in the middle of it.
void test_keepalive_and_tool_events(const dsv41::Dsv41Tokenizer& tok) {
  const std::vector<int32_t> a = tok.encode(
      "ok</think>On it.<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n"
      "<｜DSML｜ parameter name=\"text\" string=\"true\">one two three", false);
  const std::vector<int32_t> b = tok.encode(" four five</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>", false);
  dsv41::Dsv41HttpServer srv(tok, "m", [&](const dsv41::GenerationRequest& req, const dsv41::TokenEmitFn& emit) {
    dsv41::GenerationStats s;
    s.finish_reason = "stop";
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    if (req.max_tokens == 7) throw std::runtime_error("mock failure");
    for (int32_t t : a) if (!emit(t)) return s;
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    for (int32_t t : b) if (!emit(t)) return s;
    return s;
  });
  srv.set_keepalive_ms(100);
  check(srv.start("127.0.0.1", 0), "keepalive_server_start");
  const std::string msgs = R"("messages":[{"role":"user","content":"hi"}])";
  auto post = [&](const char* path, const std::string& body) { return http_request(srv.port(), "POST", path, body); };

  const std::string o = post("/v1/chat/completions", "{" + msgs + R"(,"stream":true})");
  const size_t name_at = o.find("\"name\":\"write\"");
  check(count_of(o, ": keep-alive\n\n") >= 4 && o.find(": keep-alive") < o.find("reasoning_content") &&
            name_at != std::string::npos && o.find(": keep-alive", name_at) != std::string::npos,
        "chat_keepalive_in_prefill_and_tool_call", o);
  check(count_of(o, "\"function\":{\"arguments\":") >= 5 && count_of(o, "\"id\":\"call_") == 1 &&
            o.find("\"finish_reason\":\"tool_calls\"") != std::string::npos, "chat_tool_call_pieces", o);

  const std::string m = post("/v1/messages", "{\"max_tokens\":64," + msgs + R"(,"stream":true})");
  check(count_of(m, "event: ping") >= 4 && count_of(m, "input_json_delta") >= 5 &&
            count_of(m, "event: content_block_start") == 3 && count_of(m, "event: content_block_stop") == 3 &&
            m.find("\"stop_reason\":\"tool_use\"") != std::string::npos, "anthropic_keepalive_and_tool_pieces", m);

  const std::string r = post("/v1/responses", R"({"input":"hi","stream":true})");
  check(count_of(r, ": keep-alive\n\n") >= 4 && count_of(r, "event: response.function_call_arguments.delta") >= 5 &&
            count_of(r, "event: response.output_item.done") == 2 &&
            r.find(R"("arguments":"{\"text\":\"one two three four five\"}")", r.find("event: response.completed")) != std::string::npos,
        "responses_keepalive_and_tool_pieces", r);

  for (const char* path : {"/v1/chat/completions", "/v1/messages"}) {
    const std::string whole = post(path, "{\"max_tokens\":64," + msgs + "}");
    dsv41::Json j;
    check(count_of(whole, "HTTP/1.1") == 1 && whole.find("\r\n\r\n\n\n") != std::string::npos &&
              dsv41::json_parse(http_body(whole), j) && whole.find("one two three four five") != std::string::npos,
          path[4] == 'c' ? "json_reply_keepalive_openai" : "json_reply_keepalive_anthropic", whole);
  }
  const std::string failed = post("/v1/chat/completions", "{\"max_tokens\":7," + msgs + "}");
  check(count_of(failed, "HTTP/1.1") == 1 && http_body(failed).find("mock failure") != std::string::npos,
        "json_error_after_keepalive", failed);

  srv.set_keepalive_ms(0);
  check(count_of(post("/v1/chat/completions", "{" + msgs + R"(,"stream":true})"), "keep-alive") == 0, "keepalive_off");
  srv.stop();
}

void test_openai_anthropic_http(const dsv41::Dsv41Tokenizer& tok) {
  // 1. Parser defaults (DeepSeek: temperature=1.0, top_p=1.0)
  dsv41::OpenAiChatRequest oreq;
  std::string err;
  std::string obody = R"({"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"Hello"}]})";
  check(dsv41::parse_openai_chat_request(tok, obody, "deepseek-v4.1-flash", 0, 32768, oreq, &err),
        "openai_parse_defaults", err);
  check(oreq.gen.temperature == 1.0f && oreq.gen.top_p == 1.0f && oreq.started_in_think,
        "openai_deepseek_defaults");

  // 2. Anthropic parser (system + thinking disabled + Anthropic tool schema)
  dsv41::AnthropicMessagesRequest areq;
  std::string abody = R"({"model":"deepseek-v4.1-flash","max_tokens":128,"system":"Be concise.","thinking":{"type":"disabled"},"tools":[{"name":"add","description":"Add nums","input_schema":{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"number"}},"required":["a","b"]}}],"messages":[{"role":"user","content":[{"type":"text","text":"2+3?"}]}]})";
  check(dsv41::parse_anthropic_messages_request(tok, abody, "deepseek-v4.1-flash", 0, 32768, areq, &err),
        "anthropic_parse_request", err);
  check(!areq.started_in_think && areq.gen.max_tokens == 128 &&
            areq.rendered_prompt.find("Be concise.") != std::string::npos &&
            areq.rendered_prompt.find("\"name\": \"add\"") != std::string::npos,
        "anthropic_rendered_prompt");

  // 3. Serialization checks
  dsv41::ParsedAssistantOutput pout;
  pout.reasoning_content = "need math";
  pout.content = "Calling tool";
  pout.tool_calls.push_back({"call_0", "add", R"({"a":2,"b":3})"});
  dsv41::GenerationStats st;
  st.prompt_tokens = 25;
  st.completion_tokens = 12;
  st.finish_reason = "stop";

  std::string oresp = dsv41::format_openai_chat_response("chatcmpl-1", 1700000000, "deepseek-v4.1-flash", pout, st);
  dsv41::Json oj;
  check(dsv41::json_parse(oresp, oj) &&
            oj.find("choices")->arr[0].find("finish_reason")->as_string() == "tool_calls" &&
            oj.find("choices")->arr[0].find("message")->find("reasoning_content")->as_string() == "need math" &&
            oj.find("usage")->find("total_tokens")->as_int() == 37,
        "openai_response_json");

  std::string aresp = dsv41::format_anthropic_messages_response("msg_1", "deepseek-v4.1-flash", pout, st);
  dsv41::Json aj;
  check(dsv41::json_parse(aresp, aj) &&
            aj.find("stop_reason")->as_string() == "tool_use" &&
            aj.find("content")->arr.size() == 3 &&
            aj.find("content")->arr[0].find("type")->as_string() == "thinking" &&
            aj.find("content")->arr[1].find("type")->as_string() == "text" &&
            aj.find("content")->arr[2].find("type")->as_string() == "tool_use",
        "anthropic_response_json");

  // 4. Loopback HTTP/1.1 server end-to-end test (CPU mock engine, zero GPU)
  const std::string mock_reply = "step 1</think>Final answer!";
  const std::vector<int32_t> mock_ids = tok.encode(mock_reply, false);
  dsv41::Dsv41HttpServer srv(
      tok, "deepseek-v4.1-flash",
      [&](const dsv41::GenerationRequest& req, const dsv41::TokenEmitFn& emit) {
        dsv41::GenerationStats s;
        s.prompt_tokens = static_cast<int>(req.prompt_ids.size());
        for (int32_t tid : mock_ids) {
          if (!emit(tid)) break;
          ++s.completion_tokens;
        }
        s.finish_reason = "stop";
        htr::ServeMetrics::get().requests_total.fetch_add(1);
        htr::ServeMetrics::get().output_tokens.fetch_add(static_cast<uint64_t>(s.completion_tokens));
        return s;
      },
      []() {
        dsv41::HealthSnapshot h;
        h.max_seqs = 16;
        h.max_seq_len = 32768;
        h.dspark_k = 5;
        h.dspark_ready = true;
        h.graph_enabled = true;
        h.engram_ready = true;
        return h;
      });
  check(srv.start("127.0.0.1", 0), "http_server_start_ephemeral");
  const int port = srv.port();

  std::string h_body = http_body(http_request(port, "GET", "/health"));
  check(h_body.find("\"status\":\"ok\"") != std::string::npos && h_body.find("\"max_seqs\":16") != std::string::npos,
        "http_get_health", h_body);

  std::string m_body = http_body(http_request(port, "GET", "/v1/models"));
  check(m_body.find("\"deepseek-v4.1-flash\"") != std::string::npos, "http_get_models", m_body);

  std::string o_ns = http_body(http_request(port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"hi"}],"stream":false})"));
  check(o_ns.find("\"reasoning_content\":\"step 1\"") != std::string::npos &&
            o_ns.find("\"content\":\"Final answer!\"") != std::string::npos,
        "http_openai_non_stream", o_ns);

  std::string o_sse = http_body(http_request(port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}})"));
  check(o_sse.find("reasoning_content") != std::string::npos &&
            o_sse.find("\"content\":\"Final\"") != std::string::npos &&
            o_sse.find("\"content\":\" answer\"") != std::string::npos &&
            o_sse.find("\"content\":\"!\"") != std::string::npos &&
            o_sse.find("\"usage\":{\"prompt_tokens\":") != std::string::npos &&
            o_sse.find("data: [DONE]") != std::string::npos,
        "http_openai_sse", o_sse);

  std::string a_ns = http_body(http_request(port, "POST", "/v1/messages",
      R"({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"stream":false})"));
  check(a_ns.find("\"type\":\"thinking\"") != std::string::npos &&
            a_ns.find("\"stop_reason\":\"end_turn\"") != std::string::npos,
        "http_anthropic_non_stream", a_ns);

  std::string a_sse = http_body(http_request(port, "POST", "/v1/messages",
      R"({"max_tokens":64,"messages":[{"role":"user","content":"hi"}],"stream":true})"));
  check(a_sse.find("event: message_start") != std::string::npos &&
            a_sse.find("thinking_delta") != std::string::npos &&
            a_sse.find("text_delta") != std::string::npos &&
            a_sse.find("event: message_stop") != std::string::npos,
        "http_anthropic_sse", a_sse);

  std::string prom = http_body(http_request(port, "GET", "/metrics"));
  check(prom.find("loom_serve_server_requests_total") != std::string::npos, "http_get_metrics", prom);

  srv.stop();
  test_keepalive_and_tool_events(tok);

  // 5. Think budget & SuffixDraftMatcher (Deep-SAM) CPU sanity
  check(dsv41::compute_think_budget_limit(true, 0, 512) == 0, "think_budget_auto_unlimited");
  check(dsv41::compute_think_budget_limit(true, -1, 512) == 0, "think_budget_disabled");
  check(dsv41::compute_think_budget_limit(true, 100, 512) == 100, "think_budget_explicit");

  htr::SuffixDraftMatcher sam;
  std::vector<int32_t> hist = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 10, 20, 30, 40, 50, 60};
  sam.push_many(hist.data(), hist.size());
  std::vector<int32_t> draft;
  int mlen = 0;
  int n_sam = sam.propose(4, 4, draft, &mlen);
  check(n_sam == 4 && draft[0] == 70 && draft[1] == 80 && draft[2] == 90 && draft[3] == 100 && mlen >= 5,
        "suffix_draft_matcher_propose",
        "n_sam=" + std::to_string(n_sam) + " mlen=" + std::to_string(mlen));
}

}  // namespace

int main(int argc, char** argv) {
  const char* env_m = std::getenv("DSV41_MODEL_DIR");
  if (!env_m || !*env_m) env_m = std::getenv("HTR_MODEL_DIR");
  std::string model_dir = (argc > 1) ? argv[1] : ((env_m && *env_m) ? env_m : "models/DeepSeek-V4.1-Flash-1214-HTR-1.55BPW");
  std::string ref_json = (argc > 2) ? argv[2] : "tests/tok_ref_cases.json";

  std::printf("=== test_dsv41_server (CPU-only) ===\n");
  dsv41::Dsv41Tokenizer tok;
  std::string err;
  auto t0 = std::chrono::steady_clock::now();
  bool ok = tok.load(model_dir, &err);
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  check(ok, "tokenizer_load", err);
  if (!ok) return 1;
  std::printf("  [INFO] Loaded tokenizer.json in %.1f ms (vocab_size=%d)\n", ms, tok.vocab_size());

  check(tok.bos_id() == 0, "special_bos_0");
  check(tok.eos_id() == 1, "special_eos_1");
  check(tok.pad_id() == 2, "special_pad_2");
  check(tok.system_id() == 128799, "special_system_128799");
  check(tok.user_id() == 128803, "special_user_128803");
  check(tok.assistant_id() == 128804, "special_assistant_128804");
  check(tok.think_start_id() == 128821, "special_think_start_128821");
  check(tok.think_end_id() == 128822, "special_think_end_128822");
  check(tok.dsml_id() == 128825, "special_dsml_128825");

  test_tokenizer_vs_python(tok, ref_json);
  test_think_dsml_utf8(tok);
  test_openai_anthropic_http(tok);

  // Unit tests for Dynamic Tree-Shrink DP stopping predicate (CPU-only)
  {
    // Monotonicity of measured gfx1151 tree latency table
    for (int t = 1; t < 10; ++t) {
      check(dsv41::tree_verify_latency_ms(t + 1) > dsv41::tree_verify_latency_ms(t),
            "tree_lat_monotonic");
    }
    // Never stops below min_t even on tiny probability
    check(!dsv41::tree_shrink_dp_should_stop(1, 2, 1.0f, 0.01f), "tree_shrink_respects_min_t");
    // High-confidence branch (p_hat=0.65) keeps expanding through T=2..5
    check(!dsv41::tree_shrink_dp_should_stop(2, 2, 1.65f, 0.65f), "tree_shrink_keeps_high_conf_t2");
    check(!dsv41::tree_shrink_dp_should_stop(5, 2, 3.60f, 0.65f), "tree_shrink_keeps_high_conf_t5");
    // Low-confidence branches stop early
    check(dsv41::tree_shrink_dp_should_stop(3, 2, 2.30f, 0.10f), "tree_shrink_prunes_low_conf_t3");
    check(dsv41::tree_shrink_dp_should_stop(2, 2, 1.30f, 0.05f), "tree_shrink_prunes_low_conf_t2");
    // 3.125 bpw streaming miss-adaptive latency curve & shrink DP
    for (int t = 1; t < 10; ++t) {
      check(dsv41::streaming_verify_latency_ms(t + 1, 5.0f) > dsv41::streaming_verify_latency_ms(t, 5.0f),
            "stream_tree_lat_monotonic");
    }
    check(dsv41::streaming_tree_shrink_scale(2.0f) > 0.60f, "stream_shrink_scale_warm");
    check(dsv41::streaming_tree_shrink_scale(20.0f) < 0.35f, "stream_shrink_scale_cold");
    // Warm cache (3 m/t) expands medium-high confidence branch at T=3; cold burst (24 m/t) prunes low-medium branch
    check(!dsv41::streaming_tree_shrink_dp_should_stop(3, 2, 2.10f, 0.35f, 3.0f),
          "stream_tree_expands_warm_cache");
    check(dsv41::streaming_tree_shrink_dp_should_stop(2, 2, 1.40f, 0.15f, 24.0f),
          "stream_tree_prunes_cold_miss_burst");
  }
  // The top_p filter sorts only as far as it needs to. A full sort must give the same answer.
  {
    std::mt19937 rng(11);
    std::normal_distribution<float> noise(0.0f, 1.0f);
    htr::SparseProbs got;
    htr::SamplerScratch scratch;
    bool same = true;
    for (int t = 0; t < 60; ++t) {
      std::vector<float> x(20000);
      const float spread = 0.5f + 0.15f * static_cast<float>(t);  // from nearly flat to one clear winner
      for (float& v : x) v = spread * noise(rng);
      htr::SamplingParams sp;
      sp.temperature = 0.7f;
      sp.top_p = (t % 3 == 0) ? 0.5f : (t % 3 == 1 ? 0.95f : 0.999f);
      if (t % 4 == 3) sp.top_k = 50;
      const float inv_t = 1.0f / sp.temperature, top = *std::max_element(x.begin(), x.end()) * inv_t;
      std::vector<std::pair<float, int>> all;  // -z, id: likeliest first, then lowest id
      for (int i = 0; i < 20000; ++i) if (x[static_cast<size_t>(i)] * inv_t >= top - 18.0f) all.push_back({-x[static_cast<size_t>(i)] * inv_t, i});
      std::sort(all.begin(), all.end());
      if (sp.top_k > 0) all.resize(std::min<size_t>(all.size(), 50));
      double sum = 0.0, cum = 0.0;
      for (const auto& c : all) sum += static_cast<double>(std::exp(-c.first - top));
      std::vector<int> ids;
      for (const auto& c : all) {
        cum += static_cast<double>(std::exp(-c.first - top));
        ids.push_back(c.second);
        if (cum >= static_cast<double>(sp.top_p) * sum) break;
      }
      std::sort(ids.begin(), ids.end());
      (void)htr::compute_filtered_probs_sparse(x.data(), 20000, sp, got, scratch);
      same = same && got.entries.size() == ids.size();
      for (size_t i = 0; same && i < ids.size(); ++i) same = got.entries[i].id == ids[i];
    }
    check(same, "top_p_filter_matches_full_sort");
  }
  // Drafts checked for several chats at once
  {
    const float sure[3] = {0.99f, 0.99f, 0.99f}, unsure[3] = {0.05f, 0.9f, 0.9f}, fades[3] = {0.95f, 0.9f, 0.02f};
    const float* all_sure[2] = {sure, sure};
    int a[2] = {4, 4};
    check(dsv41::keep_worthwhile_drafts(all_sure, a, 2) == 8 && a[0] == 4 && a[1] == 4, "drafts_all_kept_when_sure");
    const float* none[2] = {unsure, unsure};
    int b[2] = {4, 4};
    check(dsv41::keep_worthwhile_drafts(none, b, 2) == 2 && b[0] == 1 && b[1] == 1, "drafts_dropped_when_unsure");
    const float* one_sure[2] = {sure, unsure};
    int c[2] = {4, 4};
    check(dsv41::keep_worthwhile_drafts(one_sure, c, 2) == 5 && c[0] == 4 && c[1] == 1, "drafts_kept_per_chat");
    const float* fading[2] = {fades, nullptr};
    int d[2] = {4, 1};  // the second chat has no drafts
    check(dsv41::keep_worthwhile_drafts(fading, d, 2) == 4 && d[0] == 3 && d[1] == 1, "drafts_cut_where_they_fade");
  }

  std::printf("=== SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
