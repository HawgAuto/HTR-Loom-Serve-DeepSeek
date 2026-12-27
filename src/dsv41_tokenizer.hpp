#pragma once

#include "dsml_fsm.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dsv41 {

// Lightweight insertion-order-preserving JSON value (zero external dependencies).
// Used by the tokenizer loader, chat template renderer, DSML parser, and HTTP server.
struct Json {
  enum class Type : uint8_t { Null, Bool, Int, Double, String, Array, Object };

  Type type = Type::Null;
  bool b = false;
  int64_t i = 0;
  double d = 0.0;
  std::string s;
  std::vector<Json> arr;
  std::vector<std::pair<std::string, Json>> obj;

  static Json make_null() { return Json{}; }
  static Json make_bool(bool v) { Json j; j.type = Type::Bool; j.b = v; return j; }
  static Json make_int(int64_t v) { Json j; j.type = Type::Int; j.i = v; return j; }
  static Json make_double(double v) { Json j; j.type = Type::Double; j.d = v; return j; }
  static Json make_string(std::string v) { Json j; j.type = Type::String; j.s = std::move(v); return j; }
  static Json make_array() { Json j; j.type = Type::Array; return j; }
  static Json make_object() { Json j; j.type = Type::Object; return j; }

  bool is_null() const { return type == Type::Null; }
  bool is_bool() const { return type == Type::Bool; }
  bool is_int() const { return type == Type::Int; }
  bool is_number() const { return type == Type::Int || type == Type::Double; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  double as_double(double def = 0.0) const {
    if (type == Type::Double) return d;
    if (type == Type::Int) return static_cast<double>(i);
    return def;
  }
  int64_t as_int(int64_t def = 0) const {
    if (type == Type::Int) return i;
    if (type == Type::Double) return static_cast<int64_t>(d);
    return def;
  }
  bool as_bool(bool def = false) const {
    return type == Type::Bool ? b : def;
  }
  const std::string& as_string() const { return s; }

  const Json* find(std::string_view key) const {
    if (type != Type::Object) return nullptr;
    for (const auto& kv : obj) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
  Json* find_mut(std::string_view key) {
    if (type != Type::Object) return nullptr;
    for (auto& kv : obj) {
      if (kv.first == key) return &kv.second;
    }
    return nullptr;
  }
  void set(std::string key, Json val) {
    if (type != Type::Object) { type = Type::Object; obj.clear(); }
    if (Json* p = find_mut(key)) { *p = std::move(val); return; }
    obj.emplace_back(std::move(key), std::move(val));
  }
  void push(Json val) {
    if (type != Type::Array) { type = Type::Array; arr.clear(); }
    arr.push_back(std::move(val));
  }
};

std::string json_escape_string(std::string_view s);
bool json_parse(std::string_view input, Json& out, std::string* err = nullptr);
std::string json_dump(const Json& v, bool spaced = false);

// Streaming UTF-8 decoder: buffers incomplete trailing multi-byte sequences so
// SSE chunks never emit split U+FFFD replacement bytes.
class Utf8StreamDecoder {
 public:
  void reset() { buf_.clear(); }
  std::string push(std::string_view bytes);
  std::string flush();

 private:
  std::string buf_;
};

// Chat template options matching DeepSeek-V4.1 chat_template.jinja.
struct ChatRenderOptions {
  // "thinking" | "chat"; if empty, derived from enable_thinking / reasoning_effort.
  std::string thinking_mode;
  bool has_enable_thinking = false;
  bool enable_thinking = true;
  bool drop_thinking = true;
  bool add_generation_prompt = true;
  // Empty => "high" (75). Accepts "none","minimal","low","medium","high","xhigh","max"
  // or integer string / reasoning_effort_int in [1, 100].
  std::string reasoning_effort;
  int reasoning_effort_int = 0;
  // Optional resolved result helper.
  bool resolved_thinking() const;
  int resolved_budget() const;
};

struct ChatToolCall {
  std::string id;
  std::string name;
  std::string ns;
  Json arguments;  // Object (or will be wrapped as {"arguments": val} if non-object)
};

struct ChatMessage {
  std::string role;
  std::string content;
  std::string reasoning_content;
  std::string tool_call_id;
  std::string task;
  bool wo_eos = false;
  bool has_content_blocks = false;
  Json content_blocks;      // Array of block objects if provided
  Json tools;               // Optional message-level tools
  Json response_format;     // Optional response_format object
  std::vector<ChatToolCall> tool_calls;
};

struct ParsedToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;  // Valid JSON object string
};

struct ParsedAssistantOutput {
  std::string reasoning_content;
  std::string content;
  std::vector<ParsedToolCall> tool_calls;
  bool cut_off = false;  // the output ended inside a tool call, which is left out
};

// Parse complete assistant output into reasoning_content (<think>...</think>),
// visible content, and DSML <｜DSML｜ calls> tool_calls.
ParsedAssistantOutput parse_assistant_output(std::string_view text, bool started_in_think = false);

// Parse tool call JSON blocks from raw DSML text.
std::vector<ParsedToolCall> parse_dsml_tool_calls(std::string_view dsml_block);

// One step of a streamed tool call. Joining every `args` with the same index gives the call's arguments as JSON.
struct ToolCallDelta {
  int index = 0;
  bool begin = false;  // id and name are set
  bool end = false;    // no more args for this call
  std::string id;
  std::string name;
  std::string args;
};

// Streaming splitter for <think>...</think> and <｜DSML｜ calls>...</｜DSML｜ calls>.
// String arguments are passed on as they arrive. Other types wait for their closing tag so they can be validated.
class StreamingOutputParser {
 public:
  struct Chunk {
    std::string reasoning_delta;
    std::string content_delta;
    std::vector<ToolCallDelta> tool_calls;
    bool empty() const { return reasoning_delta.empty() && content_delta.empty() && tool_calls.empty(); }
  };

  explicit StreamingOutputParser(bool started_in_think = false);
  void reset(bool started_in_think = false);
  Chunk push(std::string_view text);
  Chunk push_token(int32_t tok_id, std::string_view text,
                   int32_t think_start_id = 128821,
                   int32_t think_end_id = 128822);
  void enter_think_now();
  Chunk close_think_now();
  Chunk finish();

  bool in_think() const { return in_think_; }
  // True when the output ended with complete tool calls. False if generation stopped inside one.
  bool cut_off() const { return cut_off_; }
  bool finished_tool_calls() const { return next_tc_idx_ > 0 && !cut_off_; }
  bool at_start_outside_think() const { return at_start_ && !in_think_ && !in_dsml_; }

 private:
  bool in_think_ = false;
  bool in_dsml_ = false;
  enum class Dsml : uint8_t { Block, Invoke, Param };
  bool push_dsml(Chunk& out);
  void add_args(Chunk& out, std::string_view text);
  void end_call(Chunk& out);

  bool at_start_ = true;
  bool cut_off_ = false;
  int next_tc_idx_ = 0;
  std::string pending_;
  std::string dsml_buf_;  // raw block text, returned as content if the block has no calls
  Dsml dsml_state_ = Dsml::Block;
  bool block_has_call_ = false;
  bool first_param_ = true;
  bool param_is_json_ = false;
  std::string param_name_;
  std::string param_buf_;
};

// DeepSeek-V4.1 Byte-Level BPE tokenizer loaded from tokenizer.json.
class Dsv41Tokenizer {
 public:
  Dsv41Tokenizer() { for (auto& x : byte_to_tok_id_) x = -1; for (auto& x : added_root_next_) x = -1; }

  bool load(const std::string& model_dir_or_json, std::string* err = nullptr);
  bool loaded() const { return loaded_; }
  int vocab_size() const { return vocab_size_; }

  // Verified DeepSeek-V4.1-Flash-1214 special token IDs.
  int32_t bos_id() const { return bos_id_; }
  int32_t eos_id() const { return eos_id_; }
  int32_t pad_id() const { return pad_id_; }
  int32_t system_id() const { return system_id_; }
  int32_t user_id() const { return user_id_; }
  int32_t assistant_id() const { return assistant_id_; }
  int32_t eot_id() const { return eot_id_; }
  int32_t think_start_id() const { return think_start_id_; }
  int32_t think_end_id() const { return think_end_id_; }
  int32_t dsml_id() const { return dsml_id_; }
  int32_t image_id() const { return image_id_; }

  bool is_special_id(int32_t id) const;
  bool is_stop_token(int32_t id) const { return id == eos_id_ || id == eot_id_; }

  int32_t token_to_id(std::string_view token) const;
  std::string id_to_token(int32_t id) const;

  std::vector<int32_t> encode(std::string_view text, bool add_bos = false, bool parse_special = true) const;
  std::vector<int32_t> encode_chat_json(const Json& messages_json,
                                        const Json& tools_json,
                                        const ChatRenderOptions& opts) const;
  std::string decode_token_bytes(int32_t id, bool skip_special_tokens = false) const;
  std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = false) const;

  // Render messages matching chat_template.jinja.
  std::string render_chat(const std::vector<ChatMessage>& messages,
                          const Json& tools,
                          const ChatRenderOptions& opts) const;
  std::string render_chat_json(const Json& messages_json,
                               const Json& tools_json,
                               const ChatRenderOptions& opts) const;

  // Build DsmlTagDispatchFSM tool specifications from OpenAI/Anthropic tool schemas.
  std::vector<DsmlToolSpec> build_dsml_tool_specs(const Json& tools_json) const;

 private:
  struct AddedToken {
    int32_t id = -1;
    std::string content;
    bool special = false;
  };
  struct MergeSlot {
    uint64_t key = ~uint64_t{0};
    int32_t rank = 0;
    int32_t merged_id = -1;
  };
  struct TrieNode {
    std::vector<std::pair<uint8_t, int32_t>> next;
    int32_t token_idx = -1;  // index into added_tokens_
  };

  void init_byte_tables();
  void build_added_trie();
  const MergeSlot* find_merge(int32_t l, int32_t r) const {
    if (merge_table_.empty()) return nullptr;
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(l)) << 32) |
                         static_cast<uint32_t>(r);
    const uint64_t h = key * 0x9E3779B97F4A7C15ULL;
    size_t idx = static_cast<size_t>((h ^ (h >> 32)) & merge_mask_);
    for (;;) {
      const MergeSlot& s = merge_table_[idx];
      if (s.key == key) return &s;
      if (s.key == ~uint64_t{0}) return nullptr;
      idx = (idx + 1) & merge_mask_;
    }
  }
  void encode_bpe_segment(std::string_view seg, std::vector<int32_t>& out) const;
  void pretokenize_and_encode(std::string_view text, std::vector<int32_t>& out) const;
  void match_added_tokens(std::string_view text,
                          std::vector<std::pair<size_t, size_t>>& spans,
                          std::vector<int32_t>& ids) const;
  std::string render_chat_impl(const std::vector<ChatMessage>* raw_ref,
                               std::vector<ChatMessage>* raw_owned,
                               const Json& tools,
                               const ChatRenderOptions& opts,
                               std::vector<std::pair<std::string, bool>>* out_segs = nullptr) const;
  static void parse_json_messages(const Json& messages_json, std::vector<ChatMessage>& msgs);

  bool loaded_ = false;
  int vocab_size_ = 0;

  int32_t bos_id_ = 0;
  int32_t eos_id_ = 1;
  int32_t pad_id_ = 2;
  int32_t system_id_ = 128799;
  int32_t user_id_ = 128803;
  int32_t assistant_id_ = 128804;
  int32_t eot_id_ = 128805;
  int32_t think_start_id_ = 128821;
  int32_t think_end_id_ = 128822;
  int32_t dsml_id_ = 128825;
  int32_t image_id_ = 129264;

  // GPT-2 ByteLevel forward/reverse mappings
  int32_t byte_to_tok_id_[256]{};
  std::string byte_to_utf8_[256];
  std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

  // Vocab & merges
  std::vector<std::string> id_to_tok_;
  std::vector<uint8_t> id_is_special_;
  std::unordered_map<std::string, int32_t> tok_to_id_;
  std::vector<MergeSlot> merge_table_;
  size_t merge_mask_ = 0;
  uint64_t cache_gen_ = 0;

  // Added tokens matched via longest-match trie (leftmost-longest) + 256-entry root filter
  std::vector<AddedToken> added_tokens_;
  std::vector<TrieNode> added_trie_;
  int32_t added_root_next_[256]{};
  uint8_t added_root_bytes_[4]{};
  uint8_t added_root_count_ = 0;
};

}  // namespace dsv41
