#include "dsv41_engine.hpp"
#include "hrx_ctx.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct RecordHeader {
  uint32_t domain_id;
  uint32_t phase;      // 0 = prefill, 1 = decode (T=1), 2 = dspark_verify (T=6)
  uint32_t layer;
  uint32_t T;
};

int main(int argc, char** argv) {
  std::string model_dir = "/mnt/fast/models/DeepSeek-V4.1-Flash-1214-HTR-W1.1-1.65bpw";
  std::string in_bin = "/tmp/gate0_prompts.bin";
  std::string out_bin = "/tmp/gate0_traces_clean.bin";
  int decode_steps = 192;
  int verify_steps = 48;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--in" && i + 1 < argc) in_bin = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_bin = argv[++i];
    else if (a == "--decode" && i + 1 < argc) decode_steps = std::atoi(argv[++i]);
    else if (a == "--verify" && i + 1 < argc) verify_steps = std::atoi(argv[++i]);
  }

  std::ifstream fin(in_bin, std::ios::binary);
  if (!fin) { std::fprintf(stderr, "cannot open %s\n", in_bin.c_str()); return 1; }
  uint32_t n_domains = 0;
  fin.read(reinterpret_cast<char*>(&n_domains), 4);
  std::vector<std::vector<int32_t>> prompts(n_domains);
  for (uint32_t d = 0; d < n_domains; ++d) {
    uint32_t len = 0;
    fin.read(reinterpret_cast<char*>(&len), 4);
    prompts[d].resize(len);
    fin.read(reinterpret_cast<char*>(prompts[d].data()), len * sizeof(int32_t));
  }

  std::ofstream fout(out_bin, std::ios::binary);
  if (!fout) { std::fprintf(stderr, "cannot open %s\n", out_bin.c_str()); return 1; }

  auto ctx = htr::HrxContext::create();
  dsv41::Dsv41EngineOptions opts;
  opts.model_dir = model_dir;
  opts.max_seqs = 1;
  opts.max_seq_len = 8192;
  opts.max_prefill_t = 2048;
  opts.load_threads = 8;
  opts.enable_engram = true;
  opts.engram_lru_mib = 512;
  opts.use_graph = false;
  opts.dspark_k = 5;
  opts.ced_tail = 0;

  dsv41::Dsv41Engine eng;
  eng.init(ctx, opts);

  uint32_t cur_dom = 0;
  uint32_t cur_phase = 0;
  std::vector<uint16_t> tmp16;
  eng.set_routing_trace_cb([&](int layer, int T, const int32_t* idx) {
    RecordHeader hdr{cur_dom, cur_phase, static_cast<uint32_t>(layer), static_cast<uint32_t>(T)};
    fout.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    const size_t n = static_cast<size_t>(T) * dsv41::Config::TOP_K;
    tmp16.resize(n);
    for (size_t i = 0; i < n; ++i) tmp16[i] = static_cast<uint16_t>(idx[i]);
    fout.write(reinterpret_cast<const char*>(tmp16.data()), n * sizeof(uint16_t));
  });

  std::vector<float> logits(dsv41::Config::VOCAB_SIZE);
  for (uint32_t d = 0; d < n_domains; ++d) {
    cur_dom = d;
    eng.reset_slot(0);
    cur_phase = 0;
    const auto& p = prompts[d];
    eng.prefill_slot(0, p.data(), static_cast<int>(p.size()), logits.data());
    int32_t tok = eng.argmax_logits();

    cur_phase = 1;
    std::fprintf(stderr, "[dom %u] dec toks:", d);
    for (int s = 0; s < decode_steps; ++s) {
      if (s < 16) std::fprintf(stderr, " %d", tok);
      tok = eng.decode_step(tok, logits.data());
    }
    std::fprintf(stderr, "\n");

    cur_phase = 2;
    if (eng.dspark_ready()) {
      int32_t draft_toks[8];
      float draft_conf[8];
      for (int s = 0; s < verify_steps; ++s) {
        int nd = eng.dspark_draft_slot(0, tok, 5, draft_toks, draft_conf);
        int32_t ver[6];
        ver[0] = tok;
        for (int j = 0; j < nd; ++j) ver[1 + j] = draft_toks[j];
        int T = 1 + nd;
        eng.forward(ver, T, eng.slot_pos(0), true, logits.data());
        tok = eng.argmax_logits();
        eng.dspark_seed_after_verify(0, T);
      }
    }
  }
  fout.flush();
  return 0;
}
