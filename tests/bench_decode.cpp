// Single-token decode benchmark, plus a check that GPU sampling matches the CPU sampler (mode gumbel-parity).
// Usage: bench_decode MODEL PROMPT_IDS STEPS REPS greedy|cpu-sample|gpu-sample|logits|gumbel-parity SECOND_PROMPT|-
#include "dsv41_engine.hpp"
#include "sampler.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using dsv41::HtrW11Kernels;
constexpr int V = dsv41::Config::VOCAB_SIZE;
static double ms(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now()-t).count();
}
static void need(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
static int argmax(const float* p) { return std::max_element(p,p+V)-p; }
static HtrW11Kernels::GumbelArgmaxParams params(int pos, int slot) {
  return {1.0f, 0x3764af91u, 0x842a5e3du, static_cast<uint32_t>(pos),
          static_cast<uint32_t>(slot), 0u, 0u, 0u};
}
static int sample(const float* p, const HtrW11Kernels::GumbelArgmaxParams& gp) {
  return htr::sample_gumbel_max_logits_f32(p,V,gp.inv_t,gp.seed_lo,gp.seed_hi,gp.pos,gp.branch_id);
}
static std::vector<int32_t> input(const std::string& file) {
  std::ifstream f(file);
  std::vector<int32_t> ids;
  for (int32_t id; f>>id;) { need(id>=0 && id<V,"token ID out of range"); ids.push_back(id); }
  need(f.eof() && !ids.empty(),"invalid prompt file");
  return ids;
}
int main(int argc,char** argv) try {
  need(argc==7,"usage: bench_decode MODEL PROMPT_IDS STEPS REPS MODE SECOND_PROMPT_OR_DASH");
  const auto prompt=input(argv[2]);
  const int steps=std::stoi(argv[3]), reps=std::stoi(argv[4]);
  const std::string mode=argv[5];
  const bool parity=mode=="gumbel-parity", cpu=mode=="cpu-sample", raw=mode=="logits", gpu=mode=="gpu-sample";
  const int B=std::string(argv[6])=="-"?1:2;
  const auto p1=B==2?input(argv[6]):std::vector<int32_t>{};
  need(steps>0 && reps>0 && (parity || cpu || raw || gpu || mode=="greedy"),"invalid run shape/mode");
  need(!parity || B==1,"parity uses duplicate slots internally");
  const int ced_tail=0, warm=12;
  dsv41::Dsv41EngineOptions o;
  o.model_dir=argv[1]; o.engram_dir=o.model_dir; o.max_seqs=parity?2:B;
  o.max_seq_len=static_cast<int>(std::max(prompt.size(),p1.size()))+steps+warm+32;
  o.max_prefill_t=512; o.ced_tail=ced_tail; o.dspark_k=0; o.engram_lru_mib=1024;
  if (const char* v=std::getenv("DECODE_BENCH_NO_GRAPH")) o.use_graph=std::atoi(v)==0;
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  auto t=Clock::now();
  auto ctx=htr::HrxContext::create(htr::HrxOptions{});
  need(ctx.gpu_arch()=="gfx1151","unexpected GPU target");
  dsv41::Dsv41Engine e; e.init(ctx,o);
  need(e.engram_ready() && !e.dspark_ready(),"Engram required and DSpark must be unloaded");
  if (gpu || parity) need(e.has_batch_gumbel(),"GPU Gumbel module unavailable");
  std::printf("[decode] arch=%s B=%d mode=%s prompt=%zu,%zu steps=%d warm=%d reps=%d graph=%d ced=%d load_ms=%.3f\n",ctx.gpu_arch().c_str(),B,mode.c_str(),prompt.size(),p1.size(),steps,warm,reps,o.use_graph,ced_tail,ms(t));
  std::vector<float> logits(static_cast<size_t>(2)*V);
  const std::array<int,2> slots{0,1};
  for (int rep=0;rep<reps;++rep) {
    std::array<int32_t,2> in{},out{};
    t=Clock::now();
    for (int b=0;b<o.max_seqs;++b) {
      const auto& p=b==0||parity?prompt:p1;
      e.reset_slot(b); e.prefill_slot(b,p.data(),p.size(),logits.data());
      in[b]=cpu||gpu||parity?sample(logits.data(),params(e.slot_pos(b),b)):argmax(logits.data());
    }
    const double pp=ms(t);
    int mismatches=0, nonargmax=0;
    std::vector<double> gaps; gaps.reserve(steps);
    std::vector<std::array<int32_t,2>> outputs; outputs.reserve(steps);
    double full_ms=0;
    for (int i=-warm;i<steps;++i) {
      const std::array<HtrW11Kernels::GumbelArgmaxParams,2> gp{params(e.slot_pos(0)+1,0),params(B==2?e.slot_pos(1)+1:0,1)};
      t=Clock::now();
      if (parity) {
        e.decode_batch(slots.data(),in.data(),1,logits.data());
        const int greedy=argmax(logits.data());
        const int expected=sample(logits.data(),gp[0]);
        e.decode_batch_gumbel(slots.data()+1,in.data(),gp.data(),1,out.data());
        if (expected!=greedy) ++nonargmax;
        if (expected!=out[0]) ++mismatches;
        out[0]=expected; out[1]=expected;
      } else if (gpu) e.decode_batch_gumbel(slots.data(),in.data(),gp.data(),B,out.data());
      else if (cpu || raw) {
        e.decode_batch(slots.data(),in.data(),B,logits.data());
        for(int b=0;b<B;++b) out[b]=cpu?sample(logits.data()+b*V,gp[b]):argmax(logits.data()+b*V);
      } else e.decode_batch_argmax(slots.data(),in.data(),B,out.data());
      const double elapsed=ms(t);
      if(i>=0){full_ms+=elapsed; gaps.push_back(elapsed); outputs.push_back(out);}
      for(int b=0;b<B;++b) need(out[b]>=0 && out[b]<V,"bad output token ID");
      in=out;
    }
    if (parity) {
      std::printf("[gumbel-parity] cases=%d expected_non_greedy=%d mismatches=%d\n",steps+warm,nonargmax,mismatches);
      if (mismatches || !nonargmax) return 3;
    }
    std::sort(gaps.begin(),gaps.end());
    std::printf("[rep] n=%d prefill_ms=%.3f decode_ms=%.3f tps=%.5f p50_ms=%.5f p95_ms=%.5f p99_ms=%.5f\n",rep,pp,full_ms,steps*B*1000.0/full_ms,gaps[(steps-1)*50/100],gaps[(steps-1)*95/100],gaps[(steps-1)*99/100]);
    for(int b=0;b<B;++b) {
      std::printf("[tokens] rep=%d slot=%d",rep,b);
      for(const auto& pair:outputs) std::printf(" %d",pair[b]);
      std::puts("");
    }
  }
  return 0;
} catch(const std::exception& e) { std::fprintf(stderr,"[bench invalid] %s\n",e.what()); return 2; }
