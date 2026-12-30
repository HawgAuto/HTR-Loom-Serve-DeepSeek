# Bare-host native C++20 HTR-Loom-Serve-DeepSeek build
# Targets AMD Strix Halo (gfx1151 RDNA 3.5 GPU + optional XDNA2 AIE2P NPU)
# Runtime links only libhrx.so (from ROCm/hrx-system) + libc/libstdc++/libpthread/libm.

HRX_ROOT    ?= ../hrx-system
HRX_INC     := $(HRX_ROOT)/libhrx/include
HRX_LIB     := $(HRX_ROOT)/bazel-bin/libhrx/src/libhrx
LOOM_COMP   ?= $(shell command -v loom-compile 2>/dev/null || echo loom-compile)
HIPCC       ?= $(shell command -v hipcc 2>/dev/null || echo hipcc)
BUNDLER     ?= $(shell command -v clang-offload-bundler 2>/dev/null || ls /opt/rocm/lib/llvm/bin/clang-offload-bundler /opt/rocm/llvm/bin/clang-offload-bundler 2>/dev/null | head -n 1)
PYTHON      ?= python3
GPU_ARCH    ?= gfx1151
XDNA_TARGET ?= amd.xdna.aie2p:amd.xdna.strix_halo.17f0_11
AUDIT_ISA   ?= 1

BUILD       := build
CXX         := g++
CXXFLAGS    := -O3 -std=c++20 -Wall -Wextra -march=native -I$(HRX_INC) -Isrc
LDFLAGS     := -L$(HRX_LIB) -Wl,-rpath,$(HRX_LIB) -lhrx -lpthread -lm
HIP_FLAGS   := --offload-arch=$(GPU_ARCH) -O3 -std=c++20 --genco -Isrc -Ikernels

# Adapt kernel sources to the installed loom-compile:
#  - older builds spell the SGPR-selector permlanex16 form without its suffix;
#  - upstream has no s_setprio yet. It is a wave-priority hint with no effect on
#    results, so drop it when the compiler does not know it.
loom_lacks   = $(shell grep -qa $(1) "$(LOOM_COMP)" 2>/dev/null || echo 1)
LOOM_SED    := $(if $(call loom_lacks,v_permlanex16_b32_src12_sgpr),-e 's/v_permlanex16_b32_src12_sgpr/v_permlanex16_b32/') \
               $(if $(call loom_lacks,s_setprio),-e '/^ *s_setprio /d')
LOOM_SED    := $(strip $(LOOM_SED))
loom_input   = $(if $(LOOM_SED),$@.loom,$<)
loom_prepare = $(if $(LOOM_SED),@sed $(LOOM_SED) $< > $@.loom,@:)

LOOM_SRCS := \
	kernels/htr_w11_rht128.loom \
	kernels/htr_w11_dense.loom \
	kernels/htr_w11_dense_f16.loom \
	kernels/htr_w11_moe.loom \
	kernels/htr_w11_moe_f16.loom \
	kernels/htr_w11_moe_few.loom \
	kernels/htr_w11_moe_k3p.loom \
	kernels/htr_w11_moe_k3p_d8.loom \
	kernels/htr_w11_moe_k3p_f16.loom \
	kernels/dsv41_prefill.loom \
	kernels/dsv41_fullbox_sh.loom \
	kernels/dsv41_idx_loom.loom \
	kernels/b1_fusions_w6.loom \
	kernels/b1_ring4_stream.loom \
	kernels/dsv41_attn_b1.loom \
	kernels/dsv41_attn_b2_ragged.loom \
	kernels/dsv41_dspark_fast.loom \
	kernels/dsv41_mqa_short_t1k.loom \
	kernels/dsv41_w6_graph_utils.loom \
	kernels/htr_w11_gumbel_argmax.loom \
	kernels/plan_split_4tier.loom \
	kernels/router_topk_packed.loom \
	kernels/t64_soa.loom

LOOM_HSACOS := $(patsubst kernels/%.loom,$(BUILD)/%.hsaco,$(LOOM_SRCS))
HIP_HSACOS  := $(BUILD)/dsv41_ops.hsaco $(BUILD)/dsv41_attn_opt.hsaco $(BUILD)/dsv41_tree_attn.hsaco \
               $(BUILD)/dsv41_vision.hsaco
ALL_HSACOS  := $(LOOM_HSACOS) $(HIP_HSACOS)

XDNA_SRCS   := \
	kernels/xdna/i8_pf512_128_5120x5120.loom \
	kernels/xdna/i8_pf512_128_5120x2304.loom
XDNA_BINS   := $(patsubst kernels/xdna/%.loom,$(BUILD)/%.xdna,$(XDNA_SRCS))

RT_OBJS := \
	$(BUILD)/hrx_ctx.o \
	$(BUILD)/safetensors.o \
	$(BUILD)/engram.o \
	$(BUILD)/htr_w11_kernels.o \
	$(BUILD)/dsv41_ops_hrx.o \
	$(BUILD)/dsv41_vision.o \
	$(BUILD)/sampler.o \
	$(BUILD)/dsv41_weights.o \
	$(BUILD)/htr_expert_cache.o \
	$(BUILD)/dsv41_dspark.o \
	$(BUILD)/dsv41_npu_shared.o \
	$(BUILD)/dsv41_engine.o

SRV_OBJS := \
	$(BUILD)/dsv41_tokenizer.o \
	$(BUILD)/prefix_cache.o \
	$(BUILD)/dsv41_scheduler.o \
	$(BUILD)/dsv41_http_server.o

.PHONY: all help hsaco loom-hsaco hip-hsaco xdna server tools tests dist clean

all: hsaco server

help:
	@echo "Targets:"
	@echo "  all      GPU code objects + build/dsv41-loom-serve (default)"
	@echo "  hsaco    GPU code objects only (23 Loom + 4 HIP modules)"
	@echo "  server   build/dsv41-loom-serve only"
	@echo "  xdna     optional XDNA2 NPU shared-expert binaries"
	@echo "  tests    test and benchmark binaries"
	@echo "  tools    Engram FP8-to-LM4 converter"
	@echo "  dist     release tarball in dist/ (needs build/engram_meta.bin)"
	@echo "  clean    remove build/"
	@echo "Variables (current value):"
	@echo "  HRX_ROOT=$(HRX_ROOT)"
	@echo "  LOOM_COMP=$(LOOM_COMP)"
	@echo "  HIPCC=$(HIPCC)"
	@echo "  AUDIT_ISA=$(AUDIT_ISA)"

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/htr_w11_moe.hsaco: kernels/htr_w11_moe.loom | $(BUILD)
	$(loom_prepare)
	LOOM_TARGET_VGPR_CEILING=96 LOOM_TARGET_VGPR_CEILING=192 LOOM_RA_WIDE_FIRST=1 $(LOOM_COMP) --target=amdgpu:$(GPU_ARCH) --format=amdgpu-hsaco $(loom_input) --output=$@
	@if [ "$(AUDIT_ISA)" = "1" ]; then $(PYTHON) audit_isa.py $@ --strict; fi

$(BUILD)/htr_w11_moe_k3p.hsaco: kernels/htr_w11_moe_k3p.loom | $(BUILD)
	$(loom_prepare)
	LOOM_TARGET_VGPR_CEILING=96 LOOM_TARGET_VGPR_CEILING=192 LOOM_RA_WIDE_FIRST=1 $(LOOM_COMP) --target=amdgpu:$(GPU_ARCH) --format=amdgpu-hsaco $(loom_input) --output=$@
	@if [ "$(AUDIT_ISA)" = "1" ]; then $(PYTHON) audit_isa.py $@ --strict; fi

$(BUILD)/htr_w11_moe_k3p_d8.hsaco: kernels/htr_w11_moe_k3p_d8.loom | $(BUILD)
	$(loom_prepare)
	LOOM_TARGET_VGPR_CEILING=192 LOOM_RA_WIDE_FIRST=1 $(LOOM_COMP) --target=amdgpu:$(GPU_ARCH) --format=amdgpu-hsaco $(loom_input) --output=$@
	@if [ "$(AUDIT_ISA)" = "1" ]; then $(PYTHON) audit_isa.py $@ --strict; fi

$(BUILD)/htr_w11_moe_k3p_f16.hsaco: kernels/htr_w11_moe_k3p_f16.loom | $(BUILD)
	$(loom_prepare)
	LOOM_TARGET_VGPR_CEILING=96 LOOM_TARGET_VGPR_CEILING=192 LOOM_RA_WIDE_FIRST=1 $(LOOM_COMP) --target=amdgpu:$(GPU_ARCH) --format=amdgpu-hsaco $(loom_input) --output=$@
	@if [ "$(AUDIT_ISA)" = "1" ]; then $(PYTHON) audit_isa.py $@ --strict; fi

# EXP-14 AlphaEvolve schedule (opt-in): dsv41_prefill (104 -> 80 VGPRs, 0 spills)
EXP14_PREFILL ?= 1
ifeq ($(EXP14_PREFILL),1)
DSV41_PREFILL_LOOM_ENV := LOOM_TARGET_VGPR_CEILING=64 LOOM_RA_WIDE_FIRST=1
else
DSV41_PREFILL_LOOM_ENV :=
endif
$(BUILD)/dsv41_prefill.hsaco: kernels/dsv41_prefill.loom | $(BUILD)
	$(loom_prepare)
	$(DSV41_PREFILL_LOOM_ENV) $(LOOM_COMP) --target=amdgpu:$(GPU_ARCH) --format=amdgpu-hsaco $(loom_input) --output=$@
	@if [ "$(AUDIT_ISA)" = "1" ]; then $(PYTHON) audit_isa.py $@ --strict; fi

$(BUILD)/dsv41_idx_loom.hsaco: kernels/dsv41_idx_loom.loom | $(BUILD)
	$(loom_prepare)
	LOOM_TARGET_VGPR_CEILING=192 LOOM_RA_WIDE_FIRST=1 $(LOOM_COMP) --target=amdgpu:$(GPU_ARCH) --format=amdgpu-hsaco $(loom_input) --output=$@
	@if [ "$(AUDIT_ISA)" = "1" ]; then $(PYTHON) audit_isa.py $@ --strict; fi

$(BUILD)/%.hsaco: kernels/%.loom | $(BUILD)
	$(loom_prepare)
	$(LOOM_COMP) --target=amdgpu:$(GPU_ARCH) --format=amdgpu-hsaco $(loom_input) --output=$@
	@if [ "$(AUDIT_ISA)" = "1" ]; then $(PYTHON) audit_isa.py $@; fi

$(BUILD)/dsv41_ops.hsaco: kernels/dsv41_kernels_ops.hip | $(BUILD)
	$(HIPCC) $(HIP_FLAGS) -o $@.bundle $<
	$(BUNDLER) -type=o -targets=hipv4-amdgcn-amd-amdhsa--$(GPU_ARCH) -input=$@.bundle -output=$@ -unbundle
	rm -f $@.bundle
	@if [ "$(AUDIT_ISA)" = "1" ]; then $(PYTHON) audit_isa.py $@; fi

$(BUILD)/dsv41_attn_opt.hsaco: kernels/dsv41_attn_opt.hip | $(BUILD)
	$(HIPCC) $(HIP_FLAGS) -o $@.bundle $<
	$(BUNDLER) -type=o -targets=hipv4-amdgcn-amd-amdhsa--$(GPU_ARCH) -input=$@.bundle -output=$@ -unbundle
	rm -f $@.bundle
	@if [ "$(AUDIT_ISA)" = "1" ]; then $(PYTHON) audit_isa.py $@; fi

$(BUILD)/dsv41_tree_attn.hsaco: kernels/dsv41_tree_attn.hip | $(BUILD)
	$(HIPCC) $(HIP_FLAGS) -o $@.bundle $<
	$(BUNDLER) -type=o -targets=hipv4-amdgcn-amd-amdhsa--$(GPU_ARCH) -input=$@.bundle -output=$@ -unbundle
	rm -f $@.bundle
	@if [ "$(AUDIT_ISA)" = "1" ]; then $(PYTHON) audit_isa.py $@; fi

$(BUILD)/dsv41_vision.hsaco: kernels/dsv41_vision.hip | $(BUILD)
	$(HIPCC) $(HIP_FLAGS) -o $@.bundle $<
	$(BUNDLER) -type=o -targets=hipv4-amdgcn-amd-amdhsa--$(GPU_ARCH) -input=$@.bundle -output=$@ -unbundle
	rm -f $@.bundle
	@if [ "$(AUDIT_ISA)" = "1" ]; then $(PYTHON) audit_isa.py $@; fi

$(BUILD)/%.xdna: kernels/xdna/%.loom | $(BUILD)
	$(LOOM_COMP) --target=$(XDNA_TARGET) $< --output=$@

loom-hsaco: $(LOOM_HSACOS)
hip-hsaco: $(HIP_HSACOS)
hsaco: $(ALL_HSACOS)
xdna: $(XDNA_BINS)
server: $(BUILD)/dsv41-loom-serve
tools: $(BUILD)/convert_engram_fp8_to_lm4 $(BUILD)/dsv41-repack-htr

tests: \
	$(BUILD)/test_hrx_ops_abi \
	$(BUILD)/test_dsv41_indexer \
	$(BUILD)/test_engram_lm4 \
	$(BUILD)/test_engram_lru_bench \
	$(BUILD)/test_htr_w11_fp64 \
	$(BUILD)/test_htr_w11_perf \
	$(BUILD)/test_dsv41_e2e_phase1 \
	$(BUILD)/test_dsv41_batch_graph \
	$(BUILD)/test_dsv41_verify_batch \
	$(BUILD)/test_dsv41_server \
	$(BUILD)/test_dsv41_vision \
	$(BUILD)/test_prefill_rope_batch \
	$(BUILD)/bench_prefill_depths \
	$(BUILD)/test_prefix_cache_disk \
	$(BUILD)/bench_decode

$(BUILD)/dsv41-loom-serve: $(BUILD)/main.o $(RT_OBJS) $(SRV_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(SRV_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_hrx_ops_abi: tests/test_hrx_ops_abi.cpp $(BUILD)/hrx_ctx.o $(BUILD)/dsv41_ops_hrx.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/hrx_ctx.o $(BUILD)/dsv41_ops_hrx.o $(LDFLAGS) -o $@

$(BUILD)/test_dsv41_indexer: tests/test_dsv41_indexer.cpp $(BUILD)/hrx_ctx.o $(BUILD)/dsv41_ops_hrx.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/hrx_ctx.o $(BUILD)/dsv41_ops_hrx.o $(LDFLAGS) -o $@

$(BUILD)/test_engram_lm4: tests/test_engram_lm4.cpp $(BUILD)/engram.o $(BUILD)/safetensors.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/engram.o $(BUILD)/safetensors.o -lpthread -lm -o $@

$(BUILD)/test_engram_lru_bench: tests/test_engram_lru_bench.cpp $(BUILD)/engram.o $(BUILD)/safetensors.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/engram.o $(BUILD)/safetensors.o -lpthread -lm -o $@

$(BUILD)/test_htr_w11_fp64: tests/test_htr_w11_fp64.cpp $(BUILD)/hrx_ctx.o $(BUILD)/safetensors.o $(BUILD)/htr_w11_kernels.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/hrx_ctx.o $(BUILD)/safetensors.o $(BUILD)/htr_w11_kernels.o $(LDFLAGS) -o $@

$(BUILD)/test_htr_w11_perf: tests/test_htr_w11_perf.cpp $(BUILD)/hrx_ctx.o $(BUILD)/safetensors.o $(BUILD)/htr_w11_kernels.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/hrx_ctx.o $(BUILD)/safetensors.o $(BUILD)/htr_w11_kernels.o $(LDFLAGS) -o $@

$(BUILD)/test_dsv41_e2e_phase1: tests/test_dsv41_e2e_phase1.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_dsv41_batch_graph: tests/test_dsv41_batch_graph.cpp tests/verify_passages.hpp $(BUILD)/dsv41_tokenizer.o $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -fno-access-control $< $(BUILD)/dsv41_tokenizer.o $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_dsv41_verify_batch: tests/test_dsv41_verify_batch.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_dsv41_server: tests/test_dsv41_server.cpp $(SRV_OBJS) $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(SRV_OBJS) $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/convert_engram_fp8_to_lm4: tools/convert_engram_fp8_to_lm4.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -pthread $< -lpthread -lm -o $@

$(BUILD)/bench_decode: tests/bench_decode.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_prefix_cache_disk: tests/test_prefix_cache_disk.cpp $(BUILD)/prefix_cache.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(BUILD)/bench_prefill_depths: tests/bench_prefill_depths.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_dsv41_prefill_ops: tests/test_dsv41_prefill_ops.cpp $(BUILD)/hrx_ctx.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/hrx_ctx.o $(LDFLAGS) -o $@

$(BUILD)/test_dsv41_npu_shared: tests/test_dsv41_npu_shared.cpp $(BUILD)/hrx_ctx.o $(BUILD)/safetensors.o $(BUILD)/htr_w11_kernels.o $(BUILD)/dsv41_ops_hrx.o $(BUILD)/dsv41_weights.o $(BUILD)/dsv41_npu_shared.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/hrx_ctx.o $(BUILD)/safetensors.o $(BUILD)/htr_w11_kernels.o $(BUILD)/dsv41_ops_hrx.o $(BUILD)/dsv41_weights.o $(BUILD)/dsv41_npu_shared.o $(LDFLAGS) -o $@

$(BUILD)/test_dsv41_vision: tests/test_dsv41_vision.cpp $(BUILD)/hrx_ctx.o $(BUILD)/safetensors.o $(BUILD)/dsv41_ops_hrx.o $(BUILD)/dsv41_vision.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/hrx_ctx.o $(BUILD)/safetensors.o $(BUILD)/dsv41_ops_hrx.o $(BUILD)/dsv41_vision.o $(LDFLAGS) -o $@

$(BUILD)/test_prefill_rope_batch: tests/test_prefill_rope_batch.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_prefill_batch_repro: tests/test_prefill_batch_repro.cpp $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(RT_OBJS) $(LDFLAGS) -o $@

$(BUILD)/test_decode_attn_win_base: tests/test_decode_attn_win_base.cpp $(BUILD)/hrx_ctx.o $(BUILD)/dsv41_ops_hrx.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $< $(BUILD)/hrx_ctx.o $(BUILD)/dsv41_ops_hrx.o $(LDFLAGS) -o $@

# Prebuilt package. It keeps the build/ layout, so the README commands work
# unchanged from the unpacked directory. The server finds libhrx.so next to itself.
VERSION     := $(shell cat VERSION)
DIST_NAME   := HTR-Loom-Serve-DeepSeek-v$(VERSION)-linux-x86_64-$(GPU_ARCH)
DIST_DIR    := dist/$(DIST_NAME)
HRX_EXT     := $(HRX_ROOT)/bazel-$(notdir $(realpath $(HRX_ROOT)))/external

dist: all xdna $(BUILD)/engram_meta.bin
	rm -rf $(DIST_DIR) && mkdir -p $(DIST_DIR)/build $(DIST_DIR)/licenses
	$(CXX) $(CXXFLAGS) -s $(BUILD)/main.o $(RT_OBJS) $(SRV_OBJS) -L$(HRX_LIB) -Wl,-rpath,'$$ORIGIN' -lhrx -lpthread -lm -o $(DIST_DIR)/build/dsv41-loom-serve
	$(CXX) $(CXXFLAGS) -s tools/dsv41_repack_htr.cpp $(BUILD)/safetensors.o -lpthread -lm -o $(DIST_DIR)/build/dsv41-repack-htr
	install -m 755 $(HRX_LIB)/libhrx.so $(DIST_DIR)/build/
	install -m 644 $(ALL_HSACOS) $(XDNA_BINS) $(BUILD)/engram_meta.bin $(DIST_DIR)/build/
	install -m 644 README.md CHANGELOG.md LICENSE VERSION $(DIST_DIR)/
	install -m 644 $(HRX_ROOT)/LICENSE $(DIST_DIR)/licenses/LICENSE.hrx-system
	install -m 644 $(HRX_EXT)/+http_archive+libbacktrace/LICENSE $(DIST_DIR)/licenses/LICENSE.libbacktrace
	{ echo "server $$(git rev-parse HEAD)"; echo "hrx-system $$(git -C $(HRX_ROOT) rev-parse HEAD)"; } > $(DIST_DIR)/BUILD_INFO
	cd $(DIST_DIR) && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs sha256sum > SHA256SUMS
	tar --sort=name --owner=0 --group=0 --numeric-owner --mtime=@$$(git log -1 --format=%ct) -C dist -c $(DIST_NAME) | gzip -9n > dist/$(DIST_NAME).tar.gz
	cd dist && sha256sum $(DIST_NAME).tar.gz > $(DIST_NAME).tar.gz.sha256

clean:
	rm -rf $(BUILD)

-include $(wildcard $(BUILD)/*.d)

$(BUILD)/dsv41-repack-htr: tools/dsv41_repack_htr.cpp $(BUILD)/safetensors.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ -lpthread -lm -o $@

$(BUILD)/test_htr_expert_cache: tests/test_htr_expert_cache.cpp $(BUILD)/hrx_ctx.o $(BUILD)/safetensors.o $(BUILD)/htr_w11_kernels.o $(BUILD)/htr_expert_cache.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/test_k3p_kernels: tests/test_k3p_kernels.cpp $(BUILD)/hrx_ctx.o $(BUILD)/safetensors.o $(BUILD)/htr_w11_kernels.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/test_phase3b_hardening: tests/test_phase3b_hardening.cpp $(BUILD)/dsv41_tokenizer.o $(BUILD)/dsv41_http_server.o $(BUILD)/dsv41_vision.o $(BUILD)/dsv41_ops_hrx.o $(BUILD)/hrx_ctx.o $(BUILD)/safetensors.o | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/test_e2e_3125bpw: tests/test_e2e_3125bpw.cpp $(BUILD)/dsv41_tokenizer.o $(RT_OBJS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/test_dsv41_crystal_wiring: tests/test_dsv41_crystal_wiring.cpp src/dsv41_mode_b1_ext.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) tests/test_dsv41_crystal_wiring.cpp -lpthread -lm -o $@
