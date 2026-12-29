#pragma once

#include <cstddef>
#include <cstdint>
#include <array>
#include <initializer_list>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include <hrx_runtime.h>

namespace htr {

void hrx_check(hrx_status_t st, const char* expr, const char* file, int line);
#define HRX_CHECK(expr) ::htr::hrx_check((expr), #expr, __FILE__, __LINE__)

class HrxBuffer {
 public:
  HrxBuffer() = default;
  HrxBuffer(hrx_buffer_t buf, size_t size, void* mapped, bool host_visible,
            size_t base_offset = 0, bool is_slice = false)
      : buf_(buf), size_(size), mapped_(mapped), host_visible_(host_visible),
        base_offset_(base_offset), is_slice_(is_slice) {}
  ~HrxBuffer();

  HrxBuffer(const HrxBuffer&) = delete;
  HrxBuffer& operator=(const HrxBuffer&) = delete;
  HrxBuffer(HrxBuffer&& o) noexcept;
  HrxBuffer& operator=(HrxBuffer&& o) noexcept;

  hrx_buffer_t handle() const { return buf_; }
  size_t size() const { return size_; }
  void* host_ptr() const { return mapped_; }
  bool host_visible() const { return host_visible_; }
  explicit operator bool() const { return buf_ != nullptr; }

  size_t base_offset() const { return base_offset_; }
  bool is_slice() const { return is_slice_; }

  hrx_buffer_ref_t ref(size_t offset = 0, size_t length = 0) const {
    return hrx_buffer_ref_t{buf_, base_offset_ + offset, length ? length : (size_ - offset)};
  }

  // Zero-copy retained alias slice inside a larger HrxBuffer (arena or weight slab).
  HrxBuffer alias_slice(size_t offset, size_t length) const;

  void reset();

 private:
  hrx_buffer_t buf_ = nullptr;
  size_t size_ = 0;
  void* mapped_ = nullptr;
  bool host_visible_ = false;
  size_t base_offset_ = 0;
  bool is_slice_ = false;
};

struct HrxKernelExport {
  uint32_t ordinal = 0;
  hrx_executable_export_info_t info{};
};

class HrxModule {
 public:
  HrxModule() = default;
  HrxModule(hrx_executable_t exec, std::string path);
  ~HrxModule();

  HrxModule(const HrxModule&) = delete;
  HrxModule& operator=(const HrxModule&) = delete;
  HrxModule(HrxModule&& o) noexcept;
  HrxModule& operator=(HrxModule&& o) noexcept;

  hrx_executable_t handle() const { return exec_; }
  const std::string& path() const { return path_; }
  const HrxKernelExport& get_export(const std::string& name) const;
  std::vector<std::string> list_exports() const;

  void reset();

 private:
  hrx_executable_t exec_ = nullptr;
  std::string path_;
  std::unordered_map<std::string, HrxKernelExport> exports_;
};

class HrxGraph {
 public:
  HrxGraph() = default;
  ~HrxGraph();
  HrxGraph(const HrxGraph&) = delete;
  HrxGraph& operator=(const HrxGraph&) = delete;
  HrxGraph(HrxGraph&& o) noexcept;
  HrxGraph& operator=(HrxGraph&& o) noexcept;

  void reset();
  bool ready() const { return exec_ != nullptr; }
  hrx_graph_exec_t exec_handle() const { return exec_; }

  void begin(hrx_device_t device);
  // Adds a kernel node depending on the current DAG frontier.
  void add_kernel(const HrxModule& mod, const std::string& kernel_name,
                              uint32_t gx, uint32_t gy, uint32_t gz,
                              const hrx_buffer_ref_t* bindings, size_t binding_count,
                              const void* constants = nullptr, size_t constants_size = 0,
                              uint32_t wx = 0, uint32_t wy = 0, uint32_t wz = 0);
  // Lanes run side by side. Between lanes_begin and lanes_end each kernel waits only for the one before it in its own
  // lane, and a lane's first kernel for the lanes named in `after`. Kernels that can run together are placed together.
  // Lanes must not share scratch memory.
  void lanes_begin();
  void lane(int id, std::initializer_list<int> after = {});
  void lanes_end();

  void instantiate(hrx_queue_t queue);
  void launch(hrx_stream_t stream) const;

 private:
  struct Pending {
    const HrxModule* mod;
    std::string name;
    std::array<uint32_t, 6> size;
    std::vector<hrx_buffer_ref_t> bindings;
    std::vector<uint8_t> constants;
    std::vector<int> deps;  // indices into pending_
    int level;
  };
  struct Lane {
    int last = -1;
    std::vector<int> after;
  };
  hrx_graph_t graph_ = nullptr;
  hrx_graph_exec_t exec_ = nullptr;
  std::vector<hrx_graph_node_t> frontier_;
  bool in_lanes_ = false;
  int lane_ = 0;
  std::map<int, Lane> lanes_;
  std::vector<Pending> pending_;
};

struct HrxOptions {
  bool enable_npu = false;
  std::string gpu_uri = "amdgpu://0";
  std::string npu_uri = "xdna://0?columns=8";
};

class HrxContext {
 public:
  using Options = HrxOptions;

  static HrxContext create(const Options& opts = Options{});
  ~HrxContext();

  HrxContext(const HrxContext&) = delete;
  HrxContext& operator=(const HrxContext&) = delete;
  HrxContext(HrxContext&& o) noexcept;
  HrxContext& operator=(HrxContext&& o) noexcept;

  hrx_device_t gpu() const { return gpu_; }
  hrx_device_t npu() const { return npu_; }
  bool has_npu() const { return npu_ != nullptr && npu_stream_ != nullptr; }
  hrx_queue_t compute_queue() const { return compute_q_; }
  hrx_queue_t transfer_queue() const { return transfer_q_; }
  hrx_stream_t stream() const { return stream_; }
  hrx_queue_t npu_queue() const { return npu_q_; }
  hrx_stream_t npu_stream() const { return npu_stream_; }

  const std::string& gpu_name() const { return gpu_name_; }
  const std::string& gpu_arch() const { return gpu_arch_; }
  const std::string& npu_name() const { return npu_name_; }
  const std::string& npu_arch() const { return npu_arch_; }
  uint32_t compute_units() const { return compute_units_; }
  uint64_t total_memory_bytes() const { return total_mem_bytes_; }

  // Allocate GPU-accessible UMA buffer (host_visible=true maps persistent CPU pointer).
  HrxBuffer alloc_buffer(size_t bytes, bool host_visible = true,
                         bool host_cached = false) const;
  // Import caller-owned page-aligned memory (e.g., MAP_HUGETLB / MADV_HUGEPAGE slab).
  HrxBuffer import_buffer(void* host_ptr, size_t bytes, bool host_cached = true) const;

  // Synchronous transfers via transfer queue.
  void copy_h2d(const void* src, const HrxBuffer& dst, size_t dst_offset,
                size_t bytes) const;
  void copy_d2h(const HrxBuffer& src, size_t src_offset, void* dst,
                size_t bytes) const;
  void copy_d2d(const HrxBuffer& src, size_t src_offset, const HrxBuffer& dst,
                size_t dst_offset, size_t bytes) const;

  // Allocate zero-copy GPU+NPU shared UMA buffer (falls back to GPU UMA when NPU disabled).
  HrxBuffer alloc_shared_buffer(size_t bytes) const;

  // Load .hsaco compiled by loom-compile --format=amdgpu-hsaco, or .xdna for AIE2P NPU.
  HrxModule load_hsaco(const std::string& path) const;
  HrxModule load_xdna(const std::string& path) const;

  // Dispatch on NPU stream + zero-CPU-sync GPU<->NPU timeline semaphore handoff.
  void dispatch_npu(const HrxModule& mod, const std::string& kernel_name,
                    uint32_t gx, uint32_t gy, uint32_t gz,
                    const hrx_buffer_ref_t* bindings, size_t binding_count,
                    const void* constants = nullptr, size_t constants_size = 0) const;
  void gpu_to_npu_handoff() const;
  void npu_to_gpu_handoff() const;
  void flush_npu() const;
  void sync_npu() const;

  // Optional 2nd hardware GPU compute queue for concurrent kernel overlap.
  bool has_q2() const { return stream2_ != nullptr; }
  void dispatch_q2(const HrxModule& mod, const std::string& kernel_name,
                   uint32_t gx, uint32_t gy, uint32_t gz,
                   const hrx_buffer_ref_t* bindings, size_t binding_count,
                   const void* constants = nullptr, size_t constants_size = 0,
                   uint32_t wx = 0, uint32_t wy = 0, uint32_t wz = 0) const;
  void gpu_to_q2_handoff() const;
  void q2_to_gpu_handoff() const;
  void npu_to_q2_handoff() const;
  void q2_to_npu_handoff() const;
  void flush_q2() const;
  void sync_q2() const;

  // Dispatch a Loom kernel export on the default stream.
  void dispatch(const HrxModule& mod, const std::string& kernel_name,
                uint32_t gx, uint32_t gy, uint32_t gz,
                const hrx_buffer_ref_t* bindings, size_t binding_count,
                const void* constants = nullptr, size_t constants_size = 0,
                uint32_t wx = 0, uint32_t wy = 0, uint32_t wz = 0) const;

  void set_capture_graph(HrxGraph* g) const { capture_graph_ = g; }
  bool capturing_graph() const { return capture_graph_ != nullptr; }
  void graph_lanes_begin() const { if (capture_graph_) capture_graph_->lanes_begin(); }
  void graph_lane(int id, std::initializer_list<int> after = {}) const { if (capture_graph_) capture_graph_->lane(id, after); }
  void graph_lanes_end() const { if (capture_graph_) capture_graph_->lanes_end(); }
  void barrier() const;
  void flush() const;
  // Submits queued work every n dispatches (0 = only when asked), so the GPU starts while the CPU still queues the rest.
  void set_flush_every(int n) const { flush_every_ = n; since_flush_ = 0; }
  void sync() const;

  // Hardware GPU event timing (milliseconds between record_start and record_stop).
  hrx_event_t create_event(bool timed = true) const;
  void record_event(hrx_event_t ev) const;
  void sync_event(hrx_event_t ev, uint32_t wait_flags = HRX_WAIT_FLAG_NONE) const;
  float elapsed_ms(hrx_event_t start, hrx_event_t stop) const;

  // Opt-in hardware GPU timestamp profiler (zero overhead when inactive).
  void xray_begin() const;
  void xray_report(const char* tag) const;

 private:
  HrxContext() = default;
  void release();

  hrx_device_group_t group_ = nullptr;
  hrx_device_t gpu_ = nullptr;
  hrx_device_t npu_ = nullptr;
  hrx_queue_t compute_q_ = nullptr;
  hrx_queue_t transfer_q_ = nullptr;
  hrx_stream_t stream_ = nullptr;
  hrx_queue_t compute_q2_ = nullptr;
  hrx_stream_t stream2_ = nullptr;
  hrx_queue_t npu_q_ = nullptr;
  hrx_stream_t npu_stream_ = nullptr;
  hrx_mem_pool_t shared_pool_ = nullptr;
  std::string gpu_name_;
  std::string gpu_arch_;
  std::string npu_name_;
  std::string npu_arch_;
  uint32_t compute_units_ = 0;
  uint64_t total_mem_bytes_ = 0;
  mutable HrxGraph* capture_graph_ = nullptr;
  mutable int flush_every_ = 0;
  mutable int since_flush_ = 0;
  struct XrayRec {
    std::string name;
    uint32_t gx, gy, gz;
    hrx_event_t ev0, ev1;
  };
  mutable bool xray_active_ = false;
  mutable std::vector<XrayRec> xray_recs_;
};

}  // namespace htr
