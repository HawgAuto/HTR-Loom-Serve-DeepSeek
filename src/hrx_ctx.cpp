#include <numeric>
#include <algorithm>
#include <cstdio>
#include <map>
#include "hrx_ctx.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace htr {

void hrx_check(hrx_status_t st, const char* expr, const char* file, int line) {
  if (hrx_status_is_ok(st)) return;
  char* msg = nullptr;
  size_t len = 0;
  hrx_status_to_string(st, &msg, &len);
  std::string s = msg ? std::string(msg, len) : "unknown hrx error";
  if (msg) hrx_status_free_message(msg);
  hrx_status_ignore(st);
  std::fprintf(stderr, "[HRX ERROR] %s:%d: %s -> %s\n", file, line, expr,
               s.c_str());
  throw std::runtime_error("HRX error in " + std::string(expr) + ": " + s);
}

// ---- HrxBuffer ----
HrxBuffer::~HrxBuffer() { reset(); }

HrxBuffer::HrxBuffer(HrxBuffer&& o) noexcept
    : buf_(o.buf_), size_(o.size_), mapped_(o.mapped_), host_visible_(o.host_visible_),
      base_offset_(o.base_offset_), is_slice_(o.is_slice_) {
  o.buf_ = nullptr;
  o.size_ = 0;
  o.mapped_ = nullptr;
  o.host_visible_ = false;
  o.base_offset_ = 0;
  o.is_slice_ = false;
}

HrxBuffer& HrxBuffer::operator=(HrxBuffer&& o) noexcept {
  if (this != &o) {
    reset();
    buf_ = o.buf_;
    size_ = o.size_;
    mapped_ = o.mapped_;
    host_visible_ = o.host_visible_;
    base_offset_ = o.base_offset_;
    is_slice_ = o.is_slice_;
    o.buf_ = nullptr;
    o.size_ = 0;
    o.mapped_ = nullptr;
    o.host_visible_ = false;
    o.base_offset_ = 0;
    o.is_slice_ = false;
  }
  return *this;
}

HrxBuffer HrxBuffer::alias_slice(size_t offset, size_t length) const {
  if (!buf_ || offset > size_ || length > size_ - offset) {
    throw std::runtime_error("HrxBuffer::alias_slice: out of bounds");
  }
  hrx_buffer_retain(buf_);
  void* ptr = mapped_ ? (static_cast<uint8_t*>(mapped_) + offset) : nullptr;
  return HrxBuffer(buf_, length, ptr, host_visible_, base_offset_ + offset, /*is_slice=*/true);
}

void HrxBuffer::reset() {
  if (mapped_ && buf_ && !is_slice_) {
    hrx_status_ignore(hrx_buffer_unmap(buf_));
  }
  mapped_ = nullptr;
  if (buf_) {
    hrx_buffer_release(buf_);
    buf_ = nullptr;
  }
  size_ = 0;
  host_visible_ = false;
  base_offset_ = 0;
  is_slice_ = false;
}

// ---- HrxModule ----
HrxModule::HrxModule(hrx_executable_t exec, std::string path)
    : exec_(exec), path_(std::move(path)) {
  size_t count = 0;
  HRX_CHECK(hrx_executable_export_count(exec_, &count));
  for (uint32_t i = 0; i < static_cast<uint32_t>(count); ++i) {
    hrx_executable_export_info_t info{};
    HRX_CHECK(hrx_executable_export_info(exec_, i, &info));
    if (info.name) {
      exports_.emplace(info.name, HrxKernelExport{i, info});
    }
  }
}

HrxModule::~HrxModule() { reset(); }

HrxModule::HrxModule(HrxModule&& o) noexcept
    : exec_(o.exec_), path_(std::move(o.path_)), exports_(std::move(o.exports_)) {
  o.exec_ = nullptr;
}

HrxModule& HrxModule::operator=(HrxModule&& o) noexcept {
  if (this != &o) {
    reset();
    exec_ = o.exec_;
    path_ = std::move(o.path_);
    exports_ = std::move(o.exports_);
    o.exec_ = nullptr;
  }
  return *this;
}

const HrxKernelExport& HrxModule::get_export(const std::string& name) const {
  auto it = exports_.find(name);
  if (it == exports_.end()) {
    throw std::runtime_error("Kernel export '" + name + "' not found in " + path_);
  }
  return it->second;
}

std::vector<std::string> HrxModule::list_exports() const {
  std::vector<std::string> names;
  names.reserve(exports_.size());
  for (const auto& kv : exports_) names.push_back(kv.first);
  return names;
}

void HrxModule::reset() {
  if (exec_) {
    hrx_executable_release(exec_);
    exec_ = nullptr;
  }
  exports_.clear();
}

// ---- HrxGraph ----
HrxGraph::~HrxGraph() { reset(); }

HrxGraph::HrxGraph(HrxGraph&& o) noexcept
    : graph_(o.graph_), exec_(o.exec_), frontier_(std::move(o.frontier_)) {
  o.graph_ = nullptr;
  o.exec_ = nullptr;
}

HrxGraph& HrxGraph::operator=(HrxGraph&& o) noexcept {
  if (this != &o) {
    reset();
    graph_ = o.graph_;
    exec_ = o.exec_;
    frontier_ = std::move(o.frontier_);
    o.graph_ = nullptr;
    o.exec_ = nullptr;
  }
  return *this;
}

void HrxGraph::reset() {
  if (exec_) {
    hrx_graph_exec_release(exec_);
    exec_ = nullptr;
  }
  if (graph_) {
    hrx_graph_release(graph_);
    graph_ = nullptr;
  }
  frontier_.clear();
}

void HrxGraph::begin(hrx_device_t device) {
  reset();
  HRX_CHECK(hrx_graph_create(device, 0, &graph_));
}

void HrxGraph::add_kernel(
    const HrxModule& mod, const std::string& kernel_name,
    uint32_t gx, uint32_t gy, uint32_t gz,
    const hrx_buffer_ref_t* bindings, size_t binding_count,
    const void* constants, size_t constants_size,
    uint32_t wx, uint32_t wy, uint32_t wz) {
  if (in_lanes_) {
    Pending p{&mod, kernel_name, {gx, gy, gz, wx, wy, wz}, {bindings, bindings + binding_count}, {}, {}, 0};
    const auto* cb = static_cast<const uint8_t*>(constants);
    if (cb) p.constants.assign(cb, cb + constants_size);
    Lane& ln = lanes_[lane_];
    if (ln.last >= 0) {
      p.deps.push_back(ln.last);
    } else {
      for (int a : ln.after) {
        if (lanes_[a].last >= 0) p.deps.push_back(lanes_[a].last);
      }
    }
    for (int d : p.deps) p.level = std::max(p.level, pending_[static_cast<size_t>(d)].level + 1);
    ln.last = static_cast<int>(pending_.size());
    pending_.push_back(std::move(p));
    return;
  }
  const HrxKernelExport& exp = mod.get_export(kernel_name);
  hrx_graph_kernel_node_attrs_t attrs{
      .executable = mod.handle(),
      .export_ordinal = exp.ordinal,
      .config = {
          .workgroup_count = {gx, gy, gz},
          .workgroup_size = {
              wx ? wx : (exp.info.workgroup_size[0] ? exp.info.workgroup_size[0] : 256u),
              wy ? wy : (exp.info.workgroup_size[1] ? exp.info.workgroup_size[1] : 1u),
              wz ? wz : (exp.info.workgroup_size[2] ? exp.info.workgroup_size[2] : 1u),
          },
      },
      .constants = constants,
      .constants_size = constants_size,
      .bindings = bindings,
      .binding_count = binding_count,
      .flags = HRX_DISPATCH_FLAG_NONE,
  };
  hrx_graph_node_t node = nullptr;
  HRX_CHECK(hrx_graph_add_kernel_node(
      graph_, frontier_.empty() ? nullptr : frontier_.data(),
      static_cast<uint32_t>(frontier_.size()), &attrs, &node));
  frontier_.clear();
  frontier_.push_back(node);
}

void HrxGraph::lanes_begin() {
  in_lanes_ = true;
  lane_ = 0;
  lanes_.clear();
  pending_.clear();
}

void HrxGraph::lane(int id, std::initializer_list<int> after) {
  if (!in_lanes_) return;
  lane_ = id;
  if (after.size()) lanes_[id].after.assign(after);
}

void HrxGraph::lanes_end() {
  if (!in_lanes_) return;
  in_lanes_ = false;
  // The recorder puts a barrier before a kernel whose inputs came after the last barrier, so kernels of one level
  // must be recorded next to each other to run together.
  std::vector<int> order(pending_.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    return pending_[static_cast<size_t>(a)].level < pending_[static_cast<size_t>(b)].level;
  });
  const std::vector<hrx_graph_node_t> before = frontier_;
  std::vector<hrx_graph_node_t> node(pending_.size());
  for (int i : order) {
    const Pending& p = pending_[static_cast<size_t>(i)];
    if (p.deps.empty()) {
      frontier_ = before;
    } else {
      frontier_.clear();
      for (int d : p.deps) frontier_.push_back(node[static_cast<size_t>(d)]);
    }
    add_kernel(*p.mod, p.name, p.size[0], p.size[1], p.size[2], p.bindings.data(), p.bindings.size(),
               p.constants.empty() ? nullptr : p.constants.data(), p.constants.size(), p.size[3], p.size[4], p.size[5]);
    node[static_cast<size_t>(i)] = frontier_.back();
  }
  frontier_ = before;
  if (!pending_.empty()) {
    frontier_.clear();
    std::vector<bool> used(pending_.size());
    for (const Pending& p : pending_) for (int d : p.deps) used[static_cast<size_t>(d)] = true;
    for (size_t i = 0; i < pending_.size(); ++i) if (!used[i]) frontier_.push_back(node[i]);
  }
  lanes_.clear();
  pending_.clear();
}

void HrxGraph::instantiate(hrx_queue_t queue) {
  HRX_CHECK(hrx_graph_instantiate(graph_, queue, 0, &exec_));
}

void HrxGraph::launch(hrx_stream_t stream) const {
  HRX_CHECK(hrx_graph_exec_launch(exec_, stream));
}

// ---- HrxContext ----
HrxContext HrxContext::create(const Options& opts) {
  HrxContext ctx;
  hrx_runtime_t rt = nullptr;
  HRX_CHECK(hrx_runtime_create(nullptr, hrx_host_allocator_system(), &rt));

  std::vector<hrx_device_create_params_t> params;
  params.push_back(hrx_device_create_params_t{
      .uri = opts.gpu_uri.c_str(),
      .completion_wait_flags = HRX_WAIT_FLAG_YIELD,
  });
  if (opts.enable_npu) {
    params.push_back(hrx_device_create_params_t{
        .uri = opts.npu_uri.c_str(),
        .completion_wait_flags = HRX_WAIT_FLAG_YIELD,
    });
  }
  hrx_status_t st = hrx_device_group_create(
      rt, static_cast<uint32_t>(params.size()), params.data(), &ctx.group_);
  hrx_runtime_release(rt);
  HRX_CHECK(st);

  ctx.gpu_ = hrx_device_group_get_device(ctx.group_, 0);
  if (opts.enable_npu) {
    ctx.npu_ = hrx_device_group_get_device(ctx.group_, 1);
    uint32_t nq = hrx_device_queue_family_count(ctx.npu_);
    for (uint32_t i = 0; i < nq; ++i) {
      hrx_queue_family_info_t fam{};
      HRX_CHECK(hrx_device_query_queue_family(ctx.npu_, i, &fam));
      if (!fam.provisioned_queue_count) continue;
      if (!ctx.npu_q_ && (fam.roles & HRX_QUEUE_ROLE_DISPATCH)) {
        ctx.npu_q_ = hrx_device_get_queue(ctx.npu_, i, 0);
      }
    }
    if (!ctx.npu_q_) {
      throw std::runtime_error("No provisioned XDNA NPU dispatch queue found");
    }
    HRX_CHECK(hrx_stream_create(ctx.npu_q_, 0, &ctx.npu_stream_));
    char nbuf[128] = {};
    if (hrx_status_is_ok(hrx_device_get_property(
            ctx.npu_, HRX_DEVICE_PROPERTY_NAME, nbuf, sizeof(nbuf)))) {
      ctx.npu_name_ = nbuf;
    }
    std::memset(nbuf, 0, sizeof(nbuf));
    if (hrx_status_is_ok(hrx_device_get_property(
            ctx.npu_, HRX_DEVICE_PROPERTY_ARCHITECTURE, nbuf, sizeof(nbuf)))) {
      ctx.npu_arch_ = nbuf;
    }
    if (ctx.npu_arch_.empty()) ctx.npu_arch_ = "amd.xdna.strix_halo.17f0_11";
  }

  uint32_t qcount = hrx_device_queue_family_count(ctx.gpu_);
  for (uint32_t i = 0; i < qcount; ++i) {
    hrx_queue_family_info_t fam{};
    HRX_CHECK(hrx_device_query_queue_family(ctx.gpu_, i, &fam));
    if (!fam.provisioned_queue_count) continue;
    if (!ctx.transfer_q_ && (fam.roles & HRX_QUEUE_ROLE_TRANSFER)) {
      ctx.transfer_q_ = hrx_device_get_queue(ctx.gpu_, i, 0);
    }
    if (!ctx.compute_q_ && (fam.roles & HRX_QUEUE_ROLE_DISPATCH) &&
        (fam.roles & HRX_QUEUE_ROLE_TRANSFER)) {
      ctx.compute_q_ = hrx_device_get_queue(ctx.gpu_, i, 0);
      if (fam.provisioned_queue_count >= 2) {
        ctx.compute_q2_ = hrx_device_get_queue(ctx.gpu_, i, 1);
      }
    }
  }
  if (!ctx.compute_q_) {
    throw std::runtime_error("No provisioned GPU compute queue found");
  }
  if (!ctx.transfer_q_) ctx.transfer_q_ = ctx.compute_q_;
  HRX_CHECK(hrx_stream_create(ctx.compute_q_, 0, &ctx.stream_));
  if (ctx.compute_q2_) {
    HRX_CHECK(hrx_stream_create(ctx.compute_q2_, 0, &ctx.stream2_));
  }
  if (ctx.npu_ && ctx.npu_q_) {
    hrx_pool_family_access_t fams[2] = {};
    fams[0].device = ctx.gpu_;
    fams[0].family_ordinal = hrx_queue_get_family_ordinal(ctx.compute_q_);
    fams[0].usage = HRX_BUFFER_USAGE_DEFAULT;
    fams[1].device = ctx.npu_;
    fams[1].family_ordinal = hrx_queue_get_family_ordinal(ctx.npu_q_);
    fams[1].usage = HRX_BUFFER_USAGE_DEFAULT;
    hrx_pool_scope_t scope = {};
    scope.family_count = 2;
    scope.families = fams;
    scope.host.access = HRX_MEMORY_ACCESS_ALL;
    scope.host.modes = HRX_MAPPING_MODE_PERSISTENT | HRX_MAPPING_MODE_SCOPED;
    scope.host.properties = HRX_HOST_MEMORY_PROPERTY_READ_CACHED | HRX_HOST_MEMORY_PROPERTY_WRITE_BACK;
    hrx_status_t pst = hrx_slab_pool_create(ctx.group_, scope, nullptr, &ctx.shared_pool_);
    if (!hrx_status_is_ok(pst)) {
      hrx_status_ignore(pst);
      // Fallback: scoped host access without persistent requirement
      scope.host.modes = HRX_MAPPING_MODE_SCOPED;
      HRX_CHECK(hrx_slab_pool_create(ctx.group_, scope, nullptr, &ctx.shared_pool_));
    }
  }

  char buf[128] = {};
  if (hrx_status_is_ok(hrx_device_get_property(
          ctx.gpu_, HRX_DEVICE_PROPERTY_NAME, buf, sizeof(buf)))) {
    ctx.gpu_name_ = buf;
  }
  std::memset(buf, 0, sizeof(buf));
  HRX_CHECK(hrx_device_get_property(ctx.gpu_, HRX_DEVICE_PROPERTY_ARCHITECTURE,
                                    buf, sizeof(buf)));
  ctx.gpu_arch_ = buf;
  uint64_t cu = 0, mem = 0;
  if (hrx_status_is_ok(hrx_device_get_property(
          ctx.gpu_, HRX_DEVICE_PROPERTY_COMPUTE_UNITS, &cu, sizeof(cu)))) {
    ctx.compute_units_ = static_cast<uint32_t>(cu);
  }
  if (hrx_status_is_ok(hrx_device_get_property(
          ctx.gpu_, HRX_DEVICE_PROPERTY_TOTAL_MEMORY, &mem, sizeof(mem)))) {
    ctx.total_mem_bytes_ = mem;
  }
  return ctx;
}

HrxContext::~HrxContext() { release(); }

HrxContext::HrxContext(HrxContext&& o) noexcept
    : group_(o.group_), gpu_(o.gpu_), npu_(o.npu_), compute_q_(o.compute_q_),
      transfer_q_(o.transfer_q_), stream_(o.stream_),
      compute_q2_(o.compute_q2_), stream2_(o.stream2_),
      npu_q_(o.npu_q_), npu_stream_(o.npu_stream_), shared_pool_(o.shared_pool_),
      gpu_name_(std::move(o.gpu_name_)), gpu_arch_(std::move(o.gpu_arch_)),
      npu_name_(std::move(o.npu_name_)), npu_arch_(std::move(o.npu_arch_)),
      compute_units_(o.compute_units_), total_mem_bytes_(o.total_mem_bytes_) {
  o.group_ = nullptr;
  o.gpu_ = nullptr;
  o.npu_ = nullptr;
  o.compute_q_ = nullptr;
  o.transfer_q_ = nullptr;
  o.stream_ = nullptr;
  o.compute_q2_ = nullptr;
  o.stream2_ = nullptr;
  o.npu_q_ = nullptr;
  o.npu_stream_ = nullptr;
  o.shared_pool_ = nullptr;
}

HrxContext& HrxContext::operator=(HrxContext&& o) noexcept {
  if (this != &o) {
    release();
    group_ = o.group_;
    gpu_ = o.gpu_;
    npu_ = o.npu_;
    compute_q_ = o.compute_q_;
    transfer_q_ = o.transfer_q_;
    stream_ = o.stream_;
    compute_q2_ = o.compute_q2_;
    stream2_ = o.stream2_;
    npu_q_ = o.npu_q_;
    npu_stream_ = o.npu_stream_;
    shared_pool_ = o.shared_pool_;
    gpu_name_ = std::move(o.gpu_name_);
    gpu_arch_ = std::move(o.gpu_arch_);
    npu_name_ = std::move(o.npu_name_);
    npu_arch_ = std::move(o.npu_arch_);
    compute_units_ = o.compute_units_;
    total_mem_bytes_ = o.total_mem_bytes_;
    o.group_ = nullptr;
    o.gpu_ = nullptr;
    o.npu_ = nullptr;
    o.compute_q_ = nullptr;
    o.transfer_q_ = nullptr;
    o.stream_ = nullptr;
    o.compute_q2_ = nullptr;
    o.stream2_ = nullptr;
    o.npu_q_ = nullptr;
    o.npu_stream_ = nullptr;
    o.shared_pool_ = nullptr;
  }
  return *this;
}

void HrxContext::release() {
  if (npu_stream_) {
    hrx_status_ignore(hrx_stream_flush(npu_stream_));
    hrx_status_ignore(hrx_stream_synchronize(npu_stream_, HRX_WAIT_FLAG_NONE));
    hrx_stream_release(npu_stream_);
    npu_stream_ = nullptr;
  }
  if (stream2_) {
    hrx_status_ignore(hrx_stream_flush(stream2_));
    hrx_status_ignore(hrx_stream_synchronize(stream2_, HRX_WAIT_FLAG_NONE));
    hrx_stream_release(stream2_);
    stream2_ = nullptr;
  }
  if (stream_) {
    hrx_status_ignore(hrx_stream_flush(stream_));
    hrx_status_ignore(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE));
    hrx_stream_release(stream_);
    stream_ = nullptr;
  }
  if (shared_pool_) {
    hrx_mem_pool_release(shared_pool_);
    shared_pool_ = nullptr;
  }
  if (group_) {
    hrx_device_group_release(group_);
    group_ = nullptr;
  }
  gpu_ = nullptr;
  npu_ = nullptr;
  compute_q_ = nullptr;
  compute_q2_ = nullptr;
  transfer_q_ = nullptr;
  npu_q_ = nullptr;
}

HrxBuffer HrxContext::alloc_buffer(size_t bytes, bool host_visible,
                                   bool host_cached) const {
  if (bytes == 0) bytes = 64;
  hrx_memory_type_t mtype = host_visible
      ? (HRX_MEMORY_TYPE_HOST_LOCAL | HRX_MEMORY_TYPE_HOST_COHERENT |
         HRX_MEMORY_TYPE_DEVICE_VISIBLE |
         (host_cached ? HRX_MEMORY_TYPE_HOST_CACHED : 0u))
      : HRX_MEMORY_TYPE_DEVICE_LOCAL;
  hrx_buffer_params_t params{
      .type = mtype,
      .access = HRX_MEMORY_ACCESS_ALL,
      .usage = HRX_BUFFER_USAGE_DEFAULT |
               (host_visible ? HRX_BUFFER_USAGE_MAPPING_PERSISTENT : 0u),
  };
  hrx_buffer_t buf = nullptr;
  HRX_CHECK(hrx_allocator_allocate_buffer(hrx_device_allocator(gpu_), params,
                                          bytes, &buf));
  void* mapped = nullptr;
  if (host_visible) {
    HRX_CHECK(hrx_buffer_map(buf, HRX_MAP_READ | HRX_MAP_WRITE, 0, bytes,
                             &mapped));
  }
  return HrxBuffer(buf, bytes, mapped, host_visible);
}

HrxBuffer HrxContext::import_buffer(void* host_ptr, size_t bytes,
                                    bool host_cached) const {
  hrx_buffer_params_t params{
      .type = HRX_MEMORY_TYPE_HOST_LOCAL | HRX_MEMORY_TYPE_HOST_COHERENT |
              HRX_MEMORY_TYPE_DEVICE_VISIBLE |
              (host_cached ? HRX_MEMORY_TYPE_HOST_CACHED : 0u),
      .access = HRX_MEMORY_ACCESS_ALL,
      .usage = HRX_BUFFER_USAGE_DEFAULT,
  };
  hrx_buffer_t buf = nullptr;
  HRX_CHECK(hrx_allocator_import_buffer(hrx_device_allocator(gpu_), params,
                                        host_ptr, bytes, &buf));
  // Caller keeps host_ptr mapped until buffer is destroyed; mark is_slice_=true so reset() skips hrx_buffer_unmap().
  return HrxBuffer(buf, bytes, host_ptr, /*host_visible=*/true, 0, /*is_slice=*/true);
}

void HrxContext::copy_h2d(const void* src, const HrxBuffer& dst,
                          size_t dst_offset, size_t bytes) const {
  HRX_CHECK(hrx_synchronous_h2d_linear(transfer_q_, src, dst.handle(),
                                       dst.base_offset() + dst_offset, bytes));
}

void HrxContext::copy_d2h(const HrxBuffer& src, size_t src_offset, void* dst,
                          size_t bytes) const {
  HRX_CHECK(hrx_synchronous_d2h_linear(transfer_q_, src.handle(),
                                       src.base_offset() + src_offset,
                                       dst, bytes));
}

void HrxContext::copy_d2d(const HrxBuffer& src, size_t src_offset,
                          const HrxBuffer& dst, size_t dst_offset,
                          size_t bytes) const {
  if (bytes == 0) return;
  HRX_CHECK(hrx_stream_copy_buffer_linear(stream_, src.handle(),
                                          src.base_offset() + src_offset,
                                          dst.handle(),
                                          dst.base_offset() + dst_offset, bytes));
}

HrxBuffer HrxContext::alloc_shared_buffer(size_t bytes) const {
  if (bytes == 0) bytes = 64;
  if (!shared_pool_) return alloc_buffer(bytes, true, false);
  hrx_semaphore_t sem = nullptr;
  HRX_CHECK(hrx_semaphore_create(gpu_, 0, &sem));
  uint64_t val = 1;
  hrx_semaphore_list_t sig{&sem, &val, 1};
  hrx_pool_reservation_request_t req{bytes, 64};
  hrx_buffer_t buf = nullptr;
  hrx_status_t st = hrx_queue_alloca(compute_q_, nullptr, &sig, shared_pool_, 1, &req, &buf);
  if (hrx_status_is_ok(st)) {
    st = hrx_semaphore_wait(sem, val, UINT64_MAX, HRX_WAIT_FLAG_NONE);
  }
  hrx_semaphore_release(sem);
  HRX_CHECK(st);
  void* mapped = nullptr;
  hrx_status_t mst = hrx_buffer_map(buf, HRX_MAP_READ | HRX_MAP_WRITE, 0, bytes, &mapped);
  if (!hrx_status_is_ok(mst)) {
    hrx_status_ignore(mst);
    mapped = nullptr;
  }
  return HrxBuffer(buf, bytes, mapped, mapped != nullptr);
}

HrxModule HrxContext::load_hsaco(const std::string& path) const {
  hrx_executable_t exec = nullptr;
  HRX_CHECK(hrx_executable_load_file(gpu_, path.c_str(), "amdgpu",
                                     gpu_arch_.c_str(), &exec));
  return HrxModule(exec, path);
}

HrxModule HrxContext::load_xdna(const std::string& path) const {
  if (!npu_) throw std::runtime_error("load_xdna called without enable_npu");
  hrx_executable_t exec = nullptr;
  HRX_CHECK(hrx_executable_load_file(npu_, path.c_str(), "xdna",
                                     npu_arch_.c_str(), &exec));
  return HrxModule(exec, path);
}

void HrxContext::dispatch_npu(const HrxModule& mod, const std::string& kernel_name,
                              uint32_t gx, uint32_t gy, uint32_t gz,
                              const hrx_buffer_ref_t* bindings,
                              size_t binding_count, const void* constants,
                              size_t constants_size) const {
  if (!npu_stream_) throw std::runtime_error("dispatch_npu called without enable_npu");
  const HrxKernelExport& exp = mod.get_export(kernel_name);
  hrx_dispatch_config_t cfg{
      .workgroup_count = {gx, gy, gz},
      .workgroup_size = {
          exp.info.workgroup_size[0] ? exp.info.workgroup_size[0] : 1u,
          exp.info.workgroup_size[1] ? exp.info.workgroup_size[1] : 1u,
          exp.info.workgroup_size[2] ? exp.info.workgroup_size[2] : 1u,
      },
  };
  HRX_CHECK(hrx_stream_dispatch(npu_stream_, mod.handle(), exp.ordinal, &cfg,
                                constants, constants_size, bindings,
                                binding_count, HRX_DISPATCH_FLAG_NONE));
}

void HrxContext::gpu_to_npu_handoff() const {
  if (!npu_stream_) return;
  HRX_CHECK(hrx_stream_flush(stream_));
  hrx_timeline_point_t pos{};
  HRX_CHECK(hrx_stream_get_timeline_position(stream_, &pos));
  HRX_CHECK(hrx_stream_wait_on(npu_stream_, pos));
}

void HrxContext::npu_to_gpu_handoff() const {
  if (!npu_stream_) return;
  HRX_CHECK(hrx_stream_flush(npu_stream_));
  hrx_timeline_point_t pos{};
  HRX_CHECK(hrx_stream_get_timeline_position(npu_stream_, &pos));
  HRX_CHECK(hrx_stream_wait_on(stream_, pos));
}

void HrxContext::flush_npu() const {
  if (npu_stream_) HRX_CHECK(hrx_stream_flush(npu_stream_));
}


void HrxContext::gpu_to_q2_handoff() const {
  if (!stream2_) return;
  HRX_CHECK(hrx_stream_flush(stream_));
  hrx_timeline_point_t pos{};
  HRX_CHECK(hrx_stream_get_timeline_position(stream_, &pos));
  HRX_CHECK(hrx_stream_wait_on(stream2_, pos));
}

void HrxContext::q2_to_gpu_handoff() const {
  if (!stream2_) return;
  HRX_CHECK(hrx_stream_flush(stream2_));
  hrx_timeline_point_t pos{};
  HRX_CHECK(hrx_stream_get_timeline_position(stream2_, &pos));
  HRX_CHECK(hrx_stream_wait_on(stream_, pos));
}

void HrxContext::npu_to_q2_handoff() const {
  if (!npu_stream_ || !stream2_) return;
  HRX_CHECK(hrx_stream_flush(npu_stream_));
  hrx_timeline_point_t pos{};
  HRX_CHECK(hrx_stream_get_timeline_position(npu_stream_, &pos));
  HRX_CHECK(hrx_stream_wait_on(stream2_, pos));
}

void HrxContext::q2_to_npu_handoff() const {
  if (!npu_stream_ || !stream2_) return;
  HRX_CHECK(hrx_stream_flush(stream2_));
  hrx_timeline_point_t pos{};
  HRX_CHECK(hrx_stream_get_timeline_position(stream2_, &pos));
  HRX_CHECK(hrx_stream_wait_on(npu_stream_, pos));
}

void HrxContext::flush_q2() const {
  if (stream2_) HRX_CHECK(hrx_stream_flush(stream2_));
}

void HrxContext::sync_q2() const {
  if (stream2_) {
    HRX_CHECK(hrx_stream_flush(stream2_));
    HRX_CHECK(hrx_stream_synchronize(stream2_, HRX_WAIT_FLAG_NONE));
  }
}

void HrxContext::dispatch_q2(const HrxModule& mod, const std::string& kernel_name,
                             uint32_t gx, uint32_t gy, uint32_t gz,
                             const hrx_buffer_ref_t* bindings,
                             size_t binding_count, const void* constants,
                             size_t constants_size, uint32_t wx, uint32_t wy,
                             uint32_t wz) const {
  if (!stream2_ || capture_graph_) {
    dispatch(mod, kernel_name, gx, gy, gz, bindings, binding_count,
             constants, constants_size, wx, wy, wz);
    return;
  }
  const HrxKernelExport& exp = mod.get_export(kernel_name);
  hrx_dispatch_config_t cfg{
      .workgroup_count = {gx, gy, gz},
      .workgroup_size = {
          wx ? wx : (exp.info.workgroup_size[0] ? exp.info.workgroup_size[0] : 256u),
          wy ? wy : (exp.info.workgroup_size[1] ? exp.info.workgroup_size[1] : 1u),
          wz ? wz : (exp.info.workgroup_size[2] ? exp.info.workgroup_size[2] : 1u),
      },
  };
  HRX_CHECK(hrx_stream_dispatch(stream2_, mod.handle(), exp.ordinal, &cfg,
                                constants, constants_size, bindings,
                                binding_count, HRX_DISPATCH_FLAG_NONE));
}

void HrxContext::sync_npu() const {
  if (npu_stream_) {
    HRX_CHECK(hrx_stream_flush(npu_stream_));
    HRX_CHECK(hrx_stream_synchronize(npu_stream_, HRX_WAIT_FLAG_NONE));
  }
}

void HrxContext::dispatch(const HrxModule& mod, const std::string& kernel_name,
                          uint32_t gx, uint32_t gy, uint32_t gz,
                          const hrx_buffer_ref_t* bindings,
                          size_t binding_count, const void* constants,
                          size_t constants_size, uint32_t wx, uint32_t wy,
                          uint32_t wz) const {
  if (capture_graph_) {
    capture_graph_->add_kernel(mod, kernel_name, gx, gy, gz, bindings, binding_count,
                               constants, constants_size, wx, wy, wz);
    return;
  }
  const HrxKernelExport& exp = mod.get_export(kernel_name);
  hrx_dispatch_config_t cfg{
      .workgroup_count = {gx, gy, gz},
      .workgroup_size = {
          wx ? wx : (exp.info.workgroup_size[0] ? exp.info.workgroup_size[0] : 256u),
          wy ? wy : (exp.info.workgroup_size[1] ? exp.info.workgroup_size[1] : 1u),
          wz ? wz : (exp.info.workgroup_size[2] ? exp.info.workgroup_size[2] : 1u),
      },
  };
  if (__builtin_expect(xray_active_, 0)) {
    hrx_event_t e0 = create_event(true);
    hrx_event_t e1 = create_event(true);
    record_event(e0);
    HRX_CHECK(hrx_stream_dispatch(stream_, mod.handle(), exp.ordinal, &cfg,
                                  constants, constants_size, bindings,
                                  binding_count, HRX_DISPATCH_FLAG_NONE));
    record_event(e1);
    xray_recs_.push_back(XrayRec{kernel_name, gx, gy, gz, e0, e1});
    return;
  }
  HRX_CHECK(hrx_stream_dispatch(stream_, mod.handle(), exp.ordinal, &cfg,
                                constants, constants_size, bindings,
                                binding_count, HRX_DISPATCH_FLAG_NONE));
  if (flush_every_ > 0 && ++since_flush_ >= flush_every_) { since_flush_ = 0; flush(); }
}

void HrxContext::barrier() const {
  HRX_CHECK(hrx_stream_barrier(stream_, nullptr));
}

void HrxContext::flush() const { HRX_CHECK(hrx_stream_flush(stream_)); }

void HrxContext::sync() const {
  HRX_CHECK(hrx_stream_flush(stream_));
  HRX_CHECK(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE));
}

hrx_event_t HrxContext::create_event(bool timed) const {
  hrx_event_t ev = nullptr;
  HRX_CHECK(hrx_event_create(
      gpu_, timed ? HRX_EVENT_FLAG_NONE : HRX_EVENT_FLAG_DISABLE_TIMING, &ev));
  return ev;
}

void HrxContext::record_event(hrx_event_t ev) const {
  HRX_CHECK(hrx_event_record(ev, stream_));
}

void HrxContext::sync_event(hrx_event_t ev, uint32_t wait_flags) const {
  HRX_CHECK(hrx_event_synchronize(ev, static_cast<hrx_wait_flags_t>(wait_flags)));
}

float HrxContext::elapsed_ms(hrx_event_t start, hrx_event_t stop) const {
  float ms = 0.0f;
  HRX_CHECK(hrx_event_elapsed_time(start, stop, &ms));
  return ms;
}

void HrxContext::xray_begin() const {
  for (auto& r : xray_recs_) {
    if (r.ev0) hrx_event_release(r.ev0);
    if (r.ev1) hrx_event_release(r.ev1);
  }
  xray_recs_.clear();
  xray_recs_.reserve(2048);
  xray_active_ = true;
}

void HrxContext::xray_report(const char* tag) const {
  xray_active_ = false;
  sync();
  struct Agg { double ms = 0.0; int calls = 0; };
  std::map<std::string, Agg> by_name;
  std::map<std::string, Agg> by_shape;
  double total_ms = 0.0;
  for (auto& r : xray_recs_) {
    float ms = elapsed_ms(r.ev0, r.ev1);
    hrx_event_release(r.ev0);
    hrx_event_release(r.ev1);
    total_ms += double(ms);
    by_name[r.name].ms += double(ms);
    by_name[r.name].calls += 1;
    char sbuf[192];
    std::snprintf(sbuf, sizeof(sbuf), "%s [%u,%u,%u]", r.name.c_str(), r.gx, r.gy, r.gz);
    by_shape[sbuf].ms += double(ms);
    by_shape[sbuf].calls += 1;
  }
  xray_recs_.clear();
  std::vector<std::pair<std::string, Agg>> vn(by_name.begin(), by_name.end());
  std::sort(vn.begin(), vn.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
  std::fprintf(stderr, "\n=== [GPU XRAY %s] total_gpu_ms=%.2f ms ===\n", tag, total_ms);
  for (size_t i = 0; i < vn.size() && i < 30; ++i) {
    double pct = (total_ms > 0.0) ? (100.0 * vn[i].second.ms / total_ms) : 0.0;
    std::fprintf(stderr, "  %2zu. %-52s %7.2f ms (%5.2f%%) | %4d calls (%.3f ms/call)\n",
                 i + 1, vn[i].first.c_str(), vn[i].second.ms, pct,
                 vn[i].second.calls, vn[i].second.ms / std::max(1, vn[i].second.calls));
  }
  std::vector<std::pair<std::string, Agg>> vs(by_shape.begin(), by_shape.end());
  std::sort(vs.begin(), vs.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
  std::fprintf(stderr, "--- [GPU XRAY %s BY SHAPE TOP 25] ---\n", tag);
  for (size_t i = 0; i < vs.size() && i < 25; ++i) {
    double pct = (total_ms > 0.0) ? (100.0 * vs[i].second.ms / total_ms) : 0.0;
    std::fprintf(stderr, "  %2zu. %-62s %7.2f ms (%5.2f%%) | %4d calls\n",
                 i + 1, vs[i].first.c_str(), vs[i].second.ms, pct, vs[i].second.calls);
  }
}

}  // namespace htr
