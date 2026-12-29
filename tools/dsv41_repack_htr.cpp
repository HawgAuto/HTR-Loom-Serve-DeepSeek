// dsv41-repack-htr: Offline Wave32-SoA pre-repacker for DeepSeek-V4.1-Flash 3.125 bpw (K3Plus).
// Writes exact 4 KiB-aligned O_DIRECT stripe files:
//   dir{d}/k3p_poolA_s{d}.bin  (K3/K3 layers, stride 13,271,040 B = 12.65625 MiB = 3,240 pages)
//   dir{d}/k3p_poolB_s{d}.bin  (K3/K4 layers, stride 14,745,600 B = 14.06250 MiB = 3,600 pages)
//   dir0/k3p_index.bin         (compact binary index with FNV-1a 64-bit checksums)
//   dir0/k3p_index.json        (human-readable summary)
// Zero CPU repack overhead on cold decode/prefill misses!

#include "dsv41_config.hpp"
#include "htr_soa_repack.hpp"
#include "k3p_packed_format.hpp"
#include "safetensors.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

void mkdir_p(const std::string& path) {
  std::string cur;
  for (size_t i = 0; i < path.size(); ++i) {
    cur.push_back(path[i]);
    if (path[i] == '/' || i + 1 == path.size()) {
      if (!cur.empty() && cur != "/") {
        if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
          throw std::runtime_error("mkdir failed for " + cur + ": " + std::strerror(errno));
        }
      }
    }
  }
}

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

void pread_exact(int fd, void* dst, size_t nbytes, uint64_t off, const std::string& lbl) {
  auto* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
    if (r < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("pread failed (" + lbl + "): " + std::strerror(errno));
    }
    if (r == 0) throw std::runtime_error("unexpected EOF (" + lbl + ")");
    done += static_cast<size_t>(r);
  }
}

void pwrite_exact(int fd, const void* src, size_t nbytes, uint64_t off, const std::string& lbl) {
  const auto* p = static_cast<const uint8_t*>(src);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t w = ::pwrite(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
    if (w < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("pwrite failed (" + lbl + "): " + std::strerror(errno));
    }
    done += static_cast<size_t>(w);
  }
}

}  // namespace

int main(int argc, char** argv) try {
  std::string model_dir;
  std::vector<std::string> packed_dirs;
  std::vector<uint32_t> weights;
  int num_threads = 8;
  int max_layers = dsv41::Config::NUM_LAYERS;
  bool verify = true;
  int intra_stripe_opt = -1; // -1=auto (ON for 2 equal-weight stripes), 0=off, 1=on

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--packed-dirs" && i + 1 < argc) packed_dirs = split_csv(argv[++i]);
    else if (a == "--stripe-weights" && i + 1 < argc) {
      for (const auto& s : split_csv(argv[++i])) weights.push_back(std::max<uint32_t>(1u, static_cast<uint32_t>(std::stoul(s))));
    } else if (a == "--threads" && i + 1 < argc) num_threads = std::max(1, std::atoi(argv[++i]));
    else if (a == "--layers" && i + 1 < argc) max_layers = std::max(1, std::min(dsv41::Config::NUM_LAYERS, std::atoi(argv[++i])));
    else if (a == "--no-verify") verify = false;
    else if (a == "--verify") verify = true;
    else if (a == "--intra-stripe") intra_stripe_opt = 1;
    else if (a == "--no-intra-stripe") intra_stripe_opt = 0;
    else {
      std::fprintf(stderr, "Usage: %s --model <DIR> --packed-dirs <d0[,d1,...]> [--stripe-weights <w0,w1,...>] [--threads 8] [--layers 40] [--no-verify]\n", argv[0]);
      return 1;
    }
  }
  if (model_dir.empty() || packed_dirs.empty() || packed_dirs.size() > 8) {
    std::fprintf(stderr, "Error: --model and 1..8 --packed-dirs are required.\n");
    return 1;
  }
  if (weights.empty()) weights.assign(packed_dirs.size(), 1u);
  if (weights.size() != packed_dirs.size()) {
    std::fprintf(stderr, "Error: --stripe-weights count (%zu) != --packed-dirs count (%zu).\n",
                 weights.size(), packed_dirs.size());
    return 1;
  }

  // Build weighted stripe schedule table
  std::vector<uint8_t> stripe_sched;
  for (size_t d = 0; d < weights.size(); ++d) {
    for (uint32_t k = 0; k < weights[d]; ++k) stripe_sched.push_back(static_cast<uint8_t>(d));
  }

  const size_t n_stripes = packed_dirs.size();
  std::vector<int> fd_a(n_stripes, -1), fd_b(n_stripes, -1);
  std::vector<uint64_t> off_a(n_stripes, 0), off_b(n_stripes, 0);
  for (size_t d = 0; d < n_stripes; ++d) {
    mkdir_p(packed_dirs[d]);
    std::string pa = packed_dirs[d] + "/k3p_poolA_s" + std::to_string(d) + ".bin";
    std::string pb = packed_dirs[d] + "/k3p_poolB_s" + std::to_string(d) + ".bin";
    fd_a[d] = ::open(pa.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    fd_b[d] = ::open(pb.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd_a[d] < 0 || fd_b[d] < 0) {
      throw std::runtime_error("Failed to create output stripe files in " + packed_dirs[d]);
    }
  }

  constexpr int E = dsv41::Config::N_ROUTED_EXPERTS;
  const bool intra_stripe = (intra_stripe_opt == 1) || (intra_stripe_opt < 0 && n_stripes == 2);
  if (intra_stripe && n_stripes != 2) {
    throw std::runtime_error("--intra-stripe requires exactly 2 --packed-dirs");
  }
  const bool weighted_intra = intra_stripe && (weights[0] != weights[1]);
  const uint64_t iw0 = weighted_intra ? weights[0] : 1u;
  const uint64_t iw1 = weighted_intra ? weights[1] : 1u;
  const uint64_t iwsum = iw0 + iw1;
  auto split0 = [&](uint32_t bytes) -> uint32_t {
    return static_cast<uint32_t>((static_cast<uint64_t>(bytes) * iw0 / iwsum) & ~4095ull);
  };
  dsv41::K3pIndexHeader hdr{};
  std::memcpy(hdr.magic, "HTRK3P01", 8);
  hdr.version = !intra_stripe ? 1u : (weighted_intra ? 3u : 2u);
  hdr.num_stripes = static_cast<uint32_t>(n_stripes);
  hdr.num_layers = static_cast<uint32_t>(max_layers);
  hdr.experts_per_layer = static_cast<uint32_t>(E);
  for (size_t d = 0; d < n_stripes; ++d) hdr.stripe_weights[d] = weights[d];
  hdr.pool_a_slot_bytes = dsv41::K3P_POOL_A_BYTES;
  hdr.pool_b_slot_bytes = dsv41::K3P_POOL_B_BYTES;

  std::vector<dsv41::K3pExpertRec> recs(static_cast<size_t>(max_layers) * E);
  std::memset(recs.data(), 0, recs.size() * sizeof(dsv41::K3pExpertRec));

  auto t_start = std::chrono::steady_clock::now();
  uint64_t total_written_bytes = 0;
  int pool_a_layers = 0, pool_b_layers = 0;

  for (int l = 0; l < max_layers; ++l) {
    auto tl0 = std::chrono::steady_clock::now();
    char fbuf[512];
    std::snprintf(fbuf, sizeof(fbuf), "%s/routed_moe/layer_%02d.safetensors", model_dir.c_str(), l);
    std::string spath(fbuf);
    auto st = htr::ShardedSafetensors::open(spath);
    int sfd = ::open(spath.c_str(), O_RDONLY);
    if (sfd < 0) throw std::runtime_error("Failed to open " + spath);

    const std::string pfx = "layers." + std::to_string(l) + ".ffn.experts.";
    const auto* w13_qw = st.find(pfx + "w13.qweight_pool");
    const auto* w13_mt = st.find(pfx + "w13.meta");
    const auto* w13_sc = st.find(pfx + "w13.scales");
    const auto* w2_qw  = st.find(pfx + "w2.qweight_pool");
    const auto* w2_mt  = st.find(pfx + "w2.meta");
    const auto* w2_sc  = st.find(pfx + "w2.scales");
    if (!w13_qw || !w13_mt || !w13_sc || !w2_qw || !w2_mt || !w2_sc) {
      ::close(sfd);
      throw std::runtime_error("Missing MoE tensors in " + spath);
    }

    const int M13 = static_cast<int>(w13_sc->shape[1]);
    const int N13 = dsv41::Config::HIDDEN_SIZE;
    const int M2  = static_cast<int>(w2_sc->shape[1]);
    const int N2  = dsv41::Config::MOE_INTER_SIZE;

    std::vector<uint64_t> m13(E * 2), m2(E * 2);
    pread_exact(sfd, m13.data(), w13_mt->nbytes, w13_mt->file_offset, "w13.meta");
    pread_exact(sfd, m2.data(),  w2_mt->nbytes,  w2_mt->file_offset,  "w2.meta");

    // Determine layer pool_id (0 = K3/K3, 1 = K3/K4) and validate every expert
    uint8_t pool_id = 0;
    for (int e = 0; e < E; ++e) {
      int k13 = static_cast<int>(m13[e * 2 + 1] & 0xFFu);
      int k2  = static_cast<int>(m2[e * 2 + 1] & 0xFFu);
      if (k13 != 12) {
        ::close(sfd);
        throw std::runtime_error("L" + std::to_string(l) + " e" + std::to_string(e) + ": expected w13 k4=12, got " + std::to_string(k13));
      }
      if (k2 != 12 && k2 != 16) {
        ::close(sfd);
        throw std::runtime_error("L" + std::to_string(l) + " e" + std::to_string(e) + ": expected w2 k4 in {12,16}, got " + std::to_string(k2));
      }
      if (k2 == 16) pool_id = 1;
    }
    hdr.layer_pool_id[l] = pool_id;
    if (pool_id == 0) pool_a_layers++; else pool_b_layers++;

    // Read whole layer qweight_pools in parallel (one layer = ~4.8-5.4 GiB, then drop page cache)
    std::vector<uint32_t> q13(w13_qw->nbytes / sizeof(uint32_t));
    std::vector<uint32_t> q2(w2_qw->nbytes / sizeof(uint32_t));
    {
      auto read_par = [&](void* dst, size_t nbytes, uint64_t foff, const std::string& lbl) {
        const size_t chunk = (nbytes + static_cast<size_t>(num_threads) - 1) / static_cast<size_t>(num_threads);
        std::vector<std::thread> ths;
        for (int t = 0; t < num_threads; ++t) {
          size_t b0 = static_cast<size_t>(t) * chunk;
          if (b0 >= nbytes) break;
          size_t len = std::min(chunk, nbytes - b0);
          ths.emplace_back([&, b0, len]() {
            pread_exact(sfd, static_cast<uint8_t*>(dst) + b0, len, foff + b0, lbl);
          });
        }
        for (auto& th : ths) th.join();
      };
      read_par(q13.data(), w13_qw->nbytes, w13_qw->file_offset, "w13.qw");
      read_par(q2.data(),  w2_qw->nbytes,  w2_qw->file_offset,  "w2.qw");
    }
    ::posix_fadvise(sfd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(sfd);

    // Pre-assign output stripe offsets for every expert in this layer (deterministic, contiguous per stripe!)
    const size_t slot_bytes = (pool_id == 0) ? dsv41::K3P_POOL_A_BYTES : dsv41::K3P_POOL_B_BYTES;
    const uint32_t mt13 = static_cast<uint32_t>(M13 / 16), nt13 = static_cast<uint32_t>(N13 / 16);
    const uint32_t mt2  = static_cast<uint32_t>(M2 / 16),  nt2  = static_cast<uint32_t>(N2 / 16);
    for (int e = 0; e < E; ++e) {
      const int gid = l * E + e;
      const uint8_t st_idx = stripe_sched[(static_cast<size_t>(l) * E + static_cast<size_t>(e)) % stripe_sched.size()];
      const int k13 = static_cast<int>(m13[e * 2 + 1] & 0xFFu);
      const int k2  = static_cast<int>(m2[e * 2 + 1] & 0xFFu);
      const uint32_t b13 = static_cast<uint32_t>(uint64_t(mt13) * nt13 * (2 * k13) * 4u);
      const uint32_t b2  = static_cast<uint32_t>(uint64_t(mt2)  * nt2  * (2 * k2)  * 4u);
      if (b13 != dsv41::K3P_W13_K12_BYTES ||
          (pool_id == 0 && b2 != dsv41::K3P_W2_K12_BYTES) ||
          (pool_id == 1 && b2 != dsv41::K3P_W2_K16_BYTES && b2 != dsv41::K3P_W2_K12_BYTES)) {
        throw std::runtime_error("Unexpected expert byte size at L" + std::to_string(l) + " e" + std::to_string(e));
      }
      auto& rec = recs[gid];
      rec.valid = 1;
      rec.stripe = intra_stripe ? 0u : st_idx;
      rec.pool_id = pool_id;
      rec.w13_k4 = static_cast<uint8_t>(k13);
      rec.w2_k4 = static_cast<uint8_t>(k2);
      const size_t step_b = intra_stripe
          ? (static_cast<size_t>(split0(b13)) + static_cast<size_t>(split0(b2)))
          : slot_bytes;
      rec.file_off = (pool_id == 0) ? off_a[rec.stripe] : off_b[rec.stripe];
      rec.w13_bytes = b13;
      rec.w2_bytes = b2;
      rec.w13_info = m13[e * 2 + 1];
      rec.w2_info  = m2[e * 2 + 1];
      if (pool_id == 0) off_a[rec.stripe] += step_b;
      else off_b[rec.stripe] += step_b;
      total_written_bytes += slot_bytes;
    }

    // Parallel Wave32-SoA repack + checksum + pwrite to stripe files
    std::atomic<int> next_e{0};
    std::mutex err_mu;
    std::string first_err;
    std::vector<std::thread> workers;
    for (int wi = 0; wi < num_threads; ++wi) {
      workers.emplace_back([&]() {
        try {
          std::vector<uint8_t> pad_zero;
          while (true) {
            int e = next_e.fetch_add(1, std::memory_order_relaxed);
            if (e >= E) break;
            const int gid = l * E + e;
            auto& rec = recs[gid];
            uint32_t* p13 = q13.data() + m13[e * 2 + 0];
            uint32_t* p2  = q2.data()  + m2[e * 2 + 0];
            dsv41::repack_htr_w11_to_wave32_soa_inplace(p13, mt13, nt13, rec.w13_k4);
            dsv41::repack_htr_w11_to_wave32_soa_inplace(p2,  mt2,  nt2,  rec.w2_k4);
            uint64_t h = dsv41::fnv1a_64(p13, rec.w13_bytes);
            h = dsv41::fnv1a_64(p2, rec.w2_bytes, h);
            rec.crc64 = h;
            if (intra_stripe) {
              const int fd0 = (rec.pool_id == 0) ? fd_a[0] : fd_b[0];
              const int fd1 = (rec.pool_id == 0) ? fd_a[1] : fd_b[1];
              const size_t s0_13 = split0(rec.w13_bytes);
              const size_t s1_13 = rec.w13_bytes - s0_13;
              const size_t s0_2  = split0(rec.w2_bytes);
              const size_t s1_2  = rec.w2_bytes - s0_2;
              const uint64_t stride0 = s0_13 + s0_2;
              const uint64_t stride1 = s1_13 + s1_2;
              const uint64_t off1 = stride0 ? ((rec.file_off / stride0) * stride1) : 0u;
              const auto* b13p = reinterpret_cast<const uint8_t*>(p13);
              const auto* b2p  = reinterpret_cast<const uint8_t*>(p2);
              pwrite_exact(fd0, b13p,         s0_13, rec.file_off,         "write w13_s0");
              pwrite_exact(fd1, b13p + s0_13, s1_13, off1,                 "write w13_s1");
              pwrite_exact(fd0, b2p,          s0_2,  rec.file_off + s0_13, "write w2_s0");
              pwrite_exact(fd1, b2p + s0_2,   s1_2,  off1 + s1_13,         "write w2_s1");
            } else {
              const int out_fd = (rec.pool_id == 0) ? fd_a[rec.stripe] : fd_b[rec.stripe];
              pwrite_exact(out_fd, p13, rec.w13_bytes, rec.file_off, "write w13");
              pwrite_exact(out_fd, p2,  rec.w2_bytes,  rec.file_off + rec.w13_bytes, "write w2");
              if (rec.w13_bytes + rec.w2_bytes < slot_bytes) {
                size_t pad = slot_bytes - (rec.w13_bytes + rec.w2_bytes);
                if (pad_zero.size() < pad) pad_zero.assign(pad, 0u);
                pwrite_exact(out_fd, pad_zero.data(), pad, rec.file_off + rec.w13_bytes + rec.w2_bytes, "write pad");
              }
            }
          }
        } catch (const std::exception& ex) {
          std::lock_guard<std::mutex> lk(err_mu);
          if (first_err.empty()) first_err = ex.what();
        }
      });
    }
    for (auto& th : workers) th.join();
    if (!first_err.empty()) throw std::runtime_error(first_err);

    // Drop dirty pages for output stripe files incrementally so we never bloat RAM
    for (size_t d = 0; d < n_stripes; ++d) {
      ::fdatasync(fd_a[d]);
      ::fdatasync(fd_b[d]);
      ::posix_fadvise(fd_a[d], 0, 0, POSIX_FADV_DONTNEED);
      ::posix_fadvise(fd_b[d], 0, 0, POSIX_FADV_DONTNEED);
    }

    double lsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
    std::fprintf(stderr, "[repack] L%02d/%02d pool=%c (%zu MiB/exp) done in %.2f s\n",
                 l, max_layers, pool_id == 0 ? 'A' : 'B', slot_bytes >> 20, lsec);
  }

  for (size_t d = 0; d < n_stripes; ++d) {
    ::close(fd_a[d]);
    ::close(fd_b[d]);
  }

  // Write k3p_index.bin
  std::string idx_bin = packed_dirs[0] + "/k3p_index.bin";
  {
    std::ofstream f(idx_bin, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Failed to write " + idx_bin);
    f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(recs.data()), recs.size() * sizeof(dsv41::K3pExpertRec));
  }

  // Write k3p_index.json
  std::string idx_json = packed_dirs[0] + "/k3p_index.json";
  {
    std::ofstream f(idx_json, std::ios::trunc);
    f << "{\n"
      << "  \"format\": \"HTRK3P01\",\n"
      << "  \"version\": " << hdr.version << ",\n"
      << "  \"num_stripes\": " << n_stripes << ",\n"
      << "  \"num_layers\": " << max_layers << ",\n"
      << "  \"experts_per_layer\": " << E << ",\n"
      << "  \"pool_a_layers\": " << pool_a_layers << ",\n"
      << "  \"pool_b_layers\": " << pool_b_layers << ",\n"
      << "  \"pool_a_slot_bytes\": " << dsv41::K3P_POOL_A_BYTES << ",\n"
      << "  \"pool_b_slot_bytes\": " << dsv41::K3P_POOL_B_BYTES << ",\n"
      << "  \"total_bytes\": " << total_written_bytes << ",\n"
      << "  \"packed_dirs\": [";
    for (size_t d = 0; d < n_stripes; ++d) f << (d ? ", " : "") << "\"" << packed_dirs[d] << "\"";
    f << "],\n  \"stripe_weights\": [";
    for (size_t d = 0; d < n_stripes; ++d) f << (d ? ", " : "") << weights[d];
    f << "]\n}\n";
  }

  // Optional O_DIRECT read-back round-trip CRC verification across all layers (samples 8 experts/layer = 320 experts)
  if (verify) {
    auto tv0 = std::chrono::steady_clock::now();
    std::vector<int> vfd_a(n_stripes, -1), vfd_b(n_stripes, -1);
    for (size_t d = 0; d < n_stripes; ++d) {
      std::string pa = packed_dirs[d] + "/k3p_poolA_s" + std::to_string(d) + ".bin";
      std::string pb = packed_dirs[d] + "/k3p_poolB_s" + std::to_string(d) + ".bin";
      vfd_a[d] = ::open(pa.c_str(), O_RDONLY | O_DIRECT);
      if (vfd_a[d] < 0) vfd_a[d] = ::open(pa.c_str(), O_RDONLY);
      vfd_b[d] = ::open(pb.c_str(), O_RDONLY | O_DIRECT);
      if (vfd_b[d] < 0) vfd_b[d] = ::open(pb.c_str(), O_RDONLY);
    }
    void* raw_buf = nullptr;
    if (::posix_memalign(&raw_buf, 4096u, dsv41::K3P_POOL_B_BYTES) != 0) {
      throw std::runtime_error("posix_memalign failed in verify");
    }
    int checked = 0;
    for (int l = 0; l < max_layers; ++l) {
      for (int e : {0, 1, 17, 63, 128, 255, 319, E - 1}) {
        if (e >= E) continue;
        const auto& rec = recs[l * E + e];
        if (intra_stripe) {
          int fd0 = (rec.pool_id == 0) ? vfd_a[0] : vfd_b[0];
          int fd1 = (rec.pool_id == 0) ? vfd_a[1] : vfd_b[1];
          size_t s0_13 = split0(rec.w13_bytes);
          size_t s1_13 = rec.w13_bytes - s0_13;
          size_t s0_2  = split0(rec.w2_bytes);
          size_t s1_2  = rec.w2_bytes - s0_2;
          uint64_t stride0 = s0_13 + s0_2;
          uint64_t stride1 = s1_13 + s1_2;
          uint64_t off1 = stride0 ? ((rec.file_off / stride0) * stride1) : 0u;
          auto* rb = static_cast<uint8_t*>(raw_buf);
          pread_exact(fd0, rb,                         s0_13, rec.file_off,         "verify w13_s0");
          pread_exact(fd1, rb + s0_13,                 s1_13, off1,                 "verify w13_s1");
          pread_exact(fd0, rb + rec.w13_bytes,         s0_2,  rec.file_off + s0_13, "verify w2_s0");
          pread_exact(fd1, rb + rec.w13_bytes + s0_2,  s1_2,  off1 + s1_13,         "verify w2_s1");
        } else {
          int fd = (rec.pool_id == 0) ? vfd_a[rec.stripe] : vfd_b[rec.stripe];
          size_t rd_bytes = rec.w13_bytes + rec.w2_bytes;
          pread_exact(fd, raw_buf, rd_bytes, rec.file_off, "verify O_DIRECT");
        }
        uint64_t h = dsv41::fnv1a_64(raw_buf, rec.w13_bytes);
        h = dsv41::fnv1a_64(static_cast<uint8_t*>(raw_buf) + rec.w13_bytes, rec.w2_bytes, h);
        if (h != rec.crc64) {
          ::free(raw_buf);
          throw std::runtime_error("VERIFY MISMATCH at L" + std::to_string(l) + " e" + std::to_string(e));
        }
        checked++;
      }
    }
    ::free(raw_buf);
    for (size_t d = 0; d < n_stripes; ++d) {
      if (vfd_a[d] >= 0) ::close(vfd_a[d]);
      if (vfd_b[d] >= 0) ::close(vfd_b[d]);
    }
    double vsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count();
    std::fprintf(stderr, "[repack] O_DIRECT CRC64 verify PASSED (%d experts across %d layers in %.2f s)\n",
                 checked, max_layers, vsec);
  }

  double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  std::fprintf(stderr, "[repack] COMPLETE: %d layers (A=%d, B=%d), %.2f GiB written across %zu stripe(s) in %.1f s (index: %s)\n",
               max_layers, pool_a_layers, pool_b_layers,
               static_cast<double>(total_written_bytes) / (1024.0 * 1024.0 * 1024.0),
               n_stripes, tot_s, idx_bin.c_str());
  return 0;
} catch (const std::exception& ex) {
  std::fprintf(stderr, "[repack] ERROR: %s\n", ex.what());
  return 1;
}
