// Disk prefix cache: what is written, what comes back, eviction, restarts and damaged files. Needs no GPU or model.
// Usage: test_prefix_cache_disk [DIR]   (DIR must support O_DIRECT; it is emptied)
#include "prefix_cache.hpp"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
namespace fs = std::filesystem;
using namespace dsv41;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("  FAIL line %d: %s ", __LINE__, #c); std::printf(__VA_ARGS__); std::puts(""); } } while (0)
constexpr int B = static_cast<int>(kPrefixBlockSize);
using Toks = std::vector<int32_t>;

// The page for block b depends on every token up to its end, as real KV does.
static uint64_t seed_of(const Toks& t, int len) { return Dsv41PrefixCache::hash_prefix_final(t.data(), len, 7, ~0ULL).lo; }
static void fill(KvPage128& p, uint64_t seed) { std::mt19937_64 r(seed); auto* w = reinterpret_cast<uint64_t*>(&p); for (size_t i = 0; i < sizeof(p) / 8; ++i) w[i] = r(); }
static std::vector<uint8_t> window(const Toks& t, int len) { std::mt19937_64 r(seed_of(t, len) ^ 1); std::vector<uint8_t> v(300001); for (auto& x : v) x = static_cast<uint8_t>(r()); return v; }
static bool save(Dsv41PrefixCache& c, const Toks& t, int len) {
  std::vector<KvPage128> p(static_cast<size_t>(len / B)); std::vector<const KvPage128*> ptr;
  for (int b = 0; b < len / B; ++b) { fill(p[static_cast<size_t>(b)], seed_of(t, (b + 1) * B)); ptr.push_back(&p[static_cast<size_t>(b)]); }
  const auto w = window(t, len); return c.save_pages_to_disk(t, len, ptr, w.data(), w.size());
}
// 1 = correct, 0 = refused, -1 = wrong data
static int load(Dsv41PrefixCache& c, const Toks& t, int len) {
  std::vector<KvPage128> p(static_cast<size_t>(len / B)); std::vector<KvPage128*> ptr; for (auto& x : p) ptr.push_back(&x);
  std::vector<uint8_t> w; if (!c.restore_pages_from_disk(t, len, ptr, &w)) return 0;
  KvPage128 want; for (int b = 0; b < len / B; ++b) { fill(want, seed_of(t, (b + 1) * B)); if (std::memcmp(&want, &p[static_cast<size_t>(b)], sizeof(want))) return -1; }
  return w == window(t, len) ? 1 : -1;
}
// Pages from a block on, without the window state: what a resume reads when RAM has the first part.
static int load_part(Dsv41PrefixCache& c, const Toks& t, int first, int blocks) {
  std::vector<KvPage128> p(static_cast<size_t>(blocks - first)); std::vector<KvPage128*> ptr; for (auto& x : p) ptr.push_back(&x);
  if (!c.restore_pages_from_disk(t, blocks * B, ptr, nullptr, first)) return 0;
  KvPage128 want; for (int b = first; b < blocks; ++b) { fill(want, seed_of(t, (b + 1) * B)); if (std::memcmp(&want, &p[static_cast<size_t>(b - first)], sizeof(want))) return -1; }
  return 1;
}
static Toks rnd(std::mt19937& r, int n) { Toks t(static_cast<size_t>(n)); for (auto& x : t) x = static_cast<int32_t>(r() % 129000); return t; }
static size_t dir_bytes(const fs::path& d) { size_t n = 0; for (auto& e : fs::directory_iterator(d)) n += e.file_size(); return n; }
static size_t files(const fs::path& d) { size_t n = 0; for (auto& e : fs::directory_iterator(d)) { (void)e; ++n; } return n; }
static void flip(const fs::path& p, size_t off) { std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary); f.seekg(static_cast<long>(off)); char c = 0; f.get(c); f.seekp(static_cast<long>(off)); f.put(static_cast<char>(c ^ 1)); }

int main(int argc, char** argv) {
  const fs::path dir = argc > 1 ? argv[1] : "/tmp/dsv41-disk-test";
  std::mt19937 r(5);
  auto fresh = [&] { fs::remove_all(dir); fs::create_directories(dir); };
  const size_t MiB = 1 << 20;

  std::puts("[1] a growing chat writes only its new blocks");
  fresh();
  { Dsv41PrefixCache c(MiB, 1); CHECK(c.configure_disk_tier(dir, 512 * MiB, 1), " "); const Toks t = rnd(r, 200 * B + 5); size_t whole = 0;
    for (int n = 140; n <= 200; n += 10) { CHECK(save(c, t, n * B), "n=%d", n); whole += static_cast<size_t>(n) * kDiskPagePaddedBytes; }
    const size_t wrote = c.stats().disk_save_bytes; std::printf("  wrote %.1f MiB; whole prompts would be %.1f MiB\n", wrote / 1048576.0, whole / 1048576.0);
    CHECK(wrote < 200 * kDiskPagePaddedBytes + 7 * 320000 + 20 * 4096, "wrote=%zu", wrote); CHECK(wrote == dir_bytes(dir) && wrote == c.disk_used_bytes(), " ");
    CHECK(save(c, t, 200 * B) && c.stats().disk_save_bytes == wrote, "saving again must write nothing");
    for (int n = 140; n <= 200; n += 10) CHECK(load(c, t, n * B) == 1, "n=%d", n);
    const auto l = c.lookup_disk_candidates(t, 1 << 30); CHECK(l.size() == 7 && l.front() == 200 * B && l.back() == 140 * B, "%zu", l.size());
    // Another chat with the same first 100 blocks.
    Toks u = t; for (size_t i = 100 * B + 3; i < u.size(); ++i) u[i] ^= 1; CHECK(c.lookup_disk_candidates(u, 1 << 30).empty(), " ");
    CHECK(save(c, u, 110 * B), " "); CHECK(c.stats().disk_save_bytes - wrote < 10 * kDiskPagePaddedBytes + 320000, "shared start must not be written again");
    CHECK(load(c, u, 110 * B) == 1 && load(c, t, 200 * B) == 1, " ");
    // Any shared block can be read, saved window or not.
    Toks v = t; for (size_t i = 173 * B + 9; i < v.size(); ++i) v[i] ^= 1;
    CHECK(c.lookup_disk_pages(v, 1 << 30) == 173 * B, "%d", c.lookup_disk_pages(v, 1 << 30)); CHECK(c.lookup_disk_candidates(v, 1 << 30).front() == 170 * B, " ");
    for (const int first : {0, 1, 127, 128, 139, 140, 172}) CHECK(load_part(c, v, first, 173) == 1, "first=%d", first);
    CHECK(load_part(c, v, 0, 174) == 0, "block 174 differs");
    std::puts("[2] restart");
    Dsv41PrefixCache d(MiB, 1); CHECK(d.configure_disk_tier(dir, 512 * MiB, 1), " "); CHECK(d.disk_used_bytes() == dir_bytes(dir) && d.disk_num_entries() == files(dir), " ");
    CHECK(load(d, t, 200 * B) == 1 && load(d, t, 150 * B) == 1 && load(d, u, 110 * B) == 1, " ");
    Dsv41PrefixCache o(MiB, 2); CHECK(o.configure_disk_tier(dir, 512 * MiB, 2), " "); CHECK(o.disk_num_entries() == 0 && o.lookup_disk_candidates(t, 1 << 30).empty(), "other model must not match"); CHECK(files(dir) == d.disk_num_entries(), "and must not remove files");
    std::puts("[3] damaged file");
    for (auto& e : fs::directory_iterator(dir)) if (e.path().filename().string().rfind("p0019200_", 0) == 0) flip(e.path(), 4096 + 3 * kDiskPagePaddedBytes + 777);
    CHECK(load(d, t, 200 * B) == 0, "damage must be noticed"); CHECK(load(d, t, 140 * B) == 1, "blocks before it stay"); CHECK(d.lookup_disk_candidates(t, 1 << 30).front() == 140 * B, " ");
    CHECK(d.disk_used_bytes() == dir_bytes(dir), " "); CHECK(save(d, t, 200 * B) && load(d, t, 200 * B) == 1, "must be repaired by the next save");
  }
  std::puts("[4] files from an older version, cut-short files, damaged header");
  fresh();
  { std::vector<char> z(8192); uint64_t magic = 0x3130564B31345344ULL; uint32_t v = 2; std::memcpy(z.data(), &magic, 8); std::memcpy(z.data() + 8, &v, 4); std::ofstream(dir / "p0000128_00.dsv41kv", std::ios::binary).write(z.data(), 8192); std::ofstream(dir / "keep.txt") << "x";
    { Dsv41PrefixCache c(MiB, 1); c.configure_disk_tier(dir, 64 * MiB, 1); CHECK(files(dir) == 1 && fs::exists(dir / "keep.txt"), " "); const Toks t = rnd(r, 900); save(c, t, 3 * B); const Toks u = rnd(r, 900); save(c, u, 3 * B); CHECK(files(dir) == 5, " "); }
    int k = 0; for (auto& e : fs::directory_iterator(dir)) if (e.path().filename().string()[0] == 'p') { if (k++) flip(e.path(), 100); else fs::resize_file(e.path(), e.file_size() - 4096); }
    Dsv41PrefixCache c(MiB, 1); c.configure_disk_tier(dir, 64 * MiB, 1); CHECK(c.disk_num_entries() == 0 && files(dir) == 1, "entries=%zu files=%zu", c.disk_num_entries(), files(dir)); }

  std::puts("[5] random chats in a small cache");
  fresh();
  { const size_t cap = 12 * MiB; auto c = std::make_unique<Dsv41PrefixCache>(MiB, 1); c->configure_disk_tier(dir, cap, 1); std::vector<Toks> chats; int hits = 0, saves = 0, refused = 0;
    for (int step = 0; step < 1500; ++step) {
      const int op = static_cast<int>(r() % 100);
      if (chats.empty() || op < 12) chats.push_back(rnd(r, 60 * B));
      else if (op < 25) { Toks u = chats[r() % chats.size()]; for (size_t i = r() % u.size(); i < u.size(); ++i) u[i] ^= 1; chats.push_back(u); }
      else if (op < 27) { c = std::make_unique<Dsv41PrefixCache>(MiB, 1); c->configure_disk_tier(dir, cap, 1); }
      const Toks& t = chats[chats.size() - 1 - r() % std::min<size_t>(chats.size(), 6)];
      if (op & 1) { const int n = 1 + static_cast<int>(r() % 59); (save(*c, t, n * B) ? saves : refused)++; if (n < 59) CHECK(load(*c, t, n * B) == 1, "just saved, step %d", step); }
      else for (const int len : c->lookup_disk_candidates(t, 1 << 30)) { CHECK(load(*c, t, len) == 1, "listed but not readable, step %d", step); ++hits; }
      if (const int n = c->lookup_disk_pages(t, 1 << 30) / B; n > 0) CHECK(load_part(*c, t, static_cast<int>(r() % static_cast<unsigned>(n)), n) == 1, "partial read, step %d", step);
      const size_t on = dir_bytes(dir); CHECK(on == c->disk_used_bytes() && on <= cap && files(dir) == c->disk_num_entries(), "step %d: %zu on disk, %zu counted", step, on, c->disk_used_bytes());
      if (fails > 20) return 1;
    }
    std::printf("  saves=%d refused=%d restores=%d\n", saves, refused, hits); CHECK(refused == 0 && hits > 100, " "); }
  fs::remove_all(dir);
  std::printf(fails ? "FAILED (%d)\n" : "PASS\n", fails);
  return fails != 0;
}
