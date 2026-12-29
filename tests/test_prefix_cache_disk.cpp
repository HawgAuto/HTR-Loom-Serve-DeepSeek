// Disk prefix cache: what is written, what comes back, eviction, restarts and damaged files. Needs no GPU or model.
// Usage: test_prefix_cache_disk [DIR]   (DIR must support O_DIRECT; it is emptied)
#include "prefix_cache.hpp"
#include "window_pool.hpp"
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

  std::puts("[6] windows are written late, and only the newest of a chat");
  fresh();
  { struct Snap { int num_layers = 20; std::vector<uint8_t> data; int dspark_layers = 0; std::vector<uint8_t> dspark_data; };
    using Pool = WindowPool<Snap>; const auto t0 = Pool::Clock::now(); const auto sec = [](int s) { return std::chrono::seconds(s); };
    Dsv41PrefixCache c(MiB, 1); CHECK(c.configure_disk_tier(dir, 512 * MiB, 1), " "); std::vector<int> wrote;
    Pool pool; auto reset = [&](size_t room) { pool.configure(room, sec(300)); wrote.clear(); };
    pool.set_writer([&](const WindowKey& k, const Snap& s) { wrote.push_back(k.prefix_len / B); return c.save_window_to_disk(k.prefix_len, k.digest, s.data.data(), s.data.size()); });
    auto pages = [&](const Toks& t, int n) { std::vector<KvPage128> p(static_cast<size_t>(n)); std::vector<const KvPage128*> q; for (int b = 0; b < n; ++b) { fill(p[static_cast<size_t>(b)], seed_of(t, (b + 1) * B)); q.push_back(&p[static_cast<size_t>(b)]); } return c.save_pages_to_disk(t, n * B, q); };
    auto put = [&](const Toks& t, int n, uint64_t turn, int at) { const auto h = c.block_hashes(t, n); Snap s; s.data = window(t, n * B); pool.put_new(WindowKey{n * B, h.back()}, std::move(s), turn, h, t0 + sec(at)); };
    const Toks t = rnd(r, 60 * B); reset(64 * MiB); CHECK(!pool.next_due(), " ");
    // Ten turns, a window after each prompt and each reply: only the last turn's two are written, once.
    for (int k = 1; k <= 10; ++k) { CHECK(pages(t, 5 * k), " "); put(t, 5 * k - 2, static_cast<uint64_t>(k), 10 * k); put(t, 5 * k, static_cast<uint64_t>(k), 10 * k + 5); }
    CHECK(wrote.empty() && c.lookup_disk_candidates(t, 1 << 30).empty() && c.lookup_disk_pages(t, 1 << 30) == 50 * B, "pages at once, windows not yet");
    CHECK(pool.next_due() == t0 + sec(400), " "); CHECK(pool.write_idle(t0 + sec(399)) == 0 && pool.write_idle(t0 + sec(402)) == 1 && pool.write_idle(t0 + sec(405)) == 1 && !pool.next_due(), " ");
    CHECK(pool.write_all() == 0 && load(c, t, 48 * B) == 1 && load(c, t, 50 * B) == 1 && c.lookup_disk_candidates(t, 1 << 30).size() == 2, " ");
    // The next prompt drops the thinking text, so it leaves the chat after the previous prompt: that turn's reply window goes too.
    const Toks a = rnd(r, 40 * B); Toks b = a; for (size_t i = 20 * B + 5; i < b.size(); ++i) b[i] ^= 1; reset(64 * MiB);
    pages(a, 30); pages(b, 35); put(a, 20, 1, 0); put(a, 30, 1, 0); put(b, 35, 2, 0); CHECK(pool.write_all() == 1 && wrote == std::vector<int>{35}, " ");
    // Two chats do not affect each other; asking the same prompt again still leaves one to write.
    const Toks x = rnd(r, 20 * B), y = rnd(r, 20 * B); reset(64 * MiB); pages(x, 10); pages(y, 12); put(x, 10, 1, 0); put(y, 12, 2, 0); put(x, 10, 3, 0); CHECK(pool.write_all() == 2, " ");
    reset(64 * MiB); put(x, 10, 4, 0); const auto before = files(dir); pool.write_all(); CHECK(files(dir) == before, "a window on disk must not be written twice");
    // Full pool: the oldest goes to disk. Without its pages on disk, a window is not written.
    reset(700000); std::vector<Toks> many; for (int k = 0; k < 5; ++k) { many.push_back(rnd(r, 9 * B)); pages(many.back(), 8); put(many.back(), 8, static_cast<uint64_t>(k + 1), 0); }
    CHECK(wrote.size() == 3 && load(c, many[0], 8 * B) == 1 && load(c, many[2], 8 * B) == 1 && c.lookup_disk_candidates(many[3], 1 << 30).empty(), "%zu", wrote.size()); CHECK(pool.used_bytes() <= 700000, " ");
    CHECK(pool.write_all() == 2 && load(c, many[4], 8 * B) == 1, "shutdown"); const Toks z = rnd(r, 9 * B); put(z, 8, 9, 0); CHECK(pool.write_all() == 0 && !pool.next_due(), " ");
    CHECK(dir_bytes(dir) == c.disk_used_bytes() && files(dir) == c.disk_num_entries(), " "); }
  fs::remove_all(dir);
  std::printf(fails ? "FAILED (%d)\n" : "PASS\n", fails);
  return fails != 0;
}
