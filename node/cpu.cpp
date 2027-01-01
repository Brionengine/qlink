// AMD (or any) processor: 8 runs side by side in one vector, one thread per core.
#include "backend.h"
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>
namespace {
constexpr int L = 8;
typedef float V __attribute__((vector_size(4 * L)));
struct Ctx {
  const uint16_t *e; int h; uint16_t D[L] = {};
  uint32_t first() const { return 0; }
  uint32_t step() const { return 1; }
  void sync() {}
  V one() const { return V{} + 1.f; }
  void load(int j) { for (int l = 0; l < L; ++l) D[l] ^= e[l * h + j]; }
  void price(int t, float odds, V &same, V &diff) const { for (int l = 0; l < L; ++l) { bool b = D[l] >> t & 1; same[l] = b ? odds : 1.f; diff[l] = b ? 1.f : odds; } }
  void normalise(V *v, uint32_t size) const { V m{}; for (uint32_t x = 0; x < size; ++x) m = v[x] > m ? v[x] : m; for (int l = 0; l < L; ++l) m[l] = m[l] > 0 ? 1.f / m[l] : 1.f; for (uint32_t x = 0; x < size; ++x) v[x] *= m; }
};
}
std::string backend_name() {
  char line[256]; std::string name = "processor"; if (FILE *f = fopen("/proc/cpuinfo", "r")) { while (fgets(line, sizeof line, f)) if (!strncmp(line, "model name", 10)) { name = strchr(line, ':') + 2; name.pop_back(); break; } fclose(f); }
  return name + ", " + std::to_string(std::thread::hardware_concurrency()) + " threads";
}
bool backend_decode(const sweep::Odds &o, int d, int R, uint32_t n, const uint16_t *e, float *out) {
  std::atomic<uint32_t> next{0}; const int h = d - 1; const uint32_t size = 1u << (R + 1), block = 64;
  auto work = [&] {
    std::vector<V> v(size); uint16_t pad[L * sweep::MAXD];
    for (uint32_t b; (b = next.fetch_add(block)) < n;)
      for (uint32_t s = b; s < n && s < b + block; s += L) {
        const uint16_t *src = e + size_t(s) * h; const uint32_t have = n - s < L ? n - s : L;
        if (have < L) { memset(pad, 0, sizeof pad); memcpy(pad, src, have * h * 2); src = pad; }
        Ctx c{src, h}; sweep::run(v.data(), d, R, o, c); V z[2]{};
        for (uint32_t x = 0; x < size; ++x) z[x >> R & 1] += v[x];
        for (uint32_t l = 0; l < have; ++l) out[s + l] = std::log(z[0][l]) - std::log(z[1][l]);
      }
  };
  unsigned k = n <= block ? 1 : std::thread::hardware_concurrency(); std::vector<std::thread> t; for (unsigned i = 1; i < k; ++i) t.emplace_back(work); work(); for (auto &x : t) x.join(); return true;
}
