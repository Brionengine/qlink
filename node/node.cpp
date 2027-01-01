// One machine of the link. NVIDIA's CUDA-Q Realtime dispatcher (the software of NVQLink) serves the requests; this program gives it a transport and our decoder.
//   wire -> reader thread -> RX ring -> NVIDIA's dispatcher -> decoder -> TX ring -> writer thread -> wire
// The wire is standard input and output, so the program is reached through SSH and opens no network port.
#include "backend.h"
#include "cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h"
#include "cudaq/realtime/daemon/dispatcher/host_dispatch_loop.h"
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <thread>
#include <unistd.h>
#include <vector>
using namespace cudaq::realtime;
namespace {
constexpr size_t SLOTS = 4, SLOT = 4u << 20;
struct Work { uint32_t d, R, n, zero; }; // then Odds, then alarms of 16 bits: all runs of the first helper, then of the next. Answers: compute seconds (double), then one 16-bit float per run
enum { OK = 0, BAD = 1, FAILED = 2 };
bool all(int fd, void *p, size_t n, bool in) { auto *c = (char *)p; while (n) { ssize_t k = in ? read(fd, c, n) : write(fd, c, n); if (k <= 0) return false; c += k; n -= k; } return true; }
int32_t decode(const uint8_t *a, uint32_t len, uint8_t *out, size_t room, uint32_t &made) {
  Work w; sweep::Odds o; if (len < sizeof w + sizeof o) return BAD; memcpy(&w, a, sizeof w); memcpy(&o, a + sizeof w, sizeof o);
  if (w.d < 3 || w.d > sweep::MAXD || w.R < 2 || w.R > sweep::MAXR || w.n < 1 || w.n > 1u << 20) return BAD;
  if (len != sizeof w + sizeof o + size_t(w.n) * (w.d - 1) * 2 || w.n * 2ul + 8 > room) return BAD;
  for (size_t i = 0; i < sizeof o / 4; ++i) { float f = ((const float *)&o)[i]; if (!(f >= 0 && f < 10)) return BAD; }
  auto t = std::chrono::steady_clock::now(); const int h = w.d - 1; static std::vector<uint16_t> e; static std::vector<float> L; e.resize(size_t(w.n) * h); L.resize(w.n); // one dispatcher thread, so no lock
  const uint16_t *in = (const uint16_t *)(a + sizeof w + sizeof o); for (int j = 0; j < h; ++j) for (uint32_t i = 0; i < w.n; ++i) e[size_t(i) * h + j] = in[size_t(j) * w.n + i];
  if (!backend_decode(o, w.d, w.R, w.n, e.data(), L.data())) return FAILED;
  auto *half = (_Float16 *)(out + 8); for (uint32_t i = 0; i < w.n; ++i) half[i] = (_Float16)std::min(std::max(L[i], -999.f), 999.f);
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); memcpy(out, &s, 8); made = 8 + w.n * 2; return OK;
}
template <int WHAT> void handler(const void *rx, void *tx, size_t size) {
  auto *q = (const RPCHeader *)rx; auto *r = (RPCResponse *)tx; auto *out = (uint8_t *)tx + sizeof *r; uint32_t made = 0; int32_t st = OK;
  if (q->arg_len > size - sizeof *q) st = BAD;
  else if (WHAT == 0) { std::string s = backend_name(); made = s.size(); memcpy(out, s.data(), made); }
  else if (WHAT == 1) { made = q->arg_len; memcpy(out, (const uint8_t *)rx + sizeof *q, made); }
  else st = decode((const uint8_t *)rx + sizeof *q, q->arg_len, out, size - sizeof *r, made);
  *r = {RPC_MAGIC_RESPONSE, st, made, q->request_id, q->ptp_timestamp};
}
uint64_t flag(volatile uint64_t *f) { return __atomic_load_n(f, __ATOMIC_ACQUIRE); }
void idle(unsigned &n) { if (++n > 2000) usleep(50); }
}
int main(int argc, char **argv) {
  std::vector<uint8_t> rx(SLOTS * SLOT), tx(SLOTS * SLOT); alignas(64) volatile uint64_t rf[SLOTS] = {}, tf[SLOTS] = {};
  cudaq_ringbuffer_t ring{}; ring.rx_flags = ring.rx_flags_host = rf; ring.tx_flags = ring.tx_flags_host = tf; ring.rx_data = ring.rx_data_host = rx.data(); ring.tx_data = ring.tx_data_host = tx.data(); ring.rx_stride_sz = ring.tx_stride_sz = SLOT;
  cudaq_function_entry_t f[3]{}; const char *names[] = {"qlink_name", "qlink_echo", "qlink_decode"}; cudaq_host_rpc_fn_t fn[] = {handler<0>, handler<1>, handler<2>};
  for (int i = 0; i < 3; ++i) { f[i].handler.host_fn = fn[i]; f[i].function_id = fnv1a_hash(names[i]); f[i].dispatch_mode = CUDAQ_DISPATCH_HOST_CALL; }
  cudaq_function_table_t table{f, 3}; cudaq_dispatcher_config_t cfg{}; cfg.num_slots = SLOTS; cfg.slot_size = SLOT; cfg.dispatch_path = CUDAQ_DISPATCH_PATH_HOST; cfg.dispatch_mode = CUDAQ_DISPATCH_HOST_CALL; cfg.kernel_type = CUDAQ_KERNEL_REGULAR;
  volatile int stop = 0; uint64_t served = 0; std::thread dispatcher(cudaq_host_ring_dispatch_loop, &ring, &table, &cfg, &stop, &served);
  auto put = [&](size_t s) { __atomic_store_n(&rf[s], (uint64_t)(rx.data() + s * SLOT), __ATOMIC_RELEASE); };
  if (argc > 1 && std::string(argv[1]) == "--latency") { // the time through NVIDIA's dispatcher and our decoder, without the network: one run per request
    for (int what : {1, 2}) { std::vector<double> t; Work w{15, 10, 1, 0}; uint32_t len = what == 1 ? 32 : sizeof w + sizeof(sweep::Odds) + 28;
      for (int i = 0; i < 20000; ++i) { size_t s = i % SLOTS; auto *q = (RPCHeader *)(rx.data() + s * SLOT); *q = {RPC_MAGIC_REQUEST, f[what].function_id, len, (uint32_t)i, 0}; if (what == 2) { memcpy(q + 1, &w, sizeof w); auto *o = (float *)((uint8_t *)(q + 1) + sizeof w); for (size_t k = 0; k < sizeof(sweep::Odds) / 4; ++k) o[k] = .01f; memset((uint8_t *)o + sizeof(sweep::Odds), 0, 28); }
        auto a = std::chrono::steady_clock::now(); put(s); while (!flag(&tf[s])) {} t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count()); __atomic_store_n(&tf[s], 0, __ATOMIC_RELEASE); }
      std::sort(t.begin(), t.end()); printf("%s: middle %.2f us, 99%% under %.2f us\n", what == 1 ? "echo" : "decode one run", t[t.size() / 2], t[t.size() * 99 / 100]); }
    stop = 1; dispatcher.join(); return 0;
  }
  std::atomic<uint64_t> in{0}; std::atomic<bool> end{false};
  std::thread writer([&] { for (uint64_t k = 0;; ++k) { size_t s = k % SLOTS; unsigned n = 0; while (!flag(&tf[s])) { if (end && k == in) return; idle(n); } auto *r = (RPCResponse *)(tx.data() + s * SLOT); if (!all(1, r, sizeof *r + r->result_len, false)) _exit(1); __atomic_store_n(&tf[s], 0, __ATOMIC_RELEASE); } });
  for (uint64_t k = 0;; ++k) { // a slot is free once its answer has left
    size_t s = k % SLOTS; unsigned n = 0; while (flag(&rf[s]) || flag(&tf[s])) idle(n); auto *q = (RPCHeader *)(rx.data() + s * SLOT);
    if (!all(0, q, sizeof *q, true)) break;
    if (q->magic != RPC_MAGIC_REQUEST || q->arg_len > SLOT - sizeof *q) { fprintf(stderr, "not a request of this link\n"); _exit(2); }
    bool known = false; for (auto &x : f) known |= x.function_id == q->function_id;
    if (!known) { fprintf(stderr, "unknown request\n"); _exit(2); }
    if (!all(0, q + 1, q->arg_len, true)) break;
    in = k + 1; put(s);
  }
  end = true; writer.join(); stop = 1; dispatcher.join(); return 0;
}
