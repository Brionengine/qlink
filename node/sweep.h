// The decoder, one source for NVIDIA GPUs (CUDA) and AMD processors (C++ vectors).
//
// Stored value: a line of d data qubits with d-1 helpers between them, checked R times. A helper's alarm at time t says that its two neighbours'
// agreement changed. For every data qubit the unknown is its whole history: one bit per time step, 2^(R+1) histories. The sweep goes from the first
// qubit to the last and keeps the total weight of each history, so the answer adds up EVERY explanation of the alarms instead of picking one.
//   index bit t (t < R): the qubit's state at time t, relative to what the alarms so far demand;  bit R: its state at the final read-out.
// All numbers are positive and only added or multiplied, so 32-bit arithmetic loses nothing that matters.
#pragma once
#include <cstdint>
#include <cstring>
#ifdef __CUDACC__
#define HD __device__ __forceinline__
#else
#define HD inline
#endif

namespace sweep {
constexpr int MAXD = 15, MAXR = 10, REACH = 4;

// Odds p/(1-p) of each independent error. Plain floats in this exact order on the wire.
struct Odds {
  float helper[MAXD - 1][MAXR][REACH]; // helper j wrong at times t .. t+k
  float mid[MAXD][MAXR];               // qubit j flips at time t after its right helper looked and before its left one did
  float idle[MAXD][MAXR + 1];          // qubit j flips before time t (t = R: before or at the final read-out)
};

HD uint32_t insert0(uint32_t i, int b) { return ((i >> b) << (b + 1)) | (i & ((1u << b) - 1)); }

// Each state may also be reached through an error that flips the bits of `mask`, whose lowest bit is `lo`.
template <class F, class C> HD void either(F *v, uint32_t size, uint32_t mask, int lo, float odds, C &c) {
  for (uint32_t i = c.first(); i < size / 2; i += c.step()) {
    uint32_t x = insert0(i, lo), y = x ^ mask;
    F a = v[x], b = v[y];
    v[x] = a + b * odds;
    v[y] = b + a * odds;
  }
  c.sync();
}

// The qubit's own history pays for each change between time t-1 and t; `same` and `diff` already include what this run's alarms demand.
template <class F, class C> HD void pay(F *v, uint32_t size, int t, F same, F diff, C &c) {
  for (uint32_t x = c.first(); x < size; x += c.step()) {
    uint32_t change = (x >> t) ^ (t ? x >> (t - 1) : 0u);
    v[x] = v[x] * ((change & 1) ? diff : same);
  }
  c.sync();
}

// c.load(j): alarms of helper j are added to the running demand.  c.price(t, odds, same, diff): prices for this run.
template <class F, class C> HD void run(F *v, int d, int R, const Odds &o, C &c) {
  const uint32_t size = 1u << (R + 1);
  for (uint32_t x = c.first(); x < size; x += c.step()) v[x] = c.one();
  c.sync();
  for (int j = 0; j < d; ++j) {
    const bool inner = j > 0 && j < d - 1;
    for (int t = R; t >= 0; --t) {
      if (inner && t < R) either(v, size, 1u << t, t, o.mid[j][t], c);
      F same, diff;
      c.price(t, o.idle[j][t], same, diff);
      pay(v, size, t, same, diff, c);
    }
    if (j == d - 1) break;
    for (int k = 0; k < REACH; ++k)
      for (int t = 0; t + k < R; ++t)
        if (o.helper[j][t][k] > 0) either(v, size, ((2u << k) - 1) << t, t, o.helper[j][t][k], c);
    c.normalise(v, size);
    c.load(j);
  }
}
} // namespace sweep
