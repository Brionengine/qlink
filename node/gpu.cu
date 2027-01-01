// NVIDIA GPU: one block of threads per run, the histories in the block's fast shared memory.
#include "backend.h"
#include <cuda_runtime.h>
#include <mutex>
namespace {
constexpr int T = 64;
struct Ctx {
  const uint16_t *e; unsigned *top; uint16_t D; int id;
  __device__ uint32_t first() const { return id; }
  __device__ uint32_t step() const { return T; }
  __device__ void sync() { __syncthreads(); }
  __device__ float one() const { return 1.f; }
  __device__ void load(int j) { D ^= e[j]; }
  __device__ void price(int t, float odds, float &same, float &diff) const { bool b = D >> t & 1; same = b ? odds : 1.f; diff = b ? 1.f : odds; }
  __device__ void normalise(float *v, uint32_t size) {
    float m = 0; if (id == 0) *top = 0; __syncthreads();
    for (uint32_t x = id; x < size; x += T) m = fmaxf(m, v[x]);
    atomicMax(top, __float_as_uint(m)); __syncthreads(); // positive floats order like their bits
    m = __uint_as_float(*top); m = m > 0 ? 1.f / m : 1.f;
    for (uint32_t x = id; x < size; x += T) v[x] *= m;
    __syncthreads();
  }
};
__global__ void kernel(const sweep::Odds *o, int d, int R, const uint16_t *e, float *out) {
  extern __shared__ float v[]; __shared__ unsigned top; __shared__ float z[2][T]; const uint32_t size = 1u << (R + 1);
  Ctx c{e + size_t(blockIdx.x) * (d - 1), &top, 0, int(threadIdx.x)}; sweep::run(v, d, R, *o, c); float a[2] = {0, 0};
  for (uint32_t x = c.id; x < size; x += T) a[x >> R & 1] += v[x];
  z[0][c.id] = a[0]; z[1][c.id] = a[1]; __syncthreads();
  if (c.id == 0) { float s0 = 0, s1 = 0; for (int i = 0; i < T; ++i) { s0 += z[0][i]; s1 += z[1][i]; } out[blockIdx.x] = logf(s0) - logf(s1); }
}
struct Mem { void *p = nullptr; size_t n = 0; void *get(size_t k) { if (k > n) { if (p) cudaFreeHost(p); p = nullptr; n = 0; if (cudaMallocHost(&p, k) != cudaSuccess) return nullptr; n = k; } return p; } } mo, me, mr;
std::mutex lock;
}
std::string backend_name() { cudaDeviceProp p; return cudaGetDeviceProperties(&p, 0) == cudaSuccess ? std::string(p.name) + " GPU" : "no GPU"; }
bool backend_decode(const sweep::Odds &o, int d, int R, uint32_t n, const uint16_t *e, float *out) {
  std::lock_guard<std::mutex> g(lock); auto *O = (sweep::Odds *)mo.get(sizeof o); auto *E = (uint16_t *)me.get(size_t(n) * (d - 1) * 2); auto *r = (float *)mr.get(n * 4ul); if (!O || !E || !r) return false;
  *O = o; memcpy(E, e, size_t(n) * (d - 1) * 2); // memory that both the processor and the GPU see directly
  for (uint32_t s = 0; s < n; s += 65535) { uint32_t k = n - s < 65535 ? n - s : 65535; kernel<<<k, T, 4u << (R + 1)>>>(O, d, R, E + size_t(s) * (d - 1), r + s); }
  if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) return false;
  memcpy(out, r, n * 4ul); return true;
}
