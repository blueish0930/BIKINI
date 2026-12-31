/* SPDX-License-Identifier: GPL-2.0-or-later
 * CUDA backend for GTE Burst volumes. Only page addresses are dense. Each
 * immutable field snapshot keeps exactly one page per supported brick.
 * Scratch allocations use the stream ordered CUDA pool. No dense grid copies. */
#include "pyro_brick_pool.h"
#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  undef min
#  undef max
#  include <GL/gl.h>
#endif
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <cuda_fp16.h>
#include <atomic>
#include <condition_variable>
#include <thread>
#include <type_traits>
#include <vector>
#include <cstring>
#include <algorithm>
#include <memory>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <mutex>
#include <chrono>
using namespace brickfx;
namespace {
#define HD __host__ __device__ __forceinline__
#define D __device__ __forceinline__
#define CHECK(x)                                                                                   \
  do {                                                                                             \
    cudaError_t e = (x);                                                                           \
    if (e != cudaSuccess) {                                                                        \
      fprintf(stderr, "[Pool] line %d %s\n", __LINE__, cudaGetErrorString(e));                     \
      throw std::runtime_error(#x);                                                                \
    }                                                                                              \
  } while (0)
using F = float3;
using I = int3;
HD F V(float x, float y, float z) { return make_float3(x, y, z); }
HD I P(int x, int y, int z) { return make_int3(x, y, z); }
HD F operator+(F a, F b) { return V(a.x + b.x, a.y + b.y, a.z + b.z); }
HD F operator-(F a, F b) { return V(a.x - b.x, a.y - b.y, a.z - b.z); }
HD F operator*(F a, float b) { return V(a.x * b, a.y * b, a.z * b); }
HD F mul(F a, F b) { return V(a.x * b.x, a.y * b.y, a.z * b.z); }
HD I operator+(I a, I b) { return P(a.x + b.x, a.y + b.y, a.z + b.z); }
HD I operator-(I a, I b) { return P(a.x - b.x, a.y - b.y, a.z - b.z); }
HD I operator*(I a, int b) { return P(a.x * b, a.y * b, a.z * b); }
HD F vec(I a) { return V(a.x, a.y, a.z); }
HD F vec(const float *a) { return V(a[0], a[1], a[2]); }
HD F xyz(float4 a) { return V(a.x, a.y, a.z); }
HD float4 Q(F a, float b) { return make_float4(a.x, a.y, a.z, b); }
HD float dp(F a, F b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD float len(F a) { return sqrtf(dp(a, a)); }
HD F unit(F a) { return a * (1.f / fmaxf(len(a), 1.e-7f)); }
HD F cross3(F a, F b) {
  return V(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
HD float sat(float a) { return fminf(1.f, fmaxf(0.f, a)); }
HD float sm(float a, float b, float t) {
  t = sat((t - a) / fmaxf(b - a, 1.e-7f));
  return t * t * (3 - 2 * t);
}
HD float mix(float a, float b, float f) { return a + (b - a) * f; }
HD F mix(F a, F b, float f) { return a + (b - a) * f; }
HD float4 mix(float4 a, float4 b, float f) { return Q(mix(xyz(a), xyz(b), f), mix(a.w, b.w, f)); }
HD int linear(I p, int n) { return (p.z * n + p.y) * n + p.x; }
HD I decode(int k, int n) { return P(k % n, k / n % n, k / (n * n)); }
HD I tile(I p) { return P(p.x >> 3, p.y >> 3, p.z >> 3); }
HD I floor3(F p) { return P(int(floorf(p.x)), int(floorf(p.y)), int(floorf(p.z))); }
HD bool inside(I p, int n) {
  return unsigned(p.x) < unsigned(n) && unsigned(p.y) < unsigned(n) && unsigned(p.z) < unsigned(n);
}
HD unsigned hash32(unsigned a) {
  a ^= a >> 16;
  a *= 0x7feb352du;
  a ^= a >> 15;
  a *= 0x846ca68bu;
  return a ^ (a >> 16);
}
D float random01(unsigned n) { return (hash32(n) >> 8) * 0x1p-24f; }
D unsigned pack_pair(__half2 a) {
  return __half_as_ushort(a.x) | (unsigned(__half_as_ushort(a.y)) << 16);
}
D __half2 unpack_pair(unsigned a) {
  return __halves2half2(__ushort_as_half(a & 65535), __ushort_as_half(a >> 16));
}
D uint2 pack(float4 a) {
  return make_uint2(pack_pair(__floats2half2_rn(a.x, a.y)), pack_pair(__floats2half2_rn(a.z, a.w)));
}
D float4 unpack(uint2 a) {
  float2 b = __half22float2(unpack_pair(a.x)), c = __half22float2(unpack_pair(a.y));
  return make_float4(b.x, b.y, c.x, c.y);
}
struct alignas(16) Cell {
  uint2 s, v;
}; // density, temperature, flame, fuel | MAC xyz, divergence
struct Fields {
  float4 s, v;
};
D Fields get(Cell a) { return {unpack(a.s), unpack(a.v)}; }
D Cell put(Fields a) { return {pack(a.s), pack(a.v)}; }
D Fields mix(Fields a, Fields b, float f) { return {mix(a.s, b.s, f), mix(a.v, b.v, f)}; }
struct Grid {
  // count bounds reserved slots and launch sizes. Only *active slots are live.
  int n, m, ground, walls, count;
  // A published volume is always Cell[]. Between source and final
  // corrector use two equally sized planes within the same allocation.
  // The two layouts address the identical uint2 lane bits.
  int lane_stride = 2, velocity_base = 1;
  template<typename T> using LaneOf = std::conditional_t<std::is_const_v<T>, const uint2, uint2>;
  template<typename T> D auto &scalars(T *a, int i) const
  {
    return reinterpret_cast<LaneOf<T> *>(a)[i * lane_stride];
  }
  template<typename T> D auto &faces(T *a, int i) const
  {
    return reinterpret_cast<LaneOf<T> *>(a)[velocity_base + i * lane_stride];
  }
  D Cell loadCell(const Cell *a, int i) const { return {scalars(a, i), faces(a, i)}; }
  D void writeCell(Cell *a, int i, Cell x) const
  {
    scalars(a, i) = x.s;
    faces(a, i) = x.v;
  }
  int *active;
  D int live() const { return __ldg(active); }
  D bool wallClosed(int face) const { return (walls & (1 << face)) != 0; }
  int *map;
  int *list;
  int *adj;
  I *origins;
  uint8_t *solid;
  uint2 *solidVel;
  /* The coarse-grid correction lives on the enclosing Cartesian grid.
   * Extend the fine residual by zero in solids. Majority masks on successive
   * levels otherwise create spurious internal Neumann walls, and trilinear
   * interpolation of zero pressure in a masked parent injects a pressure jump.
   * Restrict, relax, project and measure against the exact fine solid mask. */
  template <int B = 8> D bool isSolidAt(int idx) const {
    return B == 8 && idx >= 0 && solid != nullptr && solid[idx] != 0;
  }
  D int page(I b) const { return inside(b, m) ? __ldg(&map[linear(b, m)]) - 1 : -1; }
  template <int B = 8> D I coord(int id) const {
    if constexpr (B == 8) {
      return origins[id >> 9] * 8 + P(id & 7, (id >> 3) & 7, (id >> 6) & 7);
    } else if constexpr (B == 4) {
      return origins[id >> 6] * 4 + P(id & 3, (id >> 2) & 3, (id >> 4) & 3);
    } else if constexpr (B == 2) {
      return origins[id >> 3] * 2 + P(id & 1, (id >> 1) & 1, (id >> 2) & 1);
    } else {
      return origins[id];
    }
  }
  template <int B = 8> D int index(I p) const {
    if ((p.x | p.y | p.z) < 0)
      return -1;
    constexpr int sh = (B == 8) ? 3 : (B == 4 ? 2 : (B == 2 ? 1 : 0));
    I b = P(p.x >> sh, p.y >> sh, p.z >> sh);
    int a = page(b);
    if (a < 0)
      return -1;
    if constexpr (B == 1)
      return a;
    return (a << (sh * 3)) | ((p.z & (B - 1)) << (sh * 2)) | ((p.y & (B - 1)) << sh) |
           (p.x & (B - 1));
  }
  template <int Plane> D int nextFace(int i) const {
    constexpr int ax = Plane >> 1;
    constexpr int pos = Plane & 1;
    constexpr int sh = ax * 3;
    constexpr int stride = 1 << sh;
    int loc = i & 511;
    int u = (loc >> sh) & 7;
    if (u != (pos ? 7 : 0))
      return i + (pos ? stride : -stride);
    int nbr = __ldg(&adj[Plane * count + (i >> 9)]);
    return nbr < 0 ? -1 : (nbr << 9) + (loc + (pos ? -7 * stride : 7 * stride));
  }
};
__global__ void noiseTable(char4 *table) {
  unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned h = hash32(id * 2713u + 923u);
  table[id] = make_char4(char(h), char(h >> 8), char(h >> 16), char(h >> 24));
}
struct Runtime {
  cudaArray_t noise = nullptr;
  cudaTextureObject_t noiseTex = 0;
  cudaStream_t stream = nullptr;
  cudaStream_t copy_stream = nullptr;
  cudaMemPool_t pool = nullptr;
  int device = 0;
  std::mutex lock;
  std::mutex copy_lock;
  size_t allocated = 0, peak = 0;
  int *status = nullptr;
  cudaEvent_t topology_ready{};
  int32_t *pin_origins[2] = {nullptr, nullptr};
  uint32_t *pin_occ[2] = {nullptr, nullptr};
  uint32_t *pin_s[2] = {nullptr, nullptr};
  cudaEvent_t copy_done[2] = {nullptr, nullptr};
  int *pin_count = nullptr;
  size_t pin_cap = 0;
  float *d_gn_pos = nullptr;
  size_t d_gn_pos_cap = 0;
  float *d_gn_out = nullptr;
  size_t d_gn_out_cap = 0;
  int *d_gn_cnt = nullptr;
  std::atomic<uint64_t> next_vol_uid{1};
  /* Single-entry view-independent shading cache (zero extra VRAM across frames). */
  uint64_t lit_cache_uid = 0;
  uint64_t lit_cache_hash = 0;
  uint2 *lit_cache_ptr = nullptr;
  size_t lit_cache_cap = 0;
  unsigned *mask_cache_ptr = nullptr;
  size_t mask_cache_cap = 0;
  /* Static device collider BVH cache to skip per-frame H2D uploads. */
  uint64_t col_cache_hash = 0;
  ColliderBvhNode *col_nodes_ptr = nullptr;
  size_t col_nodes_cap = 0;
  ColliderTri *col_tris_ptr = nullptr;
  size_t col_tris_cap = 0;
  void *col_descs_ptr = nullptr;
  size_t col_descs_cap = 0;
  int col_cache_count = 0;
  void clear_transient_caches() {
    lit_cache_uid = 0;
    lit_cache_hash = 0;
    if (lit_cache_ptr) {
      cudaFreeAsync(lit_cache_ptr, stream);
      lit_cache_ptr = nullptr;
      lit_cache_cap = 0;
    }
    if (mask_cache_ptr) {
      cudaFreeAsync(mask_cache_ptr, stream);
      mask_cache_ptr = nullptr;
      mask_cache_cap = 0;
    }
    col_cache_hash = 0;
    col_cache_count = 0;
    if (col_nodes_ptr) {
      cudaFreeAsync(col_nodes_ptr, stream);
      col_nodes_ptr = nullptr;
      col_nodes_cap = 0;
    }
    if (col_tris_ptr) {
      cudaFreeAsync(col_tris_ptr, stream);
      col_tris_ptr = nullptr;
      col_tris_cap = 0;
    }
    if (col_descs_ptr) {
      cudaFreeAsync(col_descs_ptr, stream);
      col_descs_ptr = nullptr;
      col_descs_cap = 0;
    }
  }
  void ensure_gn_scratch(size_t pos_floats, size_t out_floats) {
    if (pos_floats > d_gn_pos_cap) {
      if (d_gn_pos) cudaFree(d_gn_pos);
      d_gn_pos = nullptr;
      d_gn_pos_cap = 0;
      size_t cap = std::max<size_t>(pos_floats, 65536 * 3);
      CHECK(cudaMalloc((void **)&d_gn_pos, cap * sizeof(float)));
      d_gn_pos_cap = cap;
    }
    if (out_floats > d_gn_out_cap) {
      if (d_gn_out) cudaFree(d_gn_out);
      d_gn_out = nullptr;
      d_gn_out_cap = 0;
      size_t cap = std::max<size_t>(out_floats, 65536 * 3);
      CHECK(cudaMalloc((void **)&d_gn_out, cap * sizeof(float)));
      d_gn_out_cap = cap;
    }
    if (!d_gn_cnt) {
      CHECK(cudaMalloc((void **)&d_gn_cnt, sizeof(int)));
    }
  }
  void ensure_pinned(size_t pages) {
    if (pages <= pin_cap && pin_origins[0] && pin_occ[0] && pin_s[0])
      return;
    for (int k = 0; k < 2; ++k) {
      if (pin_origins[k]) cudaFreeHost(pin_origins[k]);
      if (pin_occ[k]) cudaFreeHost(pin_occ[k]);
      if (pin_s[k]) cudaFreeHost(pin_s[k]);
      pin_origins[k] = nullptr;
      pin_occ[k] = nullptr;
      pin_s[k] = nullptr;
    }
    pin_cap = 0;
    size_t cap = std::max<size_t>(pages, 16384);
    for (int k = 0; k < 2; ++k) {
      CHECK(cudaHostAlloc((void **)&pin_origins[k], cap * 3 * sizeof(int32_t), cudaHostAllocDefault));
      CHECK(cudaHostAlloc((void **)&pin_occ[k], cap * 8 * sizeof(uint32_t), cudaHostAllocDefault));
      CHECK(cudaHostAlloc((void **)&pin_s[k], cap * 512 * sizeof(uint32_t), cudaHostAllocDefault));
    }
    pin_cap = cap;
  }
  Runtime() {
    CHECK(cudaGetDevice(&device));
    CHECK(cudaEventCreateWithFlags(&topology_ready, cudaEventDisableTiming));
    CHECK(cudaHostAlloc((void **)&status, 128, cudaHostAllocMapped));
    CHECK(cudaHostAlloc((void **)&pin_count, sizeof(int) * 4, cudaHostAllocDefault));
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
    CHECK(cudaEventCreateWithFlags(&copy_done[0], cudaEventDisableTiming));
    CHECK(cudaEventCreateWithFlags(&copy_done[1], cudaEventDisableTiming));
    cudaMemPoolProps props{};
    props.allocType = cudaMemAllocationTypePinned;
    props.location.type = cudaMemLocationTypeDevice;
    props.location.id = device;
    CHECK(cudaMemPoolCreate(&pool, &props));
    size_t freeBytes = 0, totalBytes = 0;
    CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
    // The only fixed-size 3D lookup is a 128 KiB noise table, independent of domain size.
    auto channel = cudaCreateChannelDesc<char4>();
    auto extent = make_cudaExtent(32, 32, 32);
    CHECK(cudaMalloc3DArray(&noise, &channel, extent));
    char4 *lut = nullptr;
    CHECK(cudaMalloc(&lut, 32 * 32 * 32 * sizeof(char4)));
    noiseTable<<<128, 256, 0, stream>>>(lut);
    cudaMemcpy3DParms copy{};
    copy.srcPtr = make_cudaPitchedPtr(lut, 32 * sizeof(char4), 32, 32);
    copy.dstArray = noise;
    copy.extent = extent;
    copy.kind = cudaMemcpyDeviceToDevice;
    CHECK(cudaMemcpy3DAsync(&copy, stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaFree(lut));
    cudaResourceDesc resource{};
    resource.resType = cudaResourceTypeArray;
    resource.res.array.array = noise;
    cudaTextureDesc desc{};
    desc.normalizedCoords = 1;
    desc.filterMode = cudaFilterModeLinear;
    desc.readMode = cudaReadModeNormalizedFloat;
    for (int j = 0; j < 3; j++)
      desc.addressMode[j] = cudaAddressModeWrap;
    CHECK(cudaCreateTextureObject(&noiseTex, &resource, &desc, nullptr));
    // A 400^3 plume can reuse 1.8 GiB across successive substeps. Avoid
    // repeatedly returning its last pages to WDDM at pressure barriers.
    // The pool grows only on demand and release() trims the last volume.
    uint64_t retain = std::min<size_t>(2048ull << 20, freeBytes / 2);
    CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &retain));
  }
};
Runtime *rt = nullptr;
template <class T> struct Buf {
  T *ptr = nullptr;
  size_t bytes = 0;
  Buf() = default;
  Buf(const Buf &) = delete;
  Buf &operator=(const Buf &) = delete;
  ~Buf() { clear(); }
  void clear() {
    if (ptr) {
      cudaFreeAsync(ptr, rt->stream);
      rt->allocated -= bytes;
      ptr = nullptr;
      bytes = 0;
    }
  }
  void alloc(size_t n, bool zero = false) {
    clear();
    if (!n)
      return;
    bytes = n * sizeof(T);
    CHECK(cudaMallocFromPoolAsync((void **)&ptr, bytes, rt->pool, rt->stream));
    rt->allocated += bytes;
    rt->peak = std::max(rt->peak, rt->allocated);
    if (zero)
      CHECK(cudaMemsetAsync(ptr, 0, bytes, rt->stream));
  }
  void upload(const std::vector<T> &in) {
    alloc(in.size());
    if (bytes)
      CHECK(cudaMemcpyAsync(ptr, in.data(), bytes, cudaMemcpyHostToDevice, rt->stream));
  }
};
struct Volume {
  uint64_t uid = 0;
  Buf<int> deviceCount;
  int livePages = 0;
  int reserveNext = 0, debugPages = 0;
  int binMultiplier = 1;
  int minMainPages = 0, minMainRefs = 0;
  int minTrailPages = 0, minTrailRefs = 0;
  Grid g{};
  Buf<Cell> data;
  Buf<int> map, list, adj;
  Buf<I> origins;
  Buf<unsigned> occupancy;
  float detail = 1.f;
  float maxNormSpeed = 0.f;
  float maxTemperature = -1.f; // Unknown for imported and unmeasured fields.
  float pressure_dt = 0.f;
  int frame = 0;
  cudaEvent_t ready_event = nullptr;
  ~Volume() {
    if (rt && uid != 0 && rt->lit_cache_uid == uid) {
      rt->lit_cache_uid = 0;
      rt->lit_cache_hash = 0;
    }
    if (ready_event) {
      cudaEventDestroy(ready_event);
      ready_event = nullptr;
    }
  }
};
struct Point {
  float4 pos, src, vel;
  float flame = 0, padding[3] = {};
};
static_assert(sizeof(Point) == sizeof(ExternalPoint));
struct Bin {
  int start = 0, count = 0, page = -1;
};
struct Config {
  Step st;
  cudaTextureObject_t noiseTex = 0;
  float flameLife = 1.35f, expansion = .7f, shred = 0, detail = 1;
  float burn[12] = {}, buoy[9] = {}, turb[10] = {}, dist[12] = {}, fade[8] = {};
  int hasBurn = 0;
  const float4 *roll = nullptr;
  float rollWeight = 0.f;
  bool mixFlow = false;
  bool shearTransport = false;
};
struct Rand {
  unsigned k;
  D float f() {
    k = 1664525u * k + 1013904223u;
    return (k >> 8) * 0x1p-24f;
  }
  D float s() { return f() * 2 - 1; }
  D F ball() {
    float z = s(), y = s(), x = s();
    F p = V(x, y, z);
    return p * (1.f / fmaxf(1.f, len(p)));
  }
};
struct PageStats {
  int tiles, centers, mains, trails, trailPages, refs, trailRefs, overflow, mainPages;
};
constexpr int jetStride = 6 * 144 + 35 * 62 + 60;
constexpr int trailStride = 48 * 24;
__global__ void generate(Command cmd, int n, Point *mainPts, Point *trailPts, PageStats *stats) {
  const float *a = cmd.p;
  int lane = threadIdx.x;
  if (cmd.kind == EMIT) {
    if (!lane)
      mainPts[0] = {Q(vec(a), fmaxf(a[3], fmaxf(a[4], a[5]))),
                    Q(V(a[9] * 10, a[10], a[11]), a[8]), Q(vec(a + 14), a[13]), a[12]};
    return;
  }
  const int age = int(a[3]), dur = min(max(int(a[4]), 1), 120), preset = int(a[6]);
  const float size = a[8], ca = cosf(a[9]), sa = sinf(a[9]), br = fminf(2.5f, a[14]);
  if (preset == 4) {
    if (blockIdx.x || age < 0 || age >= dur) return;
    // Stable hemisphere samples. Radius and velocity share the same drag solution.
    const float dt = a[26], L = fmaxf(a[27], .001f);
    const float t = (age + .5f)*dt, duration = fmaxf(dur*dt, .001f);
    const float decay = expf(-t/duration);
    const float speed = size * a[11] / duration;
    const float envelope = 1.f - float(age)/dur;
    for (int j = lane; j < 1536; j += blockDim.x) {
      Rand r{hash32(unsigned(a[5])+unsigned(j)*2654435761u)};
      float y = (j + r.f())/1536.f, phi = r.f()*6.283185307f;
      float h = sqrtf(1-y*y);
      F d = V(h*cosf(phi),y,h*sinf(phi));
      float ripple = dp(d,V(.65f,-.5f,.3f));
      float radial = cbrtf(r.f()) * (1 + .12f*br*(3*ripple*ripple-1));
      float distance = radial * (.1f*size + speed*duration*(1-decay));
      F pos = vec(a) + d*(distance/L);
      F v = d*(radial*speed*decay/L);
      const float fire = a[13]*envelope*(1.5f-.65f*radial);
      mainPts[j] = {Q(pos, fmaxf(2.f/n,.12f*size/L)),
                    Q(V(3*a[12]*envelope,4*fire,fire),1.f), Q(v,0)};
    }
    if (!lane) { atomicAdd(&stats->centers,1); atomicAdd(&stats->mains,1536); }
    return;
  }
  const int count = min(max(int(a[16]), 1), 12), life = min(max(int(a[20]), 1), 120);
  {
    int c = blockIdx.x;
    if (c >= count)
      return;
    Rand rng{hash32(unsigned(a[5]) + c * 85453u)};
    int f = age - c * min(max(int(a[17]), 0), 24);
    if (f < 0 || f > max(max(int(dur * 3 * a[15]), dur), life) + 1)
      return;
    float scale = size * (c == 0 ? 1.f : (.49f + .28f * rng.f()));
    F origin = vec(a);
    if (c) {
      F off = rng.ball() * a[18] * size;
      if (preset != 3)
        off.y = fabsf(off.y) * .28f;
      origin = origin + off;
    }
    auto rotate = [&](F d) { return V(ca * d.x - sa * d.y, sa * d.x + ca * d.y, d.z); };
    int offset = lane < 6 ? lane * 144 : 864 + (lane - 6) * 62;
    if (lane == 89)
      offset = jetStride - 60;
    int tail = (int(lane) - 41) * 24;
    auto point = [&](F p, float r, F field, float strength, F velocity, float kind) {
      Point q = {Q(p, fmaxf((kind ? 2.35f : 1.65f) / n, r)), Q(field, strength), Q(velocity * 5.f, kind)};
      if (kind)
        trailPts[c * trailStride + tail++] = q;
      else
        mainPts[c * jetStride + offset++] = q;
    };
    if (f < dur) {
      if (!lane)
        atomicAdd(&stats->centers, 1);
      float t = (f + 1.f) / dur, travel = 1.f - powf(1.f - t, 1.65f);
      const int jets = 9 + min(max(int(a[7]), 0), 32);
      if (lane < jets) {
        int j = lane;
        Rand jet{hash32(unsigned(a[5]) + c * 1213u + j * 7381u + 7371u)};
        float theta = j < 6 ? (-.80f + j * .34f + .085f * jet.s()) : jet.s() * 1.30f;
        float z = jet.s() * .41f;
        if (preset == 3) {
          theta = 6.2831853f * (float(j) + .28f * jet.s()) / jets;
          z = jet.s() * .92f;
        }
        float reach = (j < 6 ? .146f : .08f) + jet.f() * (j < 6 ? .067f : .125f);
        if (preset != 3) {
          if (j == 2) {
            theta = .32f;
            reach = .255f;
          }
          if (j == 0) {
            theta = -1.19f;
            reach = .172f;
          }
          if (j == 1) {
            theta = -.31f;
            reach = .155f;
          }
          if (j >= 6 && theta < -.26f)
            reach *= .73f;
          if (j == 3) {
            theta = .08f;
            reach = .201f;
          }
        }
        F axis =
            rotate(V(-sinf(theta) * a[10],
                     cosf(theta) * (preset == 1 ? 1.24f : (preset == 2 ? .7f : 1.f)), z * a[10]));
        if (preset != 3)
          axis.y = fmaxf(.035f, axis.y);
        F tip = axis * (reach * scale * travel);
        float width = (j < 6 ? .043f : .014f) * scale * (.35f + .65f * t);
        float heat = .54f + jet.f() * .64f, soot = .78f + .8f * jet.f();
        if (j == 0 || j == 4 || (j > 7 && j % 3 == 0)) {
          heat *= .16f;
          soot *= 1.45f;
        }
        int samples = j < 6 ? 144 : 62;
        for (int k = 0; k < samples; k++) {
          float u = k < samples * 3 / 4 ? (k + jet.f()) / (samples * .75f) : .83f + jet.f() * .17f;
          F offset = jet.ball();
          float r = width * (.6f + .4f * u);
          F pos = origin + tip * u + offset * (r * (.32f + .36f * br));
          F v = unit(axis) * ((.069f + .043f * u) * (theta < 0 && preset != 3 ? .72f : 1.f)) +
                offset * (.066f * br);
          float w = (.18f + .82f * u) * (.55f + .9f * jet.f());
          point(pos, r * (.46f + .51f * jet.f()),
                V(soot * a[12] * 3.2f, heat * a[13] * 3.6f, heat * a[13] * .99f), w, v * a[11], 0);
          if (!k)
            atomicAdd(&stats->mains, samples);
        }
      }
    }
    /* A separate ballistic path, sampled over a moving short shutter.
     * Only trail_density enters Ground's six mappings; temperature is
     * retained as a separate point attribute for alternative presets. */
    if (f < life && a[21] > 0) {
      if (lane >= 41 && lane < 41 + min(48, max(0, int(a[19])))) {
        int j = lane - 41;
        Rand path{hash32(51739u + unsigned(a[5]) + c * 709u + j * 913u)};
        float theta = path.s() * (preset == 3 ? 3.14159f : 1.38f);
        F axis = rotate(V(-sinf(theta) * a[10], cosf(theta), path.s() * .62f));
        if (preset != 3)
          axis.y = fmaxf(axis.y, .16f);
        F v = axis * (scale * (.52f + .48f * path.f()) * a[11]);
        float w = .65f + path.f() * .8f;
        for (int k = 0; k < 24; k++) {
          float t = fmaxf(0.f, (f + 1.f - 1.8f * (k + path.f()) / 24.f) / 24.f);
          F pos = origin + v * t + V(0, -.5f * t * t * scale, 0) + path.ball() * (.006f * scale);
          point(pos, (.008f + .007f * path.f()) * scale, V(a[21] * a[12] * w, a[13], 0),
                1 - float(f) / life, v, 1);
          if (!k)
            atomicAdd(&stats->trails, 24);
        }
      }
    }
    if (lane == 89 && f < dur * 2.2f * a[15] && preset != 3) {
      for (int k = 0; k < 60; k++) {
        F q = rng.ball();
        float t = 1 - f / (dur * 2.2f * a[15]);
        point(origin + V(q.x * .054f, fabsf(q.y) * .04f, q.z * .052f) * scale, .028f * scale,
              V(a[12], 2.4f * a[13], .72f * a[13]), t, V(0, .045f * a[11], 0), 0);
      }
    }
  }
}

// Bounds in page coordinates. A negative upper bound marks an inactive slot.
struct Box {
  I lo, hi;
};
__global__ void countBins(Grid g, const Point *pts, int count, Bin *bins, Box *boxes) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  float4 q = pts[i].pos;
  if (q.w <= 0) {
    boxes[i] = {P(0, 0, 0), P(-1, -1, -1)};
    return;
  }
  F r = V(q.w, q.w, q.w);
  I lo = tile(floor3((xyz(q) - r) * g.n)), hi = tile(floor3((xyz(q) + r) * g.n));
  boxes[i] = {lo, hi};
  for (int z = max(0, lo.z); z <= min(g.m - 1, hi.z); ++z)
    for (int y = max(0, lo.y); y <= min(g.m - 1, hi.y); ++y)
      for (int x = max(0, lo.x); x <= min(g.m - 1, hi.x); ++x)
        atomicAdd(&bins[linear(P(x, y, z), g.m)].count, 1);
}

D void expand(int *map, int m, I base, int edge, int halo) {
  I h = P(halo, halo, halo), u = P(edge - 1, edge - 1, edge - 1);
  I l = tile(base - h), r = tile(base + u + h);
  for (int z = max(0, l.z); z <= min(m - 1, r.z); z++)
    for (int y = max(0, l.y); y <= min(m - 1, r.y); y++)
      for (int x = max(0, l.x); x <= min(m - 1, r.x); x++)
        atomicOr(&map[linear(P(x, y, z), m)], 1);
}
D bool material(float4 s) { return s.x > .006f || s.y > .16f || s.z > .003f || s.w > .003f; }

D int fdiv8(int a) { return a >= 0 ? (a >> 3) : -(((-a) + 7) >> 3); }

// Combine swept support of live material cells (plus bounded high-energy air vortex cores)
// into a block-reduced brick AABB, issuing at most one atomicOr per neighbor brick.
__global__ void markHistory(Grid g, Grid prev, const unsigned *occ, const Cell *cells, float dt,
                            int h_mat, bool keep_air_vort, float vort_thresh2, F extent) {
  int b = blockIdx.x, t = threadIdx.x;
  if (b >= prev.live())
    return;
  const unsigned *flags = occ + b * 8;
  const bool has_occ =
      (flags[0] | flags[1] | flags[2] | flags[3] | flags[4] | flags[5] | flags[6] | flags[7]) != 0u;
  if (!has_occ && !keep_air_vort)
    return;
  I root = prev.origins[b];
  // Bound the swept support of each 4^3 occupancy cell separately.
  // A single box for the brick takes its extrema from unrelated
  // parcels and allocates the empty corners of their Cartesian product.
  const int lane = t & 31, octant = t >> 5;
  if (!keep_air_vort && !flags[octant])
    return;
  const int local = (lane & 3) | ((lane & 12) << 1) | ((lane & 16) << 2) |
                    ((octant & 1) << 2) | ((octant & 2) << 4) | ((octant & 4) << 6);
  int loX = 1000000, loY = 1000000, loZ = 1000000;
  int hiX = -1000000, hiY = -1000000, hiZ = -1000000;
#pragma unroll
  for (int j = 0; j < 256; j += 128) {
    int id = b * 512 + local + j;
    const bool sub_occ = flags[octant] != 0u;
    bool is_mat = sub_occ && material(unpack(cells[id].s));
    F vn = xyz(unpack(cells[id].v));
    bool is_vort = false;
    if (!is_mat && keep_air_vort) {
      F vw = mul(vn, extent);
      is_vort = dp(vw, vw) > vort_thresh2;
    }
    if (!is_mat && !is_vort)
      continue;
    I p = decode(local + j, 8);
    F v = vn * (dt * g.n);
    int h = is_mat ? h_mat : 4;
    loX = min(loX, p.x - h + min(0, __float2int_rd(v.x)));
    hiX = max(hiX, p.x + h + max(0, __float2int_ru(v.x)));
    loY = min(loY, p.y - h + min(0, __float2int_rd(v.y)));
    hiY = max(hiY, p.y + h + max(0, __float2int_ru(v.y)));
    loZ = min(loZ, p.z - h + min(0, __float2int_rd(v.z)));
    hiZ = max(hiZ, p.z + h + max(0, __float2int_ru(v.z)));
  }
  for (int d = 16; d > 0; d >>= 1) {
    loX = min(loX, __shfl_down_sync(0xffffffffu, loX, d));
    loY = min(loY, __shfl_down_sync(0xffffffffu, loY, d));
    loZ = min(loZ, __shfl_down_sync(0xffffffffu, loZ, d));
    hiX = max(hiX, __shfl_down_sync(0xffffffffu, hiX, d));
    hiY = max(hiY, __shfl_down_sync(0xffffffffu, hiY, d));
    hiZ = max(hiZ, __shfl_down_sync(0xffffffffu, hiZ, d));
  }
  const int lx = __shfl_sync(~0u, loX, 0);
  const int hx = __shfl_sync(~0u, hiX, 0);
  if (lx > hx)
    return;
  const int x = max(0, root.x + fdiv8(lx));
  const int y = max(0, root.y + fdiv8(__shfl_sync(~0u, loY, 0)));
  const int z = max(0, root.z + fdiv8(__shfl_sync(~0u, loZ, 0)));
  const int nx = min(g.m - 1, root.x + fdiv8(hx)) - x + 1;
  const int ny = min(g.m - 1, root.y + fdiv8(__shfl_sync(~0u, hiY, 0))) - y + 1;
  const int nz = min(g.m - 1, root.z + fdiv8(__shfl_sync(~0u, hiZ, 0))) - z + 1;
  for (int k = lane; k < nx * ny * nz; k += 32) {
    const int bx = x + k % nx;
    const int by = y + (k / nx) % ny;
    const int bz = z + k / (nx * ny);
    atomicOr(&g.map[linear(P(bx, by, bz), g.m)], 1);
  }
}
// Reserve contiguous CSR bins on device, then fill each bin in point index
// order. This avoids nondeterministic accumulation between CUDA launches.
__global__ void reserveBins(Grid g, Bin *bins, int *refs, int cap, int *ids, int *pages,
                            int maxPages, PageStats *stats, int halo) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= g.m * g.m * g.m)
    return;
  auto &b = bins[t];
  b.page = -1;
  if (!b.count)
    return;
  expand(g.map, g.m, decode(t, g.m) * 8, 8, halo);
  int page = atomicAdd(pages, 1);
  b.start = atomicAdd(refs, b.count);
  if (page >= maxPages || b.start > cap - b.count) {
    atomicExch(&stats->overflow, 1);
    b.count = 0;
    return;
  }
  b.page = page;
  ids[page] = t;
}
__global__ void fillBins(int m, Bin *bins, const Box *boxes, int n, int *refs, const int *ids,
                         const int *pages, const PageStats *stats) {
  int tileId = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (tileId >= *pages || stats->overflow)
    return;
  int index = ids[tileId];
  I q = decode(index, m);
  Bin b = bins[index];
  int out = b.start;
  for (int k = 0; k < n && out < b.start + b.count; k += 32) {
    int j = k + lane;
    bool hit = false;
    if (j < n) {
      Box a = boxes[j];
      hit = q.x >= a.lo.x && q.x <= a.hi.x && q.y >= a.lo.y && q.y <= a.hi.y && q.z >= a.lo.z &&
            q.z <= a.hi.z;
    }
    unsigned mask = __ballot_sync(0xffffffff, hit);
    if (hit)
      refs[out + __popc(mask & ((1u << lane) - 1u))] = j;
    out += __popc(mask);
  }
}
__global__ void markColliderBox(Grid g, I lo, I dim) {
  int total = dim.x * dim.y * dim.z;
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= total)
    return;
  int x = lo.x + (k % dim.x);
  int y = lo.y + ((k / dim.x) % dim.y);
  int z = lo.z + (k / (dim.x * dim.y));
  if (inside(P(x, y, z), g.m))
    atomicOr(&g.map[linear(P(x, y, z), g.m)], 1);
}
// Keep the active pages of one 8 x 8 x 4 group together. An 8 x 8 x 8
// voxel brick retains its original cell and checkerboard order. Page IDs
// remain one-based in the Cartesian lookup table, including partial groups.
__global__ void compactClusters(Grid g, int *count)
{
  const int t = threadIdx.x;
  // Compact in octets: an eight-page run shares its internal X, Y
  // and Z faces. Preserve the page map and the ordering inside a brick.
  const int x = blockIdx.x * 8 + (t & 1) + ((t >> 2) & 2) + ((t >> 4) & 4);
  const int y = blockIdx.y * 8 + ((t >> 1) & 1) + ((t >> 3) & 2) + ((t >> 5) & 4);
  const int z = blockIdx.z * 4 + ((t >> 2) & 1) + ((t >> 4) & 2);
  const I p = P(x, y, z);
  const int idx = linear(p, g.m);
  const int warp = t >> 5;
  const int lane = t & 31;
  const bool active = inside(p, g.m) && g.map[idx];
  const unsigned mask = __ballot_sync(~0u, active);
  __shared__ int offsets[8];
  if (lane == 0)
    offsets[warp] = __popc(mask);
  __syncthreads();
  if (t < 8) {
    const int n = offsets[t];
    int end = n;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      const int v = __shfl_up_sync(0xffu, end, d);
      if (t >= d)
        end += v;
    }
    const int base = (t == 7 && end) ? atomicAdd(count, end) : 0;
    offsets[t] = __shfl_sync(0xffu, base, 7) + end - n;
  }
  __syncthreads();
  if (active)
    g.map[idx] = offsets[warp] + __popc(mask & ((1u << lane) - 1u)) + 1;
}

__global__ void compact(Grid g, int *count) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  bool ok = t < g.m * g.m * g.m && g.map[t];
  unsigned mask = __ballot_sync(0xffffffff, ok);
  int base = 0;
  if (!(threadIdx.x & 31) && mask)
    base = atomicAdd(count, __popc(mask));
  base = __shfl_sync(0xffffffff, base, 0);
  if (ok)
    g.map[t] = base + __popc(mask & ((1u << (threadIdx.x & 31)) - 1u)) + 1;
}
// The device decides which bricks run. The host observes a capacity change
// request only after completion, never between compaction and dispatch.
struct Status {
  int next, retry, live, mainPages, refs, trailPages, trailRefs;
  PageStats telemetry;
};
static_assert(sizeof(Status) <= 128);
__global__ void finishMap(Grid g, PageStats *s, Status *status, bool profile, int sourceMargin,
                          const int *previous) {
  int n = s->tiles;
  int total = g.m * g.m * g.m;
  bool error = s->overflow || n > g.count;
  *g.active = error ? 0 : n;
  // Staggered bursts can add several thousand bricks on successive frames.
  // Only reserve for a measured surge. The extra allowance disappears
  // immediately when ignition slows. No change to the live set or stencil.
  int spare = (sourceMargin <= 256 && n > 14000) ? max(512, n / 16) : max(n / 8, sourceMargin);
  int growth = n - (previous ? *previous : 0);
  if (sourceMargin > 256 && growth > spare) {
    int budget = min(8192, total / 32);
    spare = max(spare, min(budget, growth + growth / 3));
  }
  int roundUp = (n + spare + 255) & ~255;
  status->next = min(total, max(256, roundUp));
  status->retry = s->overflow ? -1 : (n > g.count ? n : 0);
  status->live = error ? 0 : n;
  status->mainPages = s->mainPages;
  status->refs = s->refs;
  status->trailPages = s->trailPages;
  status->trailRefs = s->trailRefs;
  if (profile)
    status->telemetry = *s;
}
__global__ void invert(Grid g) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < g.m * g.m * g.m && g.map[t] && g.map[t] <= g.count)
    g.list[g.map[t] - 1] = t;
}
__global__ void adjacency(Grid g) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= g.live())
    return;
  I b = decode(g.list[i], g.m);
  g.origins[i] = b;
  for (int j = 0; j < 6; j++) {
    I d = P(j / 2 == 0, j / 2 == 1, j / 2 == 2);
    g.adj[j * g.count + i] = g.page(b + d * ((j & 1) ? 1 : -1));
  }
}
D I axis(int k) { return P(k == 0, k == 1, k == 2); }
D float3 rotate(F x) {
  return V(.8f * x.x + .6f * x.z, .48f * x.x + .6f * x.y - .64f * x.z,
           -.36f * x.x + .8f * x.y + .48f * x.z);
}
D F noiseAt(cudaTextureObject_t tex, F p) {
  float4 z = tex3D<float4>(tex, p.x * (1.f / 32), p.y * (1.f / 32), p.z * (1.f / 32));
  return xyz(z);
}
/* Non-periodic 3D gradient noise & exact FP32 analytic world-space curl noise. */
D unsigned ghash3(int x, int y, int z, unsigned seed) {
  unsigned h = unsigned(x) * 374761393u + unsigned(y) * 668265263u +
               unsigned(z) * 2246822519u + seed * 1597334677u;
  h = (h ^ (h >> 13)) * 1274126177u;
  return h ^ (h >> 16);
}
D F ggradVec(unsigned h) {
  unsigned b = h & 15u;
  float s0 = (b & 1u) ? -1.f : 1.f;
  float s1 = (b & 2u) ? -1.f : 1.f;
  const unsigned pair = b >> 2;
  return V(pair == 2 ? 0.f : s0, pair == 1 ? 0.f : (pair == 2 ? s0 : s1),
           pair == 1 || pair == 2 ? s1 : 0.f);
}
D F gnoise3Grad(F p, unsigned seed) {
  int ix = int(floorf(p.x)), iy = int(floorf(p.y)), iz = int(floorf(p.z));
  float fx = p.x - float(ix), fy = p.y - float(iy), fz = p.z - float(iz);
  float u = fx * fx * fx * (fx * (fx * 6.f - 15.f) + 10.f);
  float v = fy * fy * fy * (fy * (fy * 6.f - 15.f) + 10.f);
  float w = fz * fz * fz * (fz * (fz * 6.f - 15.f) + 10.f);
  float du = 30.f * fx * fx * (fx * (fx - 2.f) + 1.f);
  float dv = 30.f * fy * fy * (fy * (fy - 2.f) + 1.f);
  float dw = 30.f * fz * fz * (fz * (fz - 2.f) + 1.f);
  F g000 = ggradVec(ghash3(ix, iy, iz, seed));
  F g100 = ggradVec(ghash3(ix + 1, iy, iz, seed));
  F g010 = ggradVec(ghash3(ix, iy + 1, iz, seed));
  F g110 = ggradVec(ghash3(ix + 1, iy + 1, iz, seed));
  F g001 = ggradVec(ghash3(ix, iy, iz + 1, seed));
  F g101 = ggradVec(ghash3(ix + 1, iy, iz + 1, seed));
  F g011 = ggradVec(ghash3(ix, iy + 1, iz + 1, seed));
  F g111 = ggradVec(ghash3(ix + 1, iy + 1, iz + 1, seed));
  float c000 = g000.x * fx + g000.y * fy + g000.z * fz;
  float c100 = g100.x * (fx - 1.f) + g100.y * fy + g100.z * fz;
  float c010 = g010.x * fx + g010.y * (fy - 1.f) + g010.z * fz;
  float c110 = g110.x * (fx - 1.f) + g110.y * (fy - 1.f) + g110.z * fz;
  float c001 = g001.x * fx + g001.y * fy + g001.z * (fz - 1.f);
  float c101 = g101.x * (fx - 1.f) + g101.y * fy + g101.z * (fz - 1.f);
  float c011 = g011.x * fx + g011.y * (fy - 1.f) + g011.z * (fz - 1.f);
  float c111 = g111.x * (fx - 1.f) + g111.y * (fy - 1.f) + g111.z * (fz - 1.f);
  F ginterp = mix(mix(mix(g000, g100, u), mix(g010, g110, u), v),
                  mix(mix(g001, g101, u), mix(g011, g111, u), v), w);
  float k0 = c100 - c000, k1 = c010 - c000, k2 = c001 - c000;
  float k3 = c000 - c100 - c010 + c110;
  float k4 = c000 - c010 - c001 + c011;
  float k5 = c000 - c100 - c001 + c101;
  float k6 = -c000 + c100 + c010 - c110 + c001 - c101 - c011 + c111;
  return V(ginterp.x + (k0 + v * k3 + w * k5 + v * w * k6) * du,
           ginterp.y + (k1 + u * k3 + w * k4 + u * w * k6) * dv,
           ginterp.z + (k2 + v * k4 + u * k5 + u * v * k6) * dw);
}
/* Sample a centered curl of a filtered vector potential. Both differences
 * commute in the uniform interior. A nonlinear activation envelope is shared
 * by all species; the transport budget limits accumulated expansion error. */
D F fineCurl(cudaTextureObject_t tex, F q)
{
  auto delta = [&](F d) { return noiseAt(tex, q + d) - noiseAt(tex, q - d); };
  F a = delta(V(.5f, 0, 0)), b = delta(V(0, .5f, 0)), c = delta(V(0, 0, .5f));
  return V(b.z - c.y, c.x - a.z, a.y - b.x);
}
/* 2-potential Clebsch/Euler analytic world-space curl: grad(A) x grad(B) == curl(A * grad(B)).
 * Solenoidal before discretization and spatial masking. Project after applying forces. */
D F analyticCurlWorld(F p_world, float base_freq, float phase, int octaves, float rough,
                      float dx_world, unsigned seed) {
  F acc{};
  const float f_nyq = (dx_world > 0.f) ? (0.25f / dx_world) : 1.e9f;
  float freq = fmaxf(base_freq, 1.e-4f);
  if (freq >= f_nyq)
    return {};
  if (octaves == 1 || freq * 1.95f >= f_nyq) {
    const F q = p_world * freq;
    const F a = gnoise3Grad(q + V(.23f, -.43f, .17f) * phase, seed);
    const F b = gnoise3Grad(q + V(17.3f - .37f * phase, -9.1f + .19f * phase, 5.7f),
                            seed + 53u);
    return (cross3(a, b) * (1.f - sm(.68f * f_nyq, f_nyq, freq))) * 1.70f;
  }
  float amp = 1.f, norm2 = 0.f;
  const float r_clamp = fminf(fmaxf(rough, 0.f), 0.92f);
  F q = p_world * freq;
  F r0 = V(1.f, 0.f, 0.f), r1 = V(0.f, 1.f, 0.f), r2 = V(0.f, 0.f, 1.f);
#pragma unroll 1
  for (int k = 0; k < octaves; ++k) {
    if (freq >= f_nyq)
      break;
    const float w = amp * (1.f - sm(0.68f * f_nyq, f_nyq, freq));
    F dA = gnoise3Grad(q + V(.23f, -.43f, .17f) * phase, seed);
    F dB = gnoise3Grad(q + V(17.3f - .37f * phase, -9.1f + .19f * phase, 5.7f), seed + 53u);
    F c_loc = cross3(dA, dB);
    acc = acc + (r0 * c_loc.x + r1 * c_loc.y + r2 * c_loc.z) * w;
    norm2 += amp * amp;
    q = rotate(q) * 1.95f + V(12.31f, 15.54f, 7.81f);
    F nr0 = r0 * .8f + r2 * .6f;
    F nr1 = r0 * .48f + r1 * .6f - r2 * .64f;
    F nr2 = r0 * (-.36f) + r1 * .8f + r2 * .48f;
    r0 = nr0;
    r1 = nr1;
    r2 = nr2;
    freq *= 1.95f;
    amp *= r_clamp;
    seed += 137u;
  }
  return acc * (rsqrtf(fmaxf(1.e-6f, norm2)) * 1.70f);
}
D float safe(float f) { return isfinite(f) ? fminf(512.f, fmaxf(-512.f, f)) : 0.f; }
D F clean(F a) { return V(safe(a.x), safe(a.y), safe(a.z)); }
// The second raster has twice the voxel width, matching 0.10 / 0.05.
struct TrailGrid {
  const Bin *table;
  float2 *data;
  D float sample(I pos, int m) const {
    if (!table)
      return 0;
    F x = vec(pos) * .5f - V(.25f, .25f, .25f);
    I b = floor3(x);
    F t = x - vec(b);
    float d = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      I o = decode(k, 2), p = b + o;
      if (!inside(p, m * 4))
        continue;
      int a = table[linear(P(p.x / 4, p.y / 4, p.z / 4), m)].page;
      if (a >= 0) {
        float w = (o.x ? t.x : 1 - t.x) * (o.y ? t.y : 1 - t.y) * (o.z ? t.z : 1 - t.z);
        d += w * data[a * 64 + linear(P(p.x & 3, p.y & 3, p.z & 3), 4)].x;
      }
    }
    return d;
  }
};
__global__ void rasterTrails(TrailGrid trails, const int *tiles, const Point *pts, const int *refs,
                             int m, int n, const PageStats *stats) {
  if (blockIdx.x >= unsigned(stats->trailPages) || stats->overflow)
    return;
  int b = tiles[blockIdx.x], j = threadIdx.x;
  F pos = (vec(decode(b, m) * 8 + decode(j, 4) * 2) + V(1, 1, 1)) * (1.f / n);
  float2 f = {};
  Bin bin = trails.table[b];
  for (int k = 0; k < bin.count; k++) {
    Point p = pts[refs[bin.start + k]];
    F r = pos - xyz(p.pos);
    float x = dp(r, r) / (p.pos.w * p.pos.w);
    float w = fmaxf(0, exp2f(-4.8f * x) - .03589f) * p.src.w;
    f.x += w * p.src.x;
    f.y += w * p.src.y;
  }
  trails.data[blockIdx.x * 64 + j] = f;
}
D Fields raster(Fields a, F pos, Bin bin, const int *ref, const Point *pts, const Config &cfg,
                float &lit_fuel)
{
  float burning = 0.f;
  float w = 0, d = 0, t = 0, b = 0, flame = 0, div = 0;
  F momentum{};
  for (int j = 0; j < bin.count; j++) {
    int id = ref[bin.start + j];
    float4 p = pts[id].pos;
    F r = pos - xyz(p);
    float r2 = dp(r, r);
    if (r2 >= p.w * p.w)
      continue;
    float4 src = pts[id].src, vel = pts[id].vel;
    float q = (exp2f(-4.8f * r2 / (p.w * p.w)) - exp2f(-4.8f)) * src.w;

    w += q;
    d += src.x * q;
    t += src.y * q;
    b += src.z * q;
    flame += pts[id].flame * q;
    // A burning fraction is a property of incoming material. Test the
    // source temperature before the air coverage filter dilutes the cell.
    if (pts[id].flame > 0.f && cfg.hasBurn && cfg.burn[0] > 0.f) {
      burning += q * src.z * sat(pts[id].flame) * sm(cfg.burn[0], 1.25f * cfg.burn[0], src.y);
    }
    div += vel.w * q;
    momentum = momentum + xyz(vel) * q;
  }
  if (w <= 1.e-6f)
    return a;
  /* Kernel-weighted mixing. Coverage is bounded, so coincident points cannot
   * multiply velocity or inject momentum orthogonal to the source. */
  const float coverage = -expm1f(-w);
  const float weight = coverage / w;
  a.s.x += .16f * d * weight;
  // A continuously lit source replaces only the covered fraction. The
  // uncovered volume retains its heat and emission. With constant targets
  // this converges to the target without multiplying it by the point count.
  const float retained = flame > 0.f ? 1.f - coverage : 0.f;
  a.s.y = fmaxf(a.s.y, t * weight + retained * a.s.y);
  const float added = fmaxf(0.f, b * weight - a.s.w);
  lit_fuel = added * sat(burning / fmaxf(1.e-10f, b));
  a.s.w = fmaxf(a.s.w, b * weight);
  a.s.z = fmaxf(a.s.z, flame * weight + retained * a.s.z);
  a.v = Q(xyz(a.v) * (1.f - coverage) + momentum * weight, div * weight);
  return a;
}
D Cell consume(Cell input, const Config &cfg, int sub, float lit_fuel = 0.f)
{
  Fields a = get(input);
  const float dt = cfg.st.dt;
  if (sub) a.v.w = 0;
  if (!(a.s.x + a.s.y + a.s.z + a.s.w > 0)) return put(a);
  const float fuel = a.s.w;
  if (cfg.hasBurn && dt > 0) {
    const float ignition = cfg.burn[0];
    const float gate = ignition > 0 ? sm(ignition, ignition*1.25f, a.s.y) : 1.f;
    const float reaction = gate * fmaxf(0.f, cfg.burn[1]);
    const float loss = cfg.st.stats ? sat(cfg.burn[8]) : 0.f;
    // Integrate the two populations separately. No transported afterglow
    // enters the ignition test. Use one budget for heat, soot and expansion.
    const float lit = fminf(fuel, lit_fuel);
    float reacted = (fuel - lit) * (-expm1f(-dt * reaction));
    if (lit > 0.f)
      reacted += lit * (-expm1f(-dt * fmaxf(0.f, cfg.burn[1])));
    const float burned = reacted * (cfg.st.stats ? sat(cfg.burn[7]) : 1.f);
    a.s.w = (fuel - reacted) * expf(-dt*loss);
    a.s.x += burned*cfg.burn[2];
    a.s.y += burned*cfg.burn[3];
    a.v.w += cfg.expansion*cfg.burn[4]*(burned/dt);
    // Reaction luminosity follows the local fuel consumption rate; afterglow
    // has an independent lifetime and is never fed back into the fuel budget.
    const float luminosity = cfg.st.stats ? cfg.burn[9] : 1.f;
    const float active = luminosity * burned / dt;
    a.s.z = fmaxf(active, a.s.z*expf(-cfg.burn[5]*dt));
    a.s.y = cfg.burn[11]+(a.s.y-cfg.burn[11])*expf(-cfg.burn[10]*dt);
  }
  // Integrate the prescribed volume source exactly over this substep.
  const float dilution = expf(-dt*fmaxf(0.f,a.v.w));
  a.s.x *= dilution;
  a.s.w *= dilution*expf(-dt*cfg.st.fuel_loss);
  a.s.z *= dilution*expf(-dt*cfg.st.flame_loss);
  if (cfg.fade[1] > 0 && !sub) {
    int ctrl = int(cfg.fade[2]);
    float v = ctrl == 1 ? a.s.x : (ctrl == 2 ? a.s.y : a.s.z);
    float m = ctrl ? sm(cfg.fade[3], cfg.fade[4], v) : 1;
    if (ctrl && cfg.fade[5])
      m = 1 - m;
    float f = powf(fmaxf(.0001f, 1 - cfg.fade[1] * m), cfg.fade[7]);
    if (cfg.fade[0] == 0)
      a.s.x = fmaxf(a.s.x * f, cfg.fade[6]);
    if (cfg.fade[0] == 1)
      a.s.y = fmaxf(a.s.y * f, cfg.fade[6]);
    if (cfg.fade[0] == 3)
      a.s.z = fmaxf(a.s.z * f, cfg.fade[6]);
  }
  return put(a);
}
/* Integral bound for semi-Lagrangian transport. The reaction, emission and
 * dilution have already run. Undo positive dilation in the budget only, since
 * the amount transported by a parcel is concentration times expanded volume.
 * Never replace mass lost to an open boundary. Temperature is intensive. */
struct TransportBudget {
  double in[3], out[3];
};
// Reduce in independent 256-thread groups. Use the stored half values even
// in fused paths so reduction order and precision match the standalone pass.
template<bool Input, int Groups = 1>
D void accumulateTransport(Cell cell, float dt, TransportBudget *budget)
{
  const float4 q = unpack(cell.s);
  float volume = 1.f;
  if constexpr (Input)
    volume = expf(fminf(20.f, fmaxf(0.f, unpack(cell.v).w * dt)));
  __shared__ float sums[3][8 * Groups];
  const float val[3] = {q.x, q.z, q.w};
  for (int j = 0; j < 3; ++j) {
    float amount = val[j] * volume;
    for (int k = 16; k; k >>= 1)
      amount += __shfl_down_sync(~0u, amount, k);
    if (!(threadIdx.x & 31))
      sums[j][threadIdx.x >> 5] = amount;
  }
  __syncthreads();
  if ((threadIdx.x & 255) < 24) {
    const int j = (threadIdx.x & 255) >> 3;
    double amount = sums[j][(threadIdx.x >> 8) * 8 + (threadIdx.x & 7)];
    for (int k = 4; k; k >>= 1)
      amount += __shfl_down_sync(0xffffffu, amount, k, 8);
    if (!(threadIdx.x & 7) && amount > 0.)
      atomicAdd(Input ? &budget->in[j] : &budget->out[j], amount);
  }
}
// Keep each 32-word checkerboard row in one 128-byte segment. Exchange
// bits 2 and 3: the two y rows sharing a sector have the same parity.
// This halves the number of distinct sectors for an x face.
D int pressureSlot(int t)
{
  return (t & ~12) | ((t & 4) << 1) | ((t & 8) >> 1);
}
D int checker(int i) {
  return (i & ~511) + (((i ^ (i >> 3) ^ (i >> 6)) & 1) << 8) + ((i & 511) >> 1);
}
template <bool hasBins, bool FuseHeat = false>
__global__ void inject(Grid g, Grid old, const Cell *prev, Cell *dst, const Bin *bins,
                       const int *ref, const Point *points, Config cfg, TrailGrid trails,
                       bool fused, float *pressure, float ratio, TransportBudget *budget, float *heat = nullptr) {
  if (int(blockIdx.x) / (FuseHeat ? 1 : 2) >= g.live())
    return;
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  I p = g.coord(id);
  const int tileId = g.list[id >> 9];
  const int was = prev ? old.map[tileId] - 1 : -1;
  Fields a = was < 0 ? Fields{} : get(prev[was * 512 + (id & 511)]);
  // Reindex the stored pressure before injection resets the auxiliary lane.
  if (pressure)
    pressure[pressureSlot(checker(id))] = was < 0 ? 0.f : ratio * a.v.w;
  Cell input{};
  if (p.y >= g.ground && inside(p, g.n)) {
    a.v.w = 0;
    float lit_fuel = 0.f;
    if constexpr (hasBins) {
      Bin b = bins[tileId];
      if (b.count)
        a = raster(a, (vec(p) + V(.5f, .5f, .5f)) * (1.f / g.n), b, ref, points, cfg, lit_fuel);
    }
    // Ground maps only trail_density. Keep the independently rasterized
    // trail_temperature out of the primary temperature and flame channels.
    if (hasBins && trails.table)
      a.s.x = fmaxf(a.s.x, .35f * trails.sample(p, g.m));
    Cell cell = put(a);
    input = fused ? consume(cell, cfg, 0, lit_fuel) : cell;
  }
  g.writeCell(dst, id, input);
  if (budget)
    accumulateTransport<true, FuseHeat ? 2 : 1>(input, cfg.st.dt, budget);
  if constexpr (FuseHeat) {
    // Reduce the stored temperature with exactly the pairing used by brickHeat.
    __shared__ float upper[256], sum[8];
    const int t = threadIdx.x;
    float h = fmaxf(0.f, unpack(input.s).y - cfg.buoy[2]);
    if (t >= 256)
      upper[t - 256] = h;
    __syncthreads();
    if (t < 256) {
      h += upper[t];
      for (int k = 16; k; k >>= 1)
        h += __shfl_down_sync(~0u, h, k);
      if (!(t & 31))
        sum[t >> 5] = h;
    }
    __syncthreads();
    if (t == 0) {
      float total = 0.f;
      for (int j = 0; j < 8; ++j)
        total += sum[j];
      heat[tileId] = total / 512.f;
    }
  }
}
template<bool Input>
__global__ void transportIntegral(Grid g, const Cell *a, Step st, TransportBudget *budget)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i / 512 >= g.live())
    return;
  accumulateTransport<Input>(a[i], st.dt, budget);
}
__global__ void burn(Grid g, Cell *work, Config cfg, int sub, TransportBudget *budget) {
  if (int(blockIdx.x) / 2 >= g.live())
    return;
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  const Cell result = consume(g.loadCell(work, id), cfg, sub);
  g.writeCell(work, id, result);
  if (budget)
    accumulateTransport<true>(result, cfg.st.dt, budget);
}
D F velocity(Grid g, const Cell *src, int i) { return i < 0 ? F{} : xyz(unpack(g.faces(src, i))); }
template <bool HasPc = true>
D F cellVelocity(Grid g, const Cell *src, int i)
{
  if (i < 0)
    return {};
  const float4 a = unpack(g.faces(src, i));
  const int r = g.nextFace<1>(i), u = g.nextFace<3>(i), f = g.nextFace<5>(i);
  if constexpr (HasPc) {
    return (xyz(a) + V(r < 0 ? a.w : velocity(g, src, r).x,
                       u < 0 ? a.w : velocity(g, src, u).y,
                       f < 0 ? a.w : velocity(g, src, f).z)) * .5f;
  } else {
    const I p = g.coord(i);
    const float vx_hi = r >= 0 ? velocity(g, src, r).x :
                        ((p.x == g.n - 1 && g.wallClosed(1)) ? 0.f : a.x);
    const float vy_hi = u >= 0 ? velocity(g, src, u).y :
                        ((p.y == g.n - 1 && g.wallClosed(3)) ? 0.f : a.y);
    const float vz_hi = f >= 0 ? velocity(g, src, f).z :
                        ((p.z == g.n - 1 && g.wallClosed(5)) ? 0.f : a.z);
    return (xyz(a) + V(vx_hi, vy_hi, vz_hi)) * .5f;
  }
}
/* These buffers never contain a Cell while forces are being computed.
 * Neighboring threads only read curl. Store the temporary line deformation and
 * the resulting impulse in a separate plane, accessed by its owning thread. */
static_assert(sizeof(Cell) == 2 * sizeof(uint2));
struct ForceScratch {
  uint2 *curl;
  uint2 *impulse;
  bool inline_reaction;
  uint2 *projection_masks;
};
/* Store h * curl(u_world) at cell centers. A MAC velocity must be
 * reconstructed before differencing, including across a page boundary.
 * Reuse the inactive ping-pong buffer for curl and then face impulses. */
__global__ void centeredCurl(Grid g, const Cell *src, ForceScratch scratch, Step st,
                             bool shearTransport, bool mixed, Cell *reacted,
                             Config cfg, int sub, TransportBudget *budget)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i / 512 >= g.live())
    return;
  // Neighbor reads below address only .v. Keep this plane immutable until
  // the MAC gather. Forward the exact half bits of expansion in the unused
  // lane of deformation and then of impulse, never in the velocity stencil.
  unsigned expansion = 0;
  if (reacted) {
    const Cell next = consume(g.loadCell(src, i), cfg, sub);
    if (scratch.inline_reaction) {
      g.scalars(reacted, i) = next.s;
      expansion = next.v.y & 0xffff0000u;
    }
    else
      g.writeCell(reacted, i, next);
    if (budget)
      accumulateTransport<true, 2>(next, st.dt, budget);
  }
  const F ext = vec(st.extent);
  const float h = fminf(ext.x, fminf(ext.y, ext.z));
  auto centered = [&](int idx) { return mul(cellVelocity<false>(g, src, idx), ext); };
  // Share the entire 8^3 brick. Six 8^2 faces extend the centered
  // stencil. The two internal slab faces are already resident.
  __shared__ F center[512 + 6 * 64];
  const int t = threadIdx.x, base = i - t;
  center[t] = centered(i);
  if (t < 384) {
    const int k = t & 63, side = t >> 6;
    const int j = base + (side < 2 ? k * 8 : side < 4 ? (k & 7) + (k >> 3) * 64 : k);
    const int halo = side == 0 ? g.nextFace<0>(j) : side == 1 ? g.nextFace<1>(j + 7) :
                     side == 2 ? g.nextFace<2>(j) : side == 3 ? g.nextFace<3>(j + 56) :
                     side == 4 ? g.nextFace<4>(j) : g.nextFace<5>(j + 448);
    center[512 + t] = centered(halo);
  }
  __syncthreads();
  const int hx = 512 + (t >> 3);
  const int hy = 640 + (t & 7) + (t >> 6) * 8;
  const int hz = 768 + (t & 63);
  const F dx = (center[(t & 7) == 7 ? hx + 64 : t + 1] -
                center[(t & 7) == 0 ? hx : t - 1]) * (.5f * h / ext.x);
  const F dy = (center[(t & 56) == 56 ? hy + 64 : t + 8] -
                center[(t & 56) == 0 ? hy : t - 8]) * (.5f * h / ext.y);
  const F dz = (center[t >= 448 ? hz + 64 : t + 64] -
                center[t < 64 ? hz : t - 64]) * (.5f * h / ext.z);
  const F omega = V(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
  scratch.curl[i] = pack(Q(omega, len(omega)));
  if (mixed) {
    // First-order Cauchy deformation of a vortex line. Subtract the
    // isotropic dilatation before computing stretch and tilt.
    const F axis = unit(omega);
    const float dil = (dx.x + dy.y + dz.z) / 3.f;
    const F dw = (dx * axis.x + dy * axis.y + dz * axis.z - axis * dil) *
                 (st.dt * float(g.n) / h);
    const F turn = dw * rsqrtf(1.f + dp(dw, dw));
    uint2 deformation = pack(Q(turn, 0.f));
    deformation.y |= expansion;
    scratch.impulse[i] = deformation;
  }
  else if (shearTransport) {
    // Dimensionless shear fraction from the traceless symmetric gradient.
    // Zero for rigid rotation or pure expansion. For planar shear 2 S:S = |curl|^2.
    const float trace = (dx.x + dy.y + dz.z) / 3.f;
    const F diag = V(dx.x - trace, dy.y - trace, dz.z - trace);
    const F off = V(dx.y + dy.x, dx.z + dz.x, dy.z + dz.y);
    const float strain = 2.f * dp(diag, diag) + dp(off, off);
    scratch.impulse[i].x = __float_as_uint(strain / (strain + dp(omega, omega) + 1.e-10f));
  }
}
/* Resolved thermal circulation. On a grid of brick averages, curl curl(T up)
 * produces a rising core, outward cap and compensating return flow. Use two
 * identical centered stencils so div curl vanishes in the interior. No
 * tracked emitter or preferred axis. The fine MAC projection enforces walls
 * and corrects interpolation and clipping at the edge of the sparse band. */
struct ThermalFilter {
  float w[17];
  int radius;
};

__global__ void brickHeat(Grid g, const Cell *src, float background, float *heat)
{
  const int b = blockIdx.x;
  if (b >= g.live())
    return;
  __shared__ float sum[8];
  const int t = threadIdx.x, i = 512 * b + t;
  float h = fmaxf(0.f, unpack(g.scalars(src, i)).y - background) +
            fmaxf(0.f, unpack(g.scalars(src, i + 256)).y - background);
  for (int k = 16; k; k >>= 1)
    h += __shfl_down_sync(~0u, h, k);
  if (!(t & 31))
    sum[t >> 5] = h;
  __syncthreads();
  if (t == 0) {
    float total = 0.f;
    for (int j = 0; j < 8; ++j)
      total += sum[j];
    heat[linear(g.origins[b], g.m)] = total / 512.f;
  }
}

__global__ void filterHeat(int m, I dir, ThermalFilter f, const float *src, float *out)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m * m * m)
    return;
  const I p = decode(i, m);
  const int stride = linear(dir, m);
  const int x = p.x * dir.x + p.y * dir.y + p.z * dir.z;
  float h = src[i] * f.w[0];
  for (int k = 1; k <= f.radius; ++k) {
    const float a = x >= k ? src[i - k * stride] : 0.f;
    const float b = x + k < m ? src[i + k * stride] : 0.f;
    h += (a + b) * f.w[k];
  }
  out[i] = h;
}

template<bool First>
__global__ void thermalCurl(int m, const float *heat, const float4 *rot, float4 *out,
                            F up, F spacing)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m * m * m)
    return;
  const I p = decode(i, m);
  auto sample = [&](I q) {
    if (!inside(q, m))
      return F{};
    const int idx = linear(q, m);
    if constexpr (First)
      return up * heat[idx];
    else
      return xyz(rot[idx]);
  };
  auto diff = [&](I dir) { return sample(p + dir) - sample(p - dir); };
  const F dx = diff(P(1, 0, 0)) * (.5f * spacing.x);
  const F dy = diff(P(0, 1, 0)) * (.5f * spacing.y);
  const F dz = diff(P(0, 0, 1)) * (.5f * spacing.z);
  out[i] = Q(V(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x), 0.f);
}

D F thermalCell(const float4 *accel, I p, int m)
{
  const F q = vec(p) * .125f - V(.4375f, .4375f, .4375f);
  const I base = floor3(q);
  const F t = q - vec(base);
  auto at = [&](int x, int y, int z) {
    const I a = base + P(x, y, z);
    return inside(a, m) ? xyz(accel[linear(a, m)]) : F{};
  };
  auto plane = [&](int z) {
    return mix(mix(at(0, 0, z), at(1, 0, z), t.x),
               mix(at(0, 1, z), at(1, 1, z), t.x), t.y);
  };
  return mix(plane(0), plane(1), t.z);
}

template<bool UseSheet, bool Mixed = false>
// Keep three slabs in flight to overlap sparse stencil reads.
__global__ void __launch_bounds__(256, 3) forces(Grid g, const Cell *src, ForceScratch out, Config cfg, uint2 *sheet) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i / 512 >= g.live())
    return;
  I p = g.coord(i);
  const Fields a = get(g.loadCell(src, i));
  // Scalars are frozen from this point through all projection retries.
  // One pair of ballot masks per warp replaces a full scalar-plane read
  // in each checked projection. The tail of the face buffer is unused.
  if (out.projection_masks) {
    const unsigned active = __ballot_sync(~0u, material(a.s));
    const unsigned bad = __ballot_sync(~0u, !isfinite(a.s.x + a.s.y + a.s.z));
    if (!(i & 31))
      out.projection_masks[i >> 5] = make_uint2(active, bad);
  }
  [[maybe_unused]] uint2 circulation{};
  auto emit = [&](uint2 impulse) {
    if (Mixed && out.inline_reaction)
      impulse.y |= out.impulse[i].y & 0xffff0000u;
    out.impulse[i] = impulse;
  };
  if (p.y < g.ground || !inside(p, g.n) || g.isSolidAt<8>(i)) {
    emit({});
    if constexpr (UseSheet)
      sheet[i] = {};
    return;
  }
  const int i_xm = g.nextFace<0>(i), i_xp = g.nextFace<1>(i);
  const int i_ym = g.nextFace<2>(i), i_yp = g.nextFace<3>(i);
  const int i_zm = g.nextFace<4>(i), i_zp = g.nextFace<5>(i);
  const float4 s_xm = i_xm < 0 ? float4{} : unpack(g.scalars(src, i_xm));
  const float4 s_xp = i_xp < 0 ? float4{} : unpack(g.scalars(src, i_xp));
  const float4 s_ym = i_ym < 0 ? float4{} : unpack(g.scalars(src, i_ym));
  const float4 s_yp = i_yp < 0 ? float4{} : unpack(g.scalars(src, i_yp));
  const float4 s_zm = i_zm < 0 ? float4{} : unpack(g.scalars(src, i_zm));
  const float4 s_zp = i_zp < 0 ? float4{} : unpack(g.scalars(src, i_zp));

  auto actOf = [](float4 q) { return q.x + .25f * q.y + .5f * q.z; };
  const float act_c = actOf(a.s);
  const float act_max = fmaxf(
      act_c, fmaxf(fmaxf(actOf(s_xm), actOf(s_xp)),
                   fmaxf(fmaxf(actOf(s_ym), actOf(s_yp)), fmaxf(actOf(s_zm), actOf(s_zp)))));
  const float act_min = fminf(
      act_c, fminf(fminf(actOf(s_xm), actOf(s_xp)),
                   fminf(fminf(actOf(s_ym), actOf(s_yp)), fminf(actOf(s_zm), actOf(s_zp)))));

  // k^2 sigma^2 exp(-k^2 sigma^2 / 2) peaks at 2/e. Split the lift
  // between local hot cells and a normalized band of solenoidal motion.
  const F roll = cfg.roll ? thermalCell(cfg.roll, p, g.m) *
                                (1.3591409f * cfg.rollWeight * cfg.buoy[0] * cfg.st.dt) :
                            F{};
  if (act_max <= 1.e-3f) {
    const F size = vec(cfg.st.extent);
    emit(pack(Q(V(roll.x / size.x, roll.y / size.y, roll.z / size.z), 0.f)));
    if constexpr (UseSheet)
      sheet[i] = {};
    return;
  }

  // Collapse six neighbors before entering the octave loops. Their
  // component tuples need not remain live across texture and noise work.
  const F gradient = V(actOf(s_xp) - actOf(s_xm), actOf(s_yp) - actOf(s_ym),
                       actOf(s_zp) - actOf(s_zm));
  const F shred_gradient = V((s_xp.x - s_xm.x) + .5f * (s_xp.y - s_xm.y),
                             (s_yp.x - s_ym.x) + .5f * (s_yp.y - s_ym.y),
                             (s_zp.x - s_zm.x) + .5f * (s_zp.y - s_zm.y));
  auto excess = [&](float4 s) { return fmaxf(0.f, s.y - cfg.buoy[2]); };
  const float neighbors = excess(s_xm) + excess(s_xp) + excess(s_ym) +
                          excess(s_yp) + excess(s_zm) + excess(s_zp);
  const float dt = cfg.st.dt;
  const F ext = vec(cfg.st.extent);
  const F inv = V(1.f / fmaxf(ext.x, 1.e-4f), 1.f / fmaxf(ext.y, 1.e-4f),
                  1.f / fmaxf(ext.z, 1.e-4f));
  const float L_max = fmaxf(ext.x, fmaxf(ext.y, ext.z));
  const float dx_world = L_max / float(g.n);

  const F p_world = mul((vec(p) + V(.5f, .5f, .5f)) * (1.f / float(g.n)), ext);
  const F vc_world = mul(cellVelocity<false>(g, src, i), ext);
  /* Decorrelation during a cell crossing limits the impulse from stationary
   * noise. A parcel traverses an eddy of size l in l / |v| seconds. */
  const float speed2 = dp(vc_world, vc_world);
  auto coherence = [&](float frequency) {
    return rsqrtf(1.f + speed2 * (frequency / 9.81f));
  };

  F dv_world = roll;
  if (cfg.roll) {
    // Cap positive streamwise work over a thermal radius. Turn the
    // leading shear layer while limiting extra lift along a fast jet.
    const float radius = cfg.buoy[8] > 0.f ? cfg.buoy[8] :
                         fminf(ext.x, fminf(ext.y, ext.z)) / 15.f;
    const float work = fmaxf(0.f, dp(roll, vc_world));
    dv_world = dv_world - vc_world * (work / (speed2 + 9.81f * radius));
  }

  if (cfg.turb[0] > 0.f && act_max > .002f) {
    const float dens = a.s.x / (1.f + a.s.x);
    const float temp = a.s.y / (1.f + a.s.y);
    const float mask = cfg.st.stats ?
                           (1.f + cfg.turb[7] * dens + cfg.turb[8] * temp) /
                               (1.f + cfg.turb[7] + cfg.turb[8]) :
                           (cfg.turb[5] == 1.f ? dens : (cfg.turb[5] == 2.f ? temp : 1.f));
    const float freq_t = fmaxf(.5f, cfg.turb[1]) / fmaxf(L_max, 1.e-3f);
    const float phase_t = cfg.st.stats ? (cfg.st.time * cfg.turb[9]) : cfg.turb[4];
    const int oct_t = max(1, min(8, int(cfg.turb[2])));
    F c_turb{};
    if (Mixed) {
      // Band limited potential in a hardware filtered periodic atlas.
      float f = freq_t, amp = 1.f, energy = 0.f;
      F q = p_world * f;
      for (int k = 0; k < oct_t && f * dx_world < .25f; ++k) {
        const float w = amp * (1.f - sm(.17f, .25f, f * dx_world));
        c_turb = c_turb + fineCurl(cfg.noiseTex, q + V(.23f, -.43f, .17f) * phase_t) * w;
        energy += amp * amp;
        amp *= sat(cfg.turb[3]);
        f *= 1.95f;
        q = q * 1.95f + V(12.31f, 15.54f, 7.81f);
      }
      c_turb = c_turb * rsqrtf(energy + 1.e-8f);
    } else {
      c_turb = analyticCurlWorld(p_world, freq_t, phase_t, oct_t, sat(cfg.turb[3]), dx_world, 43u);
    }
    const float env = act_max / (.30f + act_max);
    const float turb_acc = cfg.turb[0] * mask * env * coherence(freq_t);
    // Do not let the random forcing push a ring bodily off its axis.
    const float rr = dp(roll, roll);
    const float kick = turb_acc * dt;
    const F tangent = c_turb - roll * (dp(c_turb, roll) / (rr + kick * kick + 1.e-12f));
    dv_world = dv_world + tangent * kick;
  }

  const float micro = cfg.dist[9] > 0.f ? cfg.dist[10] : cfg.detail;
  const float eff_shred = cfg.shred;
  if ((cfg.dist[0] * micro > 0.f || eff_shred > 0.f) &&
      act_max > fmaxf(.002f, cfg.dist[7] * .5f)) {
    const float edge_grad = sat(2.1f * (act_max - act_min) / fmaxf(.18f, act_max));
    // Do not turn an almost uniform hot core into a volume of uncorrelated kicks.
    const float edge_w = cfg.dist[4] > 0.f ? sm(.08f, .85f, edge_grad) : 1.f;
    if (edge_w > .05f) {
      const float freq_d = fmaxf(.5f, cfg.dist[1]) / fmaxf(L_max, 1.e-3f);
      const int raw_oct = int(cfg.dist[6]);
      const int oct_d = max(1, min(5, raw_oct));
      F c_dist = analyticCurlWorld(p_world, freq_d, cfg.st.time * .85f,
                                   Mixed ? 1 : oct_d, .76f, dx_world, 211u);
      if (Mixed && cfg.st.vort > 0.f) {
        // A reacting shear layer follows its deforming vortex line.
        // Soot yield converts density back to a burned-fuel proxy.
        // Return to the ambient disturbance in the spent wake.
        const F normal = unit(mul(gradient, inv));
        const F turn = xyz(unpack(out.impulse[i]));
        const float unburned = fmaxf(0.f, a.s.w * cfg.burn[2]);
        const float fresh = unburned / (unburned + fmaxf(0.f, a.s.x) + 1.e-6f);
        c_dist = mix(c_dist, cross3(turn, normal), fresh);
      }
      // One angular turnover per free-fall time at this eddy length.
      const float turnover = sqrtf(9.81f * freq_d);
      const float dlen = len(c_dist);
      const float d_gate = sm(cfg.dist[7] * .5f, cfg.dist[7] + .25f, act_max) * edge_w;
      if (cfg.dist[0] * micro > 0.f && dlen > 1.e-5f) {
        const F k = c_dist * (1.f / dlen);
        // Mixed is dispatched only for additive disturbance.
        if (!Mixed && cfg.dist[2] > .5f) {
          /* Houdini Pyro `toHat` Rodrigues velocity rotation (strictly on Disturbance). */
          const float theta = fminf(.75f,
                                    fmaxf(-.75f, cfg.dist[0] * micro * dlen * d_gate * turnover * dt));
          const float ct = cosf(theta), st_a = sinf(theta), kdv = dp(k, vc_world);
          const F v_rot = vc_world * ct + cross3(k, vc_world) * st_a + k * (kdv * (1.f - ct));
          dv_world = dv_world + (v_rot - vc_world);
        } else {
          /* Use the same angular frequency as rotate-only. Convert to
           * acceleration with an eddy velocity scale sqrt(g * length).
           * The local thermal deficit masks spent smoke. */
          const float scale = sqrtf(9.81f / freq_d);
          const float heat = fmaxf(0.f, a.s.y - cfg.buoy[2]);
          const float envelope = (.25f + heat) / (1.f + heat);
          // Only the coherent component contributes resolved momentum.
          const float rate =
              cfg.dist[0] * micro * d_gate * turnover * (Mixed ? coherence(freq_d) : 1.f);
          const float coherent = coherence(freq_d);
          dv_world = dv_world + c_dist * (rate * scale * envelope * coherent * dt);
          // Rapid crossings attenuate additive forcing. On a hot front use
          // the complementary fraction for a bounded, energy-neutral turn.
          // A Cayley rotation needs no sine/cosine and cannot amplify speed.
          if (cfg.dist[4] > 0.f && heat > 0.f) {
            const float theta = rate * (1.f - coherent) * (heat / (1.f + heat)) * dt;
            const F t = c_dist * (.5f * theta);
            const F w = cross3(t, vc_world);
            dv_world = dv_world + (w + cross3(t, w)) * (2.f / (1.f + dp(t, t)));
          }
        }
      }
      if (eff_shred > 0.f && act_max > .015f) {
        const float gs_len = len(shred_gradient);
        if (gs_len > 1.e-3f) {
          const F shred_ax = shred_gradient * (1.f / gs_len);
          const float hot_w = (a.s.y + a.s.z) / (.7f + a.s.y + a.s.z);
          dv_world = dv_world + cross3(c_dist, shred_ax) *
                                    (eff_shred * (.25f + 1.15f * edge_grad) *
                                     hot_w * 4.2f * coherence(freq_d) * dt);
        }
      }
    }
  }
  const F up = vec(cfg.buoy + 3);
  if (dp(up, up) > 1.e-8f) {
    const float thermal = fmaxf(0.f, a.s.y - cfg.buoy[2]);
    float local = (1.f - cfg.rollWeight) * cfg.buoy[0] * thermal;
    if constexpr (UseSheet) {
      // The brick heat band cannot represent buoyancy differences
      // across a thin sheet. Use the fine cell's temperature anomaly
      // relative to its six face averages. In the interior, exchanges
      // across each face are antisymmetric and cancel for linear T.
      const float anomaly = (6.f * thermal - neighbors) * (1.f / 12.f);
      local += cfg.rollWeight * cfg.buoy[0] * anomaly;
    }
    dv_world = dv_world + unit(up) * ((local - cfg.buoy[1] * a.s.x) * dt);
  }

  if (cfg.st.vort > 0.f && act_max > .004f && p.y > g.ground + 1) {
    auto magnitude = [&](int idx) { return idx < 0 ? 0.f : unpack(out.curl[idx]).w; };
    const F omega = xyz(unpack(out.curl[i]));
    const F eta = mul(inv, V(magnitude(i_xp) - magnitude(i_xm),
                             magnitude(i_yp) - magnitude(i_ym),
                             magnitude(i_zp) - magnitude(i_zm)));
    if constexpr (UseSheet) {
      // Fractional-cell interpolation has variance f(1-f). Return part
      // of its leading diffusive term via h^2 curl curl(u) only for
      // multi-cell crossings. The limiter uses the local turnover angle.
      // Integer translations, uniform flow and zero spin need no repair.
      const float step = dt * g.n / fminf(ext.x, fminf(ext.y, ext.z));
      const F phase = mul(vc_world, inv) * (g.n * dt);
      const float c2 = dp(phase, phase);
      const float w2 = dp(omega, omega) * step * step;
      auto spin = [&](int idx) { return idx < 0 ? F{} : xyz(unpack(out.curl[idx])); };
      const float h = fminf(ext.x, fminf(ext.y, ext.z));
      const F dx = (spin(i_xp) - spin(i_xm)) * (h / ext.x);
      const F dy = (spin(i_yp) - spin(i_ym)) * (h / ext.y);
      const F dz = (spin(i_zp) - spin(i_zm)) * (h / ext.z);
      const F f = phase - vec(floor3(phase));
      const float crossing = sat(1.f - 1.f / (c2 + 1.e-6f));
      // The resolved trace uses its own per-axis interpolation variance.
      // A pure x translation must not deconvolve the y and z axes.
      const F var = mul(f, V(1.f, 1.f, 1.f) - f);
      const F rotational = V(var.y * dy.z - var.z * dz.y,
                             var.z * dz.x - var.x * dx.z,
                             var.x * dx.y - var.y * dy.x) * .5f;
      dv_world = dv_world + rotational * (.25f * crossing / (1.f + w2));
      // Local layer normal and slip. A resolved shear sheet contains
      // tangential spin, unlike rotation in the plane of the interface.
      const F gs = mul(gradient, inv) * h;
      const F n = gs * rsqrtf(dp(gs, gs) + act_c * act_c / 64.f + 1.e-6f);
      const F slip = cross3(n, omega);
      const float shear = len(slip);
      const float phaseAdvance = shear * step * (Mixed ? cfg.dist[10] : 1.f);
      // Only the owning thread reads its deformation before overwriting it.
      F line = cross3(slip, n);
      if constexpr (Mixed) {
        const F deformed = omega + xyz(unpack(out.impulse[i])) * len(omega);
        line = cross3(cross3(n, deformed), n);
      }
      const float fraction = Mixed ? 0.f : __uint_as_float(out.impulse[i].x);
      // Bound the local turn to an eighth of the resolved slip.
      const float rate = phaseAdvance * rsqrtf(1.f + phaseAdvance * phaseAdvance);
      dv_world = dv_world + cross3(unit(eta), line) * (.125f * rate / (1.f + w2));
      circulation = pack(Q(Mixed ? line : line * (fraction * rate), 0.f));
    }
    if (dp(eta, eta) > 1.e-12f) {
      /* Bound the velocity increment relative to h|curl|, independently
       * of substep count. No division by cell size is needed here. */
      dv_world = dv_world + cross3(unit(eta), omega) * (-expm1f(-cfg.st.vort * dt));
    }
  }
  if constexpr (UseSheet)
    sheet[i] = circulation;
  emit(pack(Q(clean(mul(dv_world, inv)), 0.f)));
}

template<bool Local = false>
D uint2 acceleratedFace(Grid g, const uint2 *scratch, const Cell *field, int i, I p,
                        const uint2 *tile = nullptr)
{
  const float4 a = unpack(g.faces(field, i));
  auto impulse = [&](int j) {
    if (Local && ((i ^ j) & ~511) == 0)
      return xyz(unpack(tile[j & 511]));
    return j < 0 ? F{} : xyz(unpack(scratch[j]));
  };
  const F low = V(impulse(g.nextFace<0>(i)).x,
                  impulse(g.nextFace<2>(i)).y,
                  impulse(g.nextFace<4>(i)).z);
  F v = xyz(a) + (impulse(i) + low) * .5f;
  if (p.x == 0 && g.wallClosed(0))
    v.x = 0.f;
  if ((p.y == g.ground && g.ground > 0) || (p.y == 0 && g.wallClosed(2)))
    v.y = 0.f;
  if (p.z == 0 && g.wallClosed(4))
    v.z = 0.f;
  return pack(Q(clean(v), a.w));
}

/* Each face receives exactly one impulse. The scratch array is read-only
 * throughout this pass, so adjacent CUDA blocks cannot see partial updates. */
__global__ void applyFaceImpulses(Grid g, const uint2 *scratch, Cell *field)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i / 512 >= g.live())
    return;
  const I p = g.coord(i);
  if (p.y < g.ground || !inside(p, g.n) || g.isSolidAt<8>(i))
    return;
  g.faces(field, i) = acceleratedFace(g, scratch, field, i, p);
}

struct DevCollider {
  const ColliderBvhNode *nodes;
  const ColliderTri *tris;
  F bmin, bmax, avgVel;
  float offset, friction;
  int nodeCount, triCount;
};
D float aabbDist2(F p, F bmin, F bmax) {
  float dx = fmaxf(fmaxf(bmin.x - p.x, 0.f), p.x - bmax.x);
  float dy = fmaxf(fmaxf(bmin.y - p.y, 0.f), p.y - bmax.y);
  float dz = fmaxf(fmaxf(bmin.z - p.z, 0.f), p.z - bmax.z);
  return dx * dx + dy * dy + dz * dz;
}
D F closestPointOnTri(F p, F a, F b, F c, float &b0, float &b1, float &b2) {
  F ab = b - a, ac = c - a, ap = p - a;
  float d1 = dp(ab, ap), d2 = dp(ac, ap);
  if (d1 <= 0.f && d2 <= 0.f) {
    b0 = 1.f;
    b1 = 0.f;
    b2 = 0.f;
    return a;
  }
  F bp = p - b;
  float d3 = dp(ab, bp), d4 = dp(ac, bp);
  if (d3 >= 0.f && d4 <= d3) {
    b0 = 0.f;
    b1 = 1.f;
    b2 = 0.f;
    return b;
  }
  float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) {
    float v = d1 / fmaxf(d1 - d3, 1.e-12f);
    b0 = 1.f - v;
    b1 = v;
    b2 = 0.f;
    return a + ab * v;
  }
  F cp = p - c;
  float d5 = dp(ab, cp), d6 = dp(ac, cp);
  if (d6 >= 0.f && d5 <= d6) {
    b0 = 0.f;
    b1 = 0.f;
    b2 = 1.f;
    return c;
  }
  float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) {
    float w = d2 / fmaxf(d2 - d6, 1.e-12f);
    b0 = 1.f - w;
    b1 = 0.f;
    b2 = w;
    return a + ac * w;
  }
  float va = d3 * d6 - d5 * d4;
  if (va <= 0.f && (d4 - d3) >= 0.f && (d5 - d6) >= 0.f) {
    float w = (d4 - d3) / fmaxf((d4 - d3) + (d5 - d6), 1.e-12f);
    b0 = 0.f;
    b1 = 1.f - w;
    b2 = w;
    return b + (c - b) * w;
  }
  float denom = 1.f / fmaxf(va + vb + vc, 1.e-12f);
  float v = vb * denom;
  float w = vc * denom;
  b0 = 1.f - v - w;
  b1 = v;
  b2 = w;
  return a + ab * v + ac * w;
}
D bool rayTriHitPosX(F o, F dir, F v0, F v1, F v2) {
  F e1 = v1 - v0, e2 = v2 - v0;
  F h = cross3(dir, e2);
  float a = dp(e1, h);
  if (fabsf(a) < 1.e-10f)
    return false;
  float f = 1.f / a;
  F s = o - v0;
  float u = f * dp(s, h);
  if (u < 0.f || u > 1.f)
    return false;
  F q = cross3(s, e1);
  float v = f * dp(dir, q);
  if (v < 0.f || u + v > 1.f)
    return false;
  float t = f * dp(e2, q);
  return t > 0.f;
}
__global__ void rasterizeColliders(Grid g, const DevCollider *cols, int colCount) {
  if (int(blockIdx.x) / 2 >= g.live())
    return;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int b = i >> 9;
  I bo = g.origins[b] * 8;
  F bMin = vec(bo), bMax = bMin + V(8.f, 8.f, 8.f);
  I p = g.coord(i);
  F q = vec(p) + V(.5f, .5f, .5f);
  uint8_t isSolid = 0;
  F bestSolidVel{};
  float bestFric = 0.f;
  float bestSdf = 1.e20f;
  const F rayDir = V(1.f, 1.3729e-5f, 2.9173e-5f);
  for (int c = 0; c < colCount; c++) {
    const DevCollider col = cols[c];
    if (col.nodeCount <= 0 || col.triCount <= 0)
      continue;
    float effOffset = col.offset + 0.55f;
    float band = fmaxf(fabsf(effOffset) + 2.5f, 3.0f);
    if (bMax.x < col.bmin.x - band || bMin.x > col.bmax.x + band ||
        bMax.y < col.bmin.y - band || bMin.y > col.bmax.y + band ||
        bMax.z < col.bmin.z - band || bMin.z > col.bmax.z + band)
      continue;
    if (q.x < col.bmin.x - band || q.x > col.bmax.x + band ||
        q.y < col.bmin.y - band || q.y > col.bmax.y + band ||
        q.z < col.bmin.z - band || q.z > col.bmax.z + band)
      continue;
    /* 1. BVH closest-point query within narrow band */
    float bestD2 = band * band;
    bool foundClose = false;
    F surfVel = col.avgVel;
    {
      int stack[64];
      int sp = 0;
      stack[sp++] = 0;
      while (sp > 0) {
        const ColliderBvhNode nd = col.nodes[stack[--sp]];
        if (aabbDist2(q, vec(nd.bmin), vec(nd.bmax)) >= bestD2)
          continue;
        if (nd.left < 0) {
          int first = -(nd.left + 1);
          int end = first + nd.right;
          for (int ti = first; ti < end; ti++) {
            const ColliderTri tr = col.tris[ti];
            if (aabbDist2(q, vec(tr.bmin), vec(tr.bmax)) >= bestD2)
              continue;
            float w0, w1, w2;
            F cp = closestPointOnTri(q, vec(tr.v0), vec(tr.v1), vec(tr.v2), w0, w1, w2);
            F diff = q - cp;
            float d2 = dp(diff, diff);
            if (d2 < bestD2) {
              bestD2 = d2;
              foundClose = true;
              surfVel = vec(tr.vel0) * w0 + vec(tr.vel1) * w1 + vec(tr.vel2) * w2;
            }
          }
        } else {
          int l = nd.left, r = nd.right;
          float dl = aabbDist2(q, vec(col.nodes[l].bmin), vec(col.nodes[l].bmax));
          float dr = aabbDist2(q, vec(col.nodes[r].bmin), vec(col.nodes[r].bmax));
          if (dl < dr) {
            if (dr < bestD2 && sp < 64)
              stack[sp++] = r;
            if (dl < bestD2 && sp < 64)
              stack[sp++] = l;
          } else {
            if (dl < bestD2 && sp < 64)
              stack[sp++] = l;
            if (dr < bestD2 && sp < 64)
              stack[sp++] = r;
          }
        }
      }
    }
    /* 2. BVH +X parity ray cast for exact inside/outside */
    bool insideMesh = false;
    if (q.x <= col.bmax.x + 0.1f && q.x >= col.bmin.x - 0.1f &&
        q.y <= col.bmax.y + 0.1f && q.y >= col.bmin.y - 0.1f &&
        q.z <= col.bmax.z + 0.1f && q.z >= col.bmin.z - 0.1f) {
      int hits = 0;
      int stack[64];
      int sp = 0;
      stack[sp++] = 0;
      while (sp > 0) {
        const ColliderBvhNode nd = col.nodes[stack[--sp]];
        if (nd.bmax[0] < q.x - 1.e-3f || nd.bmin[1] > q.y + 0.15f || nd.bmax[1] < q.y - 0.15f ||
            nd.bmin[2] > q.z + 0.15f || nd.bmax[2] < q.z - 0.15f)
          continue;
        if (nd.left < 0) {
          int first = -(nd.left + 1);
          int end = first + nd.right;
          for (int ti = first; ti < end; ti++) {
            const ColliderTri tr = col.tris[ti];
            if (tr.bmax[0] < q.x - 1.e-3f || tr.bmin[1] > q.y + 0.15f ||
                tr.bmax[1] < q.y - 0.15f || tr.bmin[2] > q.z + 0.15f || tr.bmax[2] < q.z - 0.15f)
              continue;
            if (rayTriHitPosX(q, rayDir, vec(tr.v0), vec(tr.v1), vec(tr.v2)))
              hits++;
          }
        } else {
          if (sp < 63) {
            stack[sp++] = nd.left;
            stack[sp++] = nd.right;
          }
        }
      }
      insideMesh = (hits & 1) != 0;
    }
    float dist = foundClose ? sqrtf(bestD2) : band;
    float sdf = insideMesh ? -dist : dist;
    if (sdf <= effOffset) {
      isSolid = 1;
      if (sdf < bestSdf) {
        bestSdf = sdf;
        bestSolidVel = foundClose ? surfVel : col.avgVel;
        bestFric = col.friction;
      }
    }
  }
  // Store one flag per 256 cells immediately after the voxel mask.
  const int occupied = __syncthreads_or(isSolid);
  if (threadIdx.x == 0)
    g.solid[g.count * 512 + blockIdx.x] = occupied;
  g.solid[i] = isSolid;
  g.solidVel[i] = isSolid ? pack(Q(clean(bestSolidVel), sat(bestFric))) : make_uint2(0u, 0u);
}
template <bool ApplyFriction = false>
__global__ void enforceSolidVelocity(Grid g, Cell *cells) {
  if (int(blockIdx.x) / 2 >= g.live())
    return;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  // An obstacle can affect this brick from its interior or any adjacent brick.
  const int brick = i >> 9;
  auto occupied = [&](int b) {
    const uint8_t *mask = g.solid + g.count * 512;
    return b >= 0 && (mask[2 * b] | mask[2 * b + 1]);
  };
  bool nearSolid = occupied(brick) || occupied(g.adj[brick]) ||
                   occupied(g.adj[2 * g.count + brick]) || occupied(g.adj[4 * g.count + brick]);
  if constexpr (ApplyFriction) {
    nearSolid = nearSolid || occupied(g.adj[g.count + brick]) ||
                occupied(g.adj[3 * g.count + brick]) || occupied(g.adj[5 * g.count + brick]);
  }
  if (!nearSolid)
    return;
  if (g.solid[i]) {
    float4 sv = unpack(g.solidVel[i]);
    Cell c{};
    c.v = pack(Q(clean(xyz(sv)), 0.f));
    cells[i] = c;
    return;
  }
  Fields a = get(cells[i]);
  F v = xyz(a.v);
  bool changed = false;
  /* Normal no-penetration boundary on owned (-X, -Y, -Z) MAC faces. */
  const int nx_m = g.nextFace<0>(i);
  const bool sx_m = g.isSolidAt<8>(nx_m);
  if (sx_m) {
    v.x = unpack(g.solidVel[nx_m]).x;
    changed = true;
  }
  const int ny_m = g.nextFace<2>(i);
  const bool sy_m = g.isSolidAt<8>(ny_m);
  if (sy_m) {
    v.y = unpack(g.solidVel[ny_m]).y;
    changed = true;
  }
  const int nz_m = g.nextFace<4>(i);
  const bool sz_m = g.isSolidAt<8>(nz_m);
  if (sz_m) {
    v.z = unpack(g.solidVel[nz_m]).z;
    changed = true;
  }
  /* Symmetric tangential drag across all 6 faces, applied once per substep before projection. */
  if constexpr (ApplyFriction) {
    auto applyTang = [&](int nb, int axis) {
      if (!g.isSolidAt<8>(nb))
        return;
      const float4 sv = unpack(g.solidVel[nb]);
      if (sv.w <= 0.f)
        return;
      const float f = sv.w * 0.18f;
      if (axis != 0 && !sx_m)
        v.x = mix(v.x, sv.x, f);
      if (axis != 1 && !sy_m)
        v.y = mix(v.y, sv.y, f);
      if (axis != 2 && !sz_m)
        v.z = mix(v.z, sv.z, f);
      changed = true;
    };
    if (sx_m) applyTang(nx_m, 0);
    if (sy_m) applyTang(ny_m, 1);
    if (sz_m) applyTang(nz_m, 2);
    applyTang(g.nextFace<1>(i), 0);
    applyTang(g.nextFace<3>(i), 1);
    applyTang(g.nextFace<5>(i), 2);
  }
  if (changed) {
    a.v = Q(clean(v), a.v.w);
    cells[i] = put(a);
  }
}

template <int plane, bool RHS = false>
D float face8_smem(const float * __restrict__ s,
                   const float * __restrict__ opp,
                   const int * __restrict__ s_adj,
                   int opp_half_off,
                   int t,
                   int u,
                   int step) {
  if (u != ((plane & 1) ? 7 : 0))
    return opp[t + step];
  int b = s_adj[plane];
  constexpr int delta = plane < 2 ? 4 : plane < 4 ? 32 : 256;
  const int slot = t + step + ((plane & 1) ? -delta : delta);
  return b < 0 ? 0.f : __ldg(s + (b << 9) + opp_half_off + (RHS ? slot : pressureSlot(slot)));
}
// One owner per velocity. Internal positive faces are the same rounded
// negative faces that the adjacent cell stores. A cross-page face is
// reconstructed from the immutable state, never from a concurrently written cell.
__global__ void accelerateDivergence(Grid g, const Cell *__restrict__ src,
                                     const uint2 *__restrict__ impulse,
                                     Cell *__restrict__ dst, float *__restrict__ rhs, bool inline_reaction)
{
  const int b = blockIdx.x;
  if (b >= g.live())
    return;
  const int t = threadIdx.x, i = b * 512 + t;
  const I p = g.coord(i);
  const bool valid = p.y >= g.ground && inside(p, g.n);
  Cell a;
  // Reuse each impulse for the three incident faces. Only the low
  // boundary faces go back to the immutable neighboring brick.
  __shared__ uint2 local[512];
  local[t] = impulse[i];
  __syncthreads();
  a.v = valid ? acceleratedFace<true>(g, impulse, src, i, p, local) : g.faces(src, i);
  if (inline_reaction)
    a.v.y = (a.v.y & 0xffffu) | (local[t].y & 0xffff0000u);
  __shared__ uint2 face[512];
  face[t] = a.v;
  // Projection consumes only accelerated MAC values. The input scalars
  // already occupy their final slots in the projected allocation.
  reinterpret_cast<uint2 *>(dst)[i] = a.v;
  __syncthreads();
  const float4 v = unpack(a.v);
  auto high = [&](int axis, int coord, int j) {
    if (j < 0 || coord == g.n - 1)
      return 0.f;
    if ((coord & 7) != 7) {
      const float4 hi = unpack(face[t + (1 << (axis * 3))]);
      return (&hi.x)[axis];
    }
    const float4 u = unpack(g.faces(src, j));
    const float4 own = unpack(local[t]), adj = unpack(impulse[j]);
    const float h = (&u.x)[axis] + ((&adj.x)[axis] + (&own.x)[axis]) * .5f;
    return __half2float(__float2half_rn(safe(h)));
  };
  float r = 0.f;
  if (valid) {
    const float x = high(0, p.x, g.nextFace<1>(i)) - v.x;
    const float y = high(1, p.y, g.nextFace<3>(i)) - v.y;
    const float z = high(2, p.z, g.nextFace<5>(i)) - v.z;
    r = v.w / g.n - (x + y + z);
  }
  rhs[checker(i)] = r;
}

template <bool HasSolid>
__global__ void divergence_cb(Grid g, const Cell * __restrict__ src, float * __restrict__ rhs_cb) {
  int b = blockIdx.x;
  if (b >= g.live())
    return;
  int t = threadIdx.x;
  __shared__ uint2 sv[512];
  __shared__ float sr[512];
  __shared__ int s_adj[6];
  if (t < 6)
    s_adj[t] = g.adj[t * g.count + b];
  const int base = b << 9;
  sv[t] = src[base + t].v;
  sv[t + 256] = src[base + t + 256].v;
  __syncthreads();
  const I bo = g.origins[b] * 8;
#pragma unroll
  for (int k = 0; k < 512; k += 256) {
    const int loc = t + k;
    const int i = base + loc;
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = loc >> 6;
    const I p = bo + P(lx, ly, lz);
    float val = 0.f;
    if (p.y >= g.ground && inside(p, g.n) && (!HasSolid || !g.isSolidAt<8>(i))) {
      const float4 a = unpack(sv[loc]);
      const float vx_lo = (p.x == 0 && g.wallClosed(0)) ? 0.f : a.x;
      const float vy_lo = ((p.y == g.ground && g.ground > 0) || (p.y == 0 && g.wallClosed(2))) ? 0.f : a.y;
      const float vz_lo = (p.z == 0 && g.wallClosed(4)) ? 0.f : a.z;
      float vx_hi;
      if (p.x == g.n - 1) {
        vx_hi = 0.f;
      } else if (lx < 7) {
        vx_hi = __half2float(__ushort_as_half(uint16_t(sv[loc + 1].x & 0xFFFFu)));
      } else {
        int nb = s_adj[1];
        vx_hi = nb < 0 ? 0.f : __half2float(__ushort_as_half(uint16_t(__ldg(&src[(nb << 9) + (loc - 7)].v.x) & 0xFFFFu)));
      }
      float vy_hi;
      if (p.y == g.n - 1) {
        vy_hi = 0.f;
      } else if (ly < 7) {
        vy_hi = __half2float(__ushort_as_half(uint16_t(sv[loc + 8].x >> 16)));
      } else {
        int nb = s_adj[3];
        vy_hi = nb < 0 ? 0.f : __half2float(__ushort_as_half(uint16_t(__ldg(&src[(nb << 9) + (loc - 56)].v.x) >> 16)));
      }
      float vz_hi;
      if (p.z == g.n - 1) {
        vz_hi = 0.f;
      } else if (lz < 7) {
        vz_hi = __half2float(__ushort_as_half(uint16_t(sv[loc + 64].y & 0xFFFFu)));
      } else {
        int nb = s_adj[5];
        vz_hi = nb < 0 ? 0.f : __half2float(__ushort_as_half(uint16_t(__ldg(&src[(nb << 9) + (loc - 448)].v.y) & 0xFFFFu)));
      }
      val = a.w / g.n - ((vx_hi - vx_lo) + (vy_hi - vy_lo) + (vz_hi - vz_lo));
    }
    sr[checker(loc)] = val;
  }
  __syncthreads();
  rhs_cb[base + t] = sr[t];
  rhs_cb[base + t + 256] = sr[t + 256];
}
template <bool HasSolid>
__global__ void firstSweep8_cb(Grid g, float * __restrict__ out_cb, const float * __restrict__ rhs_cb) {
  int b = blockIdx.x;
  if (b >= g.live())
    return;
  int t = threadIdx.x;
  __shared__ float sr_even[256];
  __shared__ int s_adj[6];
  if (t < 6)
    s_adj[t] = g.adj[t * g.count + b];
  const int base = b << 9;
  const float r_even = rhs_cb[base + t];
  sr_even[t] = r_even;
  __syncthreads();
  const I bo = g.origins[b] * 8;
  const int y = (t >> 2) & 7;
  const int z = t >> 5;
  {
    const int odd0 = (y ^ z) & 1;
    const int x0 = ((t & 3) << 1) | odd0;
    const I p0 = bo + P(x0, y, z);
    const int i_nat0 = base + (t << 1) + odd0;
    if (p0.y < g.ground || !inside(p0, g.n) || (HasSolid && g.isSolidAt<8>(i_nat0)))
      out_cb[base + pressureSlot(t)] = 0.f;
    else
      out_cb[base + pressureSlot(t)] = r_even * (1.f / 6.f);
  }
  {
    const int odd1 = (y ^ z ^ 1) & 1;
    const int x1 = ((t & 3) << 1) | odd1;
    const I p1 = bo + P(x1, y, z);
    const int i_nat1 = base + (t << 1) + odd1;
    if (p1.y < g.ground || !inside(p1, g.n) || (HasSolid && g.isSolidAt<8>(i_nat1))) {
      out_cb[base + 256 + pressureSlot(t)] = 0.f;
    } else {
      const bool cx_lo = (p1.x == 0 && g.wallClosed(0));
      const bool cx_hi = (p1.x == g.n - 1 && g.wallClosed(1));
      const bool cy_lo = ((p1.y == g.ground && g.ground > 0) || (p1.y == 0 && g.wallClosed(2)));
      const bool cy_hi = (p1.y == g.n - 1 && g.wallClosed(3));
      const bool cz_lo = (p1.z == 0 && g.wallClosed(4));
      const bool cz_hi = (p1.z == g.n - 1 && g.wallClosed(5));
      float sum;
      if constexpr (!HasSolid) {
        sum = (cx_hi ? 0.f : face8_smem<1, true>(rhs_cb, sr_even, s_adj, 0, t, x1, odd1)) +
              (cx_lo ? 0.f : face8_smem<0, true>(rhs_cb, sr_even, s_adj, 0, t, x1, odd1 - 1)) +
              (cy_hi ? 0.f : face8_smem<3, true>(rhs_cb, sr_even, s_adj, 0, t, y, 4)) +
              (cy_lo ? 0.f : face8_smem<2, true>(rhs_cb, sr_even, s_adj, 0, t, y, -4)) +
              (cz_hi ? 0.f : face8_smem<5, true>(rhs_cb, sr_even, s_adj, 0, t, z, 32)) +
              (cz_lo ? 0.f : face8_smem<4, true>(rhs_cb, sr_even, s_adj, 0, t, z, -32));
      } else {
        sum = ((cx_hi || g.isSolidAt<8>(g.nextFace<1>(i_nat1))) ? 0.f : face8_smem<1, true>(rhs_cb, sr_even, s_adj, 0, t, x1, odd1)) +
              ((cx_lo || g.isSolidAt<8>(g.nextFace<0>(i_nat1))) ? 0.f : face8_smem<0, true>(rhs_cb, sr_even, s_adj, 0, t, x1, odd1 - 1)) +
              ((cy_hi || g.isSolidAt<8>(g.nextFace<3>(i_nat1))) ? 0.f : face8_smem<3, true>(rhs_cb, sr_even, s_adj, 0, t, y, 4)) +
              ((cy_lo || g.isSolidAt<8>(g.nextFace<2>(i_nat1))) ? 0.f : face8_smem<2, true>(rhs_cb, sr_even, s_adj, 0, t, y, -4)) +
              ((cz_hi || g.isSolidAt<8>(g.nextFace<5>(i_nat1))) ? 0.f : face8_smem<5, true>(rhs_cb, sr_even, s_adj, 0, t, z, 32)) +
              ((cz_lo || g.isSolidAt<8>(g.nextFace<4>(i_nat1))) ? 0.f : face8_smem<4, true>(rhs_cb, sr_even, s_adj, 0, t, z, -32));
      }
      out_cb[base + 256 + pressureSlot(t)] = (rhs_cb[base + 256 + t] + sum * (1.f / 6.f)) * (1.f / 6.f);
    }
  }
}

// One warp gathers a complete face of the opposite checkerboard color.
// For X faces, the low bit of Y is fixed by the color, side and Z.
D float pressureHalo(const float *s, int nb, int plane, int lane, int parity)
{
  if (nb < 0)
    return 0.f;
  const int hi = plane & 1;
  const int y_bit = parity ^ hi ^ ((lane >> 2) & 1);
  const int slot = plane < 2 ? lane * 8 + y_bit * 4 + (1 - hi) * 3 :
                   plane < 4 ? (lane >> 2) * 32 + (lane & 3) + (1 - hi) * 28 :
                               lane + (1 - hi) * 224;
  return __ldg(s + nb * 512 + (1 - parity) * 256 + pressureSlot(slot));
}

template <int parity, bool HasSolid>
__global__ void relax8_cb(Grid g, float * __restrict__ s, const float * __restrict__ rhs_cb,
                          float omega) {
  // Alternate page traversal without changing the two color barriers.
  const int b = parity ? int(blockIdx.x) : int(gridDim.x - 1 - blockIdx.x);
  if (b >= g.live())
    return;
  int t = threadIdx.x;
  __shared__ float opp[256];
  const int base = b << 9;
  constexpr int opp_off = (1 - parity) * 256;
  // Issue the independent center and RHS reads before waiting for the halo.
  const int i_cb = base + parity * 256 + t;
  const int slot_cb = pressureSlot(i_cb);
  const float previous = s[slot_cb];
  const float rhs = __ldg(rhs_cb + i_cb);
  opp[t] = s[base + opp_off + pressureSlot(t)];
  // Six warps stage the thirty-two opposite-color values on each face.
  // For x the checkerboard selects one of each pair of y rows.
  __shared__ float halo[6][32];
  const int plane = t >> 5, lane = t & 31;
  if (plane < 6) {
    const int nb = __ldg(g.adj + plane * g.count + b);
    halo[plane][lane] = pressureHalo(s, nb, plane, lane, parity);
  }
  __syncthreads();
  const int y = (t >> 2) & 7;
  const int z = t >> 5;
  const int odd = (y ^ z ^ parity) & 1;
  const int x = ((t & 3) << 1) | odd;
  const I p = g.origins[b] * 8 + P(x, y, z);
  const int i_nat = base + (t << 1) + odd;
  const float xp = x == 7 ? halo[1][t >> 3] : opp[t + odd];
  const float xm = x == 0 ? halo[0][t >> 3] : opp[t + odd - 1];
  const float yp = y == 7 ? halo[3][z * 4 + (t & 3)] : opp[t + 4];
  const float ym = y == 0 ? halo[2][z * 4 + (t & 3)] : opp[t - 4];
  const float zp = z == 7 ? halo[5][t & 31] : opp[t + 32];
  const float zm = z == 0 ? halo[4][t & 31] : opp[t - 32];
  if constexpr (!HasSolid) {
    // Uniform branch across the brick. No wall test per neighbor in a
    // complete interior brick. Missing sparse neighbors still give zero.
    const I origin = g.origins[b] * 8;
    if (origin.x > 0 && origin.y > g.ground && origin.z > 0 &&
        max(max(origin.x, origin.y), origin.z) + 8 < g.n) {
      const float val = xp + xm + yp + ym + zp + zm;
      s[slot_cb] = mix(previous, (val + rhs) * (1.f / 6.f), omega);
      return;
    }
  }
  if (p.y < g.ground || !inside(p, g.n) || (HasSolid && g.isSolidAt<8>(i_nat))) {
    s[slot_cb] = 0.f;
    return;
  }
  const float old = previous;
  const bool cx_lo = (p.x == 0 && g.wallClosed(0));
  const bool cx_hi = (p.x == g.n - 1 && g.wallClosed(1));
  const bool cy_lo = ((p.y == g.ground && g.ground > 0) || (p.y == 0 && g.wallClosed(2)));
  const bool cy_hi = (p.y == g.n - 1 && g.wallClosed(3));
  const bool cz_lo = (p.z == 0 && g.wallClosed(4));
  const bool cz_hi = (p.z == g.n - 1 && g.wallClosed(5));
  float val;
  if constexpr (!HasSolid) {
    val = (cx_hi ? old : xp) +
          (cx_lo ? old : xm) +
          (cy_hi ? old : yp) +
          (cy_lo ? old : ym) +
          (cz_hi ? old : zp) +
          (cz_lo ? old : zm);
  } else {
    val = ((cx_hi || g.isSolidAt<8>(g.nextFace<1>(i_nat))) ? old : xp) +
          ((cx_lo || g.isSolidAt<8>(g.nextFace<0>(i_nat))) ? old : xm) +
          ((cy_hi || g.isSolidAt<8>(g.nextFace<3>(i_nat))) ? old : yp) +
          ((cy_lo || g.isSolidAt<8>(g.nextFace<2>(i_nat))) ? old : ym) +
          ((cz_hi || g.isSolidAt<8>(g.nextFace<5>(i_nat))) ? old : zp) +
          ((cz_lo || g.isSolidAt<8>(g.nextFace<4>(i_nat))) ? old : zm);
  }
  s[slot_cb] = mix(old, (val + rhs) * (1.f / 6.f), omega);
}
template <bool HasSolid>
__global__ void down8_cb(Grid g, const float * __restrict__ s, const float * __restrict__ rhs_cb,
                         float * __restrict__ coarse) {
  const int b = gridDim.x - 1 - blockIdx.x;
  if (b >= g.live())
    return;
  int t = threadIdx.x;
  __shared__ float sp0[256];
  __shared__ float sp1[256];
  __shared__ float s_res[512];
  // The two colors share exactly six faces. Load both colors with
  // one adjacency lookup per warp before the existing barrier.
  __shared__ float halo[2][6][32];
  const int plane = t >> 5, lane = t & 31;
  if (plane < 6) {
    const int nb = __ldg(g.adj + plane * g.count + b);
#pragma unroll
    for (int color = 0; color < 2; ++color)
      halo[color][plane][lane] = pressureHalo(s, nb, plane, lane, color);
  }
  const int base = b << 9;
  const float red = __ldg(rhs_cb + base + t);
  const float black = __ldg(rhs_cb + base + t + 256);
  sp0[t] = s[base + pressureSlot(t)];
  sp1[t] = s[base + 256 + pressureSlot(t)];
  __syncthreads();
  const I bo = g.origins[b] * 8;
  const int y = (t >> 2) & 7;
  const int z = t >> 5;
#pragma unroll
  for (int parity = 0; parity < 2; parity++) {
    const int odd = (y ^ z ^ parity) & 1;
    const int x = ((t & 3) << 1) | odd;
    const I p = bo + P(x, y, z);
    const int loc = (t << 1) + odd;
    const int i_nat = base + loc;
    const float *opp = parity ? sp0 : sp1;
    const auto &face = halo[parity];
    const float self_p = parity ? sp1[t] : sp0[t];
    float res = 0.f;
    if (p.y >= g.ground && inside(p,g.n) && (!HasSolid || !g.isSolidAt<8>(i_nat))) {
      const bool cx_lo = (p.x == 0 && g.wallClosed(0));
      const bool cx_hi = (p.x == g.n - 1 && g.wallClosed(1));
      const bool cy_lo = ((p.y == g.ground && g.ground > 0) || (p.y == 0 && g.wallClosed(2)));
      const bool cy_hi = (p.y == g.n - 1 && g.wallClosed(3));
      const bool cz_lo = (p.z == 0 && g.wallClosed(4));
      const bool cz_hi = (p.z == g.n - 1 && g.wallClosed(5));
      const float xp = x == 7 ? face[1][t >> 3] : opp[t + odd];
      const float xm = x == 0 ? face[0][t >> 3] : opp[t + odd - 1];
      const float yp = y == 7 ? face[3][z * 4 + (t & 3)] : opp[t + 4];
      const float ym = y == 0 ? face[2][z * 4 + (t & 3)] : opp[t - 4];
      const float zp = z == 7 ? face[5][t & 31] : opp[t + 32];
      const float zm = z == 0 ? face[4][t & 31] : opp[t - 32];
      float sum;
      if constexpr (!HasSolid) {
        sum = (cx_hi ? self_p : xp) +
              (cx_lo ? self_p : xm) +
              (cy_hi ? self_p : yp) +
              (cy_lo ? self_p : ym) +
              (cz_hi ? self_p : zp) +
              (cz_lo ? self_p : zm);
      } else {
        sum = ((cx_hi || g.isSolidAt<8>(g.nextFace<1>(i_nat))) ? self_p : xp) +
              ((cx_lo || g.isSolidAt<8>(g.nextFace<0>(i_nat))) ? self_p : xm) +
              ((cy_hi || g.isSolidAt<8>(g.nextFace<3>(i_nat))) ? self_p : yp) +
              ((cy_lo || g.isSolidAt<8>(g.nextFace<2>(i_nat))) ? self_p : ym) +
              ((cz_hi || g.isSolidAt<8>(g.nextFace<5>(i_nat))) ? self_p : zp) +
              ((cz_lo || g.isSolidAt<8>(g.nextFace<4>(i_nat))) ? self_p : zm);
      }
      res = (parity ? black : red) + sum - 6.f * self_p;
    }
    s_res[loc] = res;
  }
  __syncthreads();
  if (t < 64) {
    const int cx = t & 3, cy = (t >> 2) & 3, cz = t >> 4;
    const int o = (cz << 7) | (cy << 4) | (cx << 1);
    const float a = s_res[o] + s_res[o + 1] + s_res[o + 8] + s_res[o + 9] +
                    s_res[o + 64] + s_res[o + 65] + s_res[o + 72] + s_res[o + 73];
    coarse[(b << 6) + t] = a * .5f;
  }
}
D I mirrorPressure(Grid g, I q, int scale)
{
  const int hi = (g.n-1)/scale;
  if (g.wallClosed(0)) q.x = max(q.x,0);
  if (g.wallClosed(1)) q.x = min(q.x,hi);
  if (g.ground || g.wallClosed(2)) q.y = max(q.y,g.ground/scale);
  if (g.wallClosed(3)) q.y = min(q.y,hi);
  if (g.wallClosed(4)) q.z = max(q.z,0);
  if (g.wallClosed(5)) q.z = min(q.z,hi);
  return q;
}
__global__ void prolongFine_cb(Grid g, float * __restrict__ fine_cb, const float * __restrict__ coarse) {
  int b = blockIdx.x;
  if (b >= g.live())
    return;
  __shared__ float tile[216];
  int t = threadIdx.x;
  if (t < 216) {
    I d = decode(t, 6);
    I q = g.origins[b] * 4 + d + P(-1, -1, -1);
    q = mirrorPressure(g,q,2);
    int i = g.index<4>(q);
    tile[t] = i < 0 ? 0.f : __ldg(&coarse[i]);
  }
  __syncthreads();
  const int base = b << 9;
  const int y = (t >> 2) & 7;
  const int z = t >> 5;
  const int dy = 6 * (2 * (y & 1) - 1);
  const int dz = 36 * (2 * (z & 1) - 1);
  const int yz_idx = 43 + 6 * (y >> 1) + 36 * (z >> 1);
#pragma unroll
  for (int parity = 0; parity < 2; parity++) {
    const int odd = (y ^ z ^ parity) & 1;
    const int x = ((t & 3) << 1) | odd;
    const int dx = 2 * odd - 1;
    const int idx = yz_idx + (x >> 1);
    float v = tile[idx] * .421875f;
#pragma unroll
    for (int n = 1; n < 8; n++) {
      int j = idx + ((n & 1) ? dx : 0) + ((n & 2) ? dy : 0) + ((n & 4) ? dz : 0);
      float w = n == 7 ? .015625f : ((n & (n - 1)) ? .046875f : .140625f);
      v += tile[j] * w;
    }
    const I p = g.origins[b] * 8 + P(x, y, z);
    fine_cb[base + parity * 256 + pressureSlot(t)] = inside(p, g.n) && p.y >= g.ground ?
                                        fine_cb[base + parity * 256 + pressureSlot(t)] + v : 0.f;
  }
}
struct Quality {
  unsigned bad, valid;
  float before, after, maxSpeed, materialBefore, materialAfter;
  int cycles;
};
/* Preserve the reduction groups of the standalone 256-thread check,
 * including in the combined one-block-per-brick projection. */
template<int Groups>
D void accumulateQuality(Quality *stats, bool has_material, bool bad_scalar, F v,
                         bool valid, float residual, float rval)
{
  if (bad_scalar || !isfinite(residual + rval + len(v)))
    atomicAdd(&stats->bad, 1u);
  float x = valid ? rval * rval : 0.f;
  float y = valid ? residual * residual : 0.f;
  const unsigned active = __ballot_sync(~0u, valid);
  const bool live = valid && has_material;
  float liveX = live ? x : 0.f, liveY = live ? y : 0.f;
  float speed = valid ? len(v) : 0.f;
  for (int j = 16; j > 0; j >>= 1) {
    liveX += __shfl_down_sync(~0u, liveX, j);
    liveY += __shfl_down_sync(~0u, liveY, j);
    x += __shfl_down_sync(~0u, x, j);
    y += __shfl_down_sync(~0u, y, j);
    speed = fmaxf(speed, __shfl_down_sync(~0u, speed, j));
  }
  // One update per 256 threads, including partial bricks.
  __shared__ float4 partial[Groups * 8];
  __shared__ unsigned count[Groups * 8];
  __shared__ float peak[Groups * 8];
  const int t = threadIdx.x;
  if (!(t & 31)) {
    partial[t >> 5] = make_float4(x, y, liveX, liveY);
    count[t >> 5] = __popc(active);
    peak[t >> 5] = speed;
  }
  __syncthreads();
  if ((t & 255) < 8) {
    const int group = (t >> 8) * 8 + (t & 7);
    float4 q = partial[group];
    unsigned n = count[group];
    float vmax = peak[group];
    for (int k = 4; k > 0; k >>= 1) {
      q.x += __shfl_down_sync(255u, q.x, k, 8);
      q.y += __shfl_down_sync(255u, q.y, k, 8);
      q.z += __shfl_down_sync(255u, q.z, k, 8);
      q.w += __shfl_down_sync(255u, q.w, k, 8);
      n += __shfl_down_sync(255u, n, k, 8);
      vmax = fmaxf(vmax, __shfl_down_sync(255u, vmax, k, 8));
    }
    if (!(t & 255)) {
      atomicAdd(&stats->valid, n);
      atomicAdd(&stats->before, q.x);
      atomicAdd(&stats->after, q.y);
      atomicAdd(&stats->materialBefore, q.z);
      atomicAdd(&stats->materialAfter, q.w);
      atomicMax((unsigned *)&stats->maxSpeed, __float_as_uint(vmax));
    }
  }
}
template <bool HasSolid, bool Checked = false, bool FacesOnly = false>
__global__ void project_cb(Grid g, const Cell * __restrict__ in, const float * __restrict__ s,
                           Cell * __restrict__ out,
                           const float *rhs = nullptr, Quality *stats = nullptr, int cycles = 0) {
  static_assert(!(Checked && HasSolid));
  static_assert(!(FacesOnly && HasSolid));
  int b = blockIdx.x;
  if (b >= g.live())
    return;
  int t = threadIdx.x;
  __shared__ float sp[512];
  __shared__ int s_adj[6];
  if (t < 6)
    s_adj[t] = g.adj[t * g.count + b];
  const int base = b << 9;
  sp[t] = s[base + pressureSlot(t)];
  if constexpr (!Checked)
    sp[t + 256] = s[base + pressureSlot(t) + 256];
  __syncthreads();
  const I bo = g.origins[b] * 8;
#pragma unroll
  for (int k = 0; k < 512; k += (Checked ? 512 : 256)) {
    const int loc = t + k;
    const int i = base + loc;
    if constexpr (HasSolid) {
      if (g.isSolidAt<8>(i)) {
        Cell c{};
        c.v = pack(Q(clean(xyz(unpack(g.solidVel[i]))), 0.f));
        out[i] = c;
        continue;
      }
    }
    const int lx = loc & 7;
    const int ly = (loc >> 3) & 7;
    const int lz = loc >> 6;
    const I p = bo + P(lx, ly, lz);
    const auto *faces_in = reinterpret_cast<const uint2 *>(in);
    Cell a = FacesOnly ? Cell{{}, faces_in[i]} : in[i];
    F v = xyz(unpack(a.v));
    const int ci_loc = checker(loc);
    const int parity = ci_loc >> 8;
    const int ct = ci_loc & 255;
    const int opp_off = (1 - parity) << 8;
    const float *opp = sp + opp_off;
    const float pc = sp[ci_loc];
    const bool cx_lo = (p.x == 0 && g.wallClosed(0));
    const bool cy_lo = ((p.y == g.ground && g.ground > 0) || (p.y == 0 && g.wallClosed(2)));
    const bool cz_lo = (p.z == 0 && g.wallClosed(4));
    if (!cx_lo && (!HasSolid || !g.isSolidAt<8>(g.nextFace<0>(i))))
      v.x += face8_smem<0>(s, opp, s_adj, opp_off, ct, lx, (lx & 1) - 1) - pc;
    if (!cy_lo && (!HasSolid || !g.isSolidAt<8>(g.nextFace<2>(i))))
      v.y += face8_smem<2>(s, opp, s_adj, opp_off, ct, ly, -4) - pc;
    if (!cz_lo && (!HasSolid || !g.isSolidAt<8>(g.nextFace<4>(i))))
      v.z += face8_smem<4>(s, opp, s_adj, opp_off, ct, lz, -32) - pc;
    if (cx_lo)
      v.x = 0.f;
    if (cy_lo)
      v.y = 0.f;
    if (cz_lo)
      v.z = 0.f;
    // One scalar suffices even at corners since all missing high faces
    // use the same zero exterior pressure and predictor velocity.
    const uint2 projected = pack(Q(clean(v), pc));
    // Scalars remain resident across the entire V-cycle (including retries).
    if constexpr (FacesOnly)
      g.faces(out, i) = projected;
    else
      out[i] = Cell{a.s, projected};
    if constexpr (Checked) {
      __shared__ uint2 faces[512];
      faces[t] = projected;
      __syncthreads();
      if (!b && !t)
        stats->cycles = cycles;
      const float4 stored = unpack(projected);
      const F low = xyz(stored);
      // Within a page share the actual rounded face. At page boundaries
      // reconstruct it from immutable input and global pressure; the adjacent
      // block may not have written its output yet.
      auto high = [&](int axis, int coord, int global) {
        if (global == g.n - 1)
          return g.wallClosed(2 * axis + 1) ? 0.f : stored.w;
        const int stride = 1 << (3 * axis);
        if (coord < 7) {
          const float4 face = unpack(faces[t + stride]);
          return (&face.x)[axis];
        }
        const int nb = s_adj[2 * axis + 1];
        if (nb < 0)
          return stored.w;
        const int j = nb * 512 + t - 7 * stride;
        const F u = FacesOnly ? xyz(unpack(faces_in[j])) : velocity(g, in, j);
        const float value = (&u.x)[axis] + (pc - s[pressureSlot(checker(j))]);
        return __half2float(__float2half_rn(safe(value)));
      };
      const float vx = high(0, lx, p.x), vy = high(1, ly, p.y), vz = high(2, lz, p.z);
      const float residual = unpack(a.v).w / g.n + low.x + low.y + low.z - vx - vy - vz;
      const bool valid = p.y >= g.ground && inside(p, g.n);
      bool occupied, bad;
      if constexpr (FacesOnly) {
        const uint2 flags = __ldg(faces_in + g.count * 512 + (i >> 5));
        const unsigned bit = 1u << (i & 31);
        occupied = (flags.x & bit) != 0;
        bad = (flags.y & bit) != 0;
      }
      else {
        const float4 q = unpack(a.s);
        occupied = material(q);
        bad = !isfinite(q.x + q.y + q.z);
      }
      accumulateQuality<2>(stats, occupied, bad, low, valid, residual, rhs[base + ci_loc]);
    }
  }
}
template <int B, bool neumann = true>
D float neighbor(Grid g, const float *s, int i, I p, I d, int stride) {
  I q = p + d;
  int ground = g.ground / (8 / B);
  int nB = (g.n + (8 / B) - 1) / (8 / B);
  if ((q.x < 0 && g.wallClosed(0)) || (q.x >= nB && g.wallClosed(1)) ||
      (q.y < ground && g.ground > 0) || (q.y < 0 && g.wallClosed(2)) ||
      (q.y >= nB && g.wallClosed(3)) || (q.z < 0 && g.wallClosed(4)) ||
      (q.z >= nB && g.wallClosed(5)))
    return neumann ? s[i] : 0.f;
  int nbrIdx;
  if (!(((p.x ^ q.x) | (p.y ^ q.y) | (p.z ^ q.z)) & B)) {
    nbrIdx = i + stride;
  } else {
    constexpr int vsh = (B == 8) ? 9 : (B == 4 ? 6 : 3);
    constexpr int vmask = (1 << vsh) - 1;
    int plane = (d.x != 0 ? 0 : (d.y != 0 ? 2 : 4)) + (stride > 0);
    int j = __ldg(&g.adj[plane * g.count + (i >> vsh)]);
    if (j < 0)
      return 0.f;
    nbrIdx = (j << vsh) + (i & vmask) - stride * (B - 1);
  }
  return s[nbrIdx];
}
template <int B, bool neumann = true> D float sum6(Grid g, const float *s, int i, I p) {
  return neighbor<B, neumann>(g, s, i, p, P(1, 0, 0), 1) +
         neighbor<B, neumann>(g, s, i, p, P(-1, 0, 0), -1) +
         neighbor<B, neumann>(g, s, i, p, P(0, 1, 0), B) +
         neighbor<B, neumann>(g, s, i, p, P(0, -1, 0), -B) +
         neighbor<B, neumann>(g, s, i, p, P(0, 0, 1), B * B) +
         neighbor<B, neumann>(g, s, i, p, P(0, 0, -1), -B * B);
}
// A zero-start red/black sweep has a closed form: red cells are rhs/6,
// black cells depend only on red neighbors. No pressure read or full clear.
template <int B> __global__ void firstSweep(Grid g, float *out, const float *rhs) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= g.live() * B * B * B)
    return;
  I p = g.coord<B>(i);
  int ground = g.ground / (8 / B);
  if (p.y < ground || !inside(p, (g.n + 8 / B - 1) / (8 / B))) {
    out[i] = 0;
    return;
  }
  float val = rhs[i];
  if ((p.x + p.y + p.z) & 1) {
    float sum = sum6<B, false>(g, rhs, i, p);
    val += sum * (1.f / 6.f);
  }
  out[i] = val * (1.f / 6.f);
}
template <int B>
__global__ void relax(Grid g, float *s, const float *rhs, int parity, float omega) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= g.live() * (B * B * B / 2))
    return;
  int i = k * 2;
  I p = g.coord<B>(i);
  int odd = (p.y + p.z + parity) & 1;
  i += odd;
  p.x += odd;
  if (p.y < g.ground / (8 / B) || !inside(p, (g.n + 8 / B - 1) / (8 / B))) {
    s[i] = 0;
    return;
  }
  float jac = (sum6<B>(g, s, i, p) + rhs[i]) * (1.f / 6.f);
  s[i] = mix(s[i], jac, omega);
}
template <int B> __global__ void down(Grid g, const float *s, const float *rhs, float *coarse) {
  __shared__ float r[256];
  int t = threadIdx.x, id = blockIdx.x * 256 + t;
  if (id < g.live() * B * B * B) {
    I p = g.coord<B>(id);
    r[t] = (p.y < g.ground / (8 / B) || !inside(p, (g.n + 8 / B - 1) / (8 / B)))
               ? 0.f
               : rhs[id] + sum6<B>(g, s, id, p) - 6 * s[id];
  }
  __syncthreads();
  if (id >= g.live() * B * B * B || (t & (1 | B | B * B)))
    return;
  float a = r[t] + r[t + 1] + r[t + B] + r[t + B + 1];
  t += B * B;
  a += r[t] + r[t + 1] + r[t + B] + r[t + B + 1];
  constexpr int sh = (B == 8) ? 3 : (B == 4 ? 2 : 1);
  constexpr int vsh = sh * 3;
  constexpr int csh = sh - 1;
  int u = id & ((1 << vsh) - 1);
  int idx = ((id >> vsh) << (csh * 3)) + (((u & (B - 1)) >> 1)) +
            ((((u >> sh) & (B - 1)) >> 1) << csh) + (((u >> (sh * 2)) >> 1) << (csh * 2));
  coarse[idx] = a * .5f;
}
template <int B> __global__ void up(Grid g, float *s, const float *coarse) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= g.live() * B * B * B)
    return;
  constexpr int sh = (B == 8) ? 3 : (B == 4 ? 2 : 1);
  constexpr int vsh = sh * 3;
  constexpr int csh = sh - 1;
  int u = i & ((1 << vsh) - 1);
  int j = ((i >> vsh) << (csh * 3)) + (((u & (B - 1)) >> 1)) +
          ((((u >> sh) & (B - 1)) >> 1) << csh) + (((u >> (sh * 2)) >> 1) << (csh * 2));
  // Cell-centred trilinear prolongation, with zero exterior pressure.
  I p = g.coord<B>(i);
  // Padding is a zero Dirichlet ghost, including between prolongation and red.
  if (!inside(p, (g.n + 8 / B - 1) / (8 / B)) || p.y < g.ground / (8 / B)) {
    s[i] = 0.f;
    return;
  }
  I q = P(p.x >> 1, p.y >> 1, p.z >> 1);
  int dx = (p.x & 1) * 2 - 1, dy = (p.y & 1) * 2 - 1, dz = (p.z & 1) * 2 - 1;
  float v = coarse[j] * .421875f;
#pragma unroll
  for (int k = 1; k < 8; k++) {
    I n = q + P(k & 1 ? dx : 0, k & 2 ? dy : 0, k & 4 ? dz : 0);
    n = mirrorPressure(g,n,16/B);
    int t = g.index<B / 2>(n);
    float w = k == 7 ? .015625f : ((k & (k - 1)) ? .046875f : .140625f);
    if (t >= 0)
      v += __ldg(&coarse[t]) * w;
  }
  s[i] += v;
}
template <int B> void sweep(Grid g, float *s, const float *r, int n, float w) {
  for (int k = 0; k < n; k++)
    for (int parity = 0; parity < 2; parity++)
      relax<B><<<(g.count * (B * B * B / 2) + 255) / 256, 256, 0, rt->stream>>>(g, s, r, parity, w);
}
template<bool FacesOnly = false>
__global__ void checkProjection(Grid g, const Cell *src, const Cell *out, const float *rhs_cb,
                                Quality *stats, int cycles, float *errors = nullptr) {
  if (!blockIdx.x && !threadIdx.x)
    stats->cycles = cycles;
  if (int(blockIdx.x) / 2 >= g.live())
    return;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  I p = g.coord(i);
  bool valid = p.y>=g.ground && inside(p,g.n) && !g.isSolidAt<8>(i);
  const Cell original = FacesOnly ? Cell{g.scalars(out, i), reinterpret_cast<const uint2 *>(src)[i]} :
                                    src[i];
  Fields a = get(original);
  F v = velocity(g, out,i);
  const float pc = unpack(g.faces(out, i)).w;
  int r=g.nextFace<1>(i), u=g.nextFace<3>(i), front=g.nextFace<5>(i);
  const float vx = p.x==g.n-1 && g.wallClosed(1) ? 0 : (r<0 || p.x==g.n-1 ? pc : velocity(g, out,r).x);
  const float vy = p.y==g.n-1 && g.wallClosed(3) ? 0 : (u<0 || p.y==g.n-1 ? pc : velocity(g, out,u).y);
  const float vz = p.z==g.n-1 && g.wallClosed(5) ? 0 : (front<0 || p.z==g.n-1 ? pc : velocity(g, out,front).z);
  float residual = a.v.w/g.n + v.x + v.y + v.z - vx - vy - vz;
  if (errors)
    errors[i] = valid ? residual : 0.f;
  const float rval = rhs_cb[checker(i)];
  accumulateQuality<1>(stats, material(a.s), !isfinite(a.s.x + a.s.y + a.s.z),
                       v, valid, residual, rval);
}
/* The pressure gradient is computed in float but the MAC velocities are
 * stored as half. On almost divergence-free inputs that last rounding can
 * dominate the residual. Minimize it on disjoint interior face pairs.
 * Raising u by delta subtracts delta from the left residual and adds it to
 * the right one. Round the continuous minimizer to the closest half, keeping
 * the old face if that does not strictly decrease the two-cell error. */
template<int Axis>
__global__ void balanceRoundedFaces(Grid g, Cell *out, float *errors, int parity)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i / 512 >= g.live() || ((i >> (3 * Axis)) & 1) != parity)
    return;
  const I p = g.coord(i);
  if (p.y < g.ground + (Axis == 1) || !inside(p, g.n) || g.isSolidAt<8>(i))
    return;
  const int l = g.nextFace<2 * Axis>(i);
  if (l < 0 || g.isSolidAt<8>(l))
    return;
  float4 velocity = unpack(g.faces(out, i));
  const float old = (&velocity.x)[Axis];
  const float diff = errors[l] - errors[i];
  const float best = __half2float(__float2half_rn(old + .5f * diff));
  const float change = best - old;
  if (change * (diff - change) > 0.f) {
    (&velocity.x)[Axis] = best;
    g.faces(out, i) = pack(velocity);
    errors[l] -= change;
    errors[i] += change;
  }
}

// One unknown per supported 8^3 brick. In-place Red-Black SOR on the bipartite
// six-neighbour page graph crushes global coarse dipole modes across 30+ brick plumes.
template <int Parity>
__global__ void bottom_rb(Grid g, float *p3, const float *rhs, float omega) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= g.live())
    return;
  const I p = g.origins[b];
  if (((p.x ^ p.y ^ p.z) & 1) != Parity)
    return;
  if (p.y < g.ground / 8) {
    p3[b] = 0.f;
    return;
  }
  float sum = rhs[b];
  float diag = 6.f;
#pragma unroll
  for (int k = 0; k < 6; k++) {
    int nbr = __ldg(&g.adj[k * g.count + b]);
    const int coord = k < 2 ? p.x : k < 4 ? p.y : p.z;
    const bool wall = g.wallClosed(k) && coord == ((k & 1) ? g.m - 1 : 0);
    if (wall || (k == 2 && g.ground && p.y == g.ground / 8)) {
      diag--;
    } else if (nbr >= 0) {
      sum += p3[nbr];
    } else {
      // Pressure is zero one fine sample outside the last fluid cell.
      // The bottom unknown is at 8*b+3.5, not at the brick's low face.
      const float dist = (k & 1) ? fminf(4.5f, g.n - 8.f * coord - 3.5f) : 4.5f;
      diag += 8.f / fmaxf(.5f, dist) - 1.f;
    }
  }
  p3[b] = (diag > 0) ? mix(p3[b], sum / float(diag), omega) : 0.f;
}
template <bool HasSolid, bool FacesOnly = false>
void pressureImpl(Grid g, const Cell *src, Cell *out, int cycles, Buf<float> &p, Buf<float> &r,
                  Quality *d_qual, bool warm_start) {
  size_t N = g.count;
  const size_t p_need = N * (512 + 64 + 8 + 1);
  const size_t r_need = N * (512 + 64 + 8 + 1);
  bool can_warm = warm_start && (p.bytes >= p_need * sizeof(float));
  if (p.bytes < p_need * sizeof(float))
    p.alloc(p_need);
  if (r.bytes < r_need * sizeof(float))
    r.alloc(r_need);
  auto p0 = p.ptr, p1 = p0 + N * 512, p2 = p1 + N * 64, r0 = r.ptr, r1 = r0 + N * 512,
       r2 = r1 + N * 64;
  if constexpr (!FacesOnly)
    divergence_cb<HasSolid><<<N, 256, 0, rt->stream>>>(g, src, r0);
  const int nCycles = std::max(1, cycles);
  const int limit = d_qual ? nCycles + 48 : nCycles;
  float last_error = -1.f;
  int stationary = 0;
  for (int k = 0; k < limit; k++) {
    CHECK(cudaMemsetAsync(p2 + 8 * N, 0, N * sizeof(float), rt->stream));
    if (k || can_warm) {
      relax8_cb<0, HasSolid><<<N, 256, 0, rt->stream>>>(g, p0, r0, 1.f);
      relax8_cb<1, HasSolid><<<N, 256, 0, rt->stream>>>(g, p0, r0, 1.f);
    } else {
      firstSweep8_cb<HasSolid><<<N, 256, 0, rt->stream>>>(g, p0, r0);
    }
    down8_cb<HasSolid><<<N, 256, 0, rt->stream>>>(g, p0, r0, r1);
    firstSweep<4><<<(N + 3) / 4, 256, 0, rt->stream>>>(g, p1, r1);
    down<4><<<(N + 3) / 4, 256, 0, rt->stream>>>(g, p1, r1, r2);
    firstSweep<2><<<(N + 31) / 32, 256, 0, rt->stream>>>(g, p2, r2);
    down<2><<<(N + 31) / 32, 256, 0, rt->stream>>>(g, p2, r2, r2 + N * 8);
    auto p3 = p2 + N * 8;
    /* Warm starts carry the long wavelength solution. Extra bottom sweeps
     * are useful for the first solve, less so for the correction equation. */
    const int bottom_sweeps = (!can_warm && k == 0) ? 24 : 12;
    for (int l = 0; l < bottom_sweeps; l++) {
      bottom_rb<0><<<(N + 127) / 128, 128, 0, rt->stream>>>(g, p3, r2 + N * 8, 1.58f);
      bottom_rb<1><<<(N + 127) / 128, 128, 0, rt->stream>>>(g, p3, r2 + N * 8, 1.58f);
    }
    up<2><<<(N + 31) / 32, 256, 0, rt->stream>>>(g, p2, p3);
    sweep<2>(g, p2, r2, 2, 1.06f);
    up<4><<<(N + 3) / 4, 256, 0, rt->stream>>>(g, p1, p2);
    sweep<4>(g, p1, r1, 1, 1.f);
    prolongFine_cb<<<N, 256, 0, rt->stream>>>(g, p0, p1);
    for (int pass = 0; pass < 2; pass++) {
      relax8_cb<0, HasSolid><<<N, 256, 0, rt->stream>>>(g, p0, r0, 1.04f);
      relax8_cb<1, HasSolid><<<N, 256, 0, rt->stream>>>(g, p0, r0, 1.04f);
    }
    // Most near-converged open plumes need one correction. Test it
    // before paying for a second full V-cycle. Keep the user minimum,
    // obstacle schedule, convergence threshold and hard limit intact.
    const int extra = k + 1 - nCycles;
    if (extra < 0 || ((HasSolid || extra > 1) && (extra & 1)))
      continue;
    if (!d_qual) {
      project_cb<HasSolid, false, FacesOnly><<<N, 256, 0, rt->stream>>>(g, src, p0, out);
      break;
    }
    CHECK(cudaMemsetAsync(d_qual, 0, sizeof(Quality), rt->stream));
    if constexpr (HasSolid) {
      project_cb<true><<<N, 256, 0, rt->stream>>>(g, src, p0, out);
      checkProjection<FacesOnly><<<N * 2, 256, 0, rt->stream>>>(g, src, out, r0, d_qual, k + 1);
    }
    else {
      project_cb<false, true, FacesOnly><<<N, 512, 0, rt->stream>>>(g, src, p0, out, r0, d_qual, k + 1);
    }
    Quality q{};
    CHECK(cudaMemcpyAsync(&q, d_qual, sizeof(q), cudaMemcpyDeviceToHost, rt->stream));
    CHECK(cudaStreamSynchronize(rt->stream));
    const float target = .0175f * .0175f * fmaxf(q.before, 1.e-20f);
    if (q.bad || q.after <= target)
      break;
    stationary = (last_error >= 0.f && q.after >= .995f * last_error) ? stationary + 1 : 0;
    last_error = q.after;
    if (stationary >= 2 || k + 1 == limit) {
      // No scratch allocation or additional launches on the normal path.
      Buf<float> errors;
      errors.alloc(N * 512);
      CHECK(cudaMemsetAsync(d_qual, 0, sizeof(Quality), rt->stream));
      checkProjection<FacesOnly><<<N * 2, 256, 0, rt->stream>>>(
          g, src, out, r0, d_qual, k + 1, errors.ptr);
      for (int phase = 0; phase < 2; ++phase) {
        balanceRoundedFaces<0><<<N * 2, 256, 0, rt->stream>>>(g, out, errors.ptr, phase);
        balanceRoundedFaces<1><<<N * 2, 256, 0, rt->stream>>>(g, out, errors.ptr, phase);
        balanceRoundedFaces<2><<<N * 2, 256, 0, rt->stream>>>(g, out, errors.ptr, phase);
      }
      CHECK(cudaMemsetAsync(d_qual, 0, sizeof(Quality), rt->stream));
      checkProjection<FacesOnly><<<N * 2, 256, 0, rt->stream>>>(g, src, out, r0, d_qual, k + 1);
      CHECK(cudaMemcpyAsync(&q, d_qual, sizeof(q), cudaMemcpyDeviceToHost, rt->stream));
      CHECK(cudaStreamSynchronize(rt->stream));
      if (q.bad || q.after <= target || k + 1 == limit)
        break;
      stationary = 0;
    }
  }
}
void pressure(Grid g, const Cell *src, Cell *out, int cycles, Buf<float> &p, Buf<float> &r,
              Quality *d_qual = nullptr, bool warm_start = false) {
  if (g.solid != nullptr)
    pressureImpl<true>(g, src, out, cycles, p, r, d_qual, warm_start);
  else
    pressureImpl<false>(g, src, out, cycles, p, r, d_qual, warm_start);
}
D void fillCornerIndices(Grid g, I base, int idx[8]) {
  int lx = base.x & 7, ly = base.y & 7, lz = base.z & 7;
  int bx = base.x >> 3, by = base.y >> 3, bz = base.z >> 3;
  int x0 = lx, x1 = (lx + 1) & 7;
  int y0 = ly << 3, y1 = ((ly + 1) & 7) << 3;
  int z0 = lz << 6, z1 = ((lz + 1) & 7) << 6;
  bool cx = (lx == 7), cy = (ly == 7), cz = (lz == 7);
  int p000 = g.page(P(bx, by, bz));
  if (!(cx || cy || cz)) {
    const int start = (p000 * 512) | z0 | y0 | x0;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      idx[k] = p000 < 0 ? -1 : start + (k & 1) + ((k & 2) << 2) + ((k & 4) << 4);
    return;
  }
  int p100 = cx ? g.page(P(bx + 1, by, bz)) : p000;
  int p010 = cy ? g.page(P(bx, by + 1, bz)) : p000;
  int p110 = (cx && cy) ? g.page(P(bx + 1, by + 1, bz)) : (cx ? p100 : p010);
  int p001, p101, p011, p111;
  if (cz) {
    int bz1 = bz + 1;
    p001 = g.page(P(bx, by, bz1));
    p101 = cx ? g.page(P(bx + 1, by, bz1)) : p001;
    p011 = cy ? g.page(P(bx, by + 1, bz1)) : p001;
    p111 = (cx && cy) ? g.page(P(bx + 1, by + 1, bz1)) : (cx ? p101 : p011);
  } else {
    p001 = p000;
    p101 = p100;
    p011 = p010;
    p111 = p110;
  }
  idx[0] = p000 < 0 ? -1 : (p000 << 9) | z0 | y0 | x0;
  idx[1] = p100 < 0 ? -1 : (p100 << 9) | z0 | y0 | x1;
  idx[2] = p010 < 0 ? -1 : (p010 << 9) | z0 | y1 | x0;
  idx[3] = p110 < 0 ? -1 : (p110 << 9) | z0 | y1 | x1;
  idx[4] = p001 < 0 ? -1 : (p001 << 9) | z1 | y0 | x0;
  idx[5] = p101 < 0 ? -1 : (p101 << 9) | z1 | y0 | x1;
  idx[6] = p011 < 0 ? -1 : (p011 << 9) | z1 | y1 | x0;
  idx[7] = p111 < 0 ? -1 : (p111 << 9) | z1 | y1 | x1;
}
D float4 low4(float4 a, float4 b) {
  return make_float4(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z), fminf(a.w, b.w));
}
D float4 high4(float4 a, float4 b) {
  return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
}
D void donorStencil(Grid g, I b, int idx[8])
{
  // For a fully in-domain stencil use compact page-table offsets.
  // Repeated addresses are coalesced, including partially shared stencils.
  if ((b.x | b.y | b.z) >= 0 && max(max(b.x, b.y), b.z) + 1 < g.n) {
    const int m = g.m;
    const int start = linear(P(b.x >> 3, b.y >> 3, b.z >> 3), m);
    const int dx = (b.x & 7) == 7;
    const int dy = (b.y & 7) == 7 ? m : 0;
    const int dz = (b.z & 7) == 7 ? m * m : 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int x = k & 1, y = (k >> 1) & 1, z = k >> 2;
      const int page = __ldg(g.map + start + x * dx + y * dy + z * dz) - 1;
      idx[k] = page * 512 + ((b.x + x) & 7) + (((b.y + y) & 7) << 3) + (((b.z + z) & 7) << 6);
    }
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k)
      idx[k] = g.index(b + P(k & 1, (k >> 1) & 1, k >> 2));
  }
}
struct Range {
  Fields lo, hi;
};
// Temporary only. A predictor brick has four unchanged scalar halfs
// followed by three consecutive MAC component planes. Pressure is immutable
// in this pass and remains in the projected field until correction finishes.
struct PredBrick {
  uint2 s[512];
  uint16_t v[3][512];
  unsigned vacant[16];
};
static_assert(sizeof(PredBrick) <= 512 * sizeof(Cell));
template<bool Compact>
D uint2 scalarBits(const Cell *src, int i)
{
  if constexpr (Compact)
    return __ldg(&reinterpret_cast<const PredBrick *>(src)[i >> 9].s[i & 511]);
  return __ldg(&src[i].s);
}
template<bool Compact>
D void predictStore(Cell *dst, int i, Cell c)
{
  if constexpr (Compact) {
    auto &brick = reinterpret_cast<PredBrick *>(dst)[i >> 9];
    const int t = i & 511;
    brick.s[t] = c.s;
    brick.v[0][t] = uint16_t(c.v.x);
    brick.v[1][t] = uint16_t(c.v.x >> 16);
    brick.v[2][t] = uint16_t(c.v.y);
  }
  else
    dst[i] = c;
}
template <bool bounds, bool Compact = false, bool Classify = false, bool AvoidSolid = false>
D Fields sampleCells(Grid g, const Cell *src, F x, Range &r, unsigned *occupied = nullptr,
                     float4 fallback_s = {})
{
  I base = floor3(x);
  F t = x - vec(base);
  int idx[8];
  donorStencil(g, base, idx);
  if constexpr (AvoidSolid && !Compact && !Classify) {
    /* Exclude solid voxels from scalar interpolation (Neumann zero-flux wall BC) so
     * hot fire/smoke wraps around solid obstacles without being quenched by solid zeros. */
    if (g.solid != nullptr) {
      const float wx[2] = {1.f - t.x, t.x};
      const float wy[2] = {1.f - t.y, t.y};
      const float wz[2] = {1.f - t.z, t.z};
      float4 s_sum{};
      float w_fluid = 0.f;
      bool has_fluid = false;
      float4 s_lo = make_float4(1.e20f, 1.e20f, 1.e20f, 1.e20f);
      float4 s_hi = make_float4(-1.e20f, -1.e20f, -1.e20f, -1.e20f);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int id = idx[k];
        if (id >= 0 && g.isSolidAt<8>(id)) {
          continue;
        }
        const float w = wx[k & 1] * wy[(k >> 1) & 1] * wz[k >> 2];
        const float4 cs = (id < 0) ? float4{} : unpack(g.scalars(src, id));
        s_sum = make_float4(s_sum.x + cs.x * w, s_sum.y + cs.y * w,
                            s_sum.z + cs.z * w, s_sum.w + cs.w * w);
        w_fluid += w;
        if constexpr (bounds) {
          s_lo = low4(s_lo, cs);
          s_hi = high4(s_hi, cs);
        }
        has_fluid = true;
      }
      Fields out{};
      if (has_fluid && w_fluid > 1.e-5f) {
        const float inv = 1.f / w_fluid;
        out.s = make_float4(s_sum.x * inv, s_sum.y * inv, s_sum.z * inv, s_sum.w * inv);
        if constexpr (bounds) {
          r.lo = {s_lo, {}};
          r.hi = {s_hi, {}};
        }
      } else {
        out.s = fallback_s;
        if constexpr (bounds) {
          r.lo = {fallback_s, {}};
          r.hi = {fallback_s, {}};
        }
      }
      return out;
    }
  }
  Fields ab[4];
#pragma unroll
  for (int pair = 0; pair < 4; pair++) {
    int m = idx[pair * 2], n = idx[pair * 2 + 1];
    // A live brick guarantees a valid address at index zero. Mask both
    // missing donors before computing interpolation bounds or weights.
    Fields a, b;
    if constexpr (Compact) {
      a = {unpack(scalarBits<true>(src, max(m, 0))), {}};
      b = {unpack(scalarBits<true>(src, max(n, 0))), {}};
    }
    else {
      if constexpr (Classify) {
        const uint2 l = m < 0 ? uint2{} : g.scalars(src, m);
        const uint2 h = n < 0 ? uint2{} : g.scalars(src, n);
        *occupied |= l.x | l.y | h.x | h.y;
        a = {unpack(l), {}};
        b = {unpack(h), {}};
      }
      else {
        a = get(g.loadCell(src, max(m, 0)));
        b = get(g.loadCell(src, max(n, 0)));
      }
    }
    if (!Classify && m < 0)
      a = {};
    if (!Classify && n < 0)
      b = {};
    if (bounds) {
      Fields lo = {low4(a.s, b.s), low4(a.v, b.v)}, hi = {high4(a.s, b.s), high4(a.v, b.v)};
      if (pair == 0) {
        r.lo = lo;
        r.hi = hi;
      } else {
        r.lo = {low4(r.lo.s, lo.s), low4(r.lo.v, lo.v)};
        r.hi = {high4(r.hi.s, hi.s), high4(r.hi.v, hi.v)};
      }
    }
    ab[pair] = mix(a, b, t.x);
  }
  return mix(mix(ab[0], ab[1], t.y), mix(ab[2], ab[3], t.y), t.z);
}
D F clampTrace(Grid g,F x,F offset)
{
  if (g.wallClosed(0)) x.x=fmaxf(-offset.x,x.x);
  if (g.wallClosed(1)) x.x=fminf(g.n-1.f-offset.x,x.x);
  if (g.ground || g.wallClosed(2)) x.y=fmaxf(g.ground-offset.y,x.y);
  if (g.wallClosed(3)) x.y=fminf(g.n-1.f-offset.y,x.y);
  if (g.wallClosed(4)) x.z=fmaxf(-offset.z,x.z);
  if (g.wallClosed(5)) x.z=fminf(g.n-1.f-offset.z,x.z);
  return x;
}
template <bool HasPc = true, bool Compact = false>
D float faceStencil(Grid g, const Cell *src, I b, F t, int axis, float &lo, float &hi,
                    const Cell *projected = nullptr)
{
  int idx[8];
  donorStencil(g, b, idx);
  // Issue the eight independent reads together. Missing pages are filled
  // from the adjacent projected face below, never from the placeholder.
  float v[8];
  int mask = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    mask |= idx[k];
    if constexpr (Compact) {
      const int j = max(idx[k], 0);
      const auto &brick = reinterpret_cast<const PredBrick *>(src)[j >> 9];
      v[k] = __half2float(__ushort_as_half(__ldg(&brick.v[axis][j & 511])));
    }
    else {
      const uint2 q = __ldg(&g.faces(src, max(idx[k], 0)));
      v[k] = __half2float(__ushort_as_half(uint16_t(axis == 2 ? q.y : (q.x >> (16 * axis)))));
    }
  }
  if (mask < 0) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (idx[k] < 0) {
        const I p = b + P(k & 1, (k >> 1) & 1, k >> 2);
        const int l = g.index(p - ::axis(axis));
        const int coord = axis == 0 ? p.x : axis == 1 ? p.y : p.z;
        v[k] = 0.f;
        if (l >= 0 && !(coord == g.n && g.wallClosed(2 * axis + 1))) {
          if constexpr (Compact) {
            const I cell = p - ::axis(axis);
            if (cell.y >= g.ground && inside(cell, g.n))
              v[k] = unpack(g.faces(projected, l)).w;
          }
          else {
            const float4 lv = unpack(g.faces(src, l));
            v[k] = HasPc ? lv.w : (&lv.x)[axis];
          }
        }
      }
    }
  }
  lo = 1.e20f;
  hi = -lo;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float z = v[k];
    lo = fminf(lo, z);
    hi = fmaxf(hi, z);
  }
  return mix(mix(mix(v[0],v[1],t.x),mix(v[2],v[3],t.x),t.y),
             mix(mix(v[4],v[5],t.x),mix(v[6],v[7],t.x),t.y),t.z);
}
template <bool HasPc = true, bool Compact = false>
D float faceSample(Grid g, const Cell *src, F x, int axis, float &lo, float &hi,
                   const Cell *projected = nullptr)
{
  const I b = floor3(x);
  return faceStencil<HasPc, Compact>(g, src, b, x - vec(b), axis, lo, hi, projected);
}
template <bool HasPc = true>
D F macAt(Grid g, const Cell *src, F x)
{
  // Each midpoint shares the same two coordinates tangential to its
  // staggered face. Compute both 1-D lattices once, retaining the exact
  // clamp-before-shift order at walls and the original FP32 weights.
  const F half = V(.5f, .5f, .5f);
  const F c = clampTrace(g, x, F{});
  const F n = clampTrace(g, x, half) + half;
  const I a = floor3(c), b = floor3(n);
  const F u = c - vec(a), v = n - vec(b);
  float lo, hi;
  const float vx = faceStencil<HasPc>(g, src, P(b.x, a.y, a.z), V(v.x, u.y, u.z), 0, lo, hi);
  const float vy = faceStencil<HasPc>(g, src, P(a.x, b.y, a.z), V(u.x, v.y, u.z), 1, lo, hi);
  const float vz = faceStencil<HasPc>(g, src, P(a.x, a.y, b.z), V(u.x, u.y, v.z), 2, lo, hi);
  return V(vx, vy, vz);
}
// Both the cached map and the explicit RK2 path use the same collision
// interval, sliding tangentially along solid surfaces and disabling MacCormack
// error correction after a hit in either direction.
D F clipSolidPath(Grid g, F x, F foot, bool &hit)
{
  if (g.solid) {
    const F delta = foot - x;
    const float dist = len(delta);
    const int count = min(64, max(1, int(ceilf(dist * 2.f))));
    const F step = delta * (1.f / float(count));
    F cur = x;
    auto solidAt = [&](F q) -> bool {
      return g.isSolidAt<8>(g.index(floor3(q + V(.5f, .5f, .5f))));
    };
    for (int j = 0; j < count; j++) {
      F next = cur + step;
      if (!solidAt(next)) {
        cur = next;
        continue;
      }
      hit = true;
      F slid = cur;
      if (step.x != 0.f && !solidAt(slid + V(step.x, 0.f, 0.f)))
        slid.x += step.x;
      if (step.y != 0.f && !solidAt(slid + V(0.f, step.y, 0.f)))
        slid.y += step.y;
      if (step.z != 0.f && !solidAt(slid + V(0.f, 0.f, step.z)))
        slid.z += step.z;
      cur = slid;
    }
    foot = cur;
  }
  return foot;
}
template <bool HasPc = true>
D F trace(Grid g,const Cell *src,F x,F v,float step,F offset,bool &hit)
{
  const F mid=clampTrace(g,x-v*(step*.5f),offset);
  F foot=clampTrace(g,x-macAt<HasPc>(g,src,mid)*step,offset);
  return clipSolidPath(g, x, foot, hit);
}
D float limited(float pred, float src, float reverse, float lo, float hi)
{
  return fminf(hi, fmaxf(lo, pred + .5f * (src - reverse)));
}
template<bool Compact = false>
D float surfaceExposure(Grid g, const Cell *src, int i, float d, float flame) {
  auto denAt = [&](int idx) -> float {
    return idx < 0 ? 0.f : __half2float(__ushort_as_half(uint16_t(scalarBits<Compact>(src, idx).x & 0xFFFFu)));
  };
  int xm1 = g.nextFace<0>(i), xp1 = g.nextFace<1>(i);
  int ym1 = g.nextFace<2>(i), yp1 = g.nextFace<3>(i);
  int zm1 = g.nextFace<4>(i), zp1 = g.nextFace<5>(i);
  float d2_avg = (denAt(xm1 < 0 ? -1 : g.nextFace<0>(xm1)) +
                  denAt(xp1 < 0 ? -1 : g.nextFace<1>(xp1)) +
                  denAt(ym1 < 0 ? -1 : g.nextFace<2>(ym1)) +
                  denAt(yp1 < 0 ? -1 : g.nextFace<3>(yp1)) +
                  denAt(zm1 < 0 ? -1 : g.nextFace<4>(zm1)) +
                  denAt(zp1 < 0 ? -1 : g.nextFace<5>(zp1))) * (1.f / 6.f);
  float shield = sat(d2_avg * .65f) * sat((d2_avg - .12f) / fmaxf(.25f, d * .90f));
  float flame_guard = sat(flame);
  return (1.f - shield) * (1.f - .30f * flame_guard);
}
D bool storeCell(Grid g, Cell *dst, int i, I p, Fields a, Step st, float exposure, float drag_dt,
                 float out_vw = 0.f, bool planar_output = false, Cell *stored = nullptr) {
  float dt = st.dt;
  float d = fmaxf(0.f, safe(a.s.x)) * expf(-st.fade * dt);
  float heat = fmaxf(0.f, safe(a.s.y));
  if (heat > 0.f) {
    /* Split linear loss and exposed T^4 loss. Temperatures are in solver
     * units. At T=1, both terms have the same rate at full exposure. */
    heat *= expf(-st.cool * dt);
    const float rad = st.cool * exposure * exposure * dt;
    heat *= rcbrtf(1.f + 3.f * rad * heat * heat * heat);
  }
  a.s = make_float4(d, heat, fmaxf(0.f, safe(a.s.z)), fmaxf(0.f, safe(a.s.w)));
  F v = clean(xyz(a.v)) * expf(-drag_dt * st.drag);
  if (p.x == 0 && g.wallClosed(0))
    v.x = 0.f;
  if ((g.ground && p.y == g.ground) || (p.y == 0 && g.wallClosed(2)))
    v.y = 0.f;
  if (p.z == 0 && g.wallClosed(4))
    v.z = 0.f;
  a.v = Q(v, out_vw);
  Cell packed = put(a);
  if (stored)
    *stored = packed;
  if (planar_output)
    g.writeCell(dst, i, packed);
  else
    dst[i] = packed;
  return material(unpack(packed.s));
}
/* Advection-Reflection velocity reflection kernel (Zehnder et al., SIGGRAPH 2018):
 * v_ref = v_mid + gamma * (v_mid - v_pre), preserving mid-projection boundary flux pc_mid. */
__global__ void reflectVelocity(Grid g, const Cell *pre, const Cell *mid, Cell *out) {
  if (int(blockIdx.x) / 2 >= g.live())
    return;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  I p = g.coord(i);
  if (p.y < g.ground || !inside(p, g.n)) {
    out[i] = {};
    return;
  }
  if (g.isSolidAt<8>(i)) {
    out[i] = mid[i];
    return;
  }
  Fields m = get(mid[i]);
  F v_pre = xyz(unpack(pre[i].v));
  F v_mid = xyz(m.v);
  F v_ref = v_mid + (v_mid - v_pre) * 0.85f;
  float vLen = len(v_ref);
  if (vLen > 24.f) {
    v_ref = v_ref * (24.f / vLen);
  }
  m.v = Q(clean(v_ref), m.v.w);
  out[i] = put(m);
}
template <int mode>
__global__ void advectVelHalf(Grid g, const Cell *src, Cell *dst, Step st, const Cell *predictor) {
  if (int(blockIdx.x) / 2 >= g.live())
    return;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  I p = g.coord(i);
  if (p.y < g.ground || !inside(p, g.n)) {
    dst[i] = {};
    return;
  }
  if (g.isSolidAt<8>(i)) {
    Cell c{};
    c.v = pack(Q(clean(xyz(unpack(g.solidVel[i]))), 0.f));
    dst[i] = c;
    return;
  }
  Fields a = get(src[i]);
  const float div_burn = a.v.w;
  const F x = vec(p);
  const float half_dt = .5f * st.dt;
  const float step = half_dt * float(g.n);
  const F face = xyz(a.v);
  if (st.advect && step > 0.f) {
    for (int j = 0; j < 3; j++) {
      F off = vec(axis(j)) * .5f;
      F start = x - off, speed = macAt<false>(g, src, start);
      bool hit = false;
      F dep = trace<false>(g, src, start, speed, step, off, hit) + off;
      float lo, hi;
      float u = faceSample<false>(g, src, dep, j, lo, hi);
      if (mode == 2 && !hit && len(speed) * step < 12.f) {
        F back = trace<false>(g, src, start, speed, -step, off, hit) + off;
        float l, h;
        float reverse = faceSample<false>(g, predictor, back, j, l, h);
        if (!hit)
          u = limited(u, (&face.x)[j], reverse, lo, hi);
      }
      (&a.v.x)[j] = u;
    }
  }
  if (mode == 1) {
    dst[i] = put(a);
  } else {
    F v = clean(xyz(a.v)) * expf(-half_dt * st.drag);
    if (p.x == 0 && g.wallClosed(0))
      v.x = 0.f;
    if ((g.ground && p.y == g.ground) || (p.y == 0 && g.wallClosed(2)))
      v.y = 0.f;
    if (p.z == 0 && g.wallClosed(4))
      v.z = 0.f;
    a.v = Q(v, div_burn);
    dst[i] = put(a);
  }
}
template <int mode>
__global__ void advectFullAR(Grid g, const Cell *adv_vel, const Cell *vel_src, Cell *dst, Step st,
                             unsigned *occ, const Cell *predictor) {
  if (int(blockIdx.x) / 2 >= g.live())
    return;
  __shared__ unsigned s_occ[4];
  if (occ && threadIdx.x < 4)
    s_occ[threadIdx.x] = 0u;
  if (occ)
    __syncthreads();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  I p = g.coord(i);
  bool supported = false;
  if (p.y < g.ground || !inside(p, g.n)) {
    dst[i] = {};
  } else if (g.isSolidAt<8>(i)) {
    Cell c{};
    c.v = pack(Q(clean(xyz(unpack(g.solidVel[i]))), 0.f));
    dst[i] = c;
  } else {
    const float saved_div = (mode == 1) ? 0.f : unpack(dst[i].v).w;
    Fields a = get(adv_vel[i]);
    const float pc_mid = a.v.w;
    const F face = xyz(unpack(vel_src[i].v));
    a.v = Q(face, pc_mid);
    const F x = vec(p);
    const F v = cellVelocity(g, adv_vel, i);
    const float step_s = st.dt * float(g.n);
    const float step_v = .5f * step_s;
    if (st.advect && step_s > 0.f &&
        (material(a.s) || (dp(v, v) + dp(face, face)) * step_s * step_s > 1.e-5f)) {
      bool hit = false;
      Range r;
      F donor = trace(g, adv_vel, x, v, step_s, F{}, hit);
      Fields pred = sampleCells<mode == 2, false, false, true>(g, adv_vel, donor, r, nullptr, a.s);
      if (mode == 2 && !hit && len(v) * step_s < 12.f) {
        F back = trace(g, adv_vel, x, v, -step_s, F{}, hit);

        Range unused;
        float4 reverse = sampleCells<false, false, false, true>(g, predictor, back, unused, nullptr, a.s).s;
        if (!hit) {
#pragma unroll
          for (int j = 0; j < 4; j++)
            (&pred.s.x)[j] = limited((&pred.s.x)[j], (&a.s.x)[j], (&reverse.x)[j],
                                     (&r.lo.s.x)[j], (&r.hi.s.x)[j]);
        }
      }
      a.s = pred.s;
      for (int j = 0; j < 3; j++) {
        F off = vec(axis(j)) * .5f;
        F start = x - off, speed = macAt(g, adv_vel, start);
        hit = false;
        F dep = trace(g, adv_vel, start, speed, step_v, off, hit) + off;
        float lo, hi;
        float u = faceSample(g, vel_src, dep, j, lo, hi);
        if (mode == 2 && !hit && len(speed) * step_v < 12.f) {
          F back = trace(g, adv_vel, start, speed, -step_v, off, hit) + off;

          float l, h;
          float reverse = faceSample(g, predictor, back, j, l, h);
          if (!hit)
            u = limited(u, (&face.x)[j], reverse, lo, hi);
        }
        (&a.v.x)[j] = u;
      }
    }
    if (mode == 1) {
      a.v.w = pc_mid;
      dst[i] = put(a);
    } else {
      const float exposure =
          (a.s.y > .25f) ? surfaceExposure(g, mode == 2 ? predictor : adv_vel, i, a.s.x, a.s.z) : 0.f;
      supported = storeCell(g, dst, i, p, a, st, exposure, .5f * st.dt, saved_div);
    }
  }
  if (occ) {
    if (supported) {
      int sub_bit = ((i & 4) >> 2) + ((i & 32) >> 4);
      atomicOr(&s_occ[sub_bit], 1u);
    }
    __syncthreads();
    if (threadIdx.x < 4 && s_occ[threadIdx.x]) {
      occ[((blockIdx.x >> 1) << 3) + ((blockIdx.x & 1) << 2) + threadIdx.x] = 1u;
    }
  }
}
/* Store midpoint displacements rather than positions, retaining fractional
 * voxel precision at the far edge of the domain. One forward / reverse pair
 * serves both MacCormack passes. Clip each cell/face path against the solid mask. */
D unsigned packOffset(float a)
{
  return unsigned(__float2int_rn(fminf(1.f, fmaxf(-1.f, a)) * 127.f)) & 255u;
}
D F mixOffset(Cell c)
{
  const unsigned xy = c.s.y >> 16, z = c.v.y >> 16;
  return V(float(int(xy << 24) >> 24), float(int(xy << 16) >> 24), float(int(z << 24) >> 24)) *
         (1.f / 127.f);
}
D F sheetCurl(Grid g, const uint2 *sheet, int i, F ext)
{
  auto spin = [&](int k) { return k < 0 ? F{} : xyz(unpack(sheet[k])); };
  const float ds = fminf(ext.x, fminf(ext.y, ext.z));
  const F dx = (spin(g.nextFace<1>(i)) - spin(g.nextFace<0>(i))) * (ds / ext.x);
  const F dy = (spin(g.nextFace<3>(i)) - spin(g.nextFace<2>(i))) * (ds / ext.y);
  const F dz = (spin(g.nextFace<5>(i)) - spin(g.nextFace<4>(i))) * (ds / ext.z);
  return V(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
}

template<bool Mixed>
__global__ void __launch_bounds__(256, 3) buildFlow(Grid g, const Cell *src, Cell *flow, float step,
                          Config cfg, const uint2 *sheet)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i / 512 >= g.live())
    return;
  const F x = vec(g.coord(i));
  const F v = cellVelocity(g, src, i);
  const F half = v * (.5f * step);
  F fwd = v, rev = v;
  /* For motion below 1/16 voxel the midpoint correction is subpixel. */
  if (dp(half, half) > 1.f / 1024.f) {
    fwd = macAt(g, src, clampTrace(g, x - half, F{}));
    rev = macAt(g, src, clampTrace(g, x + half, F{}));
  }
  // Sheet vorticity is a local vector potential for a secondary
  // circulation. Differentiate after applying the strain and turnover
  // masks. No net translation for a constant-strength planar sheet.
  F fold{};
  if (cfg.shearTransport) {
    const F ext = vec(cfg.st.extent);
    const F turn = sheetCurl(g, sheet, i, ext);
    const F rot = mul(turn, V(step / ext.x, step / ext.y, step / ext.z)) * .5f;
    // Advective flow supplies the streamwise component. Preserve
    // transverse sheet folding as a symmetric trajectory correction.
    const F transverse = rot - half * (dp(rot, half) / (1.f + dp(half, half)));
    fold = transverse * rsqrtf(1.f + 4.f * dp(transverse, transverse));
  }
  // Predict and reverse all scalar and staggered velocity trajectories
  // with the same bounded, opposite displacement.
  Cell map = {pack(Q(fwd * (-step) - fold, 0.f)), pack(Q(rev * step + fold, 0.f))};
  if constexpr (Mixed) {
    // Stir the incoming plume at the leading edge as well as the wake.
    const int at = g.index(floor3(clampTrace(g, x - fwd * step, F{}) + V(.5f, .5f, .5f)));
    const float4 s = unpack(g.scalars(src, i));
    const float4 t = at < 0 ? float4{} : unpack(g.scalars(src, at));
    const float activity = .5f * (s.x + t.x + .25f * (s.y + t.y) + .5f * (s.z + t.z));
    const float excess = fmaxf(0.f, activity - cfg.dist[7]);
    const float gate = excess / fmaxf(activity, 1.e-6f);
    if (gate > 0.f) {
      const F ext = vec(cfg.st.extent);
      const float width = fmaxf(ext.x, fmaxf(ext.y, ext.z));
      const float h = width / float(g.n);
      const float freq = fmaxf(.5f, cfg.dist[1]) / width;
      const F pos = mul(x + V(.5f, .5f, .5f), ext) * (1.f / float(g.n));
      // Reuse both midpoint samples as a symmetric low pass on the
      // carrier velocity. A single noisy MAC cell must not twist the atlas.
      const F adv = mul((fwd + rev + v * 2.f) * .25f, ext);

      // Frozen turbulence over a local turnover. Two overlapping windows
      // follow the resolved flow, avoiding a world-locked corrugation. Their
      // weight and first derivative vanish at reseeding; no extra field.
      // Adjacent epochs are half a turnover apart.
      const float period = .5f * rsqrtf(9.81f * freq);
      const float time = cfg.st.time / period;
      const float epoch = floorf(time);
      const float u = time - epoch;
      const float w1 = u * u * (3.f - 2.f * u);
      const float w0 = 1.f - w1;
      const F shift = V(11.f, 17.f, 7.f);
      F du{};
      const int n = min(5, int(cfg.dist[6]));
      float amp = 1.f, f = freq * 1.41421356f;
      float norm = 0.f;
      for (int j = 1; j < n && f * h < .25f; ++j) {
        const float w = amp * (1.f - sm(.18f, .25f, f * h));
        const F q = pos * f + shift * epoch + V(4.5f, 9.7f, 16.3f) * float(j);
        const F q0 = q - adv * (f * period * u);
        const F q1 = q + adv * (f * period * (1.f - u)) + shift;
        du = du + (fineCurl(cfg.noiseTex, q0) * w0 + fineCurl(cfg.noiseTex, q1) * w1) * w;
        norm += w * w * (w0 * w0 + w1 * w1);
        f *= 1.41421356f;
        amp *= .89089872f; // Kolmogorov velocity scaling over half an octave.
      }
      const float scale = cfg.st.dt * sqrtf(9.81f / freq) / h;
      // High-CFL parcels already travel several cells along the flow.
      // Prefer transverse folding and limit the subgrid shift to one cell.
      du = du - half * (dp(du, half) / (1.f + dp(half, half)));
      const float gain = scale * gate * cfg.dist[0] * cfg.dist[10];
      du = du * (gain * rsqrtf(norm + (1.f + gain * gain) * dp(du, du) + 1.e-8f));
      // When detail transport is enabled it already carries the
      // small-scale displacement. Keep its norm and turn it in the
      // resolved layer instead of displacing the material twice.
      // The local rotation axis is the tangential vorticity itself.
      // A material line turns at omega/2. Cayley uses tan(angle/2),
      // approximated by omega*dt/4 here and bounded for fast spin.
      const float ds = fminf(ext.x, fminf(ext.y, ext.z));
      // Average the angular velocity over the actual incoming path.
      // Opposed sheets cancel, and a parcel entering an empty cell
      // still carries its donor's half of the turn.
      const F upstream = at < 0 ? F{} : xyz(unpack(sheet[at]));
      const F rot = (xyz(unpack(sheet[i])) + upstream) * (.125f * step / ds);
      fold = rot * rsqrtf(1.f + 4.f * dp(rot, rot));
      // Rotate the existing disturbance along the resolved sheet. The
      // Cayley transform preserves displacement length before quantization.
      const F w = cross3(fold, du);
      du = du + (w + cross3(fold, w)) * (2.f / (1.f + dp(fold, fold)));
      map.s.y |= (packOffset(du.x) | (packOffset(du.y) << 8)) << 16;
      map.v.y |= packOffset(du.z) << 16;
    }
  }
  // Store trace eligibility in the last unused byte. Reconstructing
  // the same centered MAC velocity again in each pass costs six extra
  // sparse face reads. The remaining three bytes hold the detail offset.
  const F face = velocity(g, src, i);
  const bool moving = (dp(v, v) + dp(face, face)) * step * step > 1.f / 256.f;
  map.v.y |= unsigned(moving) << 24;
  map.v.y |= unsigned(len(v) * step < 12.f) << 25;
  flow[i] = map;
}

template <int mode, bool Cached = false, bool Colliders = true, bool Planar = false>
__global__ void __launch_bounds__(256, 3) transport(Grid g, const Cell *__restrict__ src, Cell *__restrict__ dst,
                          Step st, unsigned *occ, const Cell *__restrict__ predictor,
                          const Cell *__restrict__ flow = nullptr,
                          TransportBudget *budget = nullptr) {
  if constexpr (Planar)
    g.lane_stride = 1;
  // Reverse the predictor between two ascending passes, starting at
  // the recently produced end of each intermediate field.
  const int block = Cached && mode == 1 ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
  if (block / 2 >= g.live())
    return;
  int i = block * blockDim.x + threadIdx.x;
  I p = g.coord(i);
  constexpr bool Compact = Cached && !Colliders;
  unsigned occupied = 0;
  Cell corrected{};
  // All MAC face trajectories use the same packed center displacements.
  // Keep the 8 x 8 x 4 slab resident through the three axis gathers.
  // Exactly four warps stage the three negative face halos. In a
  // missing brick use the owner's displacement, including detail bits.
  __shared__ Cell localPaths[Compact ? 384 : 1];
  if constexpr (Compact) {
    const int t = threadIdx.x;
    localPaths[t] = flow[i];
    if (t < 128) {
      const int k = i - t + (t < 32 ? t * 8 :
                            t < 64 ? (t & 7) + ((t - 32) >> 3) * 64 : t - 64);
      const int n = t < 32 ? g.nextFace<0>(k) :
                    t < 64 ? g.nextFace<2>(k) : g.nextFace<4>(k);
      localPaths[256 + t] = flow[n < 0 ? k : n];
    }
    __syncthreads();
  }
  bool supported = false;
  if (p.y < g.ground || !inside(p, g.n)) {
    if (Compact && mode == 2 && !occ)
      g.writeCell(dst, i, {});
    else
      predictStore<Compact && mode == 1>(dst, i, {});
  } else if (Colliders && g.isSolidAt<8>(i)) {
    Cell c{};
    c.v = pack(Q(clean(xyz(unpack(g.solidVel[i]))), 0.f));
    dst[i] = c;
  } else {
    Fields a = get(g.loadCell(src, i));
    const float saved_pc = a.v.w;
    const F x = vec(p);
    const F v = Cached ? F{} : cellVelocity(g, src, i);
    const float step = st.dt * g.n;
    F face = xyz(a.v);
    // In the empty padding retain sub-1/16-cell drift as a face velocity,
    // matching the midpoint map tolerance. Never substitute the center.
    // The eligibility bits, both trajectories and the detail offset
    // belong to the same aligned displacement record.
    const Cell path = Compact ? localPaths[threadIdx.x] : (Cached ? flow[i] : Cell{});
    const unsigned flags = path.v.y >> 24;
    const bool moving = Cached ? (flags & 1u) != 0 :
                                 (dp(v, v) + dp(face, face)) * step * step > 1.e-5f;
    if (st.advect && step > 0 && (material(a.s) || moving)) {
      bool hit = false;
      Range r;
      const Fields paths = Cached ? get(path) : Fields{};
      // A bitwise-zero forward donor box guarantees an exact zero
      // correction. Sparse air with nonzero velocity still advects all faces.
      const bool empty = Compact && mode == 2 &&
          (reinterpret_cast<const PredBrick *>(predictor)[i >> 9].vacant[(i >> 5) & 15] &
           (1u << (i & 31)));
      if (empty)
        a.s = {};
      else {
        const F drift = Cached ? mixOffset(path) : F{};
        F donor = Cached ? clampTrace(g, x + xyz(paths.s) - drift, F{})
                         : trace(g, src, x, v, step, F{}, hit);
        if constexpr (Cached && Colliders)
          donor = clipSolidPath(g, x, donor, hit);
        Fields pred = sampleCells<mode == 2, false, Compact && mode == 1, Colliders>(
            g, src, donor, r, &occupied, a.s);
        if (mode == 2 && !hit && (Cached ? (flags & 2u) != 0 : len(v) * step < 12.f)) {
          F back = Cached ? clampTrace(g, x + xyz(paths.v) + drift, F{})
                          : trace(g, src, x, v, -step, F{}, hit);
          if constexpr (Cached && Colliders)
            back = clipSolidPath(g, x, back, hit);
          Range unused;
          float4 reverse = sampleCells<false, Compact, false, Colliders>(
              g, predictor, back, unused, nullptr, a.s).s;
          if (!hit) {
#pragma unroll
            for (int j = 0; j < 4; j++)
              (&pred.s.x)[j] = limited((&pred.s.x)[j], (&a.s.x)[j], (&reverse.x)[j],
                                       (&r.lo.s.x)[j], (&r.hi.s.x)[j]);
          }
        }
        a.s = pred.s;
      }
      // Specialize all three MAC axes for the obstacle-free cached path.
      // Keep collider traversal in the loop to limit register pressure.
#pragma unroll (Cached && (mode == 1 || !Colliders) ? 3 : 1)
      for (int j = 0; j < 3; j++) {
        F off = vec(axis(j)) * .5f;
        const F start = x - off;
        F dep, reverse_pos{}, speed;
        hit = false;
        if constexpr (Cached) {
          /* Interpolate the displacement map onto the low MAC face. Its
           * departure in the component array is (x - off) + delta + off.
           * Restore the normal velocity lost to center reconstruction. */
          Fields adj;
          if constexpr (Compact) {
            const int stride = 1 << (3 * j);
            const int local = threadIdx.x;
            const bool interior = j == 0 ? (local & 7) != 0 :
                                  j == 1 ? (local & 56) != 0 : local >= 64;
            const int halo = j == 0 ? local >> 3 :
                             j == 1 ? 32 + (local & 7) + (local >> 6) * 8 : 64 + local;
            adj = get(localPaths[interior ? local - stride : 256 + halo]);
          }
          else {
            const int l = j == 0 ? g.nextFace<0>(i) :
                          j == 1 ? g.nextFace<2>(i) : g.nextFace<4>(i);
            adj = l >= 0 ? get(flow[l]) : paths;
          }
          F d = (xyz(paths.s) + xyz(adj.s)) * .5f;
          F r = (xyz(paths.v) + xyz(adj.v)) * .5f;
          const float delta = .5f * ((&r.x)[j] - (&d.x)[j]);
          const float blend = 1.f / (1.f + dp(d, d));
          if constexpr (mode == 2 && !Colliders) {
            // Keep the three independent contractions of the looped kernel.
            // Factoring out a rounded product changes half-valued donors.
            const float adjustment = __fmaf_rn((&face.x)[j], step, -delta);
            (&d.x)[j] = __fmaf_rn(-adjustment, blend, (&d.x)[j]);
            (&r.x)[j] = __fmaf_rn(adjustment, blend, (&r.x)[j]);
          }
          else {
            const float adjustment = (&face.x)[j] * step - delta;
            (&d.x)[j] -= adjustment * blend;
            (&r.x)[j] += adjustment * blend;
          }
          dep = clampTrace(g, start + d, off);
          if constexpr (Colliders)
            dep = clipSolidPath(g, start, dep, hit);
          dep = dep + off;
          reverse_pos = clampTrace(g, start + r, off) + off;
          speed = v;
        }
        else {
          speed = macAt(g, src, start);
          dep = trace(g, src, start, speed, step, off, hit) + off;
        }
        float lo, hi;
        float u = faceSample(g, src, dep, j, lo, hi);
        if (mode == 2 && !hit && (Cached ? (flags & 2u) != 0 : len(speed) * step < 12.f)) {
          F back = Cached ? reverse_pos : trace(g, src, start, speed, -step, off, hit) + off;
          if constexpr (Cached && Colliders)
            back = clipSolidPath(g, start, back - off, hit) + off;
          float l, h;
          float reverse = faceSample<true, Compact>(g, predictor, back, j, l, h, src);
          if (!hit)
            u = limited(u, (&face.x)[j], reverse, lo, hi);
        }
        (&a.v.x)[j] = u;
      }
    }
    if (mode == 1) {
      a.v.w = saved_pc;
      predictStore<Compact>(dst, i, put(a));
    } else {
      // The source neighborhood trails a fast front by up to one CFL step.
      // Predictor density lives at the same time and location as the corrected parcel.
      const Cell *shell = mode == 2 ? predictor : src;
      const float exposure =
          (st.cool > 0.f && a.s.y > .25f) ? surfaceExposure<Compact && mode == 2>(g, shell, i, a.s.x, a.s.z) : 0.f;
      supported = storeCell(g, dst, i, p, a, st, exposure, st.dt, Cached ? saved_pc : 0.f, Compact && !occ,
                            Cached && mode == 2 ? &corrected : nullptr);
    }
  }
  if constexpr (Compact && mode == 1) {
    const unsigned mask = __ballot_sync(~0u, !occupied);
    if (!(i & 31))
      reinterpret_cast<PredBrick *>(dst)[i >> 9].vacant[(i >> 5) & 15] = mask;
  }
  // Solid destinations already have zero scalars. Subsequent wall constraints
  // only replace velocity, so this reduction covers both cached correctors.
  if constexpr (mode == 2 && Cached) {
    if (budget)
      accumulateTransport<false>(corrected, st.dt, budget);
  }
  if (occ) {
    // One warp spans four y rows. Combine four z layers for each 4^3 octant.
    __shared__ unsigned rows[8];
    const int t = threadIdx.x;
    const unsigned mask = __ballot_sync(~0u, supported);
    if ((t & 31) == 0)
      rows[t >> 5] = mask;
    __syncthreads();
    if (t < 4) {
      const int y = t >> 1;
      const unsigned bits = rows[y] | rows[y + 2] | rows[y + 4] | rows[y + 6];
      if (bits & ((t & 1) ? 0xf0f0f0f0u : 0x0f0f0f0fu))
        occ[blockIdx.x * 4 + t] = 1u;
    }
  }
}

bool logging() {
  static bool enabled = getenv("GTE_POOL_LOG") != nullptr;
  return enabled;
}
using Clock = std::chrono::steady_clock;
double took(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
__global__ void selectAdvected(Grid g, Cell *out, const Cell *input, int which) {
  if (int(blockIdx.x) / 2 >= g.live())
    return;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  Fields a = get(input[i]), b = get(out[i]);
  if (which == 0) {
    b.v.w = a.v.w;
    out[i] = put(b);
    return;
  }
  if (which == 1)
    a.v = Q(xyz(b.v), a.v.w);
  if (which == 2)
    a.s.x = b.s.x;
  if (which == 3)
    a.s.y = b.s.y;
  if (which == 5)
    a.s.z = b.s.z;
  out[i] = put(a);
}
// Only a conservative dispatch window. Per-center timing, positions, velocities,
// attributes, overlaps, bin counts, page numbers and rasterization live on CUDA.
static bool activeSource(const float *a) {
  int d = std::clamp(int(a[4]), 1, 120);
  if (int(a[6]) == 4) return a[3] >= 0 && a[3] < d;
  int tail = std::max({d, int(a[20]), int(ceilf(d * 2.2f * a[15]))});
  return a[3] >= 0 &&
         a[3] < tail + std::clamp(int(a[17]), 0, 24) * (std::clamp(int(a[16]), 1, 12) - 1);
}
__global__ void limitTransport(Grid g, Cell *a, Step st, const TransportBudget *budget)
{
  auto ratio = [&](int j, float decay) {
    return fminf(1.f, float(budget->in[j]) * decay / fmaxf(1.e-30f, float(budget->out[j])));
  };
  // Every thread sees the same budget. Avoid a full sparse-grid
  // read and write when none of the three integral limits binds.
  const F scale = V(ratio(0, expf(-st.fade * st.dt)), ratio(1, 1.f), ratio(2, 1.f));
  if (scale.x == 1.f && scale.y == 1.f && scale.z == 1.f)
    return;
  const int end = g.live() * 512;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < end; i += gridDim.x * blockDim.x) {
    float4 q = unpack(g.scalars(a, i));
    if (!(q.x + q.z + q.w > 0.f))
      continue;
    q.x *= scale.x;
    q.z *= scale.y;
    q.w *= scale.z;
    g.scalars(a, i) = pack(q);
  }
}
// Optional diagnostics. Unit conversion and comparison are done by the host test.
struct Measures {
  unsigned count, speed, normalized, density, temp, bad;
  double sum[10];
};
__global__ void measureCfl(Grid g,const Cell *a, Step st, Measures *m, bool audit)
{
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i/512>=g.live()) return;
  float4 s=unpack(a[i].s);
  F v=cellVelocity<false>(g,a,i);
  float speed=len(mul(v,vec(st.extent))), norm=len(v), d=s.x, t=s.y;
  unsigned count=__popc(__ballot_sync(~0u,material(s)));
  if (audit) {
    const F u = material(s) ? mul(v, vec(st.extent)) : F{};
    const F p = vec(g.coord(i)) + V(.5f, .5f, .5f);
    float q[] = {s.x, s.y, s.z, s.w, u.x, u.y, u.z, p.x * d, p.y * d, p.z * d};
    if (!isfinite(speed + s.x + s.y + s.z + s.w))
      atomicAdd(&m->bad, 1u);
    for (int j = 0; j < 10; ++j) {
      float val = q[j];
      for (int k = 16; k; k >>= 1)
        val += __shfl_down_sync(~0u, val, k);
      if (!(threadIdx.x & 31))
        atomicAdd(&m->sum[j], double(val));
    }
  }
  for (int k=16;k;k>>=1) {
    speed=fmaxf(speed,__shfl_down_sync(~0u,speed,k));
    norm=fmaxf(norm,__shfl_down_sync(~0u,norm,k));
    d=fmaxf(d,__shfl_down_sync(~0u,d,k));
    t=fmaxf(t,__shfl_down_sync(~0u,t,k));
  }
  if (!(threadIdx.x&31)) {
    atomicMax(&m->speed,__float_as_uint(speed));
    atomicMax(&m->normalized,__float_as_uint(norm));
    atomicMax(&m->density,__float_as_uint(d));
    atomicMax(&m->temp,__float_as_uint(t));
    atomicAdd(&m->count,count);
  }
}
void *solveImpl(const void *handle, const Step *params, const Command *commands, int count,
                const ExternalPoint *extPts, int extCount, const ColliderMesh *colliders,
                int colCount, int reserve, int multiplier) {
  try {
    CHECK(cudaSetDevice(rt->device));
    auto start = Clock::now();
    auto stream = rt->stream;
    rt->peak = rt->allocated;
    auto prior = static_cast<const Volume *>(handle);
    Config cfg{};
    cfg.st = *params;
    cfg.noiseTex = rt->noiseTex;
    auto &st = cfg.st;
    if (st.stats) *st.stats = {};
    if (st.resolution > 2048 || st.resolution < 8)
      throw std::runtime_error("invalid brick domain");
    if (prior && (!prior->g.count || prior->g.n != st.resolution))
      prior = nullptr;
    if (prior && multiplier == 1 && prior->binMultiplier > 1)
      multiplier = prior->binMultiplier;
    auto result = std::make_unique<Volume>();
    result->uid = rt->next_vol_uid.fetch_add(1, std::memory_order_relaxed);
    auto &g = result->g;
    g.n = st.resolution;
    g.m = (g.n + 7) / 8;
    g.ground = std::clamp(st.ground, 0, g.n);
    g.walls = st.walls;
    result->frame = st.frame;
    int mainCap = extCount > 0 ? extCount : 0, trailCap = 0;
    int estEmitPages = 0;
    for (int k = 0; k < count; k++) {
      const float *a = commands[k].p;
      switch (commands[k].kind) {
      case BURST:
        cfg.flameLife = fmaxf(.04f, a[22]);
        cfg.expansion = a[23];
        cfg.shred = a[24];
        cfg.detail = a[25];
        if (activeSource(a)) {
          mainCap += std::clamp(int(a[16]), 1, 12) * jetStride;
          trailCap += std::clamp(int(a[16]), 1, 12) * trailStride;
        }
        break;
      case BURN:
        cfg.hasBurn = 1;
        std::copy_n(a, 12, cfg.burn);
        break;
      case BUOY:
        std::copy_n(a, 9, cfg.buoy);
        break;
      case TURB:
        std::copy_n(a, 10, cfg.turb);
        break;
      case DIST:
        std::copy_n(a, 12, cfg.dist);
        if (a[9] > 0.5f)
          cfg.shred = fmaxf(cfg.shred, a[8]);
        if (a[10] > 0.f)
          cfg.detail = a[10];
        break;
      case FADE:
        std::copy_n(a, 8, cfg.fade);
        break;
      case EMIT: {
        mainCap++;
        float rmax = std::max({a[3], a[4], a[5], 0.0f});
        int span = std::min(g.m, std::max(1, int(std::ceil(2.0f * rmax * float(g.n) / 8.0f)) + 2));
        int64_t box = int64_t(span) * int64_t(span) * int64_t(span);
        estEmitPages = int(std::min<int64_t>(int64_t(g.m) * g.m * g.m, int64_t(estEmitPages) + box));
        break;
      }
      }
    }
    result->detail = cfg.detail;
    int total = g.m * g.m * g.m;
    if (!prior && !mainCap) {
      result->livePages = 0;
      if (logging())
        fprintf(stderr, "[PoolEmpty] frame=%d res=%d pages=0\n", st.frame, g.n);
      return result.release();
    }
    result->map.alloc(total, true);
    g.map = result->map.ptr;
    result->deviceCount.alloc(1);
    g.active = result->deviceCount.ptr;
    const int prevLive = prior ? prior->livePages : 0;
    const int padCfg = std::clamp(st.tile_padding, 0, 4);
    const int h_mat = (padCfg <= 0) ? 3 :
                      (prevLive < 8000 ? (8 * std::min(padCfg, 2) + 4) :
                                         (prevLive < 13500 ? 8 : (prevLive < 18500 ? 4 : 3)));
    const bool keep_air_vort = (padCfg > 0) && (prevLive < 12000);
    const float vort_thresh2 = (prevLive < 8000) ? 2.25f : 4.84f;
    int margin = mainCap ? std::max(1024, g.n * 4) : 256;
    int haloSpan = std::max(h_mat, 4 + int(ceilf(st.dt * g.n * .85f)));
    int estHaloPages = estEmitPages > 0 ? std::min(total, estEmitPages * 2 + haloSpan * 256) : 0;
    int initial = std::max({1536, g.n * 8, estHaloPages});
    g.count = std::min(total, std::max(reserve, prior ? prior->reserveNext : initial));
    Buf<PageStats> stats;
    stats.alloc(1, true);
    Buf<int> refs, tr, ti, mi;
    Buf<Point> pts, tp;
    Buf<Bin> bins, tb;
    Buf<float2> td;
    TrailGrid trails{};
    if (prior && prior->g.count)
      markHistory<<<prior->g.count, 256, 0, stream>>>(
          g, prior->g, prior->occupancy.ptr, prior->data.ptr, st.dt * st.substeps, h_mat,
          keep_air_vort, vort_thresh2, vec(st.extent));
    if (mainCap) {
      pts.alloc(mainCap, true);
      tp.alloc(trailCap, true);
      int head = 0, tail = 0;
      for (int k = 0; k < count; k++) {
        auto cmd = commands[k];
        if (cmd.kind == BURST && activeSource(cmd.p)) {
          int centers = std::clamp(int(cmd.p[16]), 1, 12);
          generate<<<centers, 96, 0, stream>>>(cmd, g.n, pts.ptr + head, tp.ptr + tail, stats.ptr);
          head += centers * jetStride;
          tail += centers * trailStride;
        } else if (cmd.kind == EMIT) {
          generate<<<1, 1, 0, stream>>>(cmd, g.n, pts.ptr + head++, nullptr, stats.ptr);
        }
      }
      if (extCount > 0 && extPts != nullptr) {
        CHECK(cudaMemcpyAsync(pts.ptr + head, extPts, size_t(extCount) * sizeof(Point),
                              cudaMemcpyHostToDevice, stream));
        head += extCount;
      }
      auto build = [&](int n, Point *src, Buf<Bin> &bins, Buf<int> &ref, Buf<int> &ids,
                       bool trail) {
        Buf<Box> boxes;
        boxes.alloc(n);
        bins.alloc(total, true);
        int prevPages = prior ? (trail ? prior->minTrailPages : prior->minMainPages) : 0;
        int prevRefs = prior ? (trail ? prior->minTrailRefs : prior->minMainRefs) : 0;
        int estPages = trail ? 0 : estEmitPages;
        int basePages = std::max({1024, n * 2, estPages + 256, prevPages + 512});
        int baseRefs = std::max({4096, n * (trail ? 32 : 128), estPages * 2 + 1024, prevRefs + 2048});
        int maxPages = std::min(total, basePages * multiplier);
        int capacity = baseRefs * multiplier;
        ref.alloc(capacity);
        ids.alloc(maxPages);
        auto *pages = trail ? &stats.ptr->trailPages : &stats.ptr->mainPages;
        auto *used = trail ? &stats.ptr->trailRefs : &stats.ptr->refs;
        countBins<<<(n + 255) / 256, 256, 0, stream>>>(g, src, n, bins.ptr, boxes.ptr);
        reserveBins<<<(total + 255) / 256, 256, 0, stream>>>(
            g, bins.ptr, used, capacity, ids.ptr, pages, maxPages, stats.ptr,
            trail ? 4 : haloSpan);
        fillBins<<<(maxPages + 3) / 4, 128, 0, stream>>>(g.m, bins.ptr, boxes.ptr, n, ref.ptr,
                                                         ids.ptr, pages, stats.ptr);
        if (trail) {
          td.alloc(size_t(maxPages) * 64);
          trails = {bins.ptr, td.ptr};
          rasterTrails<<<maxPages, 64, 0, stream>>>(trails, ids.ptr, src, ref.ptr, g.m, g.n,
                                                    stats.ptr);
        }
      };
      build(mainCap, pts.ptr, bins, refs, mi, false);
      if (trailCap)
        build(trailCap, tp.ptr, tb, tr, ti, true);
    }
    if (colCount > 0 && colliders != nullptr) {
      for (int c = 0; c < colCount; c++) {
        const ColliderMesh &cm = colliders[c];
        if (!cm.nodes || cm.node_count <= 0 || !cm.tris || cm.tri_count <= 0)
          continue;
        float pad = fmaxf(fabsf(cm.solid_offset + 0.55f) + 8.f, cm.animated ? 16.f : 8.f);
        auto calcBounds = [&](float p, I &lo_o, I &hi_o, I &dim_o, int64_t &bc_o) {
          lo_o = P(max(0, int(floorf((cm.bmin[0] - p) / 8.f))),
                   max(0, int(floorf((cm.bmin[1] - p) / 8.f))),
                   max(0, int(floorf((cm.bmin[2] - p) / 8.f))));
          hi_o = P(min(g.m - 1, int(floorf((cm.bmax[0] + p) / 8.f))),
                   min(g.m - 1, int(floorf((cm.bmax[1] + p) / 8.f))),
                   min(g.m - 1, int(floorf((cm.bmax[2] + p) / 8.f))));
          dim_o = P(hi_o.x - lo_o.x + 1, hi_o.y - lo_o.y + 1, hi_o.z - lo_o.z + 1);
          bc_o = (lo_o.x <= hi_o.x && lo_o.y <= hi_o.y && lo_o.z <= hi_o.z)
                     ? int64_t(dim_o.x) * int64_t(dim_o.y) * int64_t(dim_o.z) : 0;
        };
        I lo{}, hi{}, dim{};
        int64_t bc = 0;
        calcBounds(pad, lo, hi, dim, bc);
        if (bc > 16384) {
          calcBounds(fmaxf(fabsf(cm.solid_offset + 0.55f) + 2.f, 4.f), lo, hi, dim, bc);
        }
        if (bc > 0 && bc <= 16384) {
          markColliderBox<<<int((bc + 255) / 256), 256, 0, stream>>>(g, lo, dim);
        }
      }
    }
    const dim3 clusters((g.m + 7) / 8, (g.m + 7) / 8, (g.m + 3) / 4);
    compactClusters<<<clusters, 256, 0, stream>>>(g, &stats.ptr->tiles);
    auto *status = reinterpret_cast<Status *>(rt->status);
    finishMap<<<1, 1, 0, stream>>>(g, stats.ptr, status, logging(), margin,
                                   prior ? prior->g.active : nullptr);
    CHECK(cudaEventRecord(rt->topology_ready, stream));
    /* Before allocating full fields, handle a failed sparse reservation.
     * A retry used to enqueue an entire empty solve with every V-cycle. */
    if (st.stats) {
      CHECK(cudaEventSynchronize(rt->topology_ready));
      if (status->retry) {
        const int retry = status->retry;
        if (retry < 0 && multiplier >= 32)
          throw std::runtime_error("source bins exceeded capacity");
        const int next = retry < 0 ? g.count : retry;
        result.reset();
        stats.clear();
        bins.clear();
        tb.clear();
        refs.clear();
        tr.clear();
        ti.clear();
        mi.clear();
        pts.clear();
        tp.clear();
        td.clear();
        return solveImpl(handle, params, commands, count, extPts, extCount, colliders,
                         colCount, next, retry < 0 ? multiplier * 2 : multiplier);
      }
    }
    size_t N = size_t(g.count) * 512;
    size_t freeMem = 0, tot = 0;
    if (logging())
      CHECK(cudaMemGetInfo(&freeMem, &tot));
    uint64_t reserved = 0;
    result->list.alloc(g.count);
    g.list = result->list.ptr;
    invert<<<(total + 255) / 256, 256, 0, stream>>>(g);
    result->origins.alloc(g.count);
    g.origins = result->origins.ptr;
    result->adj.alloc(g.count * 6);
    g.adj = result->adj.ptr;
    adjacency<<<(g.count + 255) / 256, 256, 0, stream>>>(g);
    result->occupancy.alloc(g.count * 8, true);
    result->data.alloc(N);
    Buf<Cell> b, temp;
    b.alloc(N);
    Cell *a = result->data.ptr;
    int blocks = g.count * 2;
    /* Optional sparse GPU mesh collider rasterization (zero overhead when colCount == 0). */
    Buf<uint8_t> solidBuf;
    Buf<uint2> solidVelBuf;
    if (colCount > 0 && colliders != nullptr && g.count > 0) {
      size_t totalNodes = 0, totalTris = 0;
      int validCols = 0;
      bool anyAnimated = false;
      uint64_t colHash = 14695981039346656037ULL;
      auto mixBytes = [&](const void *ptr, size_t nbytes) {
        const uint8_t *p = static_cast<const uint8_t *>(ptr);
        for (size_t i = 0; i < nbytes; ++i) {
          colHash = (colHash ^ uint64_t(p[i])) * 1099511628211ULL;
        }
      };
      for (int c = 0; c < colCount; c++) {
        const ColliderMesh &cm = colliders[c];
        if (cm.nodes && cm.node_count > 0 && cm.tris && cm.tri_count > 0) {
          totalNodes += size_t(cm.node_count);
          totalTris += size_t(cm.tri_count);
          validCols++;
          if (cm.animated)
            anyAnimated = true;
          mixBytes(&cm.node_count, sizeof(cm.node_count));
          mixBytes(&cm.tri_count, sizeof(cm.tri_count));
          mixBytes(cm.bmin, sizeof(cm.bmin));
          mixBytes(cm.bmax, sizeof(cm.bmax));
          mixBytes(cm.avg_vel, sizeof(cm.avg_vel));
          mixBytes(&cm.solid_offset, sizeof(cm.solid_offset));
          mixBytes(&cm.friction, sizeof(cm.friction));
          mixBytes(&cm.nodes[0], sizeof(ColliderBvhNode));
          mixBytes(&cm.nodes[cm.node_count - 1], sizeof(ColliderBvhNode));
          mixBytes(&cm.tris[0], sizeof(ColliderTri));
          mixBytes(&cm.tris[cm.tri_count / 2], sizeof(ColliderTri));
          mixBytes(&cm.tris[cm.tri_count - 1], sizeof(ColliderTri));
        }
      }
      if (totalNodes > 0 && totalTris > 0) {
        bool cacheHit = (!anyAnimated && colHash != 0ULL && colHash == rt->col_cache_hash &&
                         rt->col_cache_count == validCols && rt->col_descs_ptr != nullptr &&
                         rt->col_nodes_ptr != nullptr && rt->col_tris_ptr != nullptr);
        if (!cacheHit) {
          if (totalNodes > rt->col_nodes_cap) {
            if (rt->col_nodes_ptr)
              cudaFreeAsync(rt->col_nodes_ptr, stream);
            CHECK(cudaMallocFromPoolAsync((void **)&rt->col_nodes_ptr,
                                          totalNodes * sizeof(ColliderBvhNode), rt->pool, stream));
            rt->col_nodes_cap = totalNodes;
          }
          if (totalTris > rt->col_tris_cap) {
            if (rt->col_tris_ptr)
              cudaFreeAsync(rt->col_tris_ptr, stream);
            CHECK(cudaMallocFromPoolAsync((void **)&rt->col_tris_ptr,
                                          totalTris * sizeof(ColliderTri), rt->pool, stream));
            rt->col_tris_cap = totalTris;
          }
          if (size_t(validCols) > rt->col_descs_cap) {
            if (rt->col_descs_ptr)
              cudaFreeAsync(rt->col_descs_ptr, stream);
            CHECK(cudaMallocFromPoolAsync((void **)&rt->col_descs_ptr,
                                          size_t(validCols) * sizeof(DevCollider), rt->pool,
                                          stream));
            rt->col_descs_cap = size_t(validCols);
          }
          std::vector<DevCollider> hostCols;
          hostCols.reserve(size_t(validCols));
          size_t nodeOff = 0, triOff = 0;
          for (int c = 0; c < colCount; c++) {
            const ColliderMesh &cm = colliders[c];
            if (!cm.nodes || cm.node_count <= 0 || !cm.tris || cm.tri_count <= 0)
              continue;
            CHECK(cudaMemcpyAsync(rt->col_nodes_ptr + nodeOff, cm.nodes,
                                  size_t(cm.node_count) * sizeof(ColliderBvhNode),
                                  cudaMemcpyHostToDevice, stream));
            CHECK(cudaMemcpyAsync(rt->col_tris_ptr + triOff, cm.tris,
                                  size_t(cm.tri_count) * sizeof(ColliderTri),
                                  cudaMemcpyHostToDevice, stream));
            DevCollider dc{};
            dc.nodes = rt->col_nodes_ptr + nodeOff;
            dc.tris = rt->col_tris_ptr + triOff;
            dc.bmin = vec(cm.bmin);
            dc.bmax = vec(cm.bmax);
            dc.avgVel = vec(cm.avg_vel);
            dc.offset = cm.solid_offset;
            dc.friction = cm.friction;
            dc.nodeCount = cm.node_count;
            dc.triCount = cm.tri_count;
            hostCols.push_back(dc);
            nodeOff += size_t(cm.node_count);
            triOff += size_t(cm.tri_count);
          }
          CHECK(cudaMemcpyAsync(rt->col_descs_ptr, hostCols.data(),
                                hostCols.size() * sizeof(DevCollider), cudaMemcpyHostToDevice,
                                stream));
          rt->col_cache_count = int(hostCols.size());
          rt->col_cache_hash = anyAnimated ? 0ULL : colHash;
        }
        solidBuf.alloc(N + blocks, true);
        solidVelBuf.alloc(N, true);
        g.solid = solidBuf.ptr;
        g.solidVel = solidVelBuf.ptr;
        rasterizeColliders<<<blocks, 256, 0, stream>>>(
            g, static_cast<const DevCollider *>(rt->col_descs_ptr), rt->col_cache_count);
      }
    }
    const float frameDt = st.dt * st.substeps;
    if (st.stats) {
      float estNorm = prior ? prior->maxNormSpeed : 0.f;
      const float maxInvExt = fmaxf(1.f / fmaxf(st.extent[0], 1.e-4f),
                                    fmaxf(1.f / fmaxf(st.extent[1], 1.e-4f),
                                          1.f / fmaxf(st.extent[2], 1.e-4f)));
      for (int k = 0; k < count; ++k) {
        const float *p = commands[k].p;
        if (commands[k].kind == BURST && activeSource(p)) {
          estNorm = fmaxf(estNorm, p[8] * p[11] * maxInvExt / fmaxf(frameDt * p[4], .001f));
        } else if (commands[k].kind == EMIT) {
          estNorm = fmaxf(estNorm, len(vec(p + 14)));
        } else if (commands[k].kind == BUOY) {
          estNorm += frameDt * fabsf(p[0]) * maxInvExt;
        }
      }
      if (extCount > 0 && extPts != nullptr) {
        for (int i = 0; i < extCount; ++i) {
          estNorm = fmaxf(estNorm, len(vec(extPts[i].vel)));
        }
      }
      int needed = int(ceilf(frameDt * float(g.n) * estNorm / fmaxf(st.cfl, .1f)));
      st.substeps = std::clamp(needed, st.substeps, st.max_substeps);
      st.dt = frameDt / float(st.substeps);
      cfg.st = st;
      st.stats->substeps = st.substeps;
    }
    // The first combustion pass consumes the injected values immediately
    // unless an explicit transport node intervenes.
    bool fused = true;
    for (int j = 0; j < count; ++j)
      if (commands[j].kind == ADVECT)
        fused = false;
    const bool checkLog = getenv("GTE_POOL_CHECK") != nullptr;
    const bool use_ar = st.advect_reflect && st.project && st.advect;
    const bool cache_paths = !use_ar && st.correct && st.advect && st.project;
    if (cache_paths && !g.solid && fused) {
      g.lane_stride = 1;
      g.velocity_base = int(N);
    }
    const bool remap = cache_paths && (st.stats || checkLog) && prior && prior->pressure_dt > 0.f;
    Buf<float> pScratch, rScratch;
    if (remap)
      pScratch.alloc(size_t(g.count) * (512 + 64 + 8 + 1));
    const float remap_scale = remap ? st.dt / prior->pressure_dt : 0.f;
    result->pressure_dt = cache_paths ? st.dt : 0.f;
    Buf<TransportBudget> totals;
    if (st.stats && st.advect)
      totals.alloc(st.substeps, true);
    // A collider can clear injected scalars. Only count them here without solids.
    TransportBudget *source_budget = fused && !g.solid ? totals.ptr : nullptr;
    Buf<float> heat, tmpHeat;
    Buf<float4> curlHeat, thermal;
    const int coarse = g.m * g.m * g.m;
    const int tiles = (coarse + 255) / 256;
    // Keep the regular thermal model for smoke-only, obstacle, and very small domains.
    const bool circulation = cfg.hasBurn && cfg.buoy[7] > 0.f && cfg.buoy[0] > 0.f &&
                             !g.solid && st.project && g.m >= 12 &&
                             dp(vec(cfg.buoy + 3), vec(cfg.buoy + 3)) > 0.f;
    if (circulation)
      heat.alloc(coarse, true);
    const bool fused_heat = circulation && fused && !bins.ptr;
    if (fused_heat) {
      inject<false, true><<<g.count, 512, 0, stream>>>(g, prior ? prior->g : Grid{},
          prior ? prior->data.ptr : nullptr, a, nullptr, nullptr, nullptr, cfg, {}, fused,
          pScratch.ptr, remap_scale, source_budget, heat.ptr);
    }
    else if (bins.ptr) {
      inject<true><<<blocks, 256, 0, stream>>>(g, prior ? prior->g : Grid{},
                                               prior ? prior->data.ptr : nullptr, a, bins.ptr,
                                               refs.ptr, pts.ptr, cfg, trails, fused,
                                               pScratch.ptr, remap_scale, source_budget);
    } else {
      inject<false><<<blocks, 256, 0, stream>>>(g, prior ? prior->g : Grid{},
                                                prior ? prior->data.ptr : nullptr, a, nullptr,
                                                nullptr, nullptr, cfg, {}, fused,
                                                pScratch.ptr, remap_scale, source_budget);
    }
    if (g.solid != nullptr)
      enforceSolidVelocity<<<blocks, 256, 0, stream>>>(g, a);
    bins.clear();
    refs.clear();
    pts.clear();
    tb.clear();
    tr.clear();
    ti.clear();
    tp.clear();
    td.clear();
    // Explicit advection nodes operate on the same resident pages as
    // the sim output. The optional predictor is released before projection.
    for (int j = 0; j < count; j++)
      if (commands[j].kind == ADVECT) {
        const float *op = commands[j].p;
        Step extra = st;
        extra.advect = 1;
        extra.correct = int(op[1]);
        extra.dt = op[3];
        extra.drag = extra.fade = extra.cool = op[4];
        if (extra.correct) {
          temp.alloc(N);
          transport<1><<<blocks, 256, 0, stream>>>(g, a, temp.ptr, extra, nullptr, nullptr);
        }
        if (extra.correct)
          transport<2><<<blocks, 256, 0, stream>>>(g, a, b.ptr, extra, nullptr, temp.ptr);
        else
          transport<0><<<blocks, 256, 0, stream>>>(g, a, b.ptr, extra, nullptr, nullptr);
        selectAdvected<<<blocks, 256, 0, stream>>>(g, b.ptr, a, int(op[0]));
        temp.clear();
        std::swap(result->data.ptr, b.ptr);
        a = result->data.ptr;
      }
    auto stage = Clock::now();
    bool profile = getenv("GTE_POOL_PROFILE") && !(st.frame % 12);
    auto timer = start;
    auto stamp = [&](const char *tag) {
      if (profile) {
        CHECK(cudaStreamSynchronize(stream));
        fprintf(stderr, "[Profile] %d %s %.3f\n", st.frame, tag, took(timer));
        timer = Clock::now();
      }
    };
    stamp("source");
    Buf<Cell> c_buf;
    if (use_ar)
      c_buf.alloc(N);
    Buf<Quality> qualDev;
    Buf<Measures> measDev;
    if (st.project && (st.stats || checkLog))
      qualDev.alloc(st.substeps);
    if (st.stats || checkLog)
      measDev.alloc(1, true);
    // Projection storage becomes the transport displacement map on the same stream.
    if (cache_paths)
      rScratch.alloc(N * sizeof(Cell) / sizeof(float));
    Cell *paths = reinterpret_cast<Cell *>(rScratch.ptr);
    if (circulation) {
      tmpHeat.alloc(coarse);
      curlHeat.alloc(coarse);
      thermal.alloc(coarse);
      cfg.roll = thermal.ptr;
      cfg.rollWeight = sat(cfg.buoy[7]);
      cfg.mixFlow = cache_paths && cfg.dist[4] > 0.f && cfg.dist[2] < .5f && cfg.dist[0] > 0.f &&
                    cfg.dist[6] > 1.f && cfg.dist[10] > 0.f;
    }
    // Resolved entrainment is independent of the density-edge mask.
    // A separate displacement is unnecessary for an already mixed trace.
    cfg.shearTransport = circulation && cache_paths && !cfg.mixFlow && st.vort > 0.f;
    for (int step = 0; step < st.substeps; step++) {
      const bool isLast = (step == st.substeps - 1);
      Quality *qPtr = qualDev.ptr ? qualDev.ptr + step : nullptr;
      TransportBudget *budget = totals.ptr ? totals.ptr + step : nullptr;
      const bool react_with_curl = step > 0 && cache_paths && cfg.st.vort > 0.f && temp.ptr;
      if (step || !fused) {
        if (!react_with_curl)
          burn<<<blocks, 256, 0, stream>>>(g, a, cfg, step, budget);
      }
      else if (budget && !source_budget)
        transportIntegral<true><<<blocks, 256, 0, stream>>>(g, a, st, budget);
      // A frame-frozen low band is sufficient while fine forces evolve per substep.
      if (circulation && !step) {
        if (!fused_heat)
          brickHeat<<<g.count, 256, 0, stream>>>(g, a, cfg.buoy[2], heat.ptr);
        const F ext = vec(st.extent);
        const float width = std::min({ext.x, ext.y, ext.z});
        const float radius = cfg.buoy[8] > 0.f ? cfg.buoy[8] : width / 15.f;
        const float sigma = std::clamp(radius * float(g.n) / (8.f * width), 1.f, 5.f);
        const F spacing = V(sigma * width / ext.x, sigma * width / ext.y, sigma * width / ext.z);
        auto filter = [&](I dir, float scale, float *src, float *dst) {
          ThermalFilter f{};
          f.radius = int(ceilf(3.f * scale));
          float total = 0.f;
          for (int k = 0; k <= f.radius; ++k) {
            f.w[k] = expf(-.5f * k * k / (scale * scale));
            total += (k ? 2.f : 1.f) * f.w[k];
          }
          for (int k = 0; k <= f.radius; ++k)
            f.w[k] /= total;
          filterHeat<<<tiles, 256, 0, stream>>>(g.m, dir, f, src, dst);
        };
        const F up = unit(vec(cfg.buoy + 3));
        // A buoyant cap spreads in the two transverse directions. Split
        // the kernel covariance into transverse and axial components, then
        // scale both physical derivatives equally so the two curls still
        // use the same metric. The filter, not the derivative, is anisotropic.
        const float k = 1.41421356f;
        // An axis-aligned up vector gives the exact diagonal variance.
        // For tilted plumes use the diagonal of the rotated covariance.
        // Each separable pass must fit the 17-entry half Gaussian.
        const float radial = fminf(k, 5.f / sigma);
        const float norm = sqrtf(radial);
        const F wide = spacing * norm;
        auto span = [&](float d, float a) {
          const float axial2 = .5f;
          return d * sqrtf(radial * radial * (1.f - a * a) + axial2 * a * a);
        };
        filter(P(1, 0, 0), span(spacing.x, up.x), heat.ptr, tmpHeat.ptr);
        filter(P(0, 1, 0), span(spacing.y, up.y), tmpHeat.ptr, heat.ptr);
        filter(P(0, 0, 1), span(spacing.z, up.z), heat.ptr, tmpHeat.ptr);
        thermalCurl<true><<<tiles, 256, 0, stream>>>(
            g.m, tmpHeat.ptr, nullptr, curlHeat.ptr, up, wide);
        thermalCurl<false><<<tiles, 256, 0, stream>>>(
            g.m, nullptr, curlHeat.ptr, thermal.ptr, up, wide);
        curlHeat.clear();
        tmpHeat.clear();
        heat.clear();
      }
      cfg.st.time = params->time + (step + .5f) * st.dt;
      const bool fuse_rhs = cache_paths && !g.solid;
      uint2 *planes = reinterpret_cast<uint2 *>(fuse_rhs ? paths : b.ptr);
      const bool inline_reaction = react_with_curl && fuse_rhs && cfg.mixFlow;
      const ForceScratch scratch{planes, planes + N, inline_reaction,
                                 fuse_rhs ? reinterpret_cast<uint2 *>(b.ptr) + N : nullptr};
      if (cfg.st.vort > 0.f)
        centeredCurl<<<g.count, 512, 0, stream>>>(g, a, scratch, st, cfg.shearTransport, cfg.mixFlow,
                                                inline_reaction ? a : (react_with_curl ? temp.ptr : nullptr), cfg, step, budget);
      if (react_with_curl && !inline_reaction) {
        // After one cached substep the previous predictor is dead.
        std::swap(result->data.ptr, temp.ptr);
        a = result->data.ptr;
      }
      // Reuse the first half of the predictor allocation for tangential vorticity.
      // buildFlow finishes reading it before transport writes the predictor.
      const bool needSheet = cfg.mixFlow || cfg.shearTransport;
      if (needSheet && temp.bytes < N * sizeof(Cell))
        temp.alloc(N);
      uint2 *sheet = reinterpret_cast<uint2 *>(temp.ptr);
      if (cfg.mixFlow)
        forces<true, true><<<blocks, 256, 0, stream>>>(g, a, scratch, cfg, sheet);
      else if (cfg.shearTransport)
        forces<true><<<blocks, 256, 0, stream>>>(g, a, scratch, cfg, sheet);
      else
        forces<false><<<blocks, 256, 0, stream>>>(g, a, scratch, cfg, nullptr);
      if (fuse_rhs) {
        // The expired curl plane holds the RHS. Impulses occupy the second half.
        accelerateDivergence<<<g.count, 512, 0, stream>>>(g, a, scratch.impulse, b.ptr, rScratch.ptr, inline_reaction);
      }
      else {
        applyFaceImpulses<<<blocks, 256, 0, stream>>>(g, scratch.impulse, a);
        std::swap(result->data.ptr, b.ptr);
      }
      a = result->data.ptr;
      if (g.solid != nullptr)
        enforceSolidVelocity<true><<<blocks, 256, 0, stream>>>(g, b.ptr);
      stamp("forces");
      unsigned *occ = isLast ? result->occupancy.ptr : nullptr;
      if (use_ar) {
        /* 7-step Zehnder Advection-Reflection substep preserving div_burn and pc_mid. */
        if (st.correct) {
          if (temp.bytes < N * sizeof(Cell))
            temp.alloc(N);
          advectVelHalf<1><<<blocks, 256, 0, stream>>>(g, b.ptr, temp.ptr, st, nullptr);
          advectVelHalf<2><<<blocks, 256, 0, stream>>>(g, b.ptr, c_buf.ptr, st, temp.ptr);
        } else {
          advectVelHalf<0><<<blocks, 256, 0, stream>>>(g, b.ptr, c_buf.ptr, st, nullptr);
        }
        if (g.solid != nullptr)
          enforceSolidVelocity<false><<<blocks, 256, 0, stream>>>(g, c_buf.ptr);
        const int midCycles = std::max(2, (st.cycles + 1) / 2);
        const int endCycles = std::max(7, st.cycles);
        pressure(g, c_buf.ptr, a, midCycles, pScratch, rScratch, nullptr, false);
        if (g.solid != nullptr)
          enforceSolidVelocity<false><<<blocks, 256, 0, stream>>>(g, a);
        reflectVelocity<<<blocks, 256, 0, stream>>>(g, c_buf.ptr, a, c_buf.ptr);
        if (g.solid != nullptr)
          enforceSolidVelocity<false><<<blocks, 256, 0, stream>>>(g, c_buf.ptr);
        if (st.correct) {
          if (temp.bytes < N * sizeof(Cell))
            temp.alloc(N);
          advectFullAR<1><<<blocks, 256, 0, stream>>>(g, a, c_buf.ptr, temp.ptr, st, nullptr,
                                                      nullptr);
          advectFullAR<2><<<blocks, 256, 0, stream>>>(g, a, c_buf.ptr, b.ptr, st, occ, temp.ptr);
        } else {
          advectFullAR<0><<<blocks, 256, 0, stream>>>(g, a, c_buf.ptr, b.ptr, st, occ, nullptr);
        }
        if (g.solid != nullptr)
          enforceSolidVelocity<false><<<blocks, 256, 0, stream>>>(g, b.ptr);
        pressure(g, b.ptr, a, endCycles, pScratch, rScratch, qPtr, false);
        if (g.solid != nullptr)
          enforceSolidVelocity<false><<<blocks, 256, 0, stream>>>(g, a);
        stamp("project");
      } else {
        if (st.project) {
          const int projCycles = st.cycles;
          if (fuse_rhs)
            pressureImpl<false, true>(g, b.ptr, a, projCycles, pScratch, rScratch, qPtr,
                                       step > 0 || remap);
          else
            pressure(g, b.ptr, a, projCycles, pScratch, rScratch, qPtr, step > 0 || remap);
        } else {
          std::swap(b.ptr, result->data.ptr);
        }
        a = result->data.ptr;
        if (g.solid != nullptr)
          enforceSolidVelocity<<<blocks, 256, 0, stream>>>(g, a);
        stamp("project");
        if (st.correct && st.advect) {
          if (temp.bytes < N * sizeof(Cell))
            temp.alloc(N);
          if (cache_paths) {
            if (cfg.mixFlow)
              buildFlow<true><<<blocks, 256, 0, stream>>>(g, a, paths, st.dt * g.n, cfg, sheet);
            else
              buildFlow<false><<<blocks, 256, 0, stream>>>(g, a, paths, st.dt * g.n, cfg, sheet);
            // Exclude the entire obstacle traversal loop from the no-solid kernels.
            if (g.solid)
              transport<1, true><<<blocks, 256, 0, stream>>>(g, a, temp.ptr, st, nullptr, nullptr, paths);
            else if (fused)
              transport<1, true, false, true><<<blocks, 256, 0, stream>>>(
                  g, a, temp.ptr, st, nullptr, nullptr, paths);
            else
              transport<1, true, false><<<blocks, 256, 0, stream>>>(g, a, temp.ptr, st, nullptr, nullptr, paths);
            stamp("predict");
            if (g.solid)
              transport<2, true><<<blocks, 256, 0, stream>>>(
                  g, a, b.ptr, st, occ, temp.ptr, paths, budget);
            else if (fused)
              transport<2, true, false, true><<<blocks, 256, 0, stream>>>(
                  g, a, b.ptr, st, occ, temp.ptr, paths, budget);
            else
              transport<2, true, false><<<blocks, 256, 0, stream>>>(
                  g, a, b.ptr, st, occ, temp.ptr, paths, budget);
          }
          else {
            transport<1><<<blocks, 256, 0, stream>>>(g, a, temp.ptr, st, nullptr, nullptr);
            stamp("predict");
            transport<2><<<blocks, 256, 0, stream>>>(g, a, b.ptr, st, occ, temp.ptr);
          }
          stamp("correct");
        } else {
          transport<0><<<blocks, 256, 0, stream>>>(g, a, b.ptr, st, occ, nullptr);
        }
        std::swap(result->data.ptr, b.ptr);
        a = result->data.ptr;
        if (g.solid != nullptr)
          enforceSolidVelocity<<<blocks, 256, 0, stream>>>(g, a);
      }
      // The final pass publishes ordinary interleaved cells directly.
      if (isLast) {
        g.lane_stride = 2;
        g.velocity_base = 1;
      }
      if (budget) {
        // The cached corrector already reduced its output.
        if (!cache_paths)
          transportIntegral<false><<<blocks, 256, 0, stream>>>(g, a, st, budget);
        // Uniform scales. Avoid launching one thread per voxel just to
        // return when all three integral limits are inactive.
        limitTransport<<<std::min<int>(blocks, 1024), 256, 0, stream>>>(g, a, st, budget);
      }
    }
    std::vector<TransportBudget> budgets(checkLog && totals.ptr ? st.substeps : 0);
    if (!budgets.empty())
      CHECK(cudaMemcpyAsync(budgets.data(), totals.ptr, budgets.size() * sizeof(TransportBudget),
                            cudaMemcpyDeviceToHost, stream));
    totals.clear();
    thermal.clear();
    Quality hostQual{};
    std::vector<Quality> quality(qualDev.ptr ? st.substeps : 0);
    Measures hostMeas{};
    if (st.stats || checkLog) {
      measureCfl<<<blocks, 256, 0, stream>>>(g, a, st, measDev.ptr, checkLog);
      CHECK(cudaMemcpyAsync(&hostMeas, measDev.ptr, sizeof(Measures), cudaMemcpyDeviceToHost,
                            stream));
    }
    if (qualDev.ptr) {
      CHECK(cudaMemcpyAsync(quality.data(), qualDev.ptr, quality.size() * sizeof(Quality), cudaMemcpyDeviceToHost,
                            stream));
    }
    pScratch.clear();
    rScratch.clear();
    qualDev.clear();
    measDev.clear();
    c_buf.clear();
    temp.clear();
    b.clear();
    g.solid = nullptr;
    g.solidVel = nullptr;
    CHECK(cudaEventCreateWithFlags(&result->ready_event, cudaEventDisableTiming));
    CHECK(cudaEventRecord(result->ready_event, stream));
    CHECK(cudaGetLastError());
    if (st.stats || checkLog) {
      CHECK(cudaEventSynchronize(result->ready_event));
    } else {
      CHECK(cudaEventSynchronize(rt->topology_ready));
    }
    if (status->retry) {
      int retry = status->retry;
      if (retry < 0 && multiplier >= 32)
        throw std::runtime_error("source bins exceeded capacity");
      int next = retry < 0 ? g.count : retry;
      if (logging())
        fprintf(stderr, "[Grow] f=%d capacity=%d retry=%d\n", st.frame, g.count, retry);
      result.reset();
      stats.clear();
      return solveImpl(handle, params, commands, count, extPts, extCount, colliders, colCount, next,
                       retry < 0 ? multiplier * 2 : multiplier);
    }
    auto scalar = [](unsigned u) {
      float x;
      memcpy(&x, &u, 4);
      return x;
    };
    auto ratio = [](const Quality &q) { return sqrtf(q.after / fmaxf(q.before, 1.e-20f)); };
    int sub = 0;
    for (const Quality &q : quality) {
      if (ratio(q) >= ratio(hostQual))
        hostQual = q;
      if (checkLog) {
        fprintf(stderr, "[Check] frame=%d step=%d cycles=%d bad=%u valid=%u ratio=%.8g materialRatio=%.8g speed=%.7g\n",
                st.frame, sub++, q.cycles, q.bad, q.valid, ratio(q),
                sqrtf(q.materialAfter / fmaxf(q.materialBefore, 1.e-20f)), q.maxSpeed);
      }
    }
    if (st.stats) {
      st.stats->cycles = 0;
      for (const Quality &q : quality)
        st.stats->cycles = std::max(st.stats->cycles, q.cycles);
      st.stats->residual = st.project ? sqrtf(hostQual.after / fmaxf(hostQual.before, 1.e-20f)) :
                                        0.f;
      st.stats->active = hostMeas.count;
      st.stats->speed = scalar(hostMeas.speed);
      st.stats->density = scalar(hostMeas.density);
      st.stats->temperature = scalar(hostMeas.temp);
      st.stats->bytes = rt->peak;
      result->maxNormSpeed = scalar(hostMeas.normalized);
      result->maxTemperature = scalar(hostMeas.temp);
    }
    if (checkLog) {
      for (const TransportBudget &b : budgets)
        fprintf(stderr, "[Budget] %d %.10g %.10g %.10g %.10g %.10g %.10g\n",
                st.frame, b.in[0] * expf(-st.fade * st.dt), b.out[0], b.in[1], b.out[1],
                b.in[2], b.out[2]);
      fprintf(stderr, "[Fields] %d %d %d %.9g %u %u %.7g %.7g %.7g", st.frame, extCount,
              st.substeps, st.dt, hostMeas.bad, hostMeas.count, scalar(hostMeas.speed),
              scalar(hostMeas.temp), st.dt * g.n * scalar(hostMeas.normalized));
      for (double v : hostMeas.sum)
        fprintf(stderr, " %.12g", v);
      fprintf(stderr, "\n");
    }
    result->livePages = status->live;
    result->reserveNext = status->next;
    result->binMultiplier = multiplier;
    result->minMainPages = std::max(status->mainPages, prior ? prior->minMainPages : 0);
    result->minMainRefs = std::max(status->refs, prior ? prior->minMainRefs : 0);
    result->minTrailPages = std::max(status->trailPages, prior ? prior->minTrailPages : 0);
    result->minTrailRefs = std::max(status->trailRefs, prior ? prior->minTrailRefs : 0);
    if (logging()) {
      PageStats report = status->telemetry;
      result->debugPages = report.tiles;
      fprintf(stderr, "[Resident] frame=%d capacity=%d pages=%d refs=%d trailRefs=%d\n", st.frame,
              g.count, report.tiles, report.refs, report.trailRefs);
      CHECK(cudaMemPoolGetAttribute(rt->pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
      fprintf(stderr, "[PoolMem] f=%d reserved=%llu free=%zu\n", st.frame,
              (unsigned long long)reserved, freeMem);
      fprintf(stderr,
              "[Pool] f=%d res=%d pages=%d total=%d fields=%zu pressure=%zu peak=%zu centers=%d "
              "main=%d trails=%d trail_pages=%d commands=%d setup=%.3f solve=%.3f ms=%.3f\n",
              st.frame, g.n, report.tiles, total, size_t(report.tiles) * 8192,
              size_t(report.tiles) * (586 + 585) * sizeof(float), rt->peak, report.centers,
              report.mains, report.trails, report.trailPages, count, took(start) - took(stage),
              took(stage), took(start));
    }
    return result.release();
  } catch (const std::exception &ex) {
    fprintf(stderr, "[Pool] solve error: %s\n", ex.what());
    return nullptr;
  }
}
void *solve(const void *handle, const Step *params, const Command *commands, int count) {
  std::lock_guard<std::mutex> guard(rt->lock);
  return solveImpl(handle, params, commands, count, nullptr, 0, nullptr, 0, 0, 1);
}
void *solve_ex(const void *handle, const Step *params, const Command *commands, int count,
               const ExternalPoint *extPts, int extCount) {
  std::lock_guard<std::mutex> guard(rt->lock);
  return solveImpl(handle, params, commands, count, extPts, extCount, nullptr, 0, 0, 1);
}
void *solve_full(const void *handle, const Step *params, const Command *commands, int count,
                 const ExternalPoint *extPts, int extCount, const ColliderMesh *colliders,
                 int colCount) {
  std::lock_guard<std::mutex> guard(rt->lock);
  return solveImpl(handle, params, commands, count, extPts, extCount, colliders, colCount, 0, 1);
}
void release(void *address) {
  std::lock_guard<std::mutex> guard(rt->lock);
  cudaSetDevice(rt->device);
  delete static_cast<Volume *>(address);
  if (rt->allocated == 0) {
    rt->clear_transient_caches();
    cudaStreamSynchronize(rt->stream);
    cudaMemPoolTrimTo(rt->pool, 0);
  }
}
D float4 samplePacked(Grid g, const uint2 *src, F pos) {
  I p = floor3(pos);
  F t = pos - vec(p);
  bool fast = (p.x & 7) != 7 && (p.y & 7) != 7 && (p.z & 7) != 7;
  if (fast) {
    int root = g.index(p);
    if (root < 0)
      return {};
    float4 a[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      int k0 = k * 2;
      int l = root + ((k0 & 2) << 2) + ((k0 & 4) << 4);
      a[k] = mix(unpack(__ldg(&src[l])), unpack(__ldg(&src[l + 1])), t.x);
    }
    return mix(mix(a[0], a[1], t.y), mix(a[2], a[3], t.y), t.z);
  }
  int idx[8];
  fillCornerIndices(g, p, idx);
  float4 a[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    int l = idx[k * 2], r = idx[k * 2 + 1];
    a[k] = mix(l < 0 ? float4{} : unpack(__ldg(&src[l])),
               r < 0 ? float4{} : unpack(__ldg(&src[r])), t.x);
  }
  return mix(mix(a[0], a[1], t.y), mix(a[2], a[3], t.y), t.z);
}
// Cycles kernel/tables.h and svm/math_util.h (Blender Foundation, Apache-2.0).
__device__ __constant__ float blackbody_table_r[][3] = {
 {1.61919106e+03f, -2.05010916e-03f, 5.02995757e+00f},
 {2.48845471e+03f, -1.11330907e-03f, 3.22621544e+00f},
 {3.34143193e+03f, -4.86551192e-04f, 1.76486769e+00f},
 {4.09461742e+03f, -1.27446582e-04f, 7.25731635e-01f},
 {4.67028036e+03f, 2.91258199e-05f, 1.26703442e-01f},
 {4.59509185e+03f, 2.87495649e-05f, 1.50345020e-01f},
 {3.78717450e+03f, 9.35907826e-06f, 3.99075871e-01f}
};

__device__ __constant__ float blackbody_table_g[][3] = {
 {-4.88999748e+02f, 6.04330754e-04f, -7.55807526e-02f},
 {-7.55994277e+02f, 3.16730098e-04f, 4.78306139e-01f},
 {-1.02363977e+03f, 1.20223470e-04f, 9.36662319e-01f},
 {-1.26571316e+03f, 4.87340896e-06f, 1.27054498e+00f},
 {-1.42529332e+03f, -4.01150431e-05f, 1.43972784e+00f},
 {-1.17554822e+03f, -2.16378048e-05f, 1.30408023e+00f},
 {-5.00799571e+02f, -4.59832026e-06f, 1.09098763e+00f}
};

__device__ __constant__ float blackbody_table_b[][4] = {
 {5.96945309e-11f, -4.85742887e-08f, -9.70622247e-05f, -4.07936148e-03f},
 {2.40430366e-11f, 5.55021075e-08f, -1.98503712e-04f, 2.89312858e-02f},
 {-1.40949732e-11f, 1.89878968e-07f, -3.56632824e-04f, 9.10767778e-02f},
 {-3.61460868e-11f, 2.84822009e-07f, -4.93211319e-04f, 1.56723440e-01f},
 {-1.97075738e-11f, 1.75359352e-07f, -2.50542825e-04f, -2.22783266e-02f},
 {-1.61997957e-13f, -1.64216008e-08f, 3.86216271e-04f, -7.38077418e-01f},
 {6.72650283e-13f, -2.73078809e-08f, 4.24098264e-04f, -7.52335691e-01f}
};

D F blackbody(float kelvin)
{
  if (!(kelvin > 750.f))
    return V(0.f, 0.f, 0.f);
  const float fade = sm(750.f, 1150.f, kelvin);
  const float t = fminf(12000.f, fmaxf(750.f, kelvin));
  const int i = t>=6365 ? 6 : t>=3315 ? 5 : t>=1902 ? 4 : t>=1449 ? 3 :
                t>=1167 ? 2 : t>=965 ? 1 : 0;
  const float *r=blackbody_table_r[i], *g=blackbody_table_g[i], *b=blackbody_table_b[i];
  F rgb=V(r[0]/t+r[1]*t+r[2],g[0]/t+g[1]*t+g[2],((b[0]*t+b[1])*t+b[2])*t+b[3]);
  const float u=t/1800.f;
  F em = V(fmaxf(0.f,rgb.x),fmaxf(0.f,rgb.y),fmaxf(0.f,rgb.z))*(u*u*u*u*fade);
  const float peak = fmaxf(em.x, fmaxf(em.y, em.z));
  if (peak > 16.f) {
    const float compressed = 16.f + (peak - 16.f) / (1.f + 0.045f * (peak - 16.f));
    em = em * (compressed / peak);
  }
  return em;
}
// Combustion combines a reaction fraction with thermal energy. Integrate
// dT/ds = -escape * T^4 over one optical path, using the 1800 K emissive
// normalization of blackbody(). Raw Temperature and artist ramps bypass it.
D float radiatingTemperature(float t, float escape)
{
  const float u = t / 1800.f;
  return t * rcbrtf(1.f + 3.f * escape * u * u * u);
}
D F sampleRamp(const float *lut, float t) {
  float x = sat(t) * 31.f;
  int i0 = min(31, max(0, int(floorf(x))));
  int i1 = min(31, i0 + 1);
  float f = x - float(i0);
  F c0 = V(lut[i0 * 3 + 0], lut[i0 * 3 + 1], lut[i0 * 3 + 2]);
  F c1 = V(lut[i1 * 3 + 0], lut[i1 * 3 + 1], lut[i1 * 3 + 2]);
  return mix(c0, c1, f);
}
D float4 sampleMedium(Grid g, const Cell *src, F p)
{
  int ids[8];
  I b=floor3(p);
  fillCornerIndices(g,b,ids);
  F w=p-vec(b);
  float4 ab[4];
#pragma unroll
  for(int k=0;k<4;k++) {
    int i=ids[k*2],j=ids[k*2+1];
    ab[k]=mix(i<0 ? float4{} : unpack(__ldg(&src[i].s)),
              j<0 ? float4{} : unpack(__ldg(&src[j].s)),w.x);
  }
  return mix(mix(ab[0],ab[1],w.y),mix(ab[2],ab[3],w.y),w.z);
}
D float jitter2d(int u, int v) {
  unsigned h = unsigned(u) * 1664525u + unsigned(v) * 1013904223u + 0x9e3779b9u;
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  h *= 0x846ca68bu;
  h ^= h >> 16;
  return float(h >> 8) * 0x1p-24f;
}
template <class CamT>
D float reactionWeight(const CamT &cam, float4 s)
{
  const float src = !cam.use_custom_shading || cam.fire_source==2 ?
                    sqrtf(fmaxf(0.f,s.z*s.y)) : cam.fire_source==1 ? s.y : s.z;
  const float w=cam.use_custom_shading ?
     sat((src-cam.fire_min)/fmaxf(.001f,cam.fire_max-cam.fire_min)) : sat(src);
  return w>0 ? powf(w,cam.use_custom_shading ? cam.fire_sharpness : 1.f) : 0;
}
template <class CamT>
D void integrateVolumeOcc(const CamT &cam, float4 s, float4 occ4, float ds_norm, float phase_boost,
                          F &rgb, float &T, F *em_out)
{
  const float cutoff = cam.use_custom_shading ? cam.density_min : 0.f;
  const float den = fmaxf(0.f, s.x - cutoff);
  const bool phys_bb = !cam.use_custom_shading ||
                       (cam.fire_color_mode == 0 && cam.fire_source != 0);
  const float fire = (cam.fire > 0.f) ? (cam.use_custom_shading ? reactionWeight(cam, s) : 1.f) : 0.f;
  // In Flame mode the reaction field controls the emitting fraction.
  // The node's Kelvin setting controls its color independently of coverage.
  const float kelvin = (cam.fire > 0.f) ? 1450.f * cam.temp * (phys_bb ? s.y : 1.f) : 0.f;
  const bool combustion = cam.use_custom_shading && cam.fire_source == 2 && phys_bb;
  const bool has_fire = fire > 1.e-4f && (!phys_bb || kelvin > 750.f);
  if (den <= 1.e-4f && !has_fire)
    return;

  /* Evaluate convex Beer-Lambert exponentials AFTER trilinear interpolation of smooth optical
   * depths (tau_sun, tau_ao, fire_inscatter, local_density): eliminates Jensen-inequality 1-voxel terrace
   * stripes and 1-voxel frosted rims while preserving vacuum {0,0,0,0} -> (vis=1, ao=1). */
  const float tau_s = fmaxf(0.f, occ4.x);
  const float tau_ao = fmaxf(0.f, occ4.y);
  const float fire_inscatter = fmaxf(0.f, occ4.z);
  const float vis_direct = expf(-tau_s);
  /* Scattering paths at decreasing optical depth. The second bounce
   * vanishes for absorbing soot, preventing a flat gray outer shell. */
  const float vis_ms = .7f * expf(-.45f * tau_s) + .3f * expf(-.12f * tau_s);
  const float amb_ao = expf(-tau_ao);

  // In luminous Flame mode the emitting particles absorb with the same
  // cross section (Kirchhoff). Scattering is due to smoke only.
  const bool luminous = !phys_bb && cam.fire_color_mode == 0;
  const float sigma_smoke = den * cam.density;
  const float sigma_e = luminous && has_fire ? 16.f * fire : 0.f;
  const float sigma_t = sigma_smoke + sigma_e;
  const float dtau = sigma_t * ds_norm;
  const float one_m_T = -expm1f(-dtau);

  F dL_smoke{};
  if (one_m_T > 1.e-6f) {
    const F alb = vec(cam.smoke);
    const float omega = sat(dp(alb, V(.2126f, .7152f, .0722f)));
    const float ms_gain = omega * (1.f + omega);
    const float key =
        (vis_direct * phase_boost + ms_gain * vis_ms) * (luminous ? .07957747f : .31830989f);
    const float ao_w = sat(cam.ao > 0.f ? cam.ao : .85f);
    const float ao_term = mix(1.f, .24f + .76f * amb_ao, ao_w);
    const F incoming = vec(cam.ambient) * ao_term + vec(cam.light) * key;
    F S_smoke = mul(alb, incoming);
    if (cam.scatter > 0.f && cam.fire > 0.f && fire_inscatter > 0.f) {
      const F glow = cam.use_custom_shading ? vec(cam.scatter_color) : V(1.f, .24f, .04f);
      S_smoke = S_smoke + glow * (cam.scatter * cam.fire * fire_inscatter * (1.f / 14.f));
    }
    dL_smoke = S_smoke * (one_m_T * (luminous ? sigma_smoke / sigma_t : 1.f));
  }

  F dL_em{};
  if (has_fire) {
    const F emission =
        (cam.use_custom_shading && cam.fire_color_mode == 1)
            ? sampleRamp(cam.fire_ramp, fire)
            : blackbody(combustion ? radiatingTemperature(kelvin, amb_ao * amb_ao) : kelvin);
    // Exposed soot filaments cool faster than a sheltered flame. Compare
    // interpolated densities (never a binary voxel mask) to keep thin hot
    // fissures visible and the opaque tips dark. Preserve artist color ramps.
    const float excess = fmaxf(0.f, den - occ4.w);
    const float escape = excess / (den + occ4.w + .001f);
    const bool ramp = cam.use_custom_shading && cam.fire_color_mode == 1;
    const float hot =
        cam.fire * (phys_bb ? fire * (1.f - escape) * (1.f - escape) : (ramp ? fire : 1.f));
    // Use the same flame opacity for absorption and emission.
    const F j_em = emission * (luminous ? sigma_e * cam.fire : hot * 16.f);
    const float em_w = (dtau > 1.e-4f) ? (one_m_T / sigma_t) : (ds_norm * (1.f - .5f * dtau));
    dL_em = j_em * em_w;
    if (em_out)
      *em_out = *em_out + dL_em * T;
  }

  rgb = rgb + (dL_smoke + dL_em) * T;
  T *= (1.f - one_m_T);
}
// A one-sided halo makes a trilinear gather local to one page. Include empty
// predecessors: even a sample at -0.5 can receive light from the first live page.
// Density is a separate plane for the long shadow rays. Copy original bits only.
struct OpticalTiles {
  int *map;
  unsigned *density;
  unsigned *emission;
  static constexpr int pitch = 736;
};
__global__ void indexOpticalTiles(Grid g, int *map, int capacity)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = g.m + 1;
  if (i >= m * m * m)
    return;
  const I p = decode(i, m) - P(1, 1, 1);
  bool present = false;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (g.page(p + P(k & 1, (k >> 1) & 1, k >> 2)) >= 0)
      present = true;
  }
  const int slot = present ? atomicAdd(map + m * m * m, 1) : -1;
  // Overflow is local to a tile and uses the original eight-corner sampler.
  map[i] = slot >= capacity ? -2 : slot;
  if (slot >= 0 && slot < capacity)
    map[m * m * m + 1 + slot] = i;
}

__global__ void packOpticalTiles(Grid g, const Cell *src, OpticalTiles tiles)
{
  const int slot = blockIdx.x;
  const int pages = (g.m + 1) * (g.m + 1) * (g.m + 1);
  if (slot >= tiles.map[pages])
    return;
  const I p = (decode(tiles.map[pages + 1 + slot], g.m + 1) - P(1, 1, 1)) * 8;
  __shared__ unsigned density[730];
  for (int i = threadIdx.x; i < 729; i += blockDim.x) {
    const int id = g.index(p + P(i % 9, i / 9 % 9, i / 81));
    const uint2 v = id < 0 ? uint2{} : src[id].s;
    const int j = slot * OpticalTiles::pitch + i;
    density[i] = v.x;
    if (tiles.emission)
      tiles.emission[j] = (v.x >> 16) | (v.y << 16);
  }
  if (threadIdx.x == 0)
    density[729] = 0;
  __syncthreads();
  // Only columns 0..7 are addressed. Each word carries both x taps.
  for (int i = threadIdx.x; i < 729; i += blockDim.x)
    tiles.density[slot * OpticalTiles::pitch + i] = (density[i] & 65535u) | (density[i + 1] << 16);
}

template<bool Fire>
D float4 opticalSample(Grid g, OpticalTiles tiles, const Cell *src, F p)
{
  const I b = floor3(p);
  const I tile = P((b.x >> 3) + 1, (b.y >> 3) + 1, (b.z >> 3) + 1);
  if (!inside(tile, g.m + 1))
    return {};
  const int slot = __ldg(tiles.map + linear(tile, g.m + 1));
  if (slot == -1)
    return {};
  if (slot < 0)
    return sampleMedium(g, src, p);
  const int base = slot * OpticalTiles::pitch + (b.x & 7) + 9 * (b.y & 7) + 81 * (b.z & 7);
  const F w = p - vec(b);
  float4 ab[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = base + 9 * (k & 1) + 81 * (k >> 1);
    const float2 d = __half22float2(unpack_pair(__ldg(tiles.density + i)));
    float2 a{}, b{};
    if constexpr (Fire) {
      a = __half22float2(unpack_pair(__ldg(tiles.emission + i)));
      b = __half22float2(unpack_pair(__ldg(tiles.emission + i + 1)));
    }
    ab[k] = mix(make_float4(d.x, a.x, a.y, 0.f), make_float4(d.y, b.x, b.y, 0.f), w.x);
  }
  return mix(mix(ab[0], ab[1], w.y), mix(ab[2], ab[3], w.y), w.z);
}

template<bool Tiled, bool DensityOnly = false>
__global__ void shade(Grid g, const uint2 *mask, const Cell *src, uint2 *light,
                      Camera cam, OpticalTiles tiles)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int b_idx = i >> 9;
  if (b_idx >= g.live())
    return;
  if (mask) {
    I b = g.origins[b_idx];
    I mb = P(b.x >> 2, b.y >> 2, b.z >> 2);
    uint2 bitsHere = mask[linear(mb, (g.m + 3) / 4)];
    unsigned bit = (b.x & 3) + 4 * (b.y & 3) + 16 * (b.z & 1);
    if (!(((b.z & 2) ? bitsHere.y : bitsHere.x) & (1u << bit))) {
      light[i] = {};
      return;
    }
  }
  const float cutoff = cam.use_custom_shading ? cam.density_min : 0.f;
  const F p = vec(g.coord(i)), sun = unit(vec(cam.sun));
  float tau = 0.f, distance = 0.f;
  if (cam.shadow > 0.f) {
    /* Integrate contact shadows at <=1 voxel, then grow the footprint
     * sublinearly. Stop only at the domain edge or negligible visibility. */
    for (int j = 0; j < 64; j++) {
      float step = fminf(9.f, .65f + .105f * distance);
      F x = p + sun * (distance + .5f * step);
      if (x.x < -1.f || x.y < -1.f || x.z < -1.f ||
          x.x > g.n || x.y > g.n || x.z > g.n)
        break;
      const float4 sample = Tiled ? opticalSample<false>(g, tiles, src, x) :
                                    sampleMedium(g, src, x);
      float d = fmaxf(0.f, sample.x - cutoff);
      tau += d * cam.shadow * step / float(g.n);
      distance += step;
      if (tau > 48.f)
        break;
    }
  }
  float ambient = 0.f, indirect = 0.f, local_density = 0.f;
  float radius = fmaxf(6.f, cam.radius * float(g.n));
  const bool do_fire = !DensityOnly && cam.scatter > 0.f && cam.fire > 0.f;
  const bool phys_bb = !cam.use_custom_shading ||
                       (cam.fire_color_mode == 0 && cam.fire_source != 0);
  for (int j = 0; j < 8; j++) {
    F ray = unit(rotate(V(j & 1 ? 1.f : -1.f, j & 2 ? 1.f : -1.f, j & 4 ? 1.f : -1.f)));
    float depth_ao = 0.f, depth_em = 0.f, prev_r = 0.f;
    for (int k = 0; k < 3; k++) {
      float r = fmaxf(1.5f * float(k + 1), (k == 0 ? .04f : (k == 1 ? .14f : .38f)) * radius);
      float dr = r - prev_r;
      prev_r = r;
      float4 q = Tiled ? opticalSample<!DensityOnly>(g, tiles, src, p + ray * r) :
                         sampleMedium(g, src, p + ray * r);
      // Reuse the near AO samples to estimate soot at a second scale.
      if (k < 2)
        local_density += fmaxf(0.f, q.x - cutoff) * (1.f / 16.f);
      float dtau = fmaxf(0.f, q.x - cutoff) * cam.density * dr / float(g.n);
      if (do_fire) {
        float em_lum = 0.f;
        if (phys_bb) {
          const float t = 1450.f * cam.temp * q.y;
          const bool combustion = cam.use_custom_shading && cam.fire_source == 2;
          F bb = blackbody(combustion ? radiatingTemperature(t, expf(-2.f * depth_ao)) : t);
          em_lum = fminf(4.f, dp(bb, V(.2126f, .7152f, .0722f)));
          if (cam.use_custom_shading)
            em_lum *= reactionWeight(cam, q);
        } else {
          em_lum = reactionWeight(cam, q);
        }
        indirect += em_lum * expf(-depth_em - .125f * dtau);
        depth_em += .25f * dtau;
      }
      depth_ao += .22f * dtau;
    }
    ambient += expf(-depth_ao);
  }
  ambient *= .125f;
  const float tau_ao = -logf(fmaxf(1.e-3f, sat(ambient)));
  light[i] = pack(make_float4(fminf(48.f, tau), fminf(16.f, tau_ao), fminf(64.f, indirect), local_density));
}
D float min3(F v) { return fminf(fminf(v.x, v.y), v.z); }
D float max3(F v) { return fmaxf(fmaxf(v.x, v.y), v.z); }
struct SharedImage {
  cudaExternalMemory_t memory{};
  cudaExternalSemaphore_t external_timeline{};
  cudaMipmappedArray_t mip{};
  cudaSurfaceObject_t surface{};
  int bits;
  ~SharedImage() {
    if (external_timeline)
      cudaDestroyExternalSemaphore(external_timeline);
    if (surface)
      cudaDestroySurfaceObject(surface);
    if (mip)
      cudaFreeMipmappedArray(mip);
    if (memory)
      cudaDestroyExternalMemory(memory);
  }
};
void *map_image(uint64_t handle, uint64_t bytes, const unsigned char *uuid, int w, int h,
                int bits, uint64_t timeline_handle) {
  std::lock_guard<std::mutex> guard(rt->lock);
  try {
    CHECK(cudaSetDevice(rt->device));
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, rt->device));
    if (memcmp(uuid, prop.uuid.bytes, 16) != 0)
      throw std::runtime_error("Vulkan CUDA UUID mismatch");
    auto img = std::make_unique<SharedImage>();
    img->bits = bits;
    cudaExternalSemaphoreHandleDesc sem{};
    sem.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
    sem.handle.win32.handle = reinterpret_cast<void *>(timeline_handle);
    CHECK(cudaImportExternalSemaphore(&img->external_timeline, &sem));
    cudaExternalMemoryHandleDesc desc{};
    desc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
    desc.handle.win32.handle = reinterpret_cast<void *>(handle);
    desc.size = bytes;
    desc.flags = cudaExternalMemoryDedicated;
    CHECK(cudaImportExternalMemory(&img->memory, &desc));
    cudaExternalMemoryMipmappedArrayDesc layout{};
    layout.formatDesc = cudaCreateChannelDesc(bits, bits, bits, bits, cudaChannelFormatKindFloat);
    layout.extent = make_cudaExtent(w, h, 0);
    layout.numLevels = 1;
    layout.flags = cudaArraySurfaceLoadStore | cudaArrayColorAttachment;
    CHECK(cudaExternalMemoryGetMappedMipmappedArray(&img->mip, img->memory, &layout));
    cudaResourceDesc surface{};
    surface.resType = cudaResourceTypeArray;
    CHECK(cudaGetMipmappedArrayLevel(&surface.res.array.array, img->mip, 0));
    CHECK(cudaCreateSurfaceObject(&img->surface, &surface));
    if (logging())
      fprintf(stderr, "[Interop] VK dedicated = %llu bits=%d\n", (unsigned long long)bytes, bits);
    return img.release();
  } catch (const std::exception &e) {
    fprintf(stderr, "[Interop] import failed: %s\n", e.what());
    cudaGetLastError();
    return nullptr;
  }
}
void unmap_image(void *address) {
  // Called by Vulkan retirement after the last consumer's timeline. No
  // solver lock: queued work must never depend on a discard-pool mutex.
  cudaSetDevice(rt->device);
  delete static_cast<SharedImage *>(address);
}
D void writeSurface(cudaSurfaceObject_t surface, int bits, int x, int y, float4 rgba) {
  if (bits == 16)
    surf2Dwrite(pack(rgba), surface, x * 8, y);
  else
    surf2Dwrite(rgba, surface, x * 16, y);
}
__global__ void lightMask(Grid g, const unsigned *occ, unsigned *mask) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= g.live())
    return;
  auto *u = occ + 8 * b;
  if (!(u[0] | u[1] | u[2] | u[3] | u[4] | u[5] | u[6] | u[7]))
    return;
  I p = g.origins[b];
  for (int j=0;j<27;j++) {
    I q = p + decode(j,3) - P(1,1,1);
    if (!inside(q,g.m)) continue;
    int bit=(q.x&3)+4*(q.y&3)+16*(q.z&3);
    int region=linear(P(q.x>>2,q.y>>2,q.z>>2),(g.m+3)/4);
    atomicOr(&mask[region*2+(bit>>5)],1u<<(bit&31));
  }
}
__global__ void raymarch(const uint2 *mask, Grid g, const uint2 *light, const Cell *src, Camera c,
                         float *color, float *alpha, float *emission, float time, float detail,
                         cudaTextureObject_t tex, cudaSurfaceObject_t surface, int bits) {
  int u = blockIdx.x * 16 + threadIdx.x, v = blockIdx.y * 8 + threadIdx.y;
  if (u >= c.w || v >= c.h)
    return;
  int id = v * c.w + u;
  if (!g.count || !g.live()) {
    if (surface)
      writeSurface(surface, bits, u, v, float4{});
    if (color) {
      if (c.slice)
        color[id] = 0;
      else
        reinterpret_cast<float4 *>(color)[id] = {};
    }
    if (alpha)
      alpha[id] = 0;
    if (emission) {
      if (c.slice)
        emission[id] = 0;
      else
        reinterpret_cast<float4 *>(emission)[id] = {};
    }
    return;
  }
  if (c.slice) {
    int i = g.index(P(u * g.n / c.w, v * g.n / c.h, min(g.n - 1, int(c.z * g.n))));
    float4 f = i < 0 ? float4{} : unpack(src[i].s);
    if (color)
      color[id] = f.x;
    if (alpha)
      alpha[id] = f.y;
    if (emission)
      emission[id] = f.z;
    return;
  }
  F o = vec(c.pos) * g.n;
  F d = unit(vec(c.forward) +
             (vec(c.right) * (2 * u + 1 - c.w) + vec(c.up) * (2 * v + 1 - c.h)) * (c.fov / c.h));
  F inv = V(1 / (fabsf(d.x) < 1e-7f ? 1.e-7f : d.x), 1 / (fabsf(d.y) < 1e-7f ? 1.e-7f : d.y),
            1 / (fabsf(d.z) < 1e-7f ? 1.e-7f : d.z));
  F low = mul(o * (-1), inv), high = mul(V(g.n, g.n, g.n) - o, inv);
  float t = fmaxf(0, max3(V(fminf(low.x, high.x), fminf(low.y, high.y), fminf(low.z, high.z))));
  float end = min3(V(fmaxf(low.x, high.x), fmaxf(low.y, high.y), fmaxf(low.z, high.z)));
  F rgb{}, em{};
  float T = 1.f;
  const float inv_n = 1.f / float(g.n);
  float step = fminf(.55f, fmaxf(.32f, float(g.n) / fmaxf(16.f, c.steps * 2.2f)));
  float jitter = jitter2d(u, v);
  float t_base = t + jitter * step + .0001f;
  t = t_base;
  float cos_theta = dp(d, unit(vec(c.sun)));
  const float hg_g = 0.25f;
  float hg_denom = 1.f + hg_g * hg_g - 2.f * hg_g * cos_theta;
  float hg_val = (1.f - hg_g * hg_g) / (hg_denom * sqrtf(fmaxf(hg_denom, 1.e-4f)));
  float phase_boost = mix(1.f, fminf(1.35f, fmaxf(0.85f, hg_val)), 0.35f);
  const float cutoff = c.use_custom_shading ? c.density_min : 0.f;
  while (t < end && T > .005f) {
    F a = o + d * t;
    I b = tile(floor3(a));
    I mb = P(b.x >> 2, b.y >> 2, b.z >> 2);
    bool in = inside(b, g.m);
    uint2 bitsHere = in ? mask[linear(mb, (g.m + 3) / 4)] : uint2{};
    if (in && !(bitsHere.x | bitsHere.y)) {
      F edge = vec((mb + P(d.x > 0, d.y > 0, d.z > 0)) * 32);
      float t_skip = t + fmaxf(.02f, min3(mul(edge - a, inv)) + .0005f);
      float k = ceilf(fmaxf(0.f, (t_skip - t_base) / step));
      t = t_base + k * step;
      continue;
    }
    unsigned bit = (b.x & 3) + 4 * (b.y & 3) + 16 * (b.z & 1);
    if (!(((b.z & 2) ? bitsHere.y : bitsHere.x) & (1u << bit))) {
      F edge = vec((b + P(d.x > 0, d.y > 0, d.z > 0)) * 8);
      float t_skip = t + fmaxf(.02f, min3(mul(edge - a, inv)) + .0005f);
      float k = ceilf(fmaxf(0.f, (t_skip - t_base) / step));
      t = t_base + k * step;
      continue;
    }
    float ds = fminf(step, end - t);
    if (ds > 0.f) {
      F q_mid = o + d * (t + .5f * ds) - V(.5f, .5f, .5f);
      F warp{};
      if (detail > 0.f && c.legacy) {
        F rest = q_mid + V(.38f * time, -time * 7.f, 0);
        warp = (noiseAt(tex, rest * .183f + V(.1f * time, 0, -.39f * time)) * 1.35f +
                noiseAt(tex, rotate(rest) * .407f + V(7, time * .6f, 19)) * .69f) *
               (1.23f * detail);
      }
      float4 s_mid = sampleMedium(g, src, q_mid + warp);
      float dtau_est = fmaxf(0.f, s_mid.x - cutoff) * c.density * (ds * inv_n);
      if (dtau_est > .25f) {
        int n_sub = min(4, int(ceilf(dtau_est * 4.f)));
        float ds_sub = ds / float(n_sub);
        for (int ks = 0; ks < n_sub && T > .005f; ++ks) {
          F qs = o + d * (t + (float(ks) + .5f) * ds_sub) - V(.5f, .5f, .5f) + warp;
          float4 ss = sampleMedium(g, src, qs);
          float4 occ4 = samplePacked(g, light, qs);
          integrateVolumeOcc(c, ss, occ4, ds_sub * inv_n, phase_boost, rgb, T,
                             emission ? &em : nullptr);
        }
      } else if (s_mid.x > cutoff + 1.e-4f || s_mid.y > 1.e-3f || s_mid.z > 1.e-4f) {
        float4 occ4 = samplePacked(g, light, q_mid + warp);
        integrateVolumeOcc(c, s_mid, occ4, ds * inv_n, phase_boost, rgb, T,
                           emission ? &em : nullptr);
      }
    }
    t += step;
  }
  if (surface)
    writeSurface(surface, bits, u, v, Q(rgb, 1 - T));
  if (color)
    reinterpret_cast<float4 *>(color)[id] = Q(rgb, 1 - T);
  if (alpha)
    alpha[id] = 1 - T;
  if (emission)
    reinterpret_cast<float4 *>(emission)[id] = Q(em, 1 - T);
}
static uint64_t hashShadeParams(const Camera &c) {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](const void *ptr, size_t n) {
    const uint8_t *p = static_cast<const uint8_t *>(ptr);
    for (size_t i = 0; i < n; ++i)
      h = (h ^ uint64_t(p[i])) * 1099511628211ULL;
  };
  mix(&c.legacy, sizeof(c.legacy));
  mix(c.sun, sizeof(c.sun));
  mix(c.light, sizeof(c.light));
  mix(c.ambient, sizeof(c.ambient));
  mix(c.smoke, sizeof(c.smoke));
  mix(&c.shadow, sizeof(c.shadow));
  mix(&c.density, sizeof(c.density));
  mix(&c.fire, sizeof(c.fire));
  mix(&c.temp, sizeof(c.temp));
  mix(&c.scatter, sizeof(c.scatter));
  mix(&c.radius, sizeof(c.radius));
  mix(&c.ao, sizeof(c.ao));
  mix(&c.use_custom_shading, sizeof(c.use_custom_shading));
  if (c.use_custom_shading) {
    mix(&c.fire_source, sizeof(c.fire_source));
    mix(&c.fire_color_mode, sizeof(c.fire_color_mode));
    mix(&c.density_min, sizeof(c.density_min));
    mix(&c.density_max, sizeof(c.density_max));
    mix(&c.fire_min, sizeof(c.fire_min));
    mix(&c.fire_max, sizeof(c.fire_max));
    mix(&c.fire_sharpness, sizeof(c.fire_sharpness));
    mix(c.scatter_color, sizeof(c.scatter_color));
    if (c.fire_color_mode == 1)
      mix(c.fire_ramp, sizeof(c.fire_ramp));
  }
  return h ? h : 1ULL;
}
static void ensureShaded(const Volume &v, const Camera &cam, cudaStream_t stream,
                         const unsigned *&out_mask, const uint2 *&out_lit) {
  const auto &g = v.g;
  if (!g.count) {
    out_mask = nullptr;
    out_lit = nullptr;
    return;
  }
  const uint64_t sh = hashShadeParams(cam);
  if (v.uid != 0 && rt->lit_cache_uid == v.uid && rt->lit_cache_hash == sh &&
      rt->lit_cache_ptr != nullptr && rt->mask_cache_ptr != nullptr) {
    out_mask = rt->mask_cache_ptr;
    out_lit = rt->lit_cache_ptr;
    return;
  }
  const int m = (g.m + 3) / 4;
  const size_t mask_elems = size_t(m) * m * m * 2;
  const size_t lit_elems = size_t(g.count) * 512;
  if (mask_elems > rt->mask_cache_cap) {
    if (rt->mask_cache_ptr)
      cudaFreeAsync(rt->mask_cache_ptr, stream);
    CHECK(cudaMallocFromPoolAsync((void **)&rt->mask_cache_ptr, mask_elems * sizeof(unsigned),
                                  rt->pool, stream));
    rt->mask_cache_cap = mask_elems;
  }
  if (lit_elems > rt->lit_cache_cap) {
    if (rt->lit_cache_ptr)
      cudaFreeAsync(rt->lit_cache_ptr, stream);
    CHECK(cudaMallocFromPoolAsync((void **)&rt->lit_cache_ptr, lit_elems * sizeof(uint2), rt->pool,
                                  stream));
    rt->lit_cache_cap = lit_elems;
  }
  if (v.uid == 0 || rt->lit_cache_uid != v.uid) {
    CHECK(cudaMemsetAsync(rt->mask_cache_ptr, 0, mask_elems * sizeof(unsigned), stream));
    lightMask<<<(g.count + 127) / 128, 128, 0, stream>>>(g, v.occupancy.ptr, rt->mask_cache_ptr);
  }
  const auto *mask = reinterpret_cast<const uint2 *>(rt->mask_cache_ptr);
  // Borrow released solve scratch only for the lighting pass. Bound the
  // memory and page-table work for widely separated or very large domains.
  // An optional allocation must not prevent rendering on low-memory GPUs.
  const size_t side = size_t(g.m) + 1;
  const size_t pages = side * side * side;
  const size_t capacity = std::min(pages, size_t(v.livePages) * 5 / 4 + 64);
  const size_t samples = capacity * OpticalTiles::pitch;
  // blackbody() returns exactly zero through 750 K. Trilinear interpolation
  // of nonnegative stored temperatures cannot exceed their maximum apart
  // from roundoff. Leave a full kelvin of margin for the three float mixes
  // and radiatingTemperature (which can only cool). Unknown maxima, ramps
  // and fixed-temperature flame shading always keep the full path.
  const bool thermal = !cam.use_custom_shading ||
                       (cam.fire_color_mode == 0 && cam.fire_source != 0);
  const bool cold = thermal && v.maxTemperature >= 0.f && cam.temp >= 0.f && cam.temp <= 4.f &&
                    1450.f * cam.temp * v.maxTemperature < 749.f;
  const bool density_only = cold || cam.fire <= 0.f || cam.scatter <= 0.f;
  const size_t words = pages + 1 + capacity + samples * (density_only ? 1 : 2);
  Buf<unsigned> temp;
  if (v.livePages >= 256 && pages <= size_t(v.livePages) * 128 &&
      words <= (64u << 20) && stream == rt->stream) {
    const cudaError_t err = cudaMallocFromPoolAsync(
        reinterpret_cast<void **>(&temp.ptr), words * sizeof(unsigned), rt->pool, stream);
    if (err == cudaErrorMemoryAllocation) {
      temp.ptr = nullptr;
      cudaGetLastError();
    }
    else {
      CHECK(err);
      temp.bytes = words * sizeof(unsigned);
      rt->allocated += temp.bytes;
      rt->peak = std::max(rt->peak, rt->allocated);
    }
  }
  if (temp.ptr) {
    OpticalTiles tiles{reinterpret_cast<int *>(temp.ptr),
                       temp.ptr + pages + 1 + capacity,
                       density_only ? nullptr : temp.ptr + pages + 1 + capacity + samples};
    CHECK(cudaMemsetAsync(tiles.map + pages, 0, sizeof(int), stream));
    indexOpticalTiles<<<(pages + 127) / 128, 128, 0, stream>>>(g, tiles.map, int(capacity));
    packOpticalTiles<<<capacity, 256, 0, stream>>>(g, v.data.ptr, tiles);
    if (density_only) {
      shade<true, true><<<g.count * 2, 256, 0, stream>>>(
          g, mask, v.data.ptr, rt->lit_cache_ptr, cam, tiles);
    }
    else {
      shade<true><<<g.count * 2, 256, 0, stream>>>(g, mask, v.data.ptr, rt->lit_cache_ptr, cam, tiles);
    }
  }
  else {
    shade<false><<<g.count * 2, 256, 0, stream>>>(g, mask, v.data.ptr, rt->lit_cache_ptr, cam, {});
  }
  rt->lit_cache_uid = v.uid;
  rt->lit_cache_hash = sh;
  out_mask = rt->mask_cache_ptr;
  out_lit = rt->lit_cache_ptr;
}
int draw(const void *handle, const Camera *args, float *color, float *alpha, float *emission,
         void *mapped, uint64_t ready) {
  auto *img = static_cast<SharedImage *>(mapped);
  std::lock_guard<std::mutex> guard(rt->lock);
  try {
    CHECK(cudaSetDevice(rt->device));
    auto start = Clock::now();
    auto &v = *static_cast<const Volume *>(handle);
    auto g = v.g;
    auto c = *args;
    auto stream = rt->stream;
    size_t pixels = size_t(c.w) * c.h;
    Buf<float> col, a, em;
    const unsigned *mask_ptr = nullptr;
    const uint2 *lit_ptr = nullptr;
    if (color)
      col.alloc(pixels * (c.slice ? 1 : 4));
    if (alpha)
      a.alloc(pixels);
    if (emission)
      em.alloc(pixels * (c.slice ? 1 : 4));
    if (!c.slice && g.count) {
      ensureShaded(v, c, stream, mask_ptr, lit_ptr);
    }
    if (img) {
      cudaExternalSemaphoreWaitParams wait{};
      wait.params.fence.value = ready;
      CHECK(cudaWaitExternalSemaphoresAsync(&img->external_timeline, &wait, 1, stream));
    }
    raymarch<<<dim3((c.w + 15) / 16, (c.h + 7) / 8), dim3(16, 8), 0, stream>>>(
        reinterpret_cast<const uint2 *>(mask_ptr), g, lit_ptr, v.data.ptr, c, col.ptr, a.ptr,
        em.ptr, v.frame / 24.f, v.detail, rt->noiseTex, img ? img->surface : 0,
        img ? img->bits : 0);
    CHECK(cudaGetLastError());
    if (img) {
      cudaExternalSemaphoreSignalParams signal{};
      signal.params.fence.value = ready + 1;
      CHECK(cudaSignalExternalSemaphoresAsync(&img->external_timeline, &signal, 1, stream));
      if (logging()) {
        fprintf(stderr,"[Timeline] frame=%d wait=%llu signal=%llu host_wait=0\n", v.frame,
                (unsigned long long)ready, (unsigned long long)(ready + 1));
      }
    }
    if (color)
      CHECK(cudaMemcpyAsync(color, col.ptr, col.bytes, cudaMemcpyDeviceToHost, stream));
    if (alpha)
      CHECK(cudaMemcpyAsync(alpha, a.ptr, a.bytes, cudaMemcpyDeviceToHost, stream));
    if (emission)
      CHECK(cudaMemcpyAsync(emission, em.ptr, em.bytes, cudaMemcpyDeviceToHost, stream));
    if (color || alpha || emission)
      CHECK(cudaStreamSynchronize(stream));
    if (logging())
      fprintf(stderr, "[PoolDraw] f=%d ms=%.3f light=%zu image=%zu direct=%d\n", v.frame,
              took(start), size_t(v.debugPages) * 4096, col.bytes + a.bytes + em.bytes,
              int(img != nullptr));
    return 1;
  } catch (const std::exception &ex) {
    // Error recovery only: no wait was submitted to Vulkan.
    if (img) cudaStreamSynchronize(rt->stream);
    fprintf(stderr, "[Pool] draw error: %s\n", ex.what());
    return 0;
  }
}
/* --------------------------------------------------------------------
 * Direct GPU sparse brick ingestion from Geometry Nodes Pyro (zero CPU/VDB).
 * -------------------------------------------------------------------- */
D F mulMat4Point(const float *m, F p) {
  return V(m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
           m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
           m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]);
}
D F mulMat4Dir(const float *m, F p) {
  return V(m[0] * p.x + m[4] * p.y + m[8] * p.z,
           m[1] * p.x + m[5] * p.y + m[9] * p.z,
           m[2] * p.x + m[6] * p.y + m[10] * p.z);
}
__global__ void k_ingest_build_src_map(const int32_t *coords, int count, I tmin, I tdim,
                                       int *src_map) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  int tx = coords[i * 3 + 0] - tmin.x;
  int ty = coords[i * 3 + 1] - tmin.y;
  int tz = coords[i * 3 + 2] - tmin.z;
  if (unsigned(tx) < unsigned(tdim.x) && unsigned(ty) < unsigned(tdim.y) &&
      unsigned(tz) < unsigned(tdim.z)) {
    src_map[(tz * tdim.y + ty) * tdim.x + tx] = i + 1;
  }
}
__global__ void k_ingest_mark_dst(Ingest in, Grid g) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= in.count)
    return;
  int tx = in.coords[i * 3 + 0];
  int ty = in.coords[i * 3 + 1];
  int tz = in.coords[i * 3 + 2];
  F bmin = V(1e30f, 1e30f, 1e30f);
  F bmax = V(-1e30f, -1e30f, -1e30f);
  for (int cz = 0; cz < 2; ++cz) {
    for (int cy = 0; cy < 2; ++cy) {
      for (int cx = 0; cx < 2; ++cx) {
        F pl = V(in.origin[0] + (tx * 8 + cx * 8) * in.dx,
                 in.origin[1] + (ty * 8 + cy * 8) * in.dx,
                 in.origin[2] + (tz * 8 + cz * 8) * in.dx);
        F pw = mulMat4Point(in.ob_to_world, pl);
        F pg = in.convert_z_up ? V(pw.x, pw.z, -pw.y) : pw;
        F gn = V(0.5f, 0.5f, 0.5f) + (pg - vec(in.gcent)) * in.scale_to_gte;
        bmin = V(fminf(bmin.x, gn.x), fminf(bmin.y, gn.y), fminf(bmin.z, gn.z));
        bmax = V(fmaxf(bmax.x, gn.x), fmaxf(bmax.y, gn.y), fmaxf(bmax.z, gn.z));
      }
    }
  }
  int x0 = max(0, int(floorf(bmin.x * g.n)) - 1) >> 3;
  int y0 = max(0, int(floorf(bmin.y * g.n)) - 1) >> 3;
  int z0 = max(0, int(floorf(bmin.z * g.n)) - 1) >> 3;
  int x1 = min(g.n - 1, int(ceilf(bmax.x * g.n)) + 1) >> 3;
  int y1 = min(g.n - 1, int(ceilf(bmax.y * g.n)) + 1) >> 3;
  int z1 = min(g.n - 1, int(ceilf(bmax.z * g.n)) + 1) >> 3;
  for (int bz = z0; bz <= z1; ++bz) {
    for (int by = y0; by <= y1; ++by) {
      for (int bx = x0; bx <= x1; ++bx) {
        g.map[linear(P(bx, by, bz), g.m)] = 1;
      }
    }
  }
}
D float sampleSrcScalar(const float *arr, const int *src_map, I tmin, I tdim, F gc) {
  if (!arr)
    return 0.f;
  int x0 = int(floorf(gc.x));
  int y0 = int(floorf(gc.y));
  int z0 = int(floorf(gc.z));
  float fx = gc.x - x0, fy = gc.y - y0, fz = gc.z - z0;
  auto at = [&](int x, int y, int z) -> float {
    int tx = (x >> 3) - tmin.x;
    int ty = (y >> 3) - tmin.y;
    int tz = (z >> 3) - tmin.z;
    if (unsigned(tx) >= unsigned(tdim.x) || unsigned(ty) >= unsigned(tdim.y) ||
        unsigned(tz) >= unsigned(tdim.z))
      return 0.f;
    int slot = src_map[(tz * tdim.y + ty) * tdim.x + tx] - 1;
    if (slot < 0)
      return 0.f;
    int loc = ((z & 7) << 6) | ((y & 7) << 3) | (x & 7);
    return arr[(size_t(slot) << 9) + loc];
  };
  float c00 = mix(at(x0, y0, z0), at(x0 + 1, y0, z0), fx);
  float c10 = mix(at(x0, y0 + 1, z0), at(x0 + 1, y0 + 1, z0), fx);
  float c01 = mix(at(x0, y0, z0 + 1), at(x0 + 1, y0, z0 + 1), fx);
  float c11 = mix(at(x0, y0 + 1, z0 + 1), at(x0 + 1, y0 + 1, z0 + 1), fx);
  return mix(mix(c00, c10, fy), mix(c01, c11, fy), fz);
}
__global__ void k_ingest_sample_bricks(Ingest in, Grid g, const int *src_map, I tmin, I tdim,
                                       Cell *dst, unsigned *occ) {
  int b = blockIdx.x;
  if (b >= g.count)
    return;
  I orig = g.origins[b] * 8;
  float inv_n = 1.f / float(g.n);
  float inv_scale = 1.f / fmaxf(in.scale_to_gte, 1e-7f);
  float inv_dx = 1.f / fmaxf(in.dx, 1e-7f);
  __shared__ unsigned s_occ[8];
  if (threadIdx.x < 8)
    s_occ[threadIdx.x] = 0u;
  __syncthreads();
  for (int loc = threadIdx.x; loc < 512; loc += blockDim.x) {
    int lx = loc & 7, ly = (loc >> 3) & 7, lz = loc >> 6;
    F gn = V((orig.x + lx + 0.5f) * inv_n, (orig.y + ly + 0.5f) * inv_n,
             (orig.z + lz + 0.5f) * inv_n);
    F pg = vec(in.gcent) + (gn - V(0.5f, 0.5f, 0.5f)) * inv_scale;
    F pw = in.convert_z_up ? V(pg.x, -pg.z, pg.y) : pg;
    F pl = mulMat4Point(in.world_to_ob, pw);
    F gc = V((pl.x - in.origin[0]) * inv_dx - 0.5f,
             (pl.y - in.origin[1]) * inv_dx - 0.5f,
             (pl.z - in.origin[2]) * inv_dx - 0.5f);
    float d = fmaxf(0.f, sampleSrcScalar(in.density, src_map, tmin, tdim, gc) * in.dens_scale);
    float t = fmaxf(0.f, sampleSrcScalar(in.temperature, src_map, tmin, tdim, gc) * in.temp_scale);
    float fl = fmaxf(0.f, sampleSrcScalar(in.flame, src_map, tmin, tdim, gc) * in.flame_scale);
    F vel{};
    if (in.vx && in.vy && in.vz) {
      F vl = V(sampleSrcScalar(in.vx, src_map, tmin, tdim, gc),
               sampleSrcScalar(in.vy, src_map, tmin, tdim, gc),
               sampleSrcScalar(in.vz, src_map, tmin, tdim, gc));
      F vw = mulMat4Dir(in.ob_to_world, vl);
      F vg = in.convert_z_up ? V(vw.x, vw.z, -vw.y) : vw;
      vel = vg * in.scale_to_gte;
    }
    dst[(size_t(b) << 9) + loc] = put({make_float4(d, t, fl, 0.f), Q(vel, 0.f)});
    if (d > 1e-4f || t > 1e-4f || fl > 1e-4f) {
      atomicOr(&s_occ[loc >> 6], 1u << ((loc >> 1) & 31));
    }
  }
  __syncthreads();
  if (threadIdx.x < 8)
    occ[b * 8 + threadIdx.x] = s_occ[threadIdx.x];
}
void *ingest(const Ingest *args) {
  if (!args || args->count <= 0 || args->resolution < 16)
    return nullptr;
  std::lock_guard<std::mutex> guard(rt->lock);
  try {
    CHECK(cudaSetDevice(rt->device));
    auto start = Clock::now();
    Ingest in = *args;
    auto stream = rt->stream;
    auto result = std::make_unique<Volume>();
    result->uid = rt->next_vol_uid.fetch_add(1, std::memory_order_relaxed);
    result->detail = 0.f;
    result->frame = 0;
    int n = in.resolution;
    int m = (n + 7) / 8;
    int total = m * m * m;
    result->map.alloc(total, true);
    result->deviceCount.alloc(1, true);
    Grid g{};
    g.n = n;
    g.m = m;
    g.ground = 0;
    g.walls = 0;
    g.active = result->deviceCount.ptr;
    g.map = result->map.ptr;
    k_ingest_mark_dst<<<(in.count + 255) / 256, 256, 0, stream>>>(in, g);
    compact<<<(total + 255) / 256, 256, 0, stream>>>(g, result->deviceCount.ptr);
    int dst_count = 0;
    CHECK(cudaMemcpyAsync(&dst_count, result->deviceCount.ptr, sizeof(int), cudaMemcpyDeviceToHost,
                          stream));
    CHECK(cudaStreamSynchronize(stream));
    if (dst_count <= 0) {
      result->livePages = 0;
      result->g = g;
      return result.release();
    }
    g.count = dst_count;
    result->livePages = dst_count;
    result->debugPages = dst_count;
    result->list.alloc(dst_count);
    result->origins.alloc(dst_count);
    result->adj.alloc(size_t(dst_count) * 6);
    result->data.alloc(size_t(dst_count) * 512);
    result->occupancy.alloc(size_t(dst_count) * 8, true);
    g.list = result->list.ptr;
    g.origins = result->origins.ptr;
    g.adj = result->adj.ptr;
    invert<<<(total + 255) / 256, 256, 0, stream>>>(g);
    adjacency<<<(dst_count + 255) / 256, 256, 0, stream>>>(g);

    auto fdiv8 = [](int v) { return v >= 0 ? (v / 8) : ((v - 7) / 8); };
    I tmin = P(fdiv8(in.bounds[0]) - 2, fdiv8(in.bounds[1]) - 2, fdiv8(in.bounds[2]) - 2);
    I tmax = P(fdiv8(in.bounds[3]) + 2, fdiv8(in.bounds[4]) + 2, fdiv8(in.bounds[5]) + 2);
    I tdim = P(max(1, tmax.x - tmin.x + 1), max(1, tmax.y - tmin.y + 1),
               max(1, tmax.z - tmin.z + 1));
    size_t src_slots = size_t(tdim.x) * tdim.y * tdim.z;
    if (src_slots > (1ULL << 22))
      return nullptr;
    Buf<int> src_map;
    src_map.alloc(src_slots, true);
    k_ingest_build_src_map<<<(in.count + 255) / 256, 256, 0, stream>>>(
        in.coords, in.count, tmin, tdim, src_map.ptr);
    k_ingest_sample_bricks<<<dst_count, 256, 0, stream>>>(
        in, g, src_map.ptr, tmin, tdim, result->data.ptr, result->occupancy.ptr);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(stream));
    result->g = g;
    if (logging()) {
      fprintf(stderr, "[PoolIngest] src=%d dst=%d res=%d ms=%.3f\n", in.count, dst_count, n,
              took(start));
    }
    return result.release();
  } catch (const std::exception &ex) {
    fprintf(stderr, "[Pool] ingest error: %s\n", ex.what());
    return nullptr;
  }
}
struct SharedDepth {
  cudaExternalMemory_t memory{};
  cudaMipmappedArray_t mip{};
  cudaSurfaceObject_t surface{};
  ~SharedDepth() {
    if (surface)
      cudaDestroySurfaceObject(surface);
    if (mip)
      cudaFreeMipmappedArray(mip);
    if (memory)
      cudaDestroyExternalMemory(memory);
  }
};
void *map_depth(uint64_t handle, uint64_t bytes, const unsigned char *uuid, int w, int h) {
  std::lock_guard<std::mutex> guard(rt->lock);
  try {
    CHECK(cudaSetDevice(rt->device));
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, rt->device));
    if (memcmp(uuid, prop.uuid.bytes, 16) != 0)
      throw std::runtime_error("Vulkan CUDA UUID mismatch (depth)");
    auto dep = std::make_unique<SharedDepth>();
    cudaExternalMemoryHandleDesc desc{};
    desc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
    desc.handle.win32.handle = reinterpret_cast<void *>(handle);
    desc.size = bytes;
    desc.flags = cudaExternalMemoryDedicated;
    CHECK(cudaImportExternalMemory(&dep->memory, &desc));
    cudaExternalMemoryMipmappedArrayDesc layout{};
    layout.formatDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
    layout.extent = make_cudaExtent(w, h, 0);
    layout.numLevels = 1;
    layout.flags = cudaArraySurfaceLoadStore | cudaArrayColorAttachment;
    CHECK(cudaExternalMemoryGetMappedMipmappedArray(&dep->mip, dep->memory, &layout));
    cudaResourceDesc surface{};
    surface.resType = cudaResourceTypeArray;
    CHECK(cudaGetMipmappedArrayLevel(&surface.res.array.array, dep->mip, 0));
    CHECK(cudaCreateSurfaceObject(&dep->surface, &surface));
    return dep.release();
  } catch (const std::exception &e) {
    fprintf(stderr, "[Interop] depth import failed: %s\n", e.what());
    cudaGetLastError();
    return nullptr;
  }
}
void unmap_depth(void *address) {
  cudaSetDevice(rt->device);
  delete static_cast<SharedDepth *>(address);
}
D F unprojectNdc(const float *m, float nx, float ny, float nz) {
  float x = m[0] * nx + m[4] * ny + m[8] * nz + m[12];
  float y = m[1] * nx + m[5] * ny + m[9] * nz + m[13];
  float z = m[2] * nx + m[6] * ny + m[10] * nz + m[14];
  float w = m[3] * nx + m[7] * ny + m[11] * nz + m[15];
  float iw = 1.f / (fabsf(w) < 1e-7f ? (w < 0.f ? -1e-7f : 1e-7f) : w);
  return V(x * iw, y * iw, z * iw);
}
// Both fields use the same trilinear donor addresses, including across sparse boundaries.
template<bool Light>
D float4 sampleRayField(const Cell *src, const uint2 *light, const int ids[8], F w)
{
  float4 ab[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    auto read = [&](int i) {
      const int j = max(0, i);
      const uint2 value = Light ? __ldg(light + j) : __ldg(&src[j].s);
      return i < 0 ? float4{} : unpack(value);
    };
    ab[k] = mix(read(ids[k * 2]), read(ids[k * 2 + 1]), w.x);
  }
  return mix(mix(ab[0], ab[1], w.y), mix(ab[2], ab[3], w.y), w.z);
}

__global__ void raymarch3d(const uint2 *mask, Grid g, const uint2 *light, const Cell *src,
                           Camera3D c, float *cpu_rgba, cudaSurfaceObject_t surface, int bits,
                           cudaSurfaceObject_t depth_surface) {
  int u = blockIdx.x * 16 + threadIdx.x, v = blockIdx.y * 8 + threadIdx.y;
  if (u >= c.w || v >= c.h)
    return;
  int id = v * c.w + u;
  const float empty_a = c.alpha_is_transmittance ? 1.f : 0.f;
  if (!g.count || !g.live() || !src) {
    if (surface)
      writeSurface(surface, bits, u, v, make_float4(0.f, 0.f, 0.f, empty_a));
    if (cpu_rgba)
      reinterpret_cast<float4 *>(cpu_rgba)[id] = make_float4(0.f, 0.f, 0.f, empty_a);
    return;
  }
  float nx = (2.f * u + 1.f) / float(c.w) - 1.f;
  float ny = (2.f * v + 1.f) / float(c.h) - 1.f;
  F p_near = unprojectNdc(c.ndc_to_domain, nx, ny, -1.f) * float(g.n);
  F p_far = unprojectNdc(c.ndc_to_domain, nx, ny, 1.f) * float(g.n);
  F o = p_near;
  F ray_vec = p_far - p_near;
  float ray_len = len(ray_vec);
  if (ray_len < 1e-6f) {
    if (surface)
      writeSurface(surface, bits, u, v, make_float4(0.f, 0.f, 0.f, empty_a));
    if (cpu_rgba)
      reinterpret_cast<float4 *>(cpu_rgba)[id] = make_float4(0.f, 0.f, 0.f, empty_a);
    return;
  }
  F d = ray_vec * (1.f / ray_len);
  F inv = V(1.f / (fabsf(d.x) < 1e-7f ? (d.x < 0.f ? -1e-7f : 1e-7f) : d.x),
            1.f / (fabsf(d.y) < 1e-7f ? (d.y < 0.f ? -1e-7f : 1e-7f) : d.y),
            1.f / (fabsf(d.z) < 1e-7f ? (d.z < 0.f ? -1e-7f : 1e-7f) : d.z));
  F low = mul(o * (-1.f), inv), high = mul(V(g.n, g.n, g.n) - o, inv);
  float t = fmaxf(0.f, max3(V(fminf(low.x, high.x), fminf(low.y, high.y), fminf(low.z, high.z))));
  float end = min3(V(fmaxf(low.x, high.x), fmaxf(low.y, high.y), fmaxf(low.z, high.z)));
  if (depth_surface) {
    const bool rev_z = (c.legacy & 2) != 0;
    float z_raw = rev_z ? 0.f : 1.f;
    surf2Dread(&z_raw, depth_surface, u * 4, v);
    const bool has_hit = rev_z ? (z_raw > 1.0e-7f) : (z_raw < 0.9999999f);
    if (has_hit) {
      const float nz = rev_z ? (1.f - 2.f * z_raw) : (2.f * z_raw - 1.f);
      const float mx = c.ndc_to_domain[0] * nx + c.ndc_to_domain[4] * ny +
                       c.ndc_to_domain[8] * nz + c.ndc_to_domain[12];
      const float my = c.ndc_to_domain[1] * nx + c.ndc_to_domain[5] * ny +
                       c.ndc_to_domain[9] * nz + c.ndc_to_domain[13];
      const float mz = c.ndc_to_domain[2] * nx + c.ndc_to_domain[6] * ny +
                       c.ndc_to_domain[10] * nz + c.ndc_to_domain[14];
      const float mw = c.ndc_to_domain[3] * nx + c.ndc_to_domain[7] * ny +
                       c.ndc_to_domain[11] * nz + c.ndc_to_domain[15];
      const float iw = 1.f / (fabsf(mw) < 1e-7f ? (mw < 0.f ? -1e-7f : 1e-7f) : mw);
      F p_hit = V(mx * iw * float(g.n), my * iw * float(g.n), mz * iw * float(g.n));
      float t_scene = dp(p_hit - o, d);
      end = fminf(end, fmaxf(0.f, t_scene));
    }
  }
  F rgb{};
  float T = 1.f;
  const float inv_n = 1.f / float(g.n);
  /* Fine <= 0.45-voxel step size + isotropic 2D PCG/Wang hash phase preserved across empty-brick
   * skips + adaptive sub-stepping when dtau > 0.25: eliminates slice-banding and Mach rings. */
  float step = fminf(.45f, fmaxf(.28f, float(g.n) / fmaxf(24.f, c.steps * 2.5f)));
  float jitter = jitter2d(u, v);
  float t_base = t + jitter * step + .0001f;
  t = t_base;
  /* Henyey-Greenstein forward-scattering boost applied strictly to direct sun vis_direct. */
  float cos_theta = dp(d, unit(vec(c.sun)));
  const float hg_g = 0.25f;
  float hg_denom = 1.f + hg_g * hg_g - 2.f * hg_g * cos_theta;
  float hg_val = (1.f - hg_g * hg_g) / (hg_denom * sqrtf(fmaxf(hg_denom, 1.e-4f)));
  float phase_boost = mix(1.f, fminf(1.38f, fmaxf(0.82f, hg_val)), 0.38f);
  const float cutoff = c.use_custom_shading ? c.density_min : 0.f;
  while (t < end && T > .004f) {
    F a = o + d * t;
    I b = tile(floor3(a));
    I mb = P(b.x >> 2, b.y >> 2, b.z >> 2);
    bool in = inside(b, g.m);
    uint2 bitsHere = in ? mask[linear(mb, (g.m + 3) / 4)] : uint2{};
    if (in && !(bitsHere.x | bitsHere.y)) {
      F edge = vec((mb + P(d.x > 0, d.y > 0, d.z > 0)) * 32);
      float t_skip = t + fmaxf(.02f, min3(mul(edge - a, inv)) + .0005f);
      float k = ceilf(fmaxf(0.f, (t_skip - t_base) / step));
      t = t_base + k * step;
      continue;
    }
    unsigned bit = (b.x & 3) + 4 * (b.y & 3) + 16 * (b.z & 1);
    if (!(((b.z & 2) ? bitsHere.y : bitsHere.x) & (1u << bit))) {
      F edge = vec((b + P(d.x > 0, d.y > 0, d.z > 0)) * 8);
      float t_skip = t + fmaxf(.02f, min3(mul(edge - a, inv)) + .0005f);
      float k = ceilf(fmaxf(0.f, (t_skip - t_base) / step));
      t = t_base + k * step;
      continue;
    }
    float ds = fminf(step, end - t);
    if (ds > 0.f) {
      F q_mid = o + d * (t + .5f * ds) - V(.5f, .5f, .5f);
      int ids[8];
      const I base = floor3(q_mid);
      donorStencil(g, base, ids);
      const F w = q_mid - vec(base);
      float4 s_mid = sampleRayField<false>(src, light, ids, w);
      float dtau_est = fmaxf(0.f, s_mid.x - cutoff) * c.density * (ds * inv_n);
      if (dtau_est > .25f) {
        int n_sub = min(4, int(ceilf(dtau_est * 4.f)));
        float ds_sub = ds / float(n_sub);
        for (int ks = 0; ks < n_sub && T > .004f; ++ks) {
          F qs = o + d * (t + (float(ks) + .5f) * ds_sub) - V(.5f, .5f, .5f);
          const I sub = floor3(qs);
          donorStencil(g, sub, ids);
          const F sub_w = qs - vec(sub);
          float4 ss = sampleRayField<false>(src, light, ids, sub_w);
          float4 occ4 = sampleRayField<true>(src, light, ids, sub_w);
          integrateVolumeOcc(c, ss, occ4, ds_sub * inv_n, phase_boost, rgb, T, nullptr);
        }
      } else if (s_mid.x > cutoff + 1.e-4f || s_mid.y > 1.e-3f || s_mid.z > 1.e-4f) {
        float4 occ4 = sampleRayField<true>(src, light, ids, w);
        integrateVolumeOcc(c, s_mid, occ4, ds * inv_n, phase_boost, rgb, T, nullptr);
      }
    }
    t += step;
  }
  const float out_a = c.alpha_is_transmittance ? T : (1.f - T);
  if (surface)
    writeSurface(surface, bits, u, v, Q(rgb, out_a));
  if (cpu_rgba)
    reinterpret_cast<float4 *>(cpu_rgba)[id] = Q(rgb, out_a);
}
int draw_3d(const void *handle, const Camera3D *args, void *mapped_color, uint64_t ready,
            void *mapped_depth, float *cpu_rgba) {
  auto *img = static_cast<SharedImage *>(mapped_color);
  auto *dep = static_cast<SharedDepth *>(mapped_depth);
  std::lock_guard<std::mutex> guard(rt->lock);
  try {
    CHECK(cudaSetDevice(rt->device));
    auto &v = *static_cast<const Volume *>(handle);
    auto g = v.g;
    auto c3 = *args;
    auto stream = rt->stream;
    Camera cam{};
    cam.w = c3.w;
    cam.h = c3.h;
    cam.legacy = c3.legacy & 1;
    memcpy(cam.sun, c3.sun, sizeof(cam.sun));
    memcpy(cam.light, c3.light, sizeof(cam.light));
    memcpy(cam.ambient, c3.ambient, sizeof(cam.ambient));
    memcpy(cam.smoke, c3.smoke, sizeof(cam.smoke));
    cam.shadow = c3.shadow;
    cam.density = c3.density;
    cam.fire = c3.fire;
    cam.temp = c3.temp;
    cam.scatter = c3.scatter;
    cam.radius = c3.radius;
    cam.ao = c3.ao;
    cam.steps = c3.steps;
    cam.use_custom_shading = c3.use_custom_shading;
    cam.fire_source = c3.fire_source;
    cam.fire_color_mode = c3.fire_color_mode;
    cam.density_min = c3.density_min;
    cam.density_max = c3.density_max;
    cam.fire_min = c3.fire_min;
    cam.fire_max = c3.fire_max;
    cam.fire_sharpness = c3.fire_sharpness;
    memcpy(cam.scatter_color, c3.scatter_color, sizeof(cam.scatter_color));
    memcpy(cam.fire_ramp, c3.fire_ramp, sizeof(cam.fire_ramp));
    Buf<float> col;
    const unsigned *mask_ptr = nullptr;
    const uint2 *lit_ptr = nullptr;
    if (cpu_rgba)
      col.alloc(size_t(c3.w) * c3.h * 4);
    if (g.count) {
      ensureShaded(v, cam, stream, mask_ptr, lit_ptr);
    }
    if (img) {
      cudaExternalSemaphoreWaitParams wait{};
      wait.params.fence.value = ready;
      CHECK(cudaWaitExternalSemaphoresAsync(&img->external_timeline, &wait, 1, stream));
    }
    raymarch3d<<<dim3((c3.w + 15) / 16, (c3.h + 7) / 8), dim3(16, 8), 0, stream>>>(
        reinterpret_cast<const uint2 *>(mask_ptr), g, lit_ptr, v.data.ptr, c3, col.ptr,
        img ? img->surface : 0, img ? img->bits : 0, dep ? dep->surface : 0);
    CHECK(cudaGetLastError());
    if (img) {
      cudaExternalSemaphoreSignalParams signal{};
      signal.params.fence.value = ready + 1;
      CHECK(cudaSignalExternalSemaphoresAsync(&img->external_timeline, &signal, 1, stream));
    }
    if (cpu_rgba) {
      CHECK(cudaMemcpyAsync(cpu_rgba, col.ptr, col.bytes, cudaMemcpyDeviceToHost, stream));
      CHECK(cudaStreamSynchronize(stream));
    }
    return 1;
  } catch (const std::exception &ex) {
    if (img)
      cudaStreamSynchronize(rt->stream);
    fprintf(stderr, "[Pool] draw_3d error: %s\n", ex.what());
    return 0;
  }
}
struct SharedGLImage {
  cudaGraphicsResource_t res = nullptr;
  int bits = 16;
  int is_depth = 0;
  ~SharedGLImage() {
    if (res) {
      cudaGraphicsUnregisterResource(res);
      res = nullptr;
    }
  }
};
void *map_gl_image(uint32_t gl_tex_id, int bits, int is_depth) {
  if (gl_tex_id == 0)
    return nullptr;
  std::lock_guard<std::mutex> guard(rt->lock);
  try {
    CHECK(cudaSetDevice(rt->device));
    auto img = std::make_unique<SharedGLImage>();
    img->bits = bits;
    img->is_depth = is_depth;
    CHECK(cudaGraphicsGLRegisterImage(&img->res, gl_tex_id, GL_TEXTURE_2D,
                                      cudaGraphicsRegisterFlagsSurfaceLoadStore));
    if (logging()) {
      fprintf(stderr, "[Interop] GL texture=%u bits=%d depth=%d\n", gl_tex_id, bits, is_depth);
    }
    return img.release();
  } catch (const std::exception &e) {
    fprintf(stderr, "[Interop] GL register failed (tex=%u): %s\n", gl_tex_id, e.what());
    cudaGetLastError();
    return nullptr;
  }
}
void unmap_gl_image(void *address) {
  if (!address)
    return;
  std::lock_guard<std::mutex> guard(rt->lock);
  cudaSetDevice(rt->device);
  delete static_cast<SharedGLImage *>(address);
}
int draw_3d_gl(const void *handle, const Camera3D *args, void *gl_color_ptr, void *gl_depth_ptr) {
  auto *img = static_cast<SharedGLImage *>(gl_color_ptr);
  auto *dep = static_cast<SharedGLImage *>(gl_depth_ptr);
  if (!handle || !args || !img || !img->res)
    return 0;
  std::lock_guard<std::mutex> guard(rt->lock);
  cudaGraphicsResource_t res_arr[2] = {img->res, dep ? dep->res : nullptr};
  int res_cnt = (dep && dep->res) ? 2 : 1;
  bool mapped = false;
  cudaSurfaceObject_t surf_col = 0;
  cudaSurfaceObject_t surf_dep = 0;
  try {
    CHECK(cudaSetDevice(rt->device));
    auto &v = *static_cast<const Volume *>(handle);
    auto g = v.g;
    auto c3 = *args;
    auto stream = rt->stream;
    Camera cam{};
    cam.w = c3.w;
    cam.h = c3.h;
    cam.legacy = c3.legacy & 1;
    memcpy(cam.sun, c3.sun, sizeof(cam.sun));
    memcpy(cam.light, c3.light, sizeof(cam.light));
    memcpy(cam.ambient, c3.ambient, sizeof(cam.ambient));
    memcpy(cam.smoke, c3.smoke, sizeof(cam.smoke));
    cam.shadow = c3.shadow;
    cam.density = c3.density;
    cam.fire = c3.fire;
    cam.temp = c3.temp;
    cam.scatter = c3.scatter;
    cam.radius = c3.radius;
    cam.ao = c3.ao;
    cam.steps = c3.steps;
    cam.use_custom_shading = c3.use_custom_shading;
    cam.fire_source = c3.fire_source;
    cam.fire_color_mode = c3.fire_color_mode;
    cam.density_min = c3.density_min;
    cam.density_max = c3.density_max;
    cam.fire_min = c3.fire_min;
    cam.fire_max = c3.fire_max;
    cam.fire_sharpness = c3.fire_sharpness;
    memcpy(cam.scatter_color, c3.scatter_color, sizeof(cam.scatter_color));
    memcpy(cam.fire_ramp, c3.fire_ramp, sizeof(cam.fire_ramp));
    const unsigned *mask_ptr = nullptr;
    const uint2 *lit_ptr = nullptr;
    if (g.count) {
      ensureShaded(v, cam, stream, mask_ptr, lit_ptr);
    }
    CHECK(cudaGraphicsMapResources(res_cnt, res_arr, stream));
    mapped = true;
    cudaArray_t col_arr = nullptr;
    CHECK(cudaGraphicsSubResourceGetMappedArray(&col_arr, img->res, 0, 0));
    cudaResourceDesc cdesc{};
    cdesc.resType = cudaResourceTypeArray;
    cdesc.res.array.array = col_arr;
    CHECK(cudaCreateSurfaceObject(&surf_col, &cdesc));
    if (res_cnt == 2) {
      cudaArray_t dep_arr = nullptr;
      CHECK(cudaGraphicsSubResourceGetMappedArray(&dep_arr, dep->res, 0, 0));
      cudaResourceDesc ddesc{};
      ddesc.resType = cudaResourceTypeArray;
      ddesc.res.array.array = dep_arr;
      CHECK(cudaCreateSurfaceObject(&surf_dep, &ddesc));
    }
    raymarch3d<<<dim3((c3.w + 15) / 16, (c3.h + 7) / 8), dim3(16, 8), 0, stream>>>(
        reinterpret_cast<const uint2 *>(mask_ptr), g, lit_ptr, v.data.ptr, c3, nullptr, surf_col,
        img->bits, surf_dep);
    CHECK(cudaGetLastError());
    CHECK(cudaStreamSynchronize(stream));
    if (surf_dep)
      cudaDestroySurfaceObject(surf_dep);
    if (surf_col)
      cudaDestroySurfaceObject(surf_col);
    CHECK(cudaGraphicsUnmapResources(res_cnt, res_arr, stream));
    return 1;
  } catch (const std::exception &ex) {
    if (surf_dep)
      cudaDestroySurfaceObject(surf_dep);
    if (surf_col)
      cudaDestroySurfaceObject(surf_col);
    if (mapped)
      cudaGraphicsUnmapResources(res_cnt, res_arr, rt->stream);
    cudaStreamSynchronize(rt->stream);
    fprintf(stderr, "[Pool] draw_3d_gl error: %s\n", ex.what());
    return 0;
  }
}
int get_info(const void *handle, int *r_res, int *r_pages, float *r_detail) {
  if (!handle)
    return 0;
  /* Lock-free, sync-free direct read from immutable Volume metadata so async snapshot
   * workers never acquire rt->lock or stall rt->stream! */
  const auto &v = *static_cast<const Volume *>(handle);
  if (r_res)
    *r_res = v.g.n;
  if (r_pages)
    *r_pages = v.livePages;
  if (r_detail)
    *r_detail = v.detail;
  return 1;
}
/* One warp covers four rows of a brick, all at the same pool z.
 * Match the OpenVDB export thresholds and (x, n-1-z, y) orientation exactly.
 * A vector voxel exists wherever at least one scalar is active. */
__global__ void brickLeafStats(Grid g, const Cell *cells, LeafStats *stats)
{
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const float4 a = unpack(cells[i].s);
  const unsigned density = __ballot_sync(~0u, a.x > 1.e-4f);
  const unsigned heat = __ballot_sync(~0u, a.y > 1.e-3f);
  const unsigned flame = __ballot_sync(~0u, a.z > 1.e-4f);
  const unsigned fuel = __ballot_sync(~0u, a.w > 1.e-4f);
  // One warp spans four y rows. Transpose the eight warp ballots per
  // channel, then combine them before updating the global integer box.
  __shared__ unsigned bits[5][8];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (!lane) {
    bits[0][warp] = density;
    bits[1][warp] = heat;
    bits[2][warp] = flame;
    bits[3][warp] = density | heat | flame | fuel;
    bits[4][warp] = fuel;
  }
  __syncthreads();
  if (warp >= 5 || lane >= 8)
    return;
  const unsigned m = bits[warp][lane];
  const unsigned rows = __ballot_sync(255u, m != 0);
  if (!rows)
    return;
  unsigned n = __popc(m);
  unsigned cols = m | (m >> 16);
  cols = (cols | (cols >> 8)) & 255u;
  unsigned ymin = m ? 4 * (lane & 1) + ((__ffs(m) - 1) >> 3) : 8;
  unsigned ymax = m ? 4 * (lane & 1) + ((31 - __clz(m)) >> 3) : 0;
  for (int k = 4; k; k >>= 1) {
    n += __shfl_down_sync(255u, n, k, 8);
    cols |= __shfl_down_sync(255u, cols, k, 8);
    ymin = min(ymin, __shfl_down_sync(255u, ymin, k, 8));
    ymax = max(ymax, __shfl_down_sync(255u, ymax, k, 8));
  }
  if (!lane) {
    const I base = g.coord(i - warp * 32);
    LeafStats &s = stats[warp];
    atomicAdd(&s.count, (unsigned long long)n);
    atomicMin(&s.lo[0], base.x + __ffs(cols) - 1);
    atomicMax(&s.hi[0], base.x + 31 - __clz(cols));
    atomicMin(&s.lo[1], g.n - 1 - base.z - ((31 - __clz(rows)) >> 1));
    atomicMax(&s.hi[1], g.n - 1 - base.z - ((__ffs(rows) - 1) >> 1));
    atomicMin(&s.lo[2], base.y + int(ymin));
    atomicMax(&s.hi[2], base.y + int(ymax));
  }
}

__global__ void unpackBricks(int live, const Cell *cells, uint16_t *out_s, uint16_t *out_v) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= live * 512)
    return;
  Cell c = cells[i];
  if (out_s) {
    out_s[i * 4 + 0] = uint16_t(c.s.x & 0xFFFFu);
    out_s[i * 4 + 1] = uint16_t(c.s.x >> 16);
    out_s[i * 4 + 2] = uint16_t(c.s.y & 0xFFFFu);
    out_s[i * 4 + 3] = uint16_t(c.s.y >> 16);
  }
  if (out_v) {
    out_v[i * 4 + 0] = uint16_t(c.v.x & 0xFFFFu);
    out_v[i * 4 + 1] = uint16_t(c.v.x >> 16);
    out_v[i * 4 + 2] = uint16_t(c.v.y & 0xFFFFu);
    out_v[i * 4 + 3] = uint16_t(c.v.y >> 16);
  }
}
int readback_bricks(const void *handle, int *r_res, int *r_pages, int32_t *out_origins,
                    uint16_t *out_s_fp16, uint16_t *out_v_fp16) {
  if (!handle)
    return 0;
  std::lock_guard<std::mutex> guard(rt->lock);
  try {
    CHECK(cudaSetDevice(rt->device));
    const auto &v = *static_cast<const Volume *>(handle);
    int live = v.livePages;
    if (r_res)
      *r_res = v.g.n;
    if (r_pages)
      *r_pages = live;
    if (live <= 0)
      return 1;
    if (out_origins) {
      CHECK(cudaMemcpyAsync(out_origins, v.origins.ptr, size_t(live) * 3 * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, rt->stream));
    }
    if (out_s_fp16 || out_v_fp16) {
      Buf<uint16_t> ds, dv;
      if (out_s_fp16)
        ds.alloc(size_t(live) * 512 * 4);
      if (out_v_fp16)
        dv.alloc(size_t(live) * 512 * 4);
      unpackBricks<<<(live * 512 + 255) / 256, 256, 0, rt->stream>>>(live, v.data.ptr, ds.ptr,
                                                                     dv.ptr);
      if (out_s_fp16)
        CHECK(cudaMemcpyAsync(out_s_fp16, ds.ptr, ds.bytes, cudaMemcpyDeviceToHost, rt->stream));
      if (out_v_fp16)
        CHECK(cudaMemcpyAsync(out_v_fp16, dv.ptr, dv.bytes, cudaMemcpyDeviceToHost, rt->stream));
    }
    CHECK(cudaStreamSynchronize(rt->stream));
    return 1;
  } catch (...) {
    return 0;
  }
}
__global__ void restoreDisplayMap(Grid g, int live) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= live)
    return;
  I b = g.origins[i];
  if (inside(b, g.m)) {
    int lin = linear(b, g.m);
    g.map[lin] = i + 1;
    g.list[i] = lin;
  }
}
struct CopyPool {
  static constexpr int kWorkers = 3;
  std::mutex mtx;
  std::condition_variable cv_start;
  std::condition_variable cv_done;
  std::thread threads[kWorkers];
  uint8_t *dst = nullptr;
  const uint8_t *src = nullptr;
  size_t bytes = 0;
  size_t slice = 0;
  uint64_t gen = 0;
  int pending = 0;
  bool stop = false;
  bool started = false;

  void ensure_started() {
    if (started)
      return;
    started = true;
    for (int i = 0; i < kWorkers; ++i) {
      threads[i] = std::thread([this, i]() {
        uint64_t seen = 0;
        for (;;) {
          uint8_t *d = nullptr;
          const uint8_t *s = nullptr;
          size_t off = 0, len = 0;
          {
            std::unique_lock<std::mutex> lk(mtx);
            cv_start.wait(lk, [&]() { return stop || gen != seen; });
            if (stop)
              return;
            seen = gen;
            d = dst;
            s = src;
            off = size_t(i + 1) * slice;
            len = (off < bytes) ? std::min(slice, bytes - off) : 0;
          }
          if (len > 0)
            memcpy(d + off, s + off, len);
          {
            std::lock_guard<std::mutex> lk(mtx);
            if (--pending == 0)
              cv_done.notify_one();
          }
        }
      });
    }
  }

  void run(void *d, const void *s, size_t nbytes) {
    ensure_started();
    size_t sl = (nbytes + (kWorkers + 1) - 1) / (kWorkers + 1);
    {
      std::lock_guard<std::mutex> lk(mtx);
      dst = static_cast<uint8_t *>(d);
      src = static_cast<const uint8_t *>(s);
      bytes = nbytes;
      slice = sl;
      pending = kWorkers;
      gen++;
    }
    cv_start.notify_all();
    memcpy(d, s, std::min(sl, nbytes));
    std::unique_lock<std::mutex> lk(mtx);
    cv_done.wait(lk, [&]() { return pending == 0; });
  }

  ~CopyPool() {
    if (!started)
      return;
    {
      std::lock_guard<std::mutex> lk(mtx);
      stop = true;
    }
    cv_start.notify_all();
    for (int i = 0; i < kWorkers; ++i) {
      if (threads[i].joinable())
        threads[i].join();
    }
  }
};
static void parallel_memcpy(void *dst, const void *src, size_t bytes) {
  if (bytes < (4u << 20)) {
    memcpy(dst, src, bytes);
    return;
  }
  static CopyPool pool;
  pool.run(dst, src, bytes);
}
D uint32_t packSnap32(uint2 s_u2) {
  float4 s = unpack(s_u2);
  float d = fminf(fmaxf(s.x, 0.f), 16.f);
  float t = fminf(fmaxf(s.y, 0.f), 16.f);
  float fl = fminf(fmaxf(s.z, 0.f), 12.f);
  float w = fminf(fmaxf(s.w, 0.f), 8.f);
  uint32_t qd = uint32_t(__float2int_rn(sqrtf(d * (1.f / 16.f)) * 1023.f)) & 0x3FFu;
  uint32_t qt = uint32_t(__float2int_rn(sqrtf(t * (1.f / 16.f)) * 1023.f)) & 0x3FFu;
  uint32_t qf = uint32_t(__float2int_rn(sqrtf(fl * (1.f / 12.f)) * 255.f)) & 0xFFu;
  uint32_t qw = uint32_t(__float2int_rn(sqrtf(w * (1.f / 8.f)) * 15.f)) & 0xFu;
  return qd | (qt << 10) | (qf << 20) | (qw << 28);
}
D uint2 unpackSnap32(uint32_t v) {
  float rd = float(v & 0x3FFu) * (1.f / 1023.f);
  float rt = float((v >> 10) & 0x3FFu) * (1.f / 1023.f);
  float rf = float((v >> 20) & 0xFFu) * (1.f / 255.f);
  float rw = float((v >> 28) & 0xFu) * (1.f / 15.f);
  return pack(make_float4(rd * rd * 16.f, rt * rt * 16.f, rf * rf * 12.f, rw * rw * 8.f));
}
__global__ void restoreDisplayCells(int live, const uint32_t *in_s32, Cell *cells) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= live * 512)
    return;
  Cell c{};
  c.s = unpackSnap32(in_s32[i]);
  c.v = make_uint2(0u, 0u);
  cells[i] = c;
}
__global__ void selectOccupiedBricks(int live, const unsigned *occ, int *out_idx,
                                     int *out_count) {
  int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= live)
    return;
  const unsigned *u = occ + size_t(b) * 8;
  if (u[0] | u[1] | u[2] | u[3] | u[4] | u[5] | u[6] | u[7]) {
    int slot = atomicAdd(out_count, 1);
    out_idx[slot] = b;
  }
}
__global__ void packOccupiedBricksChunk(int offset, int count, const int *idx_map,
                                        const I *in_origins, const unsigned *in_occ,
                                        const Cell *in_cells, int32_t *out_origins,
                                        uint32_t *out_occ, uint32_t *out_s32) {
  int local = blockIdx.x;
  if (local >= count)
    return;
  int b_in = idx_map[offset + local];
  int t = threadIdx.x;
  if (t == 0) {
    I o = in_origins[b_in];
    out_origins[local * 3 + 0] = o.x;
    out_origins[local * 3 + 1] = o.y;
    out_origins[local * 3 + 2] = o.z;
  }
  if (t < 8) {
    out_occ[size_t(local) * 8 + t] = in_occ[size_t(b_in) * 8 + t];
  }
  const size_t src_base = size_t(b_in) * 512;
  const size_t dst_base = size_t(local) * 512;
  out_s32[dst_base + t] = packSnap32(in_cells[src_base + t].s);
  out_s32[dst_base + t + 256] = packSnap32(in_cells[src_base + t + 256].s);
}
int snapshot_display(const void *handle, int *r_res, int *r_pages, int *r_frame, float *r_detail,
                     int32_t *out_origins, uint32_t *out_occ, uint64_t *out_s_u64) {
  if (!handle)
    return 0;
  /* Lock ONLY copy_lock (not rt->lock) so main-thread solve/draw never stalls on D2H snapshots! */
  std::lock_guard<std::mutex> guard(rt->copy_lock);
  try {
    CHECK(cudaSetDevice(rt->device));
    const auto &v = *static_cast<const Volume *>(handle);
    auto cstream = rt->copy_stream;
    if (v.ready_event) {
      CHECK(cudaStreamWaitEvent(cstream, v.ready_event, 0));
    }
    int live = v.livePages;
    if (r_res)
      *r_res = v.g.n;
    if (r_frame)
      *r_frame = v.frame;
    if (r_detail)
      *r_detail = v.detail;
    if (live <= 0) {
      if (r_pages)
        *r_pages = 0;
      return 1;
    }
    /* Compact only occupied bricks (skips empty velocity-halo bricks). */
    int *d_idx = nullptr;
    int *d_cnt = nullptr;
    CHECK(cudaMallocFromPoolAsync((void **)&d_idx, size_t(live) * sizeof(int), rt->pool, cstream));
    CHECK(cudaMallocFromPoolAsync((void **)&d_cnt, sizeof(int), rt->pool, cstream));
    CHECK(cudaMemsetAsync(d_cnt, 0, sizeof(int), cstream));
    selectOccupiedBricks<<<(live + 255) / 256, 256, 0, cstream>>>(live, v.occupancy.ptr, d_idx,
                                                                  d_cnt);
    CHECK(cudaMemcpyAsync(&rt->pin_count[1], d_cnt, sizeof(int), cudaMemcpyDeviceToHost, cstream));
    CHECK(cudaStreamSynchronize(cstream));
    int packed = rt->pin_count[1];
    if (r_pages)
      *r_pages = packed;
    if (packed <= 0) {
      cudaFreeAsync(d_idx, cstream);
      cudaFreeAsync(d_cnt, cstream);
      return 1;
    }
    /* Double-buffered 32-bit compact display snapshot (2 KiB/brick = 50% bandwidth & RAM!) in
     * 16384-brick (32 MiB) slices with 4-thread parallel host copy overlapped with GPU DMA. */
    uint32_t *out_s32 = reinterpret_cast<uint32_t *>(out_s_u64);
    const int kChunk = 16384;
    const int slice_cap = std::min(packed, kChunk);
    rt->ensure_pinned(size_t(kChunk));
    int32_t *d_orig[2] = {nullptr, nullptr};
    uint32_t *d_occ[2] = {nullptr, nullptr};
    uint32_t *d_s[2] = {nullptr, nullptr};
    for (int k = 0; k < 2; ++k) {
      CHECK(cudaMallocFromPoolAsync((void **)&d_orig[k], size_t(slice_cap) * 3 * sizeof(int32_t),
                                    rt->pool, cstream));
      CHECK(cudaMallocFromPoolAsync((void **)&d_occ[k], size_t(slice_cap) * 8 * sizeof(uint32_t),
                                    rt->pool, cstream));
      CHECK(cudaMallocFromPoolAsync((void **)&d_s[k], size_t(slice_cap) * 512 * sizeof(uint32_t),
                                    rt->pool, cstream));
    }
    auto launch_chunk = [&](int slot, int off, int cnt) {
      packOccupiedBricksChunk<<<cnt, 256, 0, cstream>>>(off, cnt, d_idx, v.origins.ptr,
                                                        v.occupancy.ptr, v.data.ptr, d_orig[slot],
                                                        d_occ[slot], d_s[slot]);
      if (out_origins) {
        CHECK(cudaMemcpyAsync(rt->pin_origins[slot], d_orig[slot],
                              size_t(cnt) * 3 * sizeof(int32_t), cudaMemcpyDeviceToHost, cstream));
      }
      if (out_occ) {
        CHECK(cudaMemcpyAsync(rt->pin_occ[slot], d_occ[slot], size_t(cnt) * 8 * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, cstream));
      }
      if (out_s32) {
        CHECK(cudaMemcpyAsync(rt->pin_s[slot], d_s[slot], size_t(cnt) * 512 * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost, cstream));
      }
      CHECK(cudaEventRecord(rt->copy_done[slot], cstream));
    };
    auto finish_chunk = [&](int slot, int off, int cnt) {
      CHECK(cudaEventSynchronize(rt->copy_done[slot]));
      if (out_origins)
        memcpy(out_origins + size_t(off) * 3, rt->pin_origins[slot],
               size_t(cnt) * 3 * sizeof(int32_t));
      if (out_occ)
        memcpy(out_occ + size_t(off) * 8, rt->pin_occ[slot], size_t(cnt) * 8 * sizeof(uint32_t));
      if (out_s32)
        parallel_memcpy(out_s32 + size_t(off) * 512, rt->pin_s[slot],
                        size_t(cnt) * 512 * sizeof(uint32_t));
    };

    const int n_chunks = (packed + kChunk - 1) / kChunk;
    launch_chunk(0, 0, std::min(kChunk, packed));
    for (int ci = 0; ci < n_chunks; ++ci) {
      const int cur = ci & 1;
      const int nxt = cur ^ 1;
      const int cur_off = ci * kChunk;
      const int cur_cnt = std::min(kChunk, packed - cur_off);
      if (ci + 1 < n_chunks) {
        const int nxt_off = (ci + 1) * kChunk;
        const int nxt_cnt = std::min(kChunk, packed - nxt_off);
        launch_chunk(nxt, nxt_off, nxt_cnt);
      }
      finish_chunk(cur, cur_off, cur_cnt);
    }

    cudaFreeAsync(d_idx, cstream);
    cudaFreeAsync(d_cnt, cstream);
    for (int k = 0; k < 2; ++k) {
      cudaFreeAsync(d_orig[k], cstream);
      cudaFreeAsync(d_occ[k], cstream);
      cudaFreeAsync(d_s[k], cstream);
    }
    return 1;
  } catch (...) {
    return 0;
  }
}
void *restore_display(int res, int pages, int frame, float detail, const int32_t *origins,
                      const uint32_t *occ, const uint64_t *s_u64) {
  if (res < 8 || pages < 0)
    return nullptr;
  std::lock_guard<std::mutex> guard(rt->lock);
  try {
    CHECK(cudaSetDevice(rt->device));
    auto stream = rt->stream;
    auto result = std::make_unique<Volume>();
    result->uid = rt->next_vol_uid.fetch_add(1, std::memory_order_relaxed);
    result->livePages = pages;
    result->frame = frame;
    result->detail = detail;
    auto &g = result->g;
    g.n = res;
    g.m = (res + 7) / 8;
    g.ground = 0;
    g.walls = 0;
    g.count = pages;
    int total = g.m * g.m * g.m;
    result->deviceCount.alloc(1);
    g.active = result->deviceCount.ptr;
    CHECK(cudaMemcpyAsync(g.active, &pages, sizeof(int), cudaMemcpyHostToDevice, stream));
    result->map.alloc(total, true);
    g.map = result->map.ptr;
    if (pages > 0) {
      result->list.alloc(pages);
      g.list = result->list.ptr;
      result->origins.alloc(pages);
      g.origins = result->origins.ptr;
      result->adj.alloc(size_t(pages) * 6);
      g.adj = result->adj.ptr;
      result->occupancy.alloc(size_t(pages) * 8);
      result->data.alloc(size_t(pages) * 512);
      CHECK(cudaMemcpyAsync(g.origins, origins, size_t(pages) * 3 * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream));
      CHECK(cudaMemcpyAsync(result->occupancy.ptr, occ, size_t(pages) * 8 * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream));
      Buf<uint32_t> ds;
      ds.alloc(size_t(pages) * 512);
      CHECK(cudaMemcpyAsync(ds.ptr, reinterpret_cast<const uint32_t *>(s_u64), ds.bytes,
                            cudaMemcpyHostToDevice, stream));
      restoreDisplayMap<<<(pages + 255) / 256, 256, 0, stream>>>(g, pages);
      adjacency<<<(pages + 255) / 256, 256, 0, stream>>>(g);
      restoreDisplayCells<<<(pages * 512 + 255) / 256, 256, 0, stream>>>(pages, ds.ptr,
                                                                         result->data.ptr);
    }
    CHECK(cudaGetLastError());
    return result.release();
  } catch (const std::exception &ex) {
    fprintf(stderr, "[Pool] restore_display error: %s\n", ex.what());
    return nullptr;
  }
}
__device__ __forceinline__ float4 fetchCellField(const Grid &g, const Cell *cells, int x, int y,
                                                 int z, int channel) {
  if (unsigned(x) >= unsigned(g.n) || unsigned(y) >= unsigned(g.n) || unsigned(z) >= unsigned(g.n))
    return make_float4(0.f, 0.f, 0.f, 0.f);
  int idx = g.index(P(x, y, z));
  if (idx < 0)
    return make_float4(0.f, 0.f, 0.f, 0.f);
  Cell c = cells[idx];
  return (channel == 3) ? unpack(c.v) : unpack(c.s);
}
__global__ void samplePointsKernel(Grid g, const Cell *cells, int channel, int interp,
                                   F dmin, F sz, const float *pos_xyz, int count, float *out_vals) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  float px = pos_xyz[i * 3 + 0];
  float py = pos_xyz[i * 3 + 1];
  float pz = pos_xyz[i * 3 + 2];
  float inv_dx = float(g.n) / fmaxf(sz.x, 1e-4f);
  float inv_dy = float(g.n) / fmaxf(sz.y, 1e-4f);
  float inv_dz = float(g.n) / fmaxf(sz.z, 1e-4f);
  float ix = (px - dmin.x) * inv_dx - 0.5f;
  float iy = (py - dmin.y) * inv_dy - 0.5f;
  float iz = (pz - dmin.z) * inv_dz - 0.5f;
  float gx = ix;
  float gy = iz;
  float gz = float(g.n - 1) - iy;

  float4 val = make_float4(0.f, 0.f, 0.f, 0.f);
  if (interp == 0) {
    int rx = int(floorf(gx + 0.5f));
    int ry = int(floorf(gy + 0.5f));
    int rz = int(floorf(gz + 0.5f));
    val = fetchCellField(g, cells, rx, ry, rz, channel);
  } else {
    int x0 = int(floorf(gx));
    int y0 = int(floorf(gy));
    int z0 = int(floorf(gz));
    float fx = gx - float(x0);
    float fy = gy - float(y0);
    float fz = gz - float(z0);
    float4 c000 = fetchCellField(g, cells, x0, y0, z0, channel);
    float4 c100 = fetchCellField(g, cells, x0 + 1, y0, z0, channel);
    float4 c010 = fetchCellField(g, cells, x0, y0 + 1, z0, channel);
    float4 c110 = fetchCellField(g, cells, x0 + 1, y0 + 1, z0, channel);
    float4 c001 = fetchCellField(g, cells, x0, y0, z0 + 1, channel);
    float4 c101 = fetchCellField(g, cells, x0 + 1, y0, z0 + 1, channel);
    float4 c011 = fetchCellField(g, cells, x0, y0 + 1, z0 + 1, channel);
    float4 c111 = fetchCellField(g, cells, x0 + 1, y0 + 1, z0 + 1, channel);
    float4 c00 = mix(c000, c100, fx);
    float4 c10 = mix(c010, c110, fx);
    float4 c01 = mix(c001, c101, fx);
    float4 c11 = mix(c011, c111, fx);
    val = mix(mix(c00, c10, fy), mix(c01, c11, fy), fz);
  }
  if (channel == 0) {
    out_vals[i] = val.x;
  } else if (channel == 1) {
    out_vals[i] = val.y;
  } else if (channel == 2) {
    out_vals[i] = val.z;
  } else if (channel == 4) {
    out_vals[i] = val.w;
  } else {
    /* channel == 3: GTE Y-up (vx, vy, vz) -> Blender Z-up (vx*sz.x, -vz*sz.y, vy*sz.z). */
    out_vals[i * 3 + 0] = val.x * sz.x;
    out_vals[i * 3 + 1] = -val.z * sz.y;
    out_vals[i * 3 + 2] = val.y * sz.z;
  }
}
__global__ void scatterPointsRandomKernel(Grid g, const Cell *cells, int pages, int channel,
                                          float density, unsigned seed, F dmin, F sz,
                                          int max_points, float *out_pos, int *out_cnt) {
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  int total = pages * 512;
  if (id >= total)
    return;
  int b = id >> 9;
  int loc = id & 511;
  float4 s = unpack(cells[id].s);
  float val = (channel == 0) ? s.x : ((channel == 1) ? s.y : ((channel == 2) ? s.z : s.w));
  if (val <= 1e-5f)
    return;
  float dx = sz.x / float(g.n);
  float dy = sz.y / float(g.n);
  float dz = sz.z / float(g.n);
  float mean = val * density * (dx * dy * dz);
  if (mean <= 1e-7f)
    return;
  I orig = g.origins[b] * 8;
  int gx = orig.x + (loc & 7);
  int gy = orig.y + ((loc >> 3) & 7);
  int gz = orig.z + (loc >> 6);
  unsigned hbase = hash32(unsigned(gx * 73856093) ^ unsigned(gy * 19349663) ^
                          unsigned(gz * 83492791) ^ (seed * 2654435761u));
  int n = int(floorf(mean));
  if (random01(hbase) < (mean - float(n)))
    n++;
  if (n <= 0)
    return;
  if (n > 64)
    n = 64;
  int base = atomicAdd(out_cnt, n);
  if (base >= max_points)
    return;
  int emit = min(n, max_points - base);
  int iy_base = g.n - 1 - gz;
  for (int k = 0; k < emit; ++k) {
    unsigned hk = hash32(hbase ^ unsigned((k + 1) * 2246822519u));
    float jx = random01(hk);
    float jy = random01(hk ^ 0x9e3779b9u);
    float jz = random01(hk ^ 0x85ebca6bu);
    int dst = (base + k) * 3;
    out_pos[dst + 0] = dmin.x + (float(gx) + jx) * dx;
    out_pos[dst + 1] = dmin.y + (float(iy_base) + jy) * dy;
    out_pos[dst + 2] = dmin.z + (float(gy) + jz) * dz;
  }
}
__global__ void scatterPointsGridKernel(Grid g, const Cell *cells, int pages, int channel,
                                        float threshold, F spacing, F dmin, F sz,
                                        int max_points, float *out_pos, int *out_cnt) {
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  int total = pages * 512;
  if (id >= total)
    return;
  int b = id >> 9;
  int loc = id & 511;
  float4 s = unpack(cells[id].s);
  float val = (channel == 0) ? s.x : ((channel == 1) ? s.y : ((channel == 2) ? s.z : s.w));
  if (val < threshold)
    return;
  float dx = sz.x / float(g.n);
  float dy = sz.y / float(g.n);
  float dz = sz.z / float(g.n);
  float spx = fmaxf(fabsf(spacing.x), 1e-4f);
  float spy = fmaxf(fabsf(spacing.y), 1e-4f);
  float spz = fmaxf(fabsf(spacing.z), 1e-4f);
  I orig = g.origins[b] * 8;
  int gx = orig.x + (loc & 7);
  int gy = orig.y + ((loc >> 3) & 7);
  int gz = orig.z + (loc >> 6);
  int iy = g.n - 1 - gz;
  /* OpenVDB box in index space: [ix-0.5, ix+0.5] -> in world space: [dmin + ix*dx, dmin + (ix+1)*dx]. */
  float x0 = dmin.x + float(gx) * dx;
  float x1 = x0 + dx;
  float y0 = dmin.y + float(iy) * dy;
  float y1 = y0 + dy;
  float z0 = dmin.z + float(gy) * dz;
  float z1 = z0 + dz;
  int kx0 = int(ceilf((x0 - dmin.x - 0.5f * dx) / spx));
  int kx1 = int(floorf((x1 - dmin.x - 0.5f * dx - 1e-6f) / spx));
  int ky0 = int(ceilf((y0 - dmin.y - 0.5f * dy) / spy));
  int ky1 = int(floorf((y1 - dmin.y - 0.5f * dy - 1e-6f) / spy));
  int kz0 = int(ceilf((z0 - dmin.z - 0.5f * dz) / spz));
  int kz1 = int(floorf((z1 - dmin.z - 0.5f * dz - 1e-6f) / spz));
  if (kx0 > kx1 || ky0 > ky1 || kz0 > kz1)
    return;
  int nx = kx1 - kx0 + 1;
  int ny = ky1 - ky0 + 1;
  int nz = kz1 - kz0 + 1;
  int n = nx * ny * nz;
  if (n <= 0 || n > 64)
    n = min(max(n, 0), 64);
  if (n <= 0)
    return;
  int base = atomicAdd(out_cnt, n);
  if (base >= max_points)
    return;
  int emitted = 0;
  for (int kz = kz0; kz <= kz1 && emitted < n && (base + emitted) < max_points; ++kz) {
    float pz = dmin.z + 0.5f * dz + float(kz) * spz;
    for (int ky = ky0; ky <= ky1 && emitted < n && (base + emitted) < max_points; ++ky) {
      float py = dmin.y + 0.5f * dy + float(ky) * spy;
      for (int kx = kx0; kx <= kx1 && emitted < n && (base + emitted) < max_points; ++kx) {
        float px = dmin.x + 0.5f * dx + float(kx) * spx;
        int dst = (base + emitted) * 3;
        out_pos[dst + 0] = px;
        out_pos[dst + 1] = py;
        out_pos[dst + 2] = pz;
        emitted++;
      }
    }
  }
}
int sample_points(const void *handle, int channel, int interpolation, const float *domain_min,
                  const float *domain_max, const float *positions_xyz, int count,
                  float *out_values) {
  if (!handle || !domain_min || !domain_max || !positions_xyz || !out_values || count <= 0)
    return 0;
  std::lock_guard<std::mutex> guard(rt->lock);
  try {
    CHECK(cudaSetDevice(rt->device));
    auto &v = *static_cast<const Volume *>(handle);
    auto stream = rt->stream;
    int out_comps = (channel == 3) ? 3 : 1;
    if (v.g.count <= 0 || v.data.ptr == nullptr) {
      memset(out_values, 0, size_t(count) * size_t(out_comps) * sizeof(float));
      return 1;
    }
    F dmin = V(domain_min[0], domain_min[1], domain_min[2]);
    F dmax = V(domain_max[0], domain_max[1], domain_max[2]);
    F sz = V(fmaxf(dmax.x - dmin.x, 1e-4f), fmaxf(dmax.y - dmin.y, 1e-4f),
             fmaxf(dmax.z - dmin.z, 1e-4f));
    const size_t pos_n = size_t(count) * 3;
    const size_t out_n = size_t(count) * size_t(out_comps);
    rt->ensure_gn_scratch(pos_n, out_n);
    CHECK(cudaMemcpyAsync(rt->d_gn_pos, positions_xyz, pos_n * sizeof(float),
                          cudaMemcpyHostToDevice, stream));
    samplePointsKernel<<<(count + 255) / 256, 256, 0, stream>>>(
        v.g, v.data.ptr, channel, interpolation, dmin, sz, rt->d_gn_pos, count, rt->d_gn_out);
    CHECK(cudaMemcpyAsync(out_values, rt->d_gn_out, out_n * sizeof(float),
                          cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    return 1;
  } catch (const std::exception &ex) {
    fprintf(stderr, "[Pool] sample_points error: %s\n", ex.what());
    cudaGetLastError();
    return 0;
  }
}
int scatter_points(const void *handle, int channel, int mode, float density_or_threshold,
                   const float *spacing_xyz, int seed, const float *domain_min,
                   const float *domain_max, int max_points, float *out_positions_xyz,
                   int *out_count) {
  if (!handle || !domain_min || !domain_max || !out_positions_xyz || !out_count || max_points <= 0)
    return 0;
  *out_count = 0;
  std::lock_guard<std::mutex> guard(rt->lock);
  try {
    CHECK(cudaSetDevice(rt->device));
    auto &v = *static_cast<const Volume *>(handle);
    auto stream = rt->stream;
    int pages = v.livePages;
    if (pages <= 0 || v.data.ptr == nullptr) {
      *out_count = 0;
      return 1;
    }
    F dmin = V(domain_min[0], domain_min[1], domain_min[2]);
    F dmax = V(domain_max[0], domain_max[1], domain_max[2]);
    F sz = V(fmaxf(dmax.x - dmin.x, 1e-4f), fmaxf(dmax.y - dmin.y, 1e-4f),
             fmaxf(dmax.z - dmin.z, 1e-4f));
    rt->ensure_gn_scratch(size_t(max_points) * 3, 0);
    CHECK(cudaMemsetAsync(rt->d_gn_cnt, 0, sizeof(int), stream));
    int total_vox = pages * 512;
    if (mode == 0) {
      scatterPointsRandomKernel<<<(total_vox + 255) / 256, 256, 0, stream>>>(
          v.g, v.data.ptr, pages, channel, density_or_threshold, unsigned(seed), dmin, sz,
          max_points, rt->d_gn_pos, rt->d_gn_cnt);
    } else {
      F sp = spacing_xyz ? V(spacing_xyz[0], spacing_xyz[1], spacing_xyz[2]) : V(0.3f, 0.3f, 0.3f);
      scatterPointsGridKernel<<<(total_vox + 255) / 256, 256, 0, stream>>>(
          v.g, v.data.ptr, pages, channel, density_or_threshold, sp, dmin, sz, max_points,
          rt->d_gn_pos, rt->d_gn_cnt);
    }
    CHECK(cudaMemcpyAsync(&rt->pin_count[3], rt->d_gn_cnt, sizeof(int), cudaMemcpyDeviceToHost,
                          stream));
    CHECK(cudaStreamSynchronize(stream));
    int clamped = min(max(rt->pin_count[3], 0), max_points);
    if (clamped > 0) {
      CHECK(cudaMemcpyAsync(out_positions_xyz, rt->d_gn_pos, size_t(clamped) * 3 * sizeof(float),
                            cudaMemcpyDeviceToHost, stream));
      CHECK(cudaStreamSynchronize(stream));
    }
    *out_count = clamped;
    return 1;
  } catch (const std::exception &ex) {
    fprintf(stderr, "[Pool] scatter_points error: %s\n", ex.what());
    cudaGetLastError();
    return 0;
  }
}
} // namespace
extern "C" __declspec(dllexport) int gte_brick_leaf_stats_v1(const void *handle, LeafStats *out)
{
  if (!rt || !handle || !out)
    return 0;
  std::lock_guard<std::mutex> guard(rt->lock);
  try {
    CHECK(cudaSetDevice(rt->device));
    const auto &v = *static_cast<const Volume *>(handle);
    for (int c = 0; c < 5; c++) {
      out[c] = {};
      for (int axis = 0; axis < 3; axis++) {
        out[c].lo[axis] = v.g.n + 8;
        out[c].hi[axis] = -8;
      }
    }
    if (v.livePages > 0) {
      Buf<LeafStats> stats;
      stats.alloc(5);
      CHECK(cudaMemcpyAsync(stats.ptr, out, stats.bytes, cudaMemcpyHostToDevice, rt->stream));
      brickLeafStats<<<v.livePages * 2, 256, 0, rt->stream>>>(v.g, v.data.ptr, stats.ptr);
      CHECK(cudaMemcpyAsync(out, stats.ptr, stats.bytes, cudaMemcpyDeviceToHost, rt->stream));
      CHECK(cudaStreamSynchronize(rt->stream));
    }
    if (getenv("GTE_POOL_LOG")) {
      for (int c = 0; c < 5; c++) {
        const LeafStats &s = out[c];
        fprintf(stderr, "[LeafStats] %d %llu %d %d %d %d %d %d\n", c, s.count,
                s.lo[0], s.lo[1], s.lo[2], s.hi[0], s.hi[1], s.hi[2]);
      }
    }
    return 1;
  } catch (...) {
    return 0;
  }
}

extern "C" __declspec(dllexport) const Api *gte_bricks(int abi) {
  if (abi != brickfx::version)
    return nullptr;
  try {
    static Runtime *singleton = new Runtime();
    rt = singleton;
    static Api api{brickfx::version, solve, draw, map_image, unmap_image, release, ingest,
                   solve_ex, map_depth, unmap_depth, draw_3d, get_info, readback_bricks,
                   snapshot_display, restore_display, solve_full, map_gl_image, unmap_gl_image,
                   draw_3d_gl, sample_points, scatter_points};
    fprintf(stderr, "[Pool] CUDA backend ready device=%d ABI=%x\n", rt->device, abi);
    return &api;
  } catch (...) {
    return nullptr;
  }
}
