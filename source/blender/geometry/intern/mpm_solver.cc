/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Sparse 4x4x4 MLS-MPM (Moving Least Squares Material Point Method) host orchestrator:
 * - Material parameter resolution & source particle sampling (Volume/Surface/Points, Jittered/BCC)
 * - Cached narrow-band 4x4x4 sparse SDF & velocity brick builder for Static/Rigid/Deforming colliders
 * - Persistent cross-frame CUDA VRAM & CPU state caching
 * - Deterministic TBB multi-threaded CPU sparse 4x4x4 MLS-MPM fallback (all 6 constitutive models)
 * - Zero-readback `bke::PointCloudGpuDisplaySource` bridge & lazy host materialization
 */

#include "GEO_mpm_solver.hh"
#include "mpm_cuda.hh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_index_range.hh"
#include "BLI_kdopbvh.hh"
#include "BLI_kdtree_new.hh"
#include "BLI_math_base.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_timeit.hh"
#include "BLI_vector.hh"

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"
#include "BKE_volume.hh"
#include "BKE_volume_grid.hh"
#include "BKE_volume_openvdb.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"
#include "DNA_volume_types.h"

#include "GEO_realize_instances.hh"

#ifdef WITH_OPENVDB
#  include <openvdb/openvdb.h>
#  include <openvdb/tools/Interpolation.h>
#  include <openvdb/tools/LevelSetRebuild.h>
#  include <openvdb/tools/MeshToVolume.h>
#endif

namespace blender::geometry {

namespace {

/* -------------------------------------------------------------------- */
/** \name Small Utilities, Hashing & Layout Conversions
 * \{ */

class ScopedTimerMs {
 private:
  double *target_ms_;
  timeit::TimePoint start_;

 public:
  explicit ScopedTimerMs(double *target_ms)
      : target_ms_(target_ms), start_(timeit::Clock::now())
  {
  }
  ~ScopedTimerMs()
  {
    if (target_ms_ != nullptr) {
      const std::chrono::duration<double, std::milli> elapsed = timeit::Clock::now() - start_;
      *target_ms_ += elapsed.count();
    }
  }
};

static inline bool is_finite_f3(const float3 &v)
{
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

static inline cuda::MpmCudaVec3 to_cuda_v3(const float3 &v)
{
  return cuda::MpmCudaVec3{v.x, v.y, v.z};
}

static inline float3 from_cuda_v3(const cuda::MpmCudaVec3 &v)
{
  return float3(v.x, v.y, v.z);
}

static inline uint32_t hash_u32(uint32_t x)
{
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

static inline float hash_unit_f(const int x,
                                const int y,
                                const int z,
                                const uint32_t salt,
                                const uint32_t seed)
{
  uint32_t h = uint32_t(x) * 73856093u ^ uint32_t(y) * 19349663u ^ uint32_t(z) * 83492791u ^
               salt * 2654435761u ^ (seed * 0x9e3779b9u);
  h = hash_u32(h);
  return float(h & 0x00ffffffu) * (1.0f / 16777216.0f);
}

static inline float3 hash_jitter_f3(const int ix, const int iy, const int iz, const uint32_t seed)
{
  return float3(hash_unit_f(ix, iy, iz, 1u, seed) - 0.5f,
                hash_unit_f(ix, iy, iz, 2u, seed) - 0.5f,
                hash_unit_f(ix, iy, iz, 3u, seed) - 0.5f);
}

static inline float hash_noise_3d(const float3 &p)
{
  const int ix = int(std::floor(p.x));
  const int iy = int(std::floor(p.y));
  const int iz = int(std::floor(p.z));
  const float fx = p.x - float(ix);
  const float fy = p.y - float(iy);
  const float fz = p.z - float(iz);
  const float ux = fx * fx * (3.0f - 2.0f * fx);
  const float uy = fy * fy * (3.0f - 2.0f * fy);
  const float uz = fz * fz * (3.0f - 2.0f * fz);

  auto n_at = [](const int x, const int y, const int z) {
    return hash_unit_f(x, y, z, 7u, 1337u) * 2.0f - 1.0f;
  };
  const float n000 = n_at(ix, iy, iz);
  const float n100 = n_at(ix + 1, iy, iz);
  const float n010 = n_at(ix, iy + 1, iz);
  const float n110 = n_at(ix + 1, iy + 1, iz);
  const float n001 = n_at(ix, iy, iz + 1);
  const float n101 = n_at(ix + 1, iy, iz + 1);
  const float n011 = n_at(ix, iy + 1, iz + 1);
  const float n111 = n_at(ix + 1, iy + 1, iz + 1);

  const float nx00 = math::interpolate(n000, n100, ux);
  const float nx10 = math::interpolate(n010, n110, ux);
  const float nx01 = math::interpolate(n001, n101, ux);
  const float nx11 = math::interpolate(n011, n111, ux);
  const float nxy0 = math::interpolate(nx00, nx10, uy);
  const float nxy1 = math::interpolate(nx01, nx11, uy);
  return math::interpolate(nxy0, nxy1, uz);
}

static uint64_t fnv1a_bytes(uint64_t h, const void *data, const size_t len)
{
  const uint8_t *b = static_cast<const uint8_t *>(data);
  for (size_t i = 0; i < len; ++i) {
    h = (h ^ uint64_t(b[i])) * 1099511628211ULL;
  }
  return h;
}

static uint32_t next_pow2_u32(uint32_t v)
{
  if (v <= 1u) {
    return 1u;
  }
  v--;
  v |= v >> 1u;
  v |= v >> 2u;
  v |= v >> 4u;
  v |= v >> 8u;
  v |= v >> 16u;
  return v + 1u;
}

static inline int floor_div4(const int x)
{
  return (x >= 0) ? (x >> 2) : -(((~x) >> 2) + 1);
}

static inline bool pack_brick_key_checked(const int bx,
                                          const int by,
                                          const int bz,
                                          uint32_t &r_key)
{
  if (bx < -1024 || bx > 1023 || by < -1024 || by > 1023 || bz < -512 || bz > 510) {
    return false;
  }
  const uint32_t ux = uint32_t(bx + 1024);
  const uint32_t uy = uint32_t(by + 1024);
  const uint32_t uz = uint32_t(bz + 512);
  r_key = (uz << 22u) | (uy << 11u) | ux;
  return r_key != cuda::MPM_CUDA_EMPTY_KEY;
}

static inline uint32_t pack_brick_key_clamped(int bx, int by, int bz)
{
  bx = std::clamp(bx, -1024, 1023);
  by = std::clamp(by, -1024, 1023);
  bz = std::clamp(bz, -512, 510);
  const uint32_t ux = uint32_t(bx + 1024);
  const uint32_t uy = uint32_t(by + 1024);
  const uint32_t uz = uint32_t(bz + 512);
  return (uz << 22u) | (uy << 11u) | ux;
}

static inline void unpack_brick_key(const uint32_t key, int &r_bx, int &r_by, int &r_bz)
{
  r_bx = int(key & 0x7FFu) - 1024;
  r_by = int((key >> 11u) & 0x7FFu) - 1024;
  r_bz = int((key >> 22u) & 0x3FFu) - 512;
}

static bke::GeometrySet realize_copy(const bke::GeometrySet &src)
{
  if (!src.has_instances()) {
    return src;
  }
  RealizeInstancesOptions opts;
  opts.keep_original_ids = true;
  opts.realize_instance_attributes = true;
  RealizeInstancesResult res = realize_instances(src, opts);
  return std::move(res.geometry);
}

static float3 safe_normalize(const float3 &v, const float3 &fallback = float3(0.0f, 0.0f, 1.0f))
{
  const float len_sq = math::length_squared(v);
  if (len_sq > 1.0e-20f) {
    return v / std::sqrt(len_sq);
  }
  return fallback;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name 3x3 Matrix Helpers & Exact 4-Sweep Half-Angle Signed SVD
 * \{ */

struct Mat3 {
  float m[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};

  static Mat3 identity()
  {
    return Mat3{};
  }
  static Mat3 zero()
  {
    Mat3 r;
    std::memset(r.m, 0, sizeof(r.m));
    return r;
  }
  float &operator()(const int r, const int c)
  {
    return m[r * 3 + c];
  }
  float operator()(const int r, const int c) const
  {
    return m[r * 3 + c];
  }
};

static inline Mat3 from_cuda_mat3(const cuda::MpmCudaMat3 &cm)
{
  Mat3 r;
  std::memcpy(r.m, cm.m, sizeof(r.m));
  return r;
}

static inline cuda::MpmCudaMat3 to_cuda_mat3(const Mat3 &rm)
{
  cuda::MpmCudaMat3 r;
  std::memcpy(r.m, rm.m, sizeof(r.m));
  return r;
}

static inline Mat3 mat3_mul(const Mat3 &A, const Mat3 &B)
{
  Mat3 C = Mat3::zero();
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      C(i, j) = A(i, 0) * B(0, j) + A(i, 1) * B(1, j) + A(i, 2) * B(2, j);
    }
  }
  return C;
}

static inline Mat3 mat3_mul_diag_transpose(const Mat3 &U, const float3 &s, const Mat3 &V)
{
  Mat3 R = Mat3::zero();
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      R(i, j) = U(i, 0) * s.x * V(j, 0) + U(i, 1) * s.y * V(j, 1) + U(i, 2) * s.z * V(j, 2);
    }
  }
  return R;
}

static inline cuda::MpmCudaSymMat3 sym3_from_u_diag_ut(const Mat3 &U, const float3 &d)
{
  cuda::MpmCudaSymMat3 s;
  s.xx = U(0, 0) * U(0, 0) * d.x + U(0, 1) * U(0, 1) * d.y + U(0, 2) * U(0, 2) * d.z;
  s.yy = U(1, 0) * U(1, 0) * d.x + U(1, 1) * U(1, 1) * d.y + U(1, 2) * U(1, 2) * d.z;
  s.zz = U(2, 0) * U(2, 0) * d.x + U(2, 1) * U(2, 1) * d.y + U(2, 2) * U(2, 2) * d.z;
  s.xy = U(0, 0) * U(1, 0) * d.x + U(0, 1) * U(1, 1) * d.y + U(0, 2) * U(1, 2) * d.z;
  s.xz = U(0, 0) * U(2, 0) * d.x + U(0, 1) * U(2, 1) * d.y + U(0, 2) * U(2, 2) * d.z;
  s.yz = U(1, 0) * U(2, 0) * d.x + U(1, 1) * U(2, 1) * d.y + U(1, 2) * U(2, 2) * d.z;
  return s;
}

static inline float mat3_det(const Mat3 &A)
{
  return A(0, 0) * (A(1, 1) * A(2, 2) - A(1, 2) * A(2, 1)) -
         A(0, 1) * (A(1, 0) * A(2, 2) - A(1, 2) * A(2, 0)) +
         A(0, 2) * (A(1, 0) * A(2, 1) - A(1, 1) * A(2, 0));
}

static inline float3 any_orthogonal(const float3 &u0)
{
  const float3 axis = (std::abs(u0.x) < 0.9f) ? float3(1.0f, 0.0f, 0.0f) :
                                                float3(0.0f, 1.0f, 0.0f);
  return safe_normalize(math::cross(u0, axis), float3(0.0f, 1.0f, 0.0f));
}

/**
 * Exact 4-sweep half-angle quaternion Jacobi + degeneracy-proof Signed Polar-QR 3x3 SVD:
 * F = U * diag(sigma) * V^T, with det(U) = det(V) = +1 and |sigma.x| >= |sigma.y| >= |sigma.z|.
 */
static void signed_svd_3x3(const Mat3 &F, Mat3 &r_U, float3 &r_sigma, Mat3 &r_V)
{
  /* S = F^T * F (symmetric) */
  float s00 = F(0, 0) * F(0, 0) + F(1, 0) * F(1, 0) + F(2, 0) * F(2, 0);
  float s11 = F(0, 1) * F(0, 1) + F(1, 1) * F(1, 1) + F(2, 1) * F(2, 1);
  float s22 = F(0, 2) * F(0, 2) + F(1, 2) * F(1, 2) + F(2, 2) * F(2, 2);
  float s01 = F(0, 0) * F(0, 1) + F(1, 0) * F(1, 1) + F(2, 0) * F(2, 1);
  float s02 = F(0, 0) * F(0, 2) + F(1, 0) * F(1, 2) + F(2, 0) * F(2, 2);
  float s12 = F(0, 1) * F(0, 2) + F(1, 1) * F(1, 2) + F(2, 1) * F(2, 2);

  /* Direct 3x3 orthogonal rotation accumulation on r_V matching CUDA svd3x3_signed. */
  r_V = Mat3::identity();

  auto jacobi_step = [&](float &app,
                         float &aqq,
                         float &apq,
                         float &apr,
                         float &aqr,
                         const int p,
                         const int q) {
    if (std::abs(apq) <= 1.0e-12f * std::max(1.0f, std::abs(app) + std::abs(aqq))) {
      return;
    }
    const float tau = (aqq - app) / (2.0f * apq);
    const float t = (tau >= 0.0f ? 1.0f : -1.0f) / (std::abs(tau) + std::sqrt(1.0f + tau * tau));
    const float c = 1.0f / std::sqrt(1.0f + t * t);
    const float s = c * t;

    const float new_app = c * c * app - 2.0f * c * s * apq + s * s * aqq;
    const float new_aqq = s * s * app + 2.0f * c * s * apq + c * c * aqq;
    const float new_apr = c * apr - s * aqr;
    const float new_aqr = s * apr + c * aqr;
    app = new_app;
    aqq = new_aqq;
    apq = 0.0f;
    apr = new_apr;
    aqr = new_aqr;

    for (int i = 0; i < 3; ++i) {
      const float vip = r_V(i, p);
      const float viq = r_V(i, q);
      r_V(i, p) = c * vip - s * viq;
      r_V(i, q) = s * vip + c * viq;
    }
  };

  for (int sweep = 0; sweep < 4; ++sweep) {
    jacobi_step(s00, s11, s01, s02, s12, 0, 1);
    jacobi_step(s00, s22, s02, s01, s12, 0, 2);
    jacobi_step(s11, s22, s12, s01, s02, 1, 2);
  }

  /* B = F * V. */
  Mat3 B = mat3_mul(F, r_V);
  float3 b0(B(0, 0), B(1, 0), B(2, 0));
  float3 b1(B(0, 1), B(1, 1), B(2, 1));
  float3 b2(B(0, 2), B(1, 2), B(2, 2));

  auto swap_cols = [](float3 &ca, float3 &cb, Mat3 &V, const int ia, const int ib) {
    const float3 tmp = ca;
    ca = -cb;
    cb = tmp;
    for (int r = 0; r < 3; ++r) {
      const float vt = V(r, ia);
      V(r, ia) = -V(r, ib);
      V(r, ib) = vt;
    }
  };

  float n0 = math::length_squared(b0);
  float n1 = math::length_squared(b1);
  float n2 = math::length_squared(b2);
  if (n0 < n1) {
    swap_cols(b0, b1, r_V, 0, 1);
    std::swap(n0, n1);
  }
  if (n0 < n2) {
    swap_cols(b0, b2, r_V, 0, 2);
    std::swap(n0, n2);
  }
  if (n1 < n2) {
    swap_cols(b1, b2, r_V, 1, 2);
    std::swap(n1, n2);
  }

  /* Signed Polar-QR on sorted columns (det(U) = +1 guaranteed). */
  const float sig0 = std::sqrt(n0);
  const float3 u0 = (sig0 > 1.0e-7f) ? (b0 / sig0) : float3(1.0f, 0.0f, 0.0f);
  const float3 b1_perp = b1 - math::dot(u0, b1) * u0;
  const float sig1 = std::sqrt(math::length_squared(b1_perp));
  const float3 u1 = (sig1 > 1.0e-7f) ? (b1_perp / sig1) : any_orthogonal(u0);
  const float3 u2 = math::cross(u0, u1);
  const float sig2 = math::dot(u2, b2);

  r_U(0, 0) = u0.x;
  r_U(1, 0) = u0.y;
  r_U(2, 0) = u0.z;
  r_U(0, 1) = u1.x;
  r_U(1, 1) = u1.y;
  r_U(2, 1) = u1.z;
  r_U(0, 2) = u2.x;
  r_U(1, 2) = u2.y;
  r_U(2, 2) = u2.z;
  r_sigma = float3(sig0, sig1, sig2);
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Persistent Session Caches (CPU World State & Collider SDFs)
 * \{ */

struct CachedColliderSdf {
  uint64_t geometry_hash = 0;
  float3 sdf_origin = float3(0.0f);
  float sdf_inv_dx = 20.0f;
  float sdf_background = 0.15f;
  float3 local_aabb_min = float3(0.0f);
  float3 local_aabb_max = float3(0.0f);
  std::vector<uint32_t> hash_keys;
  std::vector<uint32_t> hash_brick_ids;
  std::vector<float> phi_bricks;
  std::vector<cuda::MpmCudaVec3> vel_bricks;

  /* Rigid frame correspondence (for AnimatedRigid & Auto rigid tracking). */
  int verts_num = 0;
  int faces_num = 0;
  uint64_t topo_hash = 0;
  int ref_v[3] = {-1, -1, -1};
  float3 ref_centroid = float3(0.0f);
  Mat3 ref_basis = Mat3::identity();
  Vector<float3> ref_positions;
};

struct CpuWorldCacheEntry {
  uint64_t solver_cache_key = 0;
  uint64_t eval_instance_key = 0;
  float last_sim_frame = 0.0f;
  int64_t next_id = 0;
  bool initialized = false;

  Vector<float3> positions;
  Vector<float3> velocities;
  Vector<int64_t> ids;
  Vector<int> material_ids;
  Vector<float> radii;
  Vector<float> masses;
  Vector<float> volume_ratios;
  Vector<float> plastic_strains;
  Vector<uint8_t> flags;
  Vector<uint8_t> sleep_counters;

  Vector<cuda::MpmCudaMat3> apic_c;
  Vector<cuda::MpmCudaMat3> def_F;
  Vector<cuda::MpmCudaSymMat3> stress_sym6;
  Vector<int32_t> solid_slots;
};

static std::mutex &cpu_world_cache_mutex()
{
  static std::mutex *mtx = new std::mutex();
  return *mtx;
}

static std::unordered_map<uint64_t, std::shared_ptr<CpuWorldCacheEntry>> &cpu_world_caches()
{
  static auto *map = new std::unordered_map<uint64_t, std::shared_ptr<CpuWorldCacheEntry>>();
  return *map;
}

static std::mutex &collider_sdf_cache_mutex()
{
  static std::mutex *mtx = new std::mutex();
  return *mtx;
}

static std::unordered_map<uint64_t, std::shared_ptr<CachedColliderSdf>> &collider_sdf_caches()
{
  static auto *map = new std::unordered_map<uint64_t, std::shared_ptr<CachedColliderSdf>>();
  return *map;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Material Conversion
 * \{ */

static cuda::MpmCudaMaterialParams build_cuda_material_params(const MpmMaterialDesc &desc)
{
  cuda::MpmCudaMaterialParams p{};
  switch (desc.preset) {
    case MpmMaterialPreset::Liquid:
      p.model = cuda::MPM_CUDA_MAT_LIQUID;
      break;
    case MpmMaterialPreset::GranularSand:
      p.model = cuda::MPM_CUDA_MAT_SAND_DP;
      break;
    case MpmMaterialPreset::Snow:
      p.model = cuda::MPM_CUDA_MAT_SNOW;
      break;
    case MpmMaterialPreset::Hyperelastic:
      p.model = (desc.elasticity_model == MpmElasticityModel::Corotated) ?
                    cuda::MPM_CUDA_MAT_COROTATED :
                    cuda::MPM_CUDA_MAT_NEO_HOOKEAN;
      break;
    case MpmMaterialPreset::Elastoplastic:
      p.model = cuda::MPM_CUDA_MAT_VON_MISES;
      break;
  }
  p.material_id = desc.material_id;
  p.enable_sleeping = desc.enable_sleeping ? 1 : 0;
  p.breakable_cohesion = desc.breakable_cohesion ? 1 : 0;

  p.density = std::max(desc.density, 1.0f);
  p.youngs_modulus = std::max(desc.youngs_modulus, 1.0f);
  p.poissons_ratio = std::clamp(desc.poissons_ratio, -0.49f, 0.495f);

  mpm_material_resolve_derived(desc, p.mu, p.lambda, p.alpha_dp, p.sound_speed);

  p.bulk_modulus = std::max(desc.bulk_modulus, 1.0f);
  p.dynamic_viscosity = std::max(desc.dynamic_viscosity, 0.0f);
  p.tensile_clamp = std::max(desc.tensile_clamp, 0.0f);

  p.friction_angle_rad = std::clamp(desc.friction_angle_deg, 0.0f, 89.0f) * (float(M_PI) / 180.0f);
  p.cohesion = std::max(desc.cohesion, 0.0f);
  p.cohesion_break_strain = std::max(desc.cohesion_break_strain, 0.0f);
  p.volume_correction = std::clamp(desc.volume_correction, 0.0f, 1.0f);

  p.critical_compression = std::clamp(desc.critical_compression, 1.0e-5f, 0.9f);
  p.critical_stretch = std::clamp(desc.critical_stretch, 1.0e-5f, 0.9f);
  p.hardening = std::clamp(desc.hardening, 0.0f, 50.0f);

  p.yield_stress = std::max(desc.yield_stress, 1.0f);

  p.sleep_velocity = std::max(desc.sleep_velocity, 0.0f);
  p.sleep_frames = std::max(desc.sleep_frames, 1);
  return p;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Sparse 4x4x4 SDF Brick Builder & Collider Packing
 * \{ */

static void insert_sdf_brick_hash(std::vector<uint32_t> &hash_keys,
                                  std::vector<uint32_t> &hash_brick_ids,
                                  const uint32_t hash_mask,
                                  const uint32_t key,
                                  const uint32_t local_brick_id)
{
  uint32_t slot = hash_u32(key) & hash_mask;
  for (uint32_t probe = 0; probe <= hash_mask; ++probe) {
    if (hash_keys[slot] == cuda::MPM_CUDA_EMPTY_KEY || hash_keys[slot] == key) {
      hash_keys[slot] = key;
      hash_brick_ids[slot] = local_brick_id;
      return;
    }
    slot = (slot + 1u) & hash_mask;
  }
}

static inline int find_sdf_brick_in_table(const uint32_t *hash_keys,
                                          const uint32_t *hash_brick_ids,
                                          const uint32_t hash_mask,
                                          const uint32_t key)
{
  if (hash_keys == nullptr || hash_brick_ids == nullptr) {
    return -1;
  }
  uint32_t slot = hash_u32(key) & hash_mask;
  for (uint32_t probe = 0; probe <= hash_mask; ++probe) {
    const uint32_t k = hash_keys[slot];
    if (k == key) {
      return int(hash_brick_ids[slot]);
    }
    if (k == cuda::MPM_CUDA_EMPTY_KEY) {
      return -1;
    }
    slot = (slot + 1u) & hash_mask;
  }
  return -1;
}

static void build_sparse_4x4x4_sdf_from_mesh(const Span<float3> positions,
                                             const Span<int> corner_verts,
                                             const Span<int3> corner_tris,
                                             const float sdf_dx,
                                             const float half_band_voxels,
                                             const Span<float3> *opt_vert_velocities,
                                             float3 &r_sdf_origin,
                                             float &r_sdf_background,
                                             float3 &r_aabb_min,
                                             float3 &r_aabb_max,
                                             std::vector<uint32_t> &r_hash_keys,
                                             std::vector<uint32_t> &r_hash_brick_ids,
                                             std::vector<float> &r_phi_bricks,
                                             std::vector<cuda::MpmCudaVec3> *r_vel_bricks)
{
  r_hash_keys.clear();
  r_hash_brick_ids.clear();
  r_phi_bricks.clear();
  if (r_vel_bricks != nullptr) {
    r_vel_bricks->clear();
  }
  if (positions.is_empty() || corner_tris.is_empty()) {
    return;
  }

  float3 bmin = positions[0];
  float3 bmax = positions[0];
  for (const float3 &p : positions) {
    bmin = math::min(bmin, p);
    bmax = math::max(bmax, p);
  }
  const float bw_voxels = std::max(3.5f, half_band_voxels);
  const float band_world = bw_voxels * sdf_dx;
  r_sdf_background = band_world;
  r_aabb_min = bmin - float3(band_world);
  r_aabb_max = bmax + float3(band_world);
  r_sdf_origin = r_aabb_min - float3(2.0f * sdf_dx);

  std::vector<uint32_t> brick_keys;

#ifdef WITH_OPENVDB
  std::vector<openvdb::Vec3s> vdb_pts(positions.size());
  std::vector<openvdb::Vec3I> vdb_tris(corner_tris.size());
  threading::parallel_for(positions.index_range(), 2048, [&](const IndexRange r) {
    for (const int64_t i : r) {
      const float3 &p = positions[i];
      vdb_pts[size_t(i)] = openvdb::Vec3s(p.x, p.y, p.z);
    }
  });
  threading::parallel_for(corner_tris.index_range(), 2048, [&](const IndexRange r) {
    for (const int64_t i : r) {
      const int3 &t = corner_tris[i];
      vdb_tris[size_t(i)] = openvdb::Vec3I(
          corner_verts[t[0]], corner_verts[t[1]], corner_verts[t[2]]);
    }
  });

  openvdb::math::Transform::Ptr xform = openvdb::math::Transform::createLinearTransform(
      double(sdf_dx));
  xform->postTranslate(openvdb::Vec3d(double(r_sdf_origin.x) + 0.5 * double(sdf_dx),
                                      double(r_sdf_origin.y) + 0.5 * double(sdf_dx),
                                      double(r_sdf_origin.z) + 0.5 * double(sdf_dx)));
  openvdb::FloatGrid::Ptr vdb_sdf = openvdb::tools::meshToLevelSet<openvdb::FloatGrid>(
      *xform, vdb_pts, vdb_tris, bw_voxels);
  if (!vdb_sdf) {
    return;
  }

  std::unordered_set<uint32_t> active_keys;
  for (auto it = vdb_sdf->tree().cbeginValueOn(); it.test(); ++it) {
    const openvdb::CoordBBox bbox = it.getBoundingBox();
    const int bx0 = floor_div4(bbox.min().x());
    const int by0 = floor_div4(bbox.min().y());
    const int bz0 = floor_div4(bbox.min().z());
    const int bx1 = floor_div4(bbox.max().x());
    const int by1 = floor_div4(bbox.max().y());
    const int bz1 = floor_div4(bbox.max().z());
    /* Skip huge constant interior tiles unless small; narrow band values already cover boundary. */
    if (it.isTileValue() && *it >= band_world * 0.99f) {
      continue;
    }
    const int64_t tile_bricks = int64_t(bx1 - bx0 + 1) * int64_t(by1 - by0 + 1) *
                                int64_t(bz1 - bz0 + 1);
    if (tile_bricks > 65536) {
      continue;
    }
    for (int bz = bz0; bz <= bz1; ++bz) {
      for (int by = by0; by <= by1; ++by) {
        for (int bx = bx0; bx <= bx1; ++bx) {
          uint32_t key = 0;
          if (pack_brick_key_checked(bx, by, bz, key)) {
            active_keys.insert(key);
          }
        }
      }
    }
  }
  if (active_keys.empty()) {
    return;
  }
  brick_keys.assign(active_keys.begin(), active_keys.end());
  std::sort(brick_keys.begin(), brick_keys.end());

  const size_t num_bricks = brick_keys.size();
  r_phi_bricks.resize(num_bricks * 64, band_world);

  threading::parallel_for(IndexRange(int64_t(num_bricks)), 16, [&](const IndexRange r) {
    openvdb::FloatGrid::ConstAccessor acc = vdb_sdf->getConstAccessor();
    for (const int64_t bi : r) {
      int bx, by, bz;
      unpack_brick_key(brick_keys[size_t(bi)], bx, by, bz);
      float *dst = r_phi_bricks.data() + size_t(bi) * 64;
      for (int lz = 0; lz < 4; ++lz) {
        for (int ly = 0; ly < 4; ++ly) {
          for (int lx = 0; lx < 4; ++lx) {
            const openvdb::Coord c((bx << 2) + lx, (by << 2) + ly, (bz << 2) + lz);
            dst[lx + 4 * ly + 16 * lz] = acc.getValue(c);
          }
        }
      }
    }
  });
#else
  /* Non-OpenVDB BVH fallback for building sparse 4x4x4 SDF bricks. */
  const int bx0 = floor_div4(0);
  const int by0 = floor_div4(0);
  const int bz0 = floor_div4(0);
  const int bx1 = floor_div4(int(std::ceil((r_aabb_max.x - r_sdf_origin.x) / sdf_dx)));
  const int by1 = floor_div4(int(std::ceil((r_aabb_max.y - r_sdf_origin.y) / sdf_dx)));
  const int bz1 = floor_div4(int(std::ceil((r_aabb_max.z - r_sdf_origin.z) / sdf_dx)));
  const int64_t count = int64_t(bx1 - bx0 + 1) * int64_t(by1 - by0 + 1) * int64_t(bz1 - bz0 + 1);
  if (count <= 0 || count > 262144) {
    return;
  }
  BVHTree *tree = BLI_bvhtree_new(int(corner_tris.size()), 0.0f, 4, 6);
  for (const int64_t i : corner_tris.index_range()) {
    const int3 &t = corner_tris[i];
    const float3 pts[3] = {
        positions[corner_verts[t.x]], positions[corner_verts[t.y]], positions[corner_verts[t.z]]};
    BLI_bvhtree_insert(tree, int(i), pts[0], 3);
  }
  BLI_bvhtree_balance(tree);

  struct BvhMeshCtx {
    Span<float3> pos;
    Span<int> cverts;
    Span<int3> ctris;
  } ctx{positions, corner_verts, corner_tris};

  auto nearest_cb = [](void *userdata, const int index, const float co[3], BVHTreeNearest *nearest) {
    const BvhMeshCtx &c = *static_cast<const BvhMeshCtx *>(userdata);
    const int3 &t = c.ctris[index];
    float closest[3];
    closest_on_tri_to_point_v3(closest,
                               co,
                               c.pos[c.cverts[t.x]],
                               c.pos[c.cverts[t.y]],
                               c.pos[c.cverts[t.z]]);
    const float d2 = math::length_squared(float3(closest) - float3(co));
    if (d2 < nearest->dist_sq) {
      nearest->index = index;
      nearest->dist_sq = d2;
      copy_v3_v3(nearest->co, closest);
      normal_tri_v3(
          nearest->no, c.pos[c.cverts[t.x]], c.pos[c.cverts[t.y]], c.pos[c.cverts[t.z]]);
    }
  };

  for (int bz = bz0; bz <= bz1; ++bz) {
    for (int by = by0; by <= by1; ++by) {
      for (int bx = bx0; bx <= bx1; ++bx) {
        uint32_t key = 0;
        if (pack_brick_key_checked(bx, by, bz, key)) {
          brick_keys.push_back(key);
        }
      }
    }
  }
  const size_t num_bricks = brick_keys.size();
  r_phi_bricks.resize(num_bricks * 64, band_world);
  threading::parallel_for(IndexRange(int64_t(num_bricks)), 8, [&](const IndexRange r) {
    for (const int64_t bi : r) {
      int bx, by, bz;
      unpack_brick_key(brick_keys[size_t(bi)], bx, by, bz);
      float *dst = r_phi_bricks.data() + size_t(bi) * 64;
      for (int lz = 0; lz < 4; ++lz) {
        for (int ly = 0; ly < 4; ++ly) {
          for (int lx = 0; lx < 4; ++lx) {
            const float3 p = r_sdf_origin +
                             float3(float((bx << 2) + lx) + 0.5f,
                                    float((by << 2) + ly) + 0.5f,
                                    float((bz << 2) + lz) + 0.5f) *
                                 sdf_dx;
            BVHTreeNearest nearest{};
            nearest.index = -1;
            nearest.dist_sq = band_world * band_world;
            BLI_bvhtree_find_nearest(tree, p, &nearest, nearest_cb, &ctx);
            if (nearest.index >= 0) {
              const float d = std::sqrt(std::max(nearest.dist_sq, 0.0f));
              const float sign = (math::dot(p - float3(nearest.co), float3(nearest.no)) < 0.0f) ?
                                     -1.0f :
                                     1.0f;
              dst[lx + 4 * ly + 16 * lz] = sign * d;
            }
          }
        }
      }
    }
  });
  BLI_bvhtree_free(tree);
#endif

  /* Optional surface velocity bricks for AnimatedDeforming colliders via BVH nearest triangle. */
  if (r_vel_bricks != nullptr && opt_vert_velocities != nullptr &&
      opt_vert_velocities->size() == positions.size())
  {
    const size_t num_bricks = brick_keys.size();
    r_vel_bricks->resize(num_bricks * 64, cuda::MpmCudaVec3{0.0f, 0.0f, 0.0f});

    BVHTree *tree = BLI_bvhtree_new(int(corner_tris.size()), 0.0f, 4, 6);
    if (tree != nullptr) {
      for (const int64_t i : corner_tris.index_range()) {
        const int3 &t = corner_tris[i];
        const float3 pts[3] = {positions[corner_verts[t.x]],
                               positions[corner_verts[t.y]],
                               positions[corner_verts[t.z]]};
        BLI_bvhtree_insert(tree, int(i), pts[0], 3);
      }
      BLI_bvhtree_balance(tree);

      struct VelBvhCtx {
        Span<float3> pos;
        Span<int> cverts;
        Span<int3> ctris;
      } vctx{positions, corner_verts, corner_tris};

      auto nearest_vel_cb =
          [](void *userdata, const int index, const float co[3], BVHTreeNearest *nearest) {
            const VelBvhCtx &c = *static_cast<const VelBvhCtx *>(userdata);
            const int3 &t = c.ctris[index];
            float closest[3];
            closest_on_tri_to_point_v3(closest,
                                       co,
                                       c.pos[c.cverts[t.x]],
                                       c.pos[c.cverts[t.y]],
                                       c.pos[c.cverts[t.z]]);
            const float d2 = math::length_squared(float3(closest) - float3(co));
            if (d2 < nearest->dist_sq) {
              nearest->index = index;
              nearest->dist_sq = d2;
              copy_v3_v3(nearest->co, closest);
            }
          };

      threading::parallel_for(IndexRange(int64_t(num_bricks)), 8, [&](const IndexRange r) {
        for (const int64_t bi : r) {
          int bx, by, bz;
          unpack_brick_key(brick_keys[size_t(bi)], bx, by, bz);
          cuda::MpmCudaVec3 *vdst = r_vel_bricks->data() + size_t(bi) * 64;
          for (int lz = 0; lz < 4; ++lz) {
            for (int ly = 0; ly < 4; ++ly) {
              for (int lx = 0; lx < 4; ++lx) {
                const float3 p = r_sdf_origin +
                                 float3(float((bx << 2) + lx) + 0.5f,
                                        float((by << 2) + ly) + 0.5f,
                                        float((bz << 2) + lz) + 0.5f) *
                                     sdf_dx;
                BVHTreeNearest nearest{};
                nearest.index = -1;
                nearest.dist_sq = std::numeric_limits<float>::max();
                BLI_bvhtree_find_nearest(tree, p, &nearest, nearest_vel_cb, &vctx);
                if (nearest.index >= 0) {
                  const int3 &t = corner_tris[nearest.index];
                  const int v0 = corner_verts[t.x];
                  const int v1 = corner_verts[t.y];
                  const int v2 = corner_verts[t.z];
                  float bary[3], closest[3];
                  closest_on_tri_to_point_v3(
                      closest, bary, p, positions[v0], positions[v1], positions[v2]);
                  const float3 vel = (*opt_vert_velocities)[v0] * bary[0] +
                                     (*opt_vert_velocities)[v1] * bary[1] +
                                     (*opt_vert_velocities)[v2] * bary[2];
                  vdst[lx + 4 * ly + 16 * lz] = to_cuda_v3(vel);
                }
              }
            }
          }
        }
      });
      BLI_bvhtree_free(tree);
    }
  }

  const uint32_t table_cap = next_pow2_u32(std::max<uint32_t>(16u, uint32_t(brick_keys.size()) * 4u));
  const uint32_t hash_mask = table_cap - 1u;
  r_hash_keys.assign(table_cap, cuda::MPM_CUDA_EMPTY_KEY);
  r_hash_brick_ids.assign(table_cap, 0u);
  for (uint32_t bi = 0; bi < uint32_t(brick_keys.size()); ++bi) {
    insert_sdf_brick_hash(r_hash_keys, r_hash_brick_ids, hash_mask, brick_keys[bi], bi);
  }
}

static bool extract_mesh_vertex_velocities(const Mesh &curr_mesh,
                                           const Mesh *prev_mesh,
                                           const float frame_dt,
                                           Vector<float3> &r_velocities,
                                           bool &r_is_rigid_guess)
{
  const int64_t n = curr_mesh.verts_num;
  r_velocities.reinitialize(n);
  r_velocities.fill(float3(0.0f));
  r_is_rigid_guess = false;
  if (n == 0 || frame_dt <= 1.0e-7f) {
    return false;
  }

  const Span<float3> curr_pos = curr_mesh.vert_positions();
  if (prev_mesh != nullptr && prev_mesh->verts_num == n) {
    const Span<float3> prev_pos = prev_mesh->vert_positions();
    const float inv_dt = 1.0f / frame_dt;
    threading::parallel_for(IndexRange(n), 2048, [&](const IndexRange r) {
      for (const int64_t i : r) {
        r_velocities[i] = (curr_pos[i] - prev_pos[i]) * inv_dt;
      }
    });
    /* Quick rigid check: sample pairwise edge lengths at up to 32 pairs. */
    r_is_rigid_guess = true;
    const int64_t stride = std::max<int64_t>(1, n / 32);
    for (int64_t i = 0; i + stride < n; i += stride) {
      const float d0 = math::distance(prev_pos[i], prev_pos[i + stride]);
      const float d1 = math::distance(curr_pos[i], curr_pos[i + stride]);
      if (std::abs(d1 - d0) > 1.0e-3f * std::max(1.0f, d0)) {
        r_is_rigid_guess = false;
        break;
      }
    }
    return true;
  }

  /* Fallback: look up authored `velocity` / `v` point attribute. */
  const bke::AttributeAccessor attrs = curr_mesh.attributes();
  bke::AttributeReader<float3> vel_r = attrs.lookup<float3>(mpm_names::attr_velocity,
                                                            bke::AttrDomain::Point);
  if (!vel_r) {
    vel_r = attrs.lookup<float3>(mpm_names::attr_velocity_houdini, bke::AttrDomain::Point);
  }
  if (vel_r) {
    vel_r.varray.materialize(r_velocities.as_mutable_span());
    return true;
  }
  return false;
}

/** Compute rigid motion (Kabsch 3x3 SVD) from `src_pos` -> `dst_pos`. */
static void fit_rigid_transform(const Span<float3> src_pos,
                                const Span<float3> dst_pos,
                                float3 &r_src_centroid,
                                float3 &r_dst_centroid,
                                Mat3 &r_rot_src_to_dst)
{
  const int64_t n = std::min(src_pos.size(), dst_pos.size());
  r_src_centroid = float3(0.0f);
  r_dst_centroid = float3(0.0f);
  r_rot_src_to_dst = Mat3::identity();
  if (n <= 0) {
    return;
  }
  const int64_t step = std::max<int64_t>(1, n / 256);
  int64_t cnt = 0;
  for (int64_t i = 0; i < n; i += step) {
    r_src_centroid += src_pos[i];
    r_dst_centroid += dst_pos[i];
    ++cnt;
  }
  r_src_centroid /= float(cnt);
  r_dst_centroid /= float(cnt);

  /* H = sum((p_dst - c_dst) * (p_src - c_src)^T) = U * S * V^T => R = U * V^T */
  Mat3 H = Mat3::zero();
  for (int64_t i = 0; i < n; i += step) {
    const float3 ps = src_pos[i] - r_src_centroid;
    const float3 pd = dst_pos[i] - r_dst_centroid;
    H(0, 0) += pd.x * ps.x;
    H(0, 1) += pd.x * ps.y;
    H(0, 2) += pd.x * ps.z;
    H(1, 0) += pd.y * ps.x;
    H(1, 1) += pd.y * ps.y;
    H(1, 2) += pd.y * ps.z;
    H(2, 0) += pd.z * ps.x;
    H(2, 1) += pd.z * ps.y;
    H(2, 2) += pd.z * ps.z;
  }
  const float fnorm = H(0, 0) * H(0, 0) + H(1, 1) * H(1, 1) + H(2, 2) * H(2, 2) +
                      H(0, 1) * H(0, 1) + H(0, 2) * H(0, 2) + H(1, 0) * H(1, 0) +
                      H(1, 2) * H(1, 2) + H(2, 0) * H(2, 0) + H(2, 1) * H(2, 1);
  if (fnorm < 1.0e-12f) {
    return;
  }
  Mat3 U, V;
  float3 sigma;
  signed_svd_3x3(H, U, sigma, V);
  /* Proper rotation det = +1: if det(U*V^T) < 0, flip column 2 of U. */
  r_rot_src_to_dst = mat3_mul_diag_transpose(U, float3(1.0f, 1.0f, 1.0f), V);
  if (mat3_det(r_rot_src_to_dst) < 0.0f) {
    r_rot_src_to_dst = mat3_mul_diag_transpose(U, float3(1.0f, 1.0f, -1.0f), V);
  }
}

static float3 rotation_matrix_to_rotvec(const Mat3 &R)
{
  const float trace = R(0, 0) + R(1, 1) + R(2, 2);
  const float cos_theta = std::clamp(0.5f * (trace - 1.0f), -1.0f, 1.0f);
  const float theta = std::acos(cos_theta);
  if (theta < 1.0e-6f) {
    return float3(0.5f * (R(2, 1) - R(1, 2)),
                  0.5f * (R(0, 2) - R(2, 0)),
                  0.5f * (R(1, 0) - R(0, 1)));
  }
  const float3 axis(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
  const float len = math::length(axis);
  if (len > 1.0e-7f) {
    return (theta / len) * axis;
  }
  return float3(0.0f);
}

static uint64_t hash_mesh_topology(const Mesh &mesh)
{
  uint64_t h = 14695981039346656037ULL;
  const int64_t vn = mesh.verts_num;
  const int64_t fn = mesh.faces_num;
  h = fnv1a_bytes(h, &vn, sizeof(vn));
  h = fnv1a_bytes(h, &fn, sizeof(fn));
  const Span<int> cverts = mesh.corner_verts();
  if (!cverts.is_empty()) {
    const int64_t step = std::max<int64_t>(1, cverts.size() / 64);
    for (int64_t i = 0; i < cverts.size(); i += step) {
      h = fnv1a_bytes(h, &cverts[i], sizeof(int));
    }
  }
  return h;
}

static uint64_t hash_mesh_geometry_full(const Mesh &mesh, const float sdf_dx)
{
  uint64_t h = hash_mesh_topology(mesh);
  h = fnv1a_bytes(h, &sdf_dx, sizeof(sdf_dx));
  const Span<float3> pos = mesh.vert_positions();
  if (!pos.is_empty()) {
    h = fnv1a_bytes(h, pos.data(), size_t(pos.size_in_bytes()));
  }
  return h;
}

static void materialize_colliders_sdf_pool(const Span<std::shared_ptr<CachedColliderSdf>> sdfs,
                                           cuda::MpmCudaCollidersIO &r_io)
{
  r_io.sdf_hash_keys.clear();
  r_io.sdf_hash_brick_ids.clear();
  r_io.sdf_phi_bricks.clear();
  r_io.sdf_vel_bricks.clear();
  r_io.sdf_bricks_omitted = false;

  size_t total_hash = 0;
  size_t total_phi = 0;
  size_t total_vel = 0;
  for (int64_t i = 0; i < sdfs.size(); ++i) {
    const CachedColliderSdf &s = *sdfs[i];
    total_hash += s.hash_keys.size();
    total_phi += s.phi_bricks.size();
    if ((r_io.colliders[size_t(i)].flags & cuda::MPM_CUDA_COL_HAS_VEL_BRICKS) != 0u) {
      total_vel = size_t(r_io.colliders[size_t(i)].sdf_brick_offset) * 64u + s.vel_bricks.size();
    }
  }
  r_io.sdf_hash_keys.reserve(total_hash);
  r_io.sdf_hash_brick_ids.reserve(total_hash);
  r_io.sdf_phi_bricks.reserve(total_phi);
  if (total_vel > 0) {
    r_io.sdf_vel_bricks.reserve(total_vel);
  }

  for (int64_t i = 0; i < sdfs.size(); ++i) {
    const CachedColliderSdf &s = *sdfs[i];
    const cuda::MpmCudaColliderMeta &meta = r_io.colliders[size_t(i)];
    r_io.sdf_hash_keys.insert(r_io.sdf_hash_keys.end(), s.hash_keys.begin(), s.hash_keys.end());
    r_io.sdf_hash_brick_ids.insert(
        r_io.sdf_hash_brick_ids.end(), s.hash_brick_ids.begin(), s.hash_brick_ids.end());
    r_io.sdf_phi_bricks.insert(
        r_io.sdf_phi_bricks.end(), s.phi_bricks.begin(), s.phi_bricks.end());
    if ((meta.flags & cuda::MPM_CUDA_COL_HAS_VEL_BRICKS) != 0u) {
      const size_t target_offset = size_t(meta.sdf_brick_offset) * 64u;
      if (r_io.sdf_vel_bricks.size() < target_offset) {
        r_io.sdf_vel_bricks.resize(target_offset, cuda::MpmCudaVec3{0.0f, 0.0f, 0.0f});
      }
      r_io.sdf_vel_bricks.insert(
          r_io.sdf_vel_bricks.end(), s.vel_bricks.begin(), s.vel_bricks.end());
    }
  }
}

static void build_colliders_io(const Span<MpmColliderDesc> colliders,
                               const float default_dx,
                               const float frame_dt,
                               const uint64_t cuda_cache_key_for_skip,
                               const MpmCouplingInputs *coupling_in,
                               cuda::MpmCudaCollidersIO &r_io,
                               Vector<std::shared_ptr<CachedColliderSdf>> &r_resolved_sdfs,
                               float &r_max_collider_speed)
{
  r_io = cuda::MpmCudaCollidersIO{};
  r_resolved_sdfs.clear();
  r_max_collider_speed = 0.0f;
  uint32_t running_hash_size = 0u;
  uint32_t running_brick_count = 0u;
  size_t expected_vel_size = 0u;

  for (int64_t ci = 0; ci < colliders.size(); ++ci) {
    const MpmColliderDesc &col = colliders[ci];
    if (!col.enable || col.geometry.is_empty()) {
      continue;
    }
    const bke::GeometrySet realized_curr = realize_copy(col.geometry);
    const Mesh *curr_mesh = realized_curr.get_mesh();
    if (curr_mesh == nullptr || curr_mesh->verts_num == 0 || curr_mesh->corner_tris().is_empty()) {
      continue;
    }

    const bke::GeometrySet realized_prev = (!col.previous_geometry.is_empty()) ?
                                               realize_copy(col.previous_geometry) :
                                               bke::GeometrySet();
    const Mesh *prev_mesh = realized_prev.get_mesh();

    const float sdf_dx = std::max(
        1.0e-4f, (col.voxel_size > 1.0e-5f) ? col.voxel_size : (0.5f * default_dx));
    const float margin = std::max(col.thickness_margin, 0.0f);
    const float half_band_voxels = std::max(4.0f, std::ceil(margin / sdf_dx) + 3.0f);

    Vector<float3> vert_vels;
    bool is_rigid_guess = false;
    const bool has_vel = (col.motion_mode != MpmColliderMotionMode::Static) &&
                         extract_mesh_vertex_velocities(
                             *curr_mesh, prev_mesh, frame_dt, vert_vels, is_rigid_guess);

    MpmColliderMotionMode resolved_mode = col.motion_mode;
    if (resolved_mode == MpmColliderMotionMode::Auto) {
      if (!has_vel) {
        resolved_mode = MpmColliderMotionMode::Static;
      }
      else if (is_rigid_guess) {
        resolved_mode = MpmColliderMotionMode::AnimatedRigid;
      }
      else {
        resolved_mode = MpmColliderMotionMode::AnimatedDeforming;
      }
    }

    const Span<float3> curr_pos = curr_mesh->vert_positions();
    const Span<int> cverts = curr_mesh->corner_verts();
    const Span<int3> ctris = curr_mesh->corner_tris();

    cuda::MpmCudaColliderMeta meta{};
    meta.lin_vel_friction = {0.0f, 0.0f, 0.0f, std::clamp(col.friction, 0.0f, 10.0f)};
    meta.ang_vel_restitution = {0.0f, 0.0f, 0.0f, std::clamp(col.bounce, 0.0f, 2.0f)};
    meta.pivot_adhesion = {0.0f, 0.0f, 0.0f, std::clamp(col.adhesion, 0.0f, 1.0f)};

    uint32_t flags = (uint32_t(col.collision_type) & 3u) |
                     ((uint32_t(resolved_mode) & 3u) << 2u) | cuda::MPM_CUDA_COL_ENABLED;
    if (col.kill_particles) {
      flags |= cuda::MPM_CUDA_COL_KILL_PARTICLES;
    }

    std::shared_ptr<CachedColliderSdf> cached_sdf;
    uint64_t cache_key = 0;

    if (resolved_mode == MpmColliderMotionMode::Static ||
        resolved_mode == MpmColliderMotionMode::AnimatedRigid)
    {
      /* Use collider_id + topology hash so rigid animated colliders reuse local SDF bricks. */
      const uint64_t topo_h = hash_mesh_topology(*curr_mesh);
      const uint64_t rigid_key = (col.collider_id != 0) ?
                                     (col.collider_id ^ (topo_h * 0x9e3779b97f4a7c15ULL)) :
                                     hash_mesh_geometry_full(*curr_mesh, sdf_dx);

      std::shared_ptr<CachedColliderSdf> existing;
      if (resolved_mode == MpmColliderMotionMode::AnimatedRigid && col.collider_id != 0) {
        std::lock_guard<std::mutex> lock(collider_sdf_cache_mutex());
        auto it = collider_sdf_caches().find(rigid_key);
        if (it != collider_sdf_caches().end() && it->second &&
            it->second->verts_num == curr_mesh->verts_num &&
            it->second->faces_num == curr_mesh->faces_num &&
            std::abs(it->second->sdf_inv_dx - 1.0f / sdf_dx) < 1.0e-4f)
        {
          existing = it->second;
        }
      }
      else {
        const uint64_t static_h = hash_mesh_geometry_full(*curr_mesh, sdf_dx);
        std::lock_guard<std::mutex> lock(collider_sdf_cache_mutex());
        auto it = collider_sdf_caches().find(static_h);
        if (it != collider_sdf_caches().end()) {
          existing = it->second;
        }
        cache_key = static_h;
      }

      if (!existing) {
        existing = std::make_shared<CachedColliderSdf>();
        existing->verts_num = curr_mesh->verts_num;
        existing->faces_num = curr_mesh->faces_num;
        existing->topo_hash = topo_h;
        existing->sdf_inv_dx = 1.0f / sdf_dx;

        /* Center local SDF around initial mesh centroid for rigid transform reuse. */
        float3 c0(0.0f);
        for (const float3 &p : curr_pos) {
          c0 += p;
        }
        c0 /= float(std::max<int64_t>(1, curr_pos.size()));
        existing->ref_centroid = c0;
        existing->ref_positions.resize(curr_pos.size());
        for (int64_t vi = 0; vi < curr_pos.size(); ++vi) {
          existing->ref_positions[vi] = curr_pos[vi] - c0;
        }

        build_sparse_4x4x4_sdf_from_mesh(existing->ref_positions.as_span(),
                                         cverts,
                                         ctris,
                                         sdf_dx,
                                         half_band_voxels,
                                         nullptr,
                                         existing->sdf_origin,
                                         existing->sdf_background,
                                         existing->local_aabb_min,
                                         existing->local_aabb_max,
                                         existing->hash_keys,
                                         existing->hash_brick_ids,
                                         existing->phi_bricks,
                                         nullptr);

        cache_key = (resolved_mode == MpmColliderMotionMode::AnimatedRigid && col.collider_id != 0) ?
                        rigid_key :
                        hash_mesh_geometry_full(*curr_mesh, sdf_dx);
        existing->geometry_hash = cache_key;
        std::lock_guard<std::mutex> lock(collider_sdf_cache_mutex());
        if (collider_sdf_caches().size() > 128) {
          collider_sdf_caches().clear();
        }
        collider_sdf_caches()[cache_key] = existing;
      }

      cached_sdf = existing;
      cache_key = existing->geometry_hash;

      /* Compute world-to-local transform from current world vertices vs cached ref_positions.
       * For Static colliders, use exact identity rotation (zero SVD symmetry-flip risk on slabs). */
      float3 ref_c(0.0f);
      float3 curr_c = existing->ref_centroid;
      Mat3 R_ref_to_curr = Mat3::identity();
      if (resolved_mode == MpmColliderMotionMode::AnimatedRigid) {
        fit_rigid_transform(
            existing->ref_positions.as_span(), curr_pos, ref_c, curr_c, R_ref_to_curr);
      }

      /* w2l = R^T * (x - curr_c) + ref_c */
      const float3 t_w2l = ref_c - float3(
          R_ref_to_curr(0, 0) * curr_c.x + R_ref_to_curr(1, 0) * curr_c.y +
              R_ref_to_curr(2, 0) * curr_c.z,
          R_ref_to_curr(0, 1) * curr_c.x + R_ref_to_curr(1, 1) * curr_c.y +
              R_ref_to_curr(2, 1) * curr_c.z,
          R_ref_to_curr(0, 2) * curr_c.x + R_ref_to_curr(1, 2) * curr_c.y +
              R_ref_to_curr(2, 2) * curr_c.z);
      meta.w2l_row0 = {R_ref_to_curr(0, 0), R_ref_to_curr(1, 0), R_ref_to_curr(2, 0), t_w2l.x};
      meta.w2l_row1 = {R_ref_to_curr(0, 1), R_ref_to_curr(1, 1), R_ref_to_curr(2, 1), t_w2l.y};
      meta.w2l_row2 = {R_ref_to_curr(0, 2), R_ref_to_curr(1, 2), R_ref_to_curr(2, 2), t_w2l.z};

      /* Rigid velocity from prev_mesh -> curr_mesh if available. */
      if (resolved_mode == MpmColliderMotionMode::AnimatedRigid && prev_mesh != nullptr &&
          prev_mesh->verts_num == curr_mesh->verts_num && frame_dt > 1.0e-7f)
      {
        float3 prev_c(0.0f), dummy_c(0.0f);
        Mat3 R_prev_to_curr = Mat3::identity();
        fit_rigid_transform(
            prev_mesh->vert_positions(), curr_pos, prev_c, dummy_c, R_prev_to_curr);
        const float3 lin_v = (curr_c - prev_c) / frame_dt;
        const float3 ang_v = rotation_matrix_to_rotvec(R_prev_to_curr) / frame_dt;
        meta.lin_vel_friction.x = lin_v.x;
        meta.lin_vel_friction.y = lin_v.y;
        meta.lin_vel_friction.z = lin_v.z;
        meta.ang_vel_restitution.x = ang_v.x;
        meta.ang_vel_restitution.y = ang_v.y;
        meta.ang_vel_restitution.z = ang_v.z;
        meta.pivot_adhesion.x = curr_c.x;
        meta.pivot_adhesion.y = curr_c.y;
        meta.pivot_adhesion.z = curr_c.z;

        const float speed = math::length(lin_v) +
                            math::length(ang_v) *
                                math::length(existing->local_aabb_max - existing->local_aabb_min);
        r_max_collider_speed = std::max(r_max_collider_speed, speed);
        if (speed > 1.0e-6f) {
          flags |= cuda::MPM_CUDA_COL_IS_MOVING;
        }
      }

      /* World AABB over transformed local_aabb corners + margin. */
      float3 wbmin(std::numeric_limits<float>::max());
      float3 wbmax(-std::numeric_limits<float>::max());
      for (int c = 0; c < 8; ++c) {
        const float3 lp((c & 1) ? existing->local_aabb_max.x : existing->local_aabb_min.x,
                        (c & 2) ? existing->local_aabb_max.y : existing->local_aabb_min.y,
                        (c & 4) ? existing->local_aabb_max.z : existing->local_aabb_min.z);
        const float3 dl = lp - ref_c;
        const float3 wp(curr_c.x + R_ref_to_curr(0, 0) * dl.x + R_ref_to_curr(0, 1) * dl.y +
                            R_ref_to_curr(0, 2) * dl.z,
                        curr_c.y + R_ref_to_curr(1, 0) * dl.x + R_ref_to_curr(1, 1) * dl.y +
                            R_ref_to_curr(1, 2) * dl.z,
                        curr_c.z + R_ref_to_curr(2, 0) * dl.x + R_ref_to_curr(2, 1) * dl.y +
                            R_ref_to_curr(2, 2) * dl.z);
        wbmin = math::min(wbmin, wp);
        wbmax = math::max(wbmax, wp);
      }
      meta.aabb_min_margin = {wbmin.x - margin, wbmin.y - margin, wbmin.z - margin, margin};
      meta.aabb_max_inv_dx = {
          wbmax.x + margin, wbmax.y + margin, wbmax.z + margin, existing->sdf_inv_dx};
      meta.sdf_origin_band = {existing->sdf_origin.x,
                              existing->sdf_origin.y,
                              existing->sdf_origin.z,
                              existing->sdf_background};
    }
    else {
      /* AnimatedDeforming: world-space narrow-band 4^3 SDF + surface velocity bricks. */
      cached_sdf = std::make_shared<CachedColliderSdf>();
      cached_sdf->sdf_inv_dx = 1.0f / sdf_dx;
      const Span<float3> vert_vels_span = vert_vels.as_span();
      build_sparse_4x4x4_sdf_from_mesh(curr_pos,
                                       cverts,
                                       ctris,
                                       sdf_dx,
                                       half_band_voxels,
                                       has_vel ? &vert_vels_span : nullptr,
                                       cached_sdf->sdf_origin,
                                       cached_sdf->sdf_background,
                                       cached_sdf->local_aabb_min,
                                       cached_sdf->local_aabb_max,
                                       cached_sdf->hash_keys,
                                       cached_sdf->hash_brick_ids,
                                       cached_sdf->phi_bricks,
                                       has_vel ? &cached_sdf->vel_bricks : nullptr);
      cache_key = hash_mesh_geometry_full(*curr_mesh, sdf_dx) ^ uint64_t(ci + 1) * 0x517cc1b727220a95ULL;
      if (has_vel && !cached_sdf->vel_bricks.empty()) {
        flags |= cuda::MPM_CUDA_COL_HAS_VEL_BRICKS | cuda::MPM_CUDA_COL_IS_MOVING;
        for (const float3 &v : vert_vels) {
          r_max_collider_speed = std::max(r_max_collider_speed, math::length(v));
        }
      }
      meta.aabb_min_margin = {cached_sdf->local_aabb_min.x - margin,
                              cached_sdf->local_aabb_min.y - margin,
                              cached_sdf->local_aabb_min.z - margin,
                              margin};
      meta.aabb_max_inv_dx = {cached_sdf->local_aabb_max.x + margin,
                              cached_sdf->local_aabb_max.y + margin,
                              cached_sdf->local_aabb_max.z + margin,
                              cached_sdf->sdf_inv_dx};
      meta.sdf_origin_band = {cached_sdf->sdf_origin.x,
                              cached_sdf->sdf_origin.y,
                              cached_sdf->sdf_origin.z,
                              cached_sdf->sdf_background};
    }

    if (!cached_sdf || cached_sdf->hash_keys.empty() || cached_sdf->phi_bricks.empty()) {
      continue;
    }

    meta.sdf_hash_offset = running_hash_size;
    meta.sdf_hash_mask = uint32_t(cached_sdf->hash_keys.size() - 1u);
    meta.sdf_brick_offset = running_brick_count;
    meta.flags = flags;

    if ((flags & cuda::MPM_CUDA_COL_HAS_VEL_BRICKS) != 0u) {
      expected_vel_size = size_t(running_brick_count) * 64u + cached_sdf->vel_bricks.size();
    }
    running_hash_size += uint32_t(cached_sdf->hash_keys.size());
    running_brick_count += uint32_t(cached_sdf->phi_bricks.size() / 64u);

    r_io.colliders.push_back(meta);
    r_io.collider_cache_keys.push_back(cache_key);
    int32_t rbd_id = -1;
    coupling::CouplingVec3 rbd_com = {};
    if (coupling_in != nullptr && ci < coupling_in->num_colliders &&
        coupling_in->collider_rbd_ids != nullptr)
    {
      rbd_id = coupling_in->collider_rbd_ids[ci];
      if (coupling_in->collider_coms != nullptr) {
        rbd_com = coupling_in->collider_coms[ci];
      }
    }
    r_io.collider_rbd_ids.push_back(rbd_id);
    r_io.collider_coms.push_back(rbd_com);
    r_resolved_sdfs.append(std::move(cached_sdf));
  }

  if (!r_resolved_sdfs.is_empty()) {
    bool skip_sdf_copy = false;
#ifdef WITH_MPM_CUDA
    const size_t expected_phi_size = size_t(running_brick_count) * 64u;
    if (cuda_cache_key_for_skip != 0ULL &&
        cuda::mpm_solver_cuda_colliders_cached(
            cuda_cache_key_for_skip, r_io.collider_cache_keys, expected_phi_size, expected_vel_size))
    {
      skip_sdf_copy = true;
    }
#else
    UNUSED_VARS(cuda_cache_key_for_skip, expected_vel_size);
#endif
    if (skip_sdf_copy) {
      r_io.sdf_bricks_omitted = true;
    }
    else {
      materialize_colliders_sdf_pool(r_resolved_sdfs.as_span(), r_io);
    }
  }
}

static bool sample_collider_sdf_world(const cuda::MpmCudaCollidersIO &colliders_io,
                                      const size_t col_idx,
                                      const float3 &world_pos,
                                      float &r_phi,
                                      float3 &r_normal,
                                      float3 &r_surf_vel)
{
  const cuda::MpmCudaColliderMeta &m = colliders_io.colliders[col_idx];
  const float margin = m.aabb_min_margin.w;
  if (world_pos.x < m.aabb_min_margin.x || world_pos.y < m.aabb_min_margin.y ||
      world_pos.z < m.aabb_min_margin.z || world_pos.x > m.aabb_max_inv_dx.x ||
      world_pos.y > m.aabb_max_inv_dx.y || world_pos.z > m.aabb_max_inv_dx.z)
  {
    return false;
  }

  /* World -> local position. */
  const float3 lp(m.w2l_row0.x * world_pos.x + m.w2l_row0.y * world_pos.y +
                      m.w2l_row0.z * world_pos.z + m.w2l_row0.w,
                  m.w2l_row1.x * world_pos.x + m.w2l_row1.y * world_pos.y +
                      m.w2l_row1.z * world_pos.z + m.w2l_row1.w,
                  m.w2l_row2.x * world_pos.x + m.w2l_row2.y * world_pos.y +
                      m.w2l_row2.z * world_pos.z + m.w2l_row2.w);

  const float3 sdf_orig(m.sdf_origin_band.x, m.sdf_origin_band.y, m.sdf_origin_band.z);
  const float inv_dx = m.aabb_max_inv_dx.w;
  const float bg = m.sdf_origin_band.w;

  const uint32_t *hkeys = colliders_io.sdf_hash_keys.data() + m.sdf_hash_offset;
  const uint32_t *hbids = colliders_io.sdf_hash_brick_ids.data() + m.sdf_hash_offset;
  const float *phi_base = colliders_io.sdf_phi_bricks.data() + size_t(m.sdf_brick_offset) * 64u;

  auto fetch_phi = [&](const int ix, const int iy, const int iz) -> float {
    const int bx = floor_div4(ix);
    const int by = floor_div4(iy);
    const int bz = floor_div4(iz);
    uint32_t key = 0;
    if (!pack_brick_key_checked(bx, by, bz, key)) {
      return bg;
    }
    const int bid = find_sdf_brick_in_table(hkeys, hbids, m.sdf_hash_mask, key);
    if (bid < 0) {
      return bg;
    }
    const int lx = ix - (bx << 2);
    const int ly = iy - (by << 2);
    const int lz = iz - (bz << 2);
    return phi_base[size_t(bid) * 64u + size_t(lx + 4 * ly + 16 * lz)];
  };

  const float3 u = (lp - sdf_orig) * inv_dx - float3(0.5f);
  const int ix = int(std::floor(u.x));
  const int iy = int(std::floor(u.y));
  const int iz = int(std::floor(u.z));
  const float fx = u.x - float(ix);
  const float fy = u.y - float(iy);
  const float fz = u.z - float(iz);

  const float c000 = fetch_phi(ix, iy, iz);
  const float c100 = fetch_phi(ix + 1, iy, iz);
  const float c010 = fetch_phi(ix, iy + 1, iz);
  const float c110 = fetch_phi(ix + 1, iy + 1, iz);
  const float c001 = fetch_phi(ix, iy, iz + 1);
  const float c101 = fetch_phi(ix + 1, iy, iz + 1);
  const float c011 = fetch_phi(ix, iy + 1, iz + 1);
  const float c111 = fetch_phi(ix + 1, iy + 1, iz + 1);

  const float x00 = math::interpolate(c000, c100, fx);
  const float x10 = math::interpolate(c010, c110, fx);
  const float x01 = math::interpolate(c001, c101, fx);
  const float x11 = math::interpolate(c011, c111, fx);
  const float y0 = math::interpolate(x00, x10, fy);
  const float y1 = math::interpolate(x01, x11, fy);
  const float raw_phi = math::interpolate(y0, y1, fz);

  r_phi = raw_phi - margin;
  if (r_phi > 0.5f / inv_dx) {
    return false;
  }

  /* Trilinear gradient in local space -> transform back to world space by R = W2L^T. */
  const float dpx = ((c100 - c000) * (1.0f - fy) + (c110 - c010) * fy) * (1.0f - fz) +
                    ((c101 - c001) * (1.0f - fy) + (c111 - c011) * fy) * fz;
  const float dpy = ((c010 - c000) * (1.0f - fx) + (c110 - c100) * fx) * (1.0f - fz) +
                    ((c011 - c001) * (1.0f - fx) + (c111 - c101) * fx) * fz;
  const float dpz = ((c001 - c000) * (1.0f - fx) + (c101 - c100) * fx) * (1.0f - fy) +
                    ((c011 - c010) * (1.0f - fx) + (c111 - c110) * fx) * fy;
  const float3 grad_local(dpx, dpy, dpz);
  const float3 grad_world(m.w2l_row0.x * grad_local.x + m.w2l_row1.x * grad_local.y +
                              m.w2l_row2.x * grad_local.z,
                          m.w2l_row0.y * grad_local.x + m.w2l_row1.y * grad_local.y +
                              m.w2l_row2.y * grad_local.z,
                          m.w2l_row0.z * grad_local.x + m.w2l_row1.z * grad_local.y +
                              m.w2l_row2.z * grad_local.z);
  r_normal = safe_normalize(grad_world, float3(0.0f, 0.0f, 1.0f));

  if ((m.flags & cuda::MPM_CUDA_COL_HAS_VEL_BRICKS) != 0u &&
      !colliders_io.sdf_vel_bricks.empty())
  {
    const int nbx = floor_div4(int(std::round(u.x)));
    const int nby = floor_div4(int(std::round(u.y)));
    const int nbz = floor_div4(int(std::round(u.z)));
    uint32_t key = 0;
    if (pack_brick_key_checked(nbx, nby, nbz, key)) {
      const int bid = find_sdf_brick_in_table(hkeys, hbids, m.sdf_hash_mask, key);
      if (bid >= 0) {
        const int lx = std::clamp(int(std::round(u.x)) - (nbx << 2), 0, 3);
        const int ly = std::clamp(int(std::round(u.y)) - (nby << 2), 0, 3);
        const int lz = std::clamp(int(std::round(u.z)) - (nbz << 2), 0, 3);
        const cuda::MpmCudaVec3 &cv =
            colliders_io.sdf_vel_bricks[size_t(m.sdf_brick_offset + uint32_t(bid)) * 64u +
                                        size_t(lx + 4 * ly + 16 * lz)];
        r_surf_vel = from_cuda_v3(cv);
      }
      else {
        r_surf_vel = float3(0.0f);
      }
    }
    else {
      r_surf_vel = float3(0.0f);
    }
  }
  else {
    const float3 lin_v(m.lin_vel_friction.x, m.lin_vel_friction.y, m.lin_vel_friction.z);
    const float3 ang_v(m.ang_vel_restitution.x, m.ang_vel_restitution.y, m.ang_vel_restitution.z);
    const float3 pivot(m.pivot_adhesion.x, m.pivot_adhesion.y, m.pivot_adhesion.z);
    r_surf_vel = lin_v + math::cross(ang_v, world_pos - pivot);
  }
  return true;
}

static void build_drain_volumes(const Span<MpmSourceDesc> sources,
                                const float default_dx,
                                std::vector<cuda::MpmCudaDrainVolume> &r_drains)
{
  r_drains.clear();
  for (const MpmSourceDesc &src : sources) {
    if (src.emit_mode != MpmEmitMode::Drain || src.geometry.is_empty()) {
      continue;
    }
    const bke::GeometrySet realized = realize_copy(src.geometry);
    if (const Mesh *mesh = realized.get_mesh()) {
      if (mesh->verts_num == 0 || mesh->corner_tris().is_empty()) {
        continue;
      }
      cuda::MpmCudaDrainVolume dv;
      const float sdf_dx = std::max(1.0e-4f, default_dx);
      dv.sdf_inv_dx = 1.0f / sdf_dx;
      float3 origin(0.0f), bmin(0.0f), bmax(0.0f);
      float bg = 0.0f;
      build_sparse_4x4x4_sdf_from_mesh(mesh->vert_positions(),
                                       mesh->corner_verts(),
                                       mesh->corner_tris(),
                                       sdf_dx,
                                       3.5f,
                                       nullptr,
                                       origin,
                                       bg,
                                       bmin,
                                       bmax,
                                       dv.sdf_hash_keys,
                                       dv.sdf_hash_brick_ids,
                                       dv.sdf_phi_bricks,
                                       nullptr);
      dv.sdf_origin = to_cuda_v3(origin);
      dv.aabb_min = to_cuda_v3(bmin);
      dv.aabb_max = to_cuda_v3(bmax);
      r_drains.push_back(std::move(dv));
    }
    else if (const PointCloud *pc = realized.get_pointcloud()) {
      if (pc->totpoint == 0) {
        continue;
      }
      const Bounds<float3> bounds = *pc->bounds_min_max();
      cuda::MpmCudaDrainVolume dv;
      dv.aabb_min = to_cuda_v3(bounds.min);
      dv.aabb_max = to_cuda_v3(bounds.max);
      r_drains.push_back(std::move(dv));
    }
  }
}

static bool point_inside_drain(const cuda::MpmCudaDrainVolume &dv, const float3 &p)
{
  if (p.x < dv.aabb_min.x || p.y < dv.aabb_min.y || p.z < dv.aabb_min.z ||
      p.x > dv.aabb_max.x || p.y > dv.aabb_max.y || p.z > dv.aabb_max.z)
  {
    return false;
  }
  if (dv.sdf_hash_keys.empty() || dv.sdf_phi_bricks.empty()) {
    return true;
  }
  const float3 u = (p - from_cuda_v3(dv.sdf_origin)) * dv.sdf_inv_dx - float3(0.5f);
  const int ix = int(std::floor(u.x));
  const int iy = int(std::floor(u.y));
  const int iz = int(std::floor(u.z));
  const uint32_t mask = uint32_t(dv.sdf_hash_keys.size() - 1u);
  const float fx = u.x - float(ix);
  const float fy = u.y - float(iy);
  const float fz = u.z - float(iz);

  auto fetch = [&](const int x, const int y, const int z) -> float {
    const int bx = floor_div4(x);
    const int by = floor_div4(y);
    const int bz = floor_div4(z);
    uint32_t key = 0;
    if (!pack_brick_key_checked(bx, by, bz, key)) {
      return 1.0f;
    }
    const int bid = find_sdf_brick_in_table(
        dv.sdf_hash_keys.data(), dv.sdf_hash_brick_ids.data(), mask, key);
    if (bid < 0) {
      return 1.0f;
    }
    const int lx = x - (bx << 2);
    const int ly = y - (by << 2);
    const int lz = z - (bz << 2);
    return dv.sdf_phi_bricks[size_t(bid) * 64u + size_t(lx + 4 * ly + 16 * lz)];
  };

  const float x00 = math::interpolate(fetch(ix, iy, iz), fetch(ix + 1, iy, iz), fx);
  const float x10 = math::interpolate(fetch(ix, iy + 1, iz), fetch(ix + 1, iy + 1, iz), fx);
  const float x01 = math::interpolate(fetch(ix, iy, iz + 1), fetch(ix + 1, iy, iz + 1), fx);
  const float x11 = math::interpolate(
      fetch(ix, iy + 1, iz + 1), fetch(ix + 1, iy + 1, iz + 1), fx);
  const float phi = math::interpolate(
      math::interpolate(x00, x10, fy), math::interpolate(x01, x11, fy), fz);
  return phi <= 0.0f;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Force Evaluation & Domain Bounds Helpers
 * \{ */

static float3 eval_mpm_force_accel(const cuda::MpmCudaForce &f,
                                   const float3 &pos,
                                   const float3 &vel,
                                   const float sim_time)
{
  if (!f.enable) {
    return float3(0.0f);
  }
  const float3 fv(f.vector.x, f.vector.y, f.vector.z);
  const float3 fc(f.center.x, f.center.y, f.center.z);
  const float3 fa = safe_normalize(float3(f.axis.x, f.axis.y, f.axis.z));

  float falloff = 1.0f;
  if (f.use_falloff && f.falloff_radius > 1.0e-5f) {
    const float dist = math::distance(pos, fc);
    if (dist >= f.falloff_radius) {
      return float3(0.0f);
    }
    const float t = 1.0f - dist / f.falloff_radius;
    falloff = std::pow(t, std::max(f.falloff_power, 0.01f));
  }

  float3 accel(0.0f);
  switch (f.kind) {
    case cuda::MPM_CUDA_FORCE_GRAVITY_WIND:
      accel = fv * f.strength;
      break;
    case cuda::MPM_CUDA_FORCE_TURBULENCE: {
      const float freq = std::max(f.frequency, 1.0e-3f);
      const float3 sp = pos * freq + float3(sim_time * f.speed);
      accel = float3(hash_noise_3d(sp + float3(11.3f, 0.0f, 0.0f)),
                     hash_noise_3d(sp + float3(0.0f, 27.1f, 0.0f)),
                     hash_noise_3d(sp + float3(0.0f, 0.0f, 43.7f))) *
              f.strength;
      break;
    }
    case cuda::MPM_CUDA_FORCE_VORTEX: {
      const float3 r_vec = pos - fc;
      const float3 r_perp = r_vec - math::dot(r_vec, fa) * fa;
      const float r_len = math::length(r_perp);
      if (r_len > 1.0e-5f) {
        const float3 tang = math::cross(fa, r_perp / r_len);
        accel = tang * f.strength;
      }
      break;
    }
    case cuda::MPM_CUDA_FORCE_RADIAL: {
      const float3 d = pos - fc;
      const float len = math::length(d);
      if (len > 1.0e-5f) {
        accel = (d / len) * f.strength;
      }
      break;
    }
    case cuda::MPM_CUDA_FORCE_DRAG:
      accel = -vel * std::max(f.strength, 0.0f);
      break;
    default:
      break;
  }
  return accel * falloff;
}

static void resolve_container_bounds(const MpmContainerDesc &container,
                                     float3 &r_domain_min,
                                     float3 &r_domain_max,
                                     float3 &r_grid_origin)
{
  r_domain_min = container.domain_min;
  r_domain_max = container.domain_max;
  if (container.bounds_mode == MpmBoundsMode::FromGeometry && !container.bounds_geometry.is_empty())
  {
    const std::optional<Bounds<float3>> b =
        realize_copy(container.bounds_geometry).compute_boundbox_without_instances();
    if (b.has_value()) {
      r_domain_min = b->min;
      r_domain_max = b->max;
    }
  }
  for (int a = 0; a < 3; ++a) {
    if (r_domain_max[a] <= r_domain_min[a] + 1.0e-4f) {
      r_domain_max[a] = r_domain_min[a] + 1.0f;
    }
  }
  r_grid_origin = (container.bounds_mode == MpmBoundsMode::DynamicUnbounded) ? float3(0.0f) :
                                                                             r_domain_min;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Deterministic TBB CPU Sparse 4x4x4 MLS-MPM Solver Fallback
 * \{ */

struct CpuSparseMpmGrid {
  float dx = 0.04f;
  float inv_dx = 25.0f;
  float3 origin = float3(0.0f);
  int num_bricks = 0;

  Vector<uint32_t> brick_keys;
  Vector<int3> brick_coords;
  Vector<uint32_t> hash_keys;
  Vector<int32_t> hash_bids;
  uint32_t hash_mask = 0;

  /* 8-entry positive-octant {0,+1}^3 neighbor brick LUT per active brick. */
  Vector<int32_t> octant_lut;
  /* Per-brick node storage: 64 nodes per brick. */
  Vector<float> node_mass;
  Vector<float3> node_mom;
  Vector<float3> node_vel;
  Vector<uint8_t> node_active;

  /* Carrier particle binning & symmetric 27-neighbor sleep classification. */
  Vector<uint8_t> brick_flags; /* bit0: AWAKE, bit1: FAST_WAKE, bit2: MOVING_COL */
  Vector<uint8_t> brick_state; /* 0 = ASLEEP, 1 = CUSHION, 2 = AWAKE */
  Vector<int32_t> brick_p_offset;
  Vector<int32_t> brick_p_count;
  Vector<int32_t> binned_particles;

  int find_brick(const int bx, const int by, const int bz) const
  {
    uint32_t key = 0;
    if (!pack_brick_key_checked(bx, by, bz, key) || hash_keys.is_empty()) {
      return -1;
    }
    uint32_t slot = hash_u32(key) & hash_mask;
    for (uint32_t probe = 0; probe <= hash_mask; ++probe) {
      const uint32_t k = hash_keys[slot];
      if (k == key) {
        return hash_bids[slot];
      }
      if (k == cuda::MPM_CUDA_EMPTY_KEY) {
        return -1;
      }
      slot = (slot + 1u) & hash_mask;
    }
    return -1;
  }

  void build_for_particles(const Span<float3> positions,
                           const Span<uint8_t> pflags,
                           const Span<uint8_t> sleep_counters,
                           const Span<float3> velocities,
                           const Span<int> mat_slots,
                           const Span<cuda::MpmCudaMaterialParams> materials,
                           const cuda::MpmCudaCollidersIO &colliders_io,
                           const MpmSolverSettings &settings,
                           Vector<int32_t> &p_carrier_bid)
  {
    const int64_t n = positions.size();
    p_carrier_bid.reinitialize(n);
    p_carrier_bid.fill(-1);

    std::unordered_set<uint32_t> active_keys;
    active_keys.reserve(size_t(n) / 2u + 256u);

    Array<int3> p_base_block(n);
    Array<int3> p_local_base(n);

    for (int64_t p = 0; p < n; ++p) {
      if ((pflags[p] & cuda::MPM_CUDA_PFLAG_DEAD) != 0u) {
        continue;
      }
      const float3 u = (positions[p] - origin) * inv_dx;
      const int bx_g = int(std::floor(u.x - 0.5f));
      const int by_g = int(std::floor(u.y - 0.5f));
      const int bz_g = int(std::floor(u.z - 0.5f));
      const int3 B(floor_div4(bx_g), floor_div4(by_g), floor_div4(bz_g));
      const int3 l(bx_g - (B.x << 2), by_g - (B.y << 2), bz_g - (B.z << 2));
      p_base_block[p] = B;
      p_local_base[p] = l;

      const int ox_max = (l.x >= 2) ? 1 : 0;
      const int oy_max = (l.y >= 2) ? 1 : 0;
      const int oz_max = (l.z >= 2) ? 1 : 0;
      for (int oz = 0; oz <= oz_max; ++oz) {
        for (int oy = 0; oy <= oy_max; ++oy) {
          for (int ox = 0; ox <= ox_max; ++ox) {
            uint32_t key = 0;
            if (pack_brick_key_checked(B.x + ox, B.y + oy, B.z + oz, key)) {
              active_keys.insert(key);
            }
          }
        }
      }
    }

    brick_keys.clear();
    brick_keys.reserve(int64_t(active_keys.size()));
    for (const uint32_t k : active_keys) {
      brick_keys.append(k);
    }
    std::sort(brick_keys.begin(), brick_keys.end());
    num_bricks = int(brick_keys.size());
    brick_coords.resize(num_bricks);
    for (int b = 0; b < num_bricks; ++b) {
      unpack_brick_key(brick_keys[b], brick_coords[b].x, brick_coords[b].y, brick_coords[b].z);
    }

    if (num_bricks == 0) {
      return;
    }

    const uint32_t cap = next_pow2_u32(std::max<uint32_t>(16u, uint32_t(num_bricks) * 4u));
    hash_mask = cap - 1u;
    hash_keys.reinitialize(cap);
    hash_bids.reinitialize(cap);
    hash_keys.fill(cuda::MPM_CUDA_EMPTY_KEY);
    hash_bids.fill(-1);
    for (int b = 0; b < num_bricks; ++b) {
      uint32_t slot = hash_u32(brick_keys[b]) & hash_mask;
      while (hash_keys[slot] != cuda::MPM_CUDA_EMPTY_KEY) {
        slot = (slot + 1u) & hash_mask;
      }
      hash_keys[slot] = brick_keys[b];
      hash_bids[slot] = b;
    }

    octant_lut.reinitialize(int64_t(num_bricks) * 8);
    threading::parallel_for(IndexRange(num_bricks), 64, [&](const IndexRange r) {
      for (const int64_t b : r) {
        const int3 bc = brick_coords[b];
        for (int oct = 0; oct < 8; ++oct) {
          const int ox = oct & 1;
          const int oy = (oct >> 1) & 1;
          const int oz = (oct >> 2) & 1;
          octant_lut[b * 8 + oct] = find_brick(bc.x + ox, bc.y + oy, bc.z + oz);
        }
      }
    });

    const int64_t n_nodes = int64_t(num_bricks) * 64;
    node_mass.reinitialize(n_nodes);
    node_mom.reinitialize(n_nodes);
    node_vel.reinitialize(n_nodes);
    node_active.reinitialize(n_nodes);
    node_mass.fill(0.0f);
    node_mom.fill(float3(0.0f));
    node_vel.fill(float3(0.0f));
    node_active.fill(0);

    brick_flags.reinitialize(num_bricks);
    brick_state.reinitialize(num_bricks);
    brick_p_offset.reinitialize(num_bricks);
    brick_p_count.reinitialize(num_bricks);
    brick_flags.fill(0);
    brick_p_count.fill(0);

    /* Flag bricks overlapped by moving colliders. */
    if (!colliders_io.colliders.empty()) {
      const float brick_size = 4.0f * dx;
      threading::parallel_for(IndexRange(num_bricks), 64, [&](const IndexRange r) {
        for (const int64_t b : r) {
          const int3 bc = brick_coords[b];
          const float3 bmin = origin + float3(bc.x, bc.y, bc.z) * brick_size;
          const float3 bmax = bmin + float3(brick_size);
          for (const cuda::MpmCudaColliderMeta &cm : colliders_io.colliders) {
            if ((cm.flags & cuda::MPM_CUDA_COL_IS_MOVING) == 0u) {
              continue;
            }
            if (bmax.x >= cm.aabb_min_margin.x && bmin.x <= cm.aabb_max_inv_dx.x &&
                bmax.y >= cm.aabb_min_margin.y && bmin.y <= cm.aabb_max_inv_dx.y &&
                bmax.z >= cm.aabb_min_margin.z && bmin.z <= cm.aabb_max_inv_dx.z)
            {
              brick_flags[b] |= 4u;
              break;
            }
          }
        }
      });
    }

    /* Count particles per carrier brick & update awake/fast-wake flags. */
    for (int64_t p = 0; p < n; ++p) {
      if ((pflags[p] & cuda::MPM_CUDA_PFLAG_DEAD) != 0u) {
        continue;
      }
      const int3 &B = p_base_block[p];
      const int bid = find_brick(B.x, B.y, B.z);
      if (bid < 0) {
        continue;
      }
      p_carrier_bid[p] = bid;
      brick_p_count[bid] += 1;

      const int ms = mat_slots[p];
      const cuda::MpmCudaMaterialParams &mp = materials[ms];
      const bool sleep_en = settings.enable_block_sleeping && (mp.enable_sleeping != 0);
      if (!sleep_en || int(sleep_counters[p]) < mp.sleep_frames) {
        brick_flags[bid] |= 1u; /* BLOCK_HAS_AWAKE */
      }
      const float wake_v = 2.5f * mp.sleep_velocity;
      if (math::length_squared(velocities[p]) > wake_v * wake_v) {
        brick_flags[bid] |= 2u; /* BLOCK_HAS_FAST_WAKE */
      }
    }

    /* Prefix sum into deterministic binned_particles array. */
    int32_t running = 0;
    for (int b = 0; b < num_bricks; ++b) {
      brick_p_offset[b] = running;
      running += brick_p_count[b];
      brick_p_count[b] = 0;
    }
    binned_particles.reinitialize(running);
    for (int64_t p = 0; p < n; ++p) {
      const int bid = p_carrier_bid[p];
      if (bid >= 0) {
        const int32_t dst = brick_p_offset[bid] + brick_p_count[bid];
        brick_p_count[bid] += 1;
        binned_particles[dst] = int32_t(p);
      }
    }

    /* Symmetric 27-neighbor sleep classification: AWAKE(2), CUSHION(1), ASLEEP(0). */
    threading::parallel_for(IndexRange(num_bricks), 64, [&](const IndexRange r) {
      for (const int64_t b : r) {
        if (brick_p_count[b] == 0) {
          brick_state[b] = 0;
          continue;
        }
        const uint8_t self_f = brick_flags[b];
        if ((self_f & (1u | 4u)) != 0u) {
          brick_state[b] = 2;
          continue;
        }
        const int3 bc = brick_coords[b];
        bool wake_nbr = false;
        bool awake_nbr = false;
        for (int dz = -1; dz <= 1 && !wake_nbr; ++dz) {
          for (int dy = -1; dy <= 1 && !wake_nbr; ++dy) {
            for (int dx_i = -1; dx_i <= 1; ++dx_i) {
              if (dx_i == 0 && dy == 0 && dz == 0) {
                continue;
              }
              const int nb = find_brick(bc.x + dx_i, bc.y + dy, bc.z + dz);
              if (nb < 0) {
                continue;
              }
              const uint8_t nf = brick_flags[nb];
              if ((nf & (2u | 4u)) != 0u) {
                wake_nbr = true;
                break;
              }
              if ((nf & 1u) != 0u) {
                awake_nbr = true;
              }
            }
          }
        }
        if (wake_nbr) {
          brick_state[b] = 2;
        }
        else if (awake_nbr) {
          brick_state[b] = 1; /* CUSHION: P2G only for hydrostatic resting support */
        }
        else {
          brick_state[b] = 0; /* ASLEEP */
        }
      }
    });
  }
};

static inline void compute_bspline_weights(const float3 &fx, float3 &w0, float3 &w1, float3 &w2)
{
  const float3 d0 = float3(1.5f) - fx;
  const float3 d1 = fx - float3(1.0f);
  const float3 d2 = fx - float3(0.5f);
  w0 = 0.5f * d0 * d0;
  w1 = float3(0.75f) - d1 * d1;
  w2 = 0.5f * d2 * d2;
}

static cuda::MpmCudaSymMat3 cpu_stress_from_F(const cuda::MpmCudaMaterialParams &mp,
                                              const cuda::MpmCudaMat3 &def_F_in,
                                              const float vol_ratio)
{
  cuda::MpmCudaSymMat3 tau{};
  if (mp.model == cuda::MPM_CUDA_MAT_LIQUID) {
    return tau;
  }
  const Mat3 F = from_cuda_mat3(def_F_in);
  const float det_F = mat3_det(F);
  if (mp.model == cuda::MPM_CUDA_MAT_NEO_HOOKEAN && det_F > 0.1f) {
    const float log_j = std::log(det_F);
    auto dot_row = [&](const int r0, const int r1) {
      return F(r0, 0) * F(r1, 0) + F(r0, 1) * F(r1, 1) + F(r0, 2) * F(r1, 2);
    };
    const float shift = mp.lambda * log_j - mp.mu;
    tau.xx = mp.mu * dot_row(0, 0) + shift;
    tau.yy = mp.mu * dot_row(1, 1) + shift;
    tau.zz = mp.mu * dot_row(2, 2) + shift;
    tau.xy = mp.mu * dot_row(0, 1);
    tau.xz = mp.mu * dot_row(0, 2);
    tau.yz = mp.mu * dot_row(1, 2);
    return tau;
  }

  Mat3 U, V;
  float3 sig;
  signed_svd_3x3(F, U, sig, V);

  if (mp.model == cuda::MPM_CUDA_MAT_NEO_HOOKEAN) {
    const float s_min = 0.25f;
    const float s0 = std::clamp(sig.x, -5.0f, 5.0f);
    const float s1 = std::clamp(sig.y, -5.0f, 5.0f);
    const float s2 = std::clamp(sig.z, -5.0f, 5.0f);
    const float c0 = std::max(s0, s_min);
    const float c1 = std::max(s1, s_min);
    const float c2 = std::max(s2, s_min);
    const float lnJc = std::log(c0 * c1 * c2);
    auto eval_piola_inv = [&](const float s) -> float {
      if (s >= s_min) {
        return mp.mu * (s - 1.0f / s) + mp.lambda * lnJc / s;
      }
      const float p_at = mp.mu * (s_min - 1.0f / s_min) + mp.lambda * lnJc / s_min;
      const float dp_at = mp.mu * (1.0f + 1.0f / (s_min * s_min)) +
                          mp.lambda * (1.0f - lnJc) / (s_min * s_min);
      return p_at + std::max(dp_at, mp.mu) * (s - s_min);
    };
    return sym3_from_u_diag_ut(
        U, float3(eval_piola_inv(s0) * s0, eval_piola_inv(s1) * s1, eval_piola_inv(s2) * s2));
  }
  if (mp.model == cuda::MPM_CUDA_MAT_COROTATED) {
    const float s0 = std::clamp(sig.x, 0.05f, 5.0f);
    const float s1 = std::clamp(sig.y, 0.05f, 5.0f);
    const float s2 = std::clamp(sig.z, 0.05f, 5.0f);
    const float J = s0 * s1 * s2;
    const float jm1_j = mp.lambda * (J - 1.0f) * J;
    return sym3_from_u_diag_ut(U,
                               float3(2.0f * mp.mu * (s0 - 1.0f) * s0 + jm1_j,
                                      2.0f * mp.mu * (s1 - 1.0f) * s1 + jm1_j,
                                      2.0f * mp.mu * (s2 - 1.0f) * s2 + jm1_j));
  }
  if (mp.model == cuda::MPM_CUDA_MAT_SNOW) {
    const float s0 = std::max(sig.x, 0.05f);
    const float s1 = std::max(sig.y, 0.05f);
    const float s2 = std::max(sig.z, 0.05f);
    const float J_E = s0 * s1 * s2;
    const float J_P = std::clamp(vol_ratio, 0.55f, 20.0f);
    float hard = std::exp(std::clamp(mp.hardening * (1.0f - J_P), -3.0f, 1.609438f));
    if (J_P > 1.03f) {
      hard = std::max(0.02f, hard * std::exp(-12.0f * (J_P - 1.03f)));
    }
    const float mu_h = mp.mu * hard;
    const float lam_h = mp.lambda * hard;
    const float jm1_j = lam_h * (J_E - 1.0f) * J_E;
    const float tensile_keep = (J_P > 1.03f) ? std::exp(-18.0f * (J_P - 1.03f)) : 1.0f;
    float t0 = 2.0f * mu_h * (s0 - 1.0f) * s0 + jm1_j;
    float t1 = 2.0f * mu_h * (s1 - 1.0f) * s1 + jm1_j;
    float t2 = 2.0f * mu_h * (s2 - 1.0f) * s2 + jm1_j;
    if (tensile_keep < 1.0f) {
      if (t0 > 0.0f) {
        t0 *= tensile_keep;
      }
      if (t1 > 0.0f) {
        t1 *= tensile_keep;
      }
      if (t2 > 0.0f) {
        t2 *= tensile_keep;
      }
    }
    return sym3_from_u_diag_ut(U, float3(t0, t1, t2));
  }
  /* MAT_SAND_DP and MAT_VON_MISES (Hencky log-strain Kirchhoff stress). */
  const float3 eps_E(std::log(std::max(sig.x, 0.05f)),
                     std::log(std::max(sig.y, 0.05f)),
                     std::log(std::max(sig.z, 0.05f)));
  const float tr_E = eps_E.x + eps_E.y + eps_E.z;
  return sym3_from_u_diag_ut(U, 2.0f * mp.mu * eps_E + float3(mp.lambda * tr_E));
}

static void cpu_evaluate_constitutive(const int32_t p,
                                      const cuda::MpmCudaMaterialParams &mp,
                                      const Mat3 &C,
                                      const float dt_sub,
                                      const float dx,
                                      uint8_t &io_flag,
                                      float &io_vol_ratio,
                                      float &io_plastic_strain,
                                      cuda::MpmCudaMat3 &io_def_F,
                                      cuda::MpmCudaSymMat3 &r_stress)
{
  if (mp.model == cuda::MPM_CUDA_MAT_LIQUID) {
    /* Liquid tracks only scalar volume ratio J_p; P2G computes pressure + viscosity inline. */
    const float tr_C = C(0, 0) + C(1, 1) + C(2, 2);
    const float j_max = std::max(
        2.5f, 1.0f + mp.tensile_clamp / (7.0f * std::max(mp.bulk_modulus, 1.0e-3f)));
    io_vol_ratio = std::clamp((1.0f + dt_sub * tr_C) * io_vol_ratio, 0.25f, j_max);
    return;
  }

  /* Update trial elastic deformation gradient F_tr = (I + dt_sub * C) * F_n. */
  Mat3 step = Mat3::identity();
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      step(i, j) += dt_sub * C(i, j);
    }
  }
  const Mat3 F_tr = mat3_mul(step, from_cuda_mat3(io_def_F));
  const float det_F = mat3_det(F_tr);

  /* Hybrid Invertible Neo-Hookean fast path: SVD-free for det(F) > 0.1. */
  if (mp.model == cuda::MPM_CUDA_MAT_NEO_HOOKEAN && det_F > 0.1f) {
    io_def_F = to_cuda_mat3(F_tr);
    const float log_j = std::log(det_F);
    const float mu = mp.mu;
    const float lam = mp.lambda;
    /* tau = mu * (F * F^T - I) + lambda * log(J) * I */
    auto dot_row = [&](const int r0, const int r1) {
      return F_tr(r0, 0) * F_tr(r1, 0) + F_tr(r0, 1) * F_tr(r1, 1) + F_tr(r0, 2) * F_tr(r1, 2);
    };
    const float shift = lam * log_j - mu;
    r_stress.xx = mu * dot_row(0, 0) + shift;
    r_stress.yy = mu * dot_row(1, 1) + shift;
    r_stress.zz = mu * dot_row(2, 2) + shift;
    r_stress.xy = mu * dot_row(0, 1);
    r_stress.xz = mu * dot_row(0, 2);
    r_stress.yz = mu * dot_row(1, 2);
    io_vol_ratio = det_F;
    return;
  }

  /* Full Exact 4-Sweep Half-Angle Signed 3x3 SVD. */
  Mat3 U, V;
  float3 sig;
  signed_svd_3x3(F_tr, U, sig, V);

  if (mp.model == cuda::MPM_CUDA_MAT_NEO_HOOKEAN) {
    /* Invertible Neo-Hookean Signed-SVD recovery (C1-linearized below sigma_min = 0.25). */
    const float s_min = 0.25f;
    const float s0 = std::clamp(sig.x, -5.0f, 5.0f);
    const float s1 = std::clamp(sig.y, -5.0f, 5.0f);
    const float s2 = std::clamp(sig.z, -5.0f, 5.0f);
    const float c0 = std::max(s0, s_min);
    const float c1 = std::max(s1, s_min);
    const float c2 = std::max(s2, s_min);
    const float Jc = c0 * c1 * c2;
    const float lnJc = std::log(Jc);
    auto eval_piola_inv = [&](const float s) -> float {
      if (s >= s_min) {
        return mp.mu * (s - 1.0f / s) + mp.lambda * lnJc / s;
      }
      const float p_at = mp.mu * (s_min - 1.0f / s_min) + mp.lambda * lnJc / s_min;
      const float dp_at = mp.mu * (1.0f + 1.0f / (s_min * s_min)) +
                          mp.lambda * (1.0f - lnJc) / (s_min * s_min);
      return p_at + std::max(dp_at, mp.mu) * (s - s_min);
    };
    const float3 tau_d(eval_piola_inv(s0) * s0, eval_piola_inv(s1) * s1, eval_piola_inv(s2) * s2);
    io_def_F = to_cuda_mat3(mat3_mul_diag_transpose(U, float3(s0, s1, s2), V));
    r_stress = sym3_from_u_diag_ut(U, tau_d);
    io_vol_ratio = s0 * s1 * s2;
    return;
  }

  if (mp.model == cuda::MPM_CUDA_MAT_COROTATED) {
    const float s0 = std::clamp(sig.x, 0.05f, 5.0f);
    const float s1 = std::clamp(sig.y, 0.05f, 5.0f);
    const float s2 = std::clamp(sig.z, 0.05f, 5.0f);
    const float J = s0 * s1 * s2;
    const float jm1_j = mp.lambda * (J - 1.0f) * J;
    const float3 tau_d(2.0f * mp.mu * (s0 - 1.0f) * s0 + jm1_j,
                       2.0f * mp.mu * (s1 - 1.0f) * s1 + jm1_j,
                       2.0f * mp.mu * (s2 - 1.0f) * s2 + jm1_j);
    io_def_F = to_cuda_mat3(mat3_mul_diag_transpose(U, float3(s0, s1, s2), V));
    r_stress = sym3_from_u_diag_ut(U, tau_d);
    io_vol_ratio = J;
    return;
  }

  if (mp.model == cuda::MPM_CUDA_MAT_SNOW) {
    const float s_lo = std::max(1.0f - mp.critical_compression, 0.05f);
    const float s_hi = 1.0f + std::max(mp.critical_stretch, 0.0f);
    const float s0_tr = std::max(sig.x, 0.05f);
    const float s1_tr = std::max(sig.y, 0.05f);
    const float s2_tr = std::max(sig.z, 0.05f);
    float s0 = std::clamp(s0_tr, s_lo, s_hi);
    float s1 = std::clamp(s1_tr, s_lo, s_hi);
    float s2 = std::clamp(s2_tr, s_lo, s_hi);

    const float J_tr = s0_tr * s1_tr * s2_tr;
    float J_E = s0 * s1 * s2;
    const float min_Jp = 0.55f;
    const float J_P_old = std::clamp(io_vol_ratio, min_Jp, 20.0f);
    const float J_P_raw = J_P_old * (J_tr / std::max(J_E, 1.0e-6f));
    const float J_P = std::clamp(J_P_raw, min_Jp, 20.0f);
    if (J_P_raw < min_Jp) {
      /* Packed snow reached solid-ice density floor: keep remaining compression elastic! */
      const float scale = std::cbrt(std::max(J_P_raw / min_Jp, 0.125f));
      s0 *= scale;
      s1 *= scale;
      s2 *= scale;
      J_E = s0 * s1 * s2;
    }
    float hard = std::exp(std::clamp(mp.hardening * (1.0f - J_P), -1.0f, 1.609438f));
    const float max_c_ratio = (1.62f * dx) / std::max(dt_sub * mp.sound_speed, 1.0e-6f);
    hard = std::min(hard, std::max(1.0f, max_c_ratio * max_c_ratio));
    const float mu_h = mp.mu * hard;
    const float lam_h = mp.lambda * hard;
    const float jm1_j = lam_h * (J_E - 1.0f) * J_E;
    const float t0 = 2.0f * mu_h * (s0 - 1.0f) * s0 + jm1_j;
    const float t1 = 2.0f * mu_h * (s1 - 1.0f) * s1 + jm1_j;
    const float t2 = 2.0f * mu_h * (s2 - 1.0f) * s2 + jm1_j;
    const float3 tau_d(t0, t1, t2);
    io_def_F = to_cuda_mat3(mat3_mul_diag_transpose(U, float3(s0, s1, s2), V));
    r_stress = sym3_from_u_diag_ut(U, tau_d);
    io_vol_ratio = J_P;
    io_plastic_strain += std::abs(std::log(std::max(J_tr / std::max(J_E, 1.0e-6f), 1.0e-4f)));
    return;
  }

  if (mp.model == cuda::MPM_CUDA_MAT_SAND_DP) {
    float c_coh = ((io_flag & cuda::MPM_CUDA_PFLAG_COHESION_BROKEN) != 0u) ?
                      0.0f :
                      std::max(mp.cohesion, 0.0f);
    const float q_old = std::clamp(
        std::isfinite(io_vol_ratio) ? io_vol_ratio : 0.0f, 0.0f, 1.5f);
    const float3 log_s(std::log(std::max(sig.x, 0.05f)),
                       std::log(std::max(sig.y, 0.05f)),
                       std::log(std::max(sig.z, 0.05f)));

    /* Check breakable cohesion against tensile expansion OR deviatoric/accumulated shear strain. */
    if (mp.breakable_cohesion != 0 && c_coh > 0.0f) {
      const float tr_test = (log_s.x + log_s.y + log_s.z - 3.0f * c_coh) + q_old;
      const float m_test = (log_s.x + log_s.y + log_s.z) * (1.0f / 3.0f);
      const float dev_test = math::length(
          float3(log_s.x - m_test, log_s.y - m_test, log_s.z - m_test));
      if (tr_test > mp.cohesion_break_strain || dev_test > mp.cohesion_break_strain) {
        io_flag |= cuda::MPM_CUDA_PFLAG_COHESION_BROKEN;
        c_coh = 0.0f;
      }
    }

    const float3 eps_raw(log_s.x - c_coh, log_s.y - c_coh, log_s.z - c_coh);
    const float tr_raw = eps_raw.x + eps_raw.y + eps_raw.z;
    const float tr_corr = tr_raw + q_old;
    const float mean_corr = tr_corr * (1.0f / 3.0f);
    const float3 eps_shifted(eps_raw.x + q_old * (1.0f / 3.0f),
                             eps_raw.y + q_old * (1.0f / 3.0f),
                             eps_raw.z + q_old * (1.0f / 3.0f));
    const float3 eps_hat(eps_shifted.x - mean_corr,
                         eps_shifted.y - mean_corr,
                         eps_shifted.z - mean_corr);
    const float norm_hat = math::length(eps_hat);

    float3 eps_E;
    float q_new = 0.0f;
    float d_gamma = 0.0f;
    if (tr_corr >= 0.0f) {
      /* Case II: project to cohesive apex; accumulate raw log-volume change (no q_old double-count). */
      eps_E = float3(c_coh);
      q_new = std::clamp(q_old + mp.volume_correction * tr_raw, 0.0f, 1.5f);
      d_gamma = norm_hat + std::max(tr_raw, 0.0f);
    }
    else {
      /* Case I & III: net compression; q_old is absorbed into tr_corr -> reset q_new = 0. */
      q_new = 0.0f;
      const float k_ratio = (3.0f * mp.lambda + 2.0f * mp.mu) / std::max(2.0f * mp.mu, 1.0e-6f);
      d_gamma = norm_hat + k_ratio * tr_corr * mp.alpha_dp;
      if (d_gamma <= 0.0f) {
        eps_E = eps_shifted + float3(c_coh);
        d_gamma = 0.0f;
      }
      else if (norm_hat > 1.0e-8f) {
        const float scale = 1.0f - d_gamma / norm_hat;
        eps_E = float3(mean_corr + c_coh) + scale * eps_hat;
      }
      else {
        eps_E = float3(c_coh);
      }
    }

    const float tr_E = eps_E.x + eps_E.y + eps_E.z;
    const float3 s_new(std::exp(eps_E.x), std::exp(eps_E.y), std::exp(eps_E.z));
    const float3 tau_d = 2.0f * mp.mu * eps_E + float3(mp.lambda * tr_E);
    io_def_F = to_cuda_mat3(mat3_mul_diag_transpose(U, s_new, V));
    r_stress = sym3_from_u_diag_ut(U, tau_d);
    io_vol_ratio = q_new;
    io_plastic_strain += d_gamma;
    return;
  }

  /* MPM_CUDA_MAT_VON_MISES (Hencky J2 elastoplastic metal / clay / mud). */
  {
    const float3 s_pos(std::max(sig.x, 0.05f), std::max(sig.y, 0.05f), std::max(sig.z, 0.05f));
    const float3 eps_tr(std::log(s_pos.x), std::log(s_pos.y), std::log(s_pos.z));
    const float tr_eps = eps_tr.x + eps_tr.y + eps_tr.z;
    const float3 eps_hat = eps_tr - float3(tr_eps / 3.0f);
    const float norm_hat = std::sqrt(math::length_squared(eps_hat));
    const float q_trial = 2.0f * mp.mu * norm_hat;

    float3 eps_E = eps_tr;
    if (q_trial > mp.yield_stress && q_trial > 1.0e-12f) {
      const float scale = mp.yield_stress / q_trial;
      eps_E = eps_hat * scale + float3(tr_eps / 3.0f);
      io_plastic_strain += (q_trial - mp.yield_stress) / (2.0f * mp.mu);
    }
    const float tr_E = eps_E.x + eps_E.y + eps_E.z;
    const float3 s_new(std::exp(eps_E.x), std::exp(eps_E.y), std::exp(eps_E.z));
    const float3 tau_d = 2.0f * mp.mu * eps_E + float3(mp.lambda * tr_E);
    io_def_F = to_cuda_mat3(mat3_mul_diag_transpose(U, s_new, V));
    r_stress = sym3_from_u_diag_ut(U, tau_d);
    io_vol_ratio = s_new.x * s_new.y * s_new.z;
  }
  UNUSED_VARS(p);
}

static void apply_boundary_velocity_collision(float3 &v,
                                              const float3 &v_solid,
                                              const float3 &n,
                                              const uint32_t col_type,
                                              const float friction,
                                              const float bounce,
                                              const float adhesion)
{
  const float3 v_rel = v - v_solid;
  const float vn = math::dot(v_rel, n);
  if (col_type == cuda::MPM_CUDA_COLLIDE_STICKY) {
    v = v_solid;
    return;
  }
  if (col_type == cuda::MPM_CUDA_COLLIDE_SLIP) {
    float3 v_t = v_rel - vn * n;
    const float vt_len = math::length(v_t);
    if (friction > 0.0f && vt_len > 1.0e-8f && vn < 0.0f) {
      v_t *= std::max(0.0f, 1.0f + friction * vn / vt_len);
    }
    v = v_solid + v_t;
    return;
  }
  /* MPM_CUDA_COLLIDE_SEPARATING */
  if (vn < 0.0f) {
    float3 v_t = v_rel - vn * n;
    const float vt_len = math::length(v_t);
    if (friction > 0.0f && vt_len > 1.0e-8f) {
      const float imp = (-vn) * (1.0f + bounce);
      v_t *= std::max(0.0f, 1.0f - friction * imp / vt_len);
    }
    const float vn_new = -bounce * vn;
    v = v_solid + v_t + vn_new * n;
  }
  else if (adhesion > 0.0f && vn < adhesion) {
    const float3 v_t = v_rel - vn * n;
    v = v_solid + v_t;
  }
}

static bool run_cpu_mpm_step(const MpmSolverSettings &settings,
                             const MpmContainerDesc &container,
                             const float3 &domain_min,
                             const float3 &domain_max,
                             const float3 &grid_origin,
                             const float dx,
                             const float default_sep,
                             const std::vector<cuda::MpmCudaMaterialParams> &materials,
                             const std::unordered_map<int, int> &mat_id_to_slot,
                             const std::vector<cuda::MpmCudaForce> &forces,
                             const cuda::MpmCudaCollidersIO &colliders_io,
                             const std::vector<cuda::MpmCudaDrainVolume> &drains,
                             const float max_collider_speed,
                             const cuda::MpmCudaEmitBatch &emit_batch,
                             const float frame_dt,
                             const bool is_reset,
                             MpmParticleData &io_particles,
                             Vector<MpmActiveBrickBox> *r_active_bricks,
                             MpmSolverStats *r_stats,
                             std::string &r_error,
                             const MpmCouplingInputs *coupling_in,
                             MpmCouplingOutputs *coupling_out)
{
  const double step_t0_ms = 0.0;
  UNUSED_VARS(step_t0_ms);

  std::shared_ptr<CpuWorldCacheEntry> cache_entry;
  if (settings.use_persistent_cache && settings.solver_cache_key != 0ULL) {
    std::lock_guard<std::mutex> lock(cpu_world_cache_mutex());
    cache_entry = cpu_world_caches()[settings.solver_cache_key];
    if (!cache_entry) {
      cache_entry = std::make_shared<CpuWorldCacheEntry>();
      cache_entry->solver_cache_key = settings.solver_cache_key;
      cpu_world_caches()[settings.solver_cache_key] = cache_entry;
    }
  }
  else {
    cache_entry = std::make_shared<CpuWorldCacheEntry>();
  }

  /* Restore or initialize internal state (`apic_c`, `def_F`, `stress_sym6`, `solid_slots`). */
  Vector<cuda::MpmCudaMat3> apic_c;
  Vector<cuda::MpmCudaMat3> def_F;
  Vector<cuda::MpmCudaSymMat3> stress_sym6;
  Vector<int32_t> solid_slots;

  const bool cache_valid = !is_reset && cache_entry->initialized &&
                           cache_entry->positions.size() == io_particles.positions.size() &&
                           std::abs(settings.sim_frame - cache_entry->last_sim_frame - 1.0f) <=
                               1.5f;

  if (cache_valid && !io_particles.positions.is_empty()) {
    if (r_stats != nullptr) {
      r_stats->cache_hit = true;
    }
    io_particles.positions = cache_entry->positions;
    io_particles.velocities = cache_entry->velocities;
    io_particles.ids = cache_entry->ids;
    io_particles.material_ids = cache_entry->material_ids;
    io_particles.radii = cache_entry->radii;
    io_particles.masses = cache_entry->masses;
    io_particles.volume_ratios = cache_entry->volume_ratios;
    io_particles.plastic_strains = cache_entry->plastic_strains;
    io_particles.flags = cache_entry->flags;
    io_particles.sleep_counters = cache_entry->sleep_counters;
    io_particles.next_id = cache_entry->next_id;
    apic_c = cache_entry->apic_c;
    def_F = cache_entry->def_F;
    stress_sym6 = cache_entry->stress_sym6;
    solid_slots = cache_entry->solid_slots;
  }
  else {
    const int64_t n0 = io_particles.positions.size();
    const float def_vol = default_sep * default_sep * default_sep;
    const bool had_vol_ratios = (io_particles.volume_ratios.size() == n0);
    const bool had_def_F = (io_particles.def_F_r0.size() == n0 &&
                            io_particles.def_F_r1.size() == n0 &&
                            io_particles.def_F_r2.size() == n0);
    const bool had_apic_c = (io_particles.apic_c_r0.size() == n0 &&
                             io_particles.apic_c_r1.size() == n0 &&
                             io_particles.apic_c_r2.size() == n0);

    io_particles.velocities.resize(n0, float3(0.0f));
    io_particles.ids.resize(n0);
    for (int64_t i = 0; i < n0; ++i) {
      if (io_particles.ids[i] == 0 && i > 0) {
        io_particles.ids[i] = io_particles.next_id++;
      }
    }
    io_particles.material_ids.resize(
        n0, materials.empty() ? 0 : materials[0].material_id);
    io_particles.radii.resize(n0, 0.5f * default_sep);
    io_particles.masses.resize(n0, 0.0f);
    io_particles.volume_ratios.resize(n0, 1.0f);
    io_particles.plastic_strains.resize(n0, 0.0f);
    io_particles.flags.resize(n0, cuda::MPM_CUDA_PFLAG_NONE);
    io_particles.sleep_counters.resize(n0, 0);

    apic_c.resize(n0, cuda::MpmCudaMat3{});
    solid_slots.resize(n0, -1);
    int32_t s_cnt = 0;
    for (int64_t i = 0; i < n0; ++i) {
      auto it = mat_id_to_slot.find(io_particles.material_ids[i]);
      const int ms = (it != mat_id_to_slot.end()) ? it->second : 0;
      if (io_particles.masses[i] <= 0.0f) {
        io_particles.masses[i] = materials[ms].density * def_vol;
      }
      if (materials[ms].model == cuda::MPM_CUDA_MAT_SAND_DP) {
        if (!had_vol_ratios) {
          io_particles.volume_ratios[i] = 0.0f;
        }
        else {
          io_particles.volume_ratios[i] = std::clamp(
              std::isfinite(io_particles.volume_ratios[i]) ? io_particles.volume_ratios[i] : 0.0f,
              0.0f,
              1.5f);
        }
      }
      if (had_apic_c) {
        const float3 &r0 = io_particles.apic_c_r0[i];
        const float3 &r1 = io_particles.apic_c_r1[i];
        const float3 &r2 = io_particles.apic_c_r2[i];
        apic_c[i] = cuda::MpmCudaMat3{{r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z}};
      }
      else {
        apic_c[i] = cuda::MpmCudaMat3{{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
      }
      if (materials[ms].model != cuda::MPM_CUDA_MAT_LIQUID) {
        solid_slots[i] = s_cnt++;
      }
    }
    def_F.resize(s_cnt, cuda::MpmCudaMat3{});
    stress_sym6.resize(s_cnt, cuda::MpmCudaSymMat3{});
    if (had_def_F && s_cnt > 0) {
      for (int64_t i = 0; i < n0; ++i) {
        const int32_t ss = solid_slots[i];
        if (ss < 0) {
          continue;
        }
        const float3 &r0 = io_particles.def_F_r0[i];
        const float3 &r1 = io_particles.def_F_r1[i];
        const float3 &r2 = io_particles.def_F_r2[i];
        def_F[ss] = cuda::MpmCudaMat3{{r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z}};
        auto it = mat_id_to_slot.find(io_particles.material_ids[i]);
        const int ms = (it != mat_id_to_slot.end()) ? it->second : 0;
        stress_sym6[ss] = cpu_stress_from_F(
            materials[ms], def_F[ss], io_particles.volume_ratios[i]);
      }
    }
  }

  /* Append newly emitted particles from `emit_batch` (respecting `max_particles_cap` and
   * skipping continuous emission candidates overlapping existing particles within 0.65 * sep). */
  if (!emit_batch.empty()) {
    const int64_t cap = std::max<int64_t>(1, settings.max_particles_cap);
    const int64_t room = std::max<int64_t>(0, cap - io_particles.positions.size());
    const int64_t add_n = std::min<int64_t>(int64_t(emit_batch.size()), room);
    const int64_t base_n = io_particles.positions.size();
    if (add_n > 0) {
      std::unique_ptr<KDTree<float3>> existing_kdtree;
      if (base_n > 0) {
        existing_kdtree = std::make_unique<KDTree<float3>>(io_particles.positions.as_span());
      }

      io_particles.positions.reserve(base_n + add_n);
      io_particles.velocities.reserve(base_n + add_n);
      io_particles.ids.reserve(base_n + add_n);
      io_particles.material_ids.reserve(base_n + add_n);
      io_particles.radii.reserve(base_n + add_n);
      io_particles.masses.reserve(base_n + add_n);
      io_particles.volume_ratios.reserve(base_n + add_n);
      io_particles.plastic_strains.reserve(base_n + add_n);
      io_particles.flags.reserve(base_n + add_n);
      io_particles.sleep_counters.reserve(base_n + add_n);
      apic_c.reserve(base_n + add_n);
      solid_slots.reserve(base_n + add_n);

      int64_t actual_added = 0;
      for (int64_t i = 0; i < add_n; ++i) {
        const size_t si = size_t(i);
        const float3 ep = from_cuda_v3(emit_batch.positions[si]);
        if (existing_kdtree) {
          const float p_sep = std::max(2.0f * emit_batch.radii[si], 1.0e-4f);
          const float min_d = 0.65f * p_sep;
          const int nearest = existing_kdtree->find_nearest(ep);
          if (nearest >= 0 &&
              math::distance_squared(ep, io_particles.positions[nearest]) < min_d * min_d)
          {
            continue;
          }
        }
        io_particles.positions.append(ep);
        io_particles.velocities.append(from_cuda_v3(emit_batch.velocities[si]));
        io_particles.ids.append(emit_batch.ids[si]);
        const int mid = emit_batch.material_ids[si];
        io_particles.material_ids.append(mid);
        io_particles.radii.append(emit_batch.radii[si]);
        io_particles.masses.append(emit_batch.masses[si]);
        auto it = mat_id_to_slot.find(mid);
        const int ms = (it != mat_id_to_slot.end()) ? it->second : 0;
        io_particles.volume_ratios.append(
            (materials[ms].model == cuda::MPM_CUDA_MAT_SAND_DP) ? 0.0f : 1.0f);
        io_particles.plastic_strains.append(0.0f);
        io_particles.flags.append(cuda::MPM_CUDA_PFLAG_EMITTED);
        io_particles.sleep_counters.append(0);
        apic_c.append(cuda::MpmCudaMat3{{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}});

        if (materials[ms].model != cuda::MPM_CUDA_MAT_LIQUID) {
          solid_slots.append(int32_t(def_F.size()));
          def_F.append(cuda::MpmCudaMat3{});
          stress_sym6.append(cuda::MpmCudaSymMat3{});
        }
        else {
          solid_slots.append(-1);
        }
        ++actual_added;
      }
      if (r_stats != nullptr) {
        r_stats->particles_emitted = int(actual_added);
      }
    }
  }

  const int64_t n = io_particles.positions.size();
  if (n == 0 || frame_dt <= 1.0e-9f) {
    io_particles.sim_frame += 1;
    io_particles.initialized = true;
    if (r_stats != nullptr) {
      r_stats->particle_count = int(n);
    }
    return true;
  }

  /* Map each particle to material slot index once for this frame. */
  Array<int> mat_slots(n);
  for (int64_t p = 0; p < n; ++p) {
    auto it = mat_id_to_slot.find(io_particles.material_ids[p]);
    mat_slots[p] = (it != mat_id_to_slot.end()) ? it->second : 0;
  }

  /* Apply FLIP & Pyro 2-way field coupling on CPU when host-resident views are provided. */
  if (coupling_out != nullptr) {
    coupling_out->rbd_wrenches.clear();
    coupling_out->fluid_deposits.clear();
    coupling_out->pyro_deposits.clear();
  }
  if (coupling_in != nullptr && n > 0) {
    auto apply_cpu_field = [&](const coupling::MultiCudaFieldView *view,
                               const bool is_flip,
                               std::vector<coupling::CouplingMomentumDeposit> *r_deposits) {
      if (view == nullptr || !view->valid || view->on_device || view->num_tiles <= 0) {
        return;
      }
      std::vector<coupling::CouplingVec3> qpos(static_cast<size_t>(n));
      for (int64_t p = 0; p < n; ++p) {
        qpos[size_t(p)] = {
            io_particles.positions[p].x, io_particles.positions[p].y, io_particles.positions[p].z};
      }
      std::vector<coupling::CouplingVec3> qvel(static_cast<size_t>(n));
      std::vector<float> qliq;
      std::vector<float> qtemp;
      if (is_flip) {
        qliq.resize(size_t(n), 0.0f);
      }
      else {
        qtemp.resize(size_t(n), 0.0f);
      }
      coupling::sample_field_view_on_cpu(*view,
                                         qpos.data(),
                                         size_t(n),
                                         qvel.data(),
                                         nullptr,
                                         is_flip ? qliq.data() : nullptr,
                                         is_flip ? nullptr : qtemp.data());

      struct DepositBucket {
        double wx = 0.0, wy = 0.0, wz = 0.0, wsum = 0.0;
        double jx = 0.0, jy = 0.0, jz = 0.0;
      };
      constexpr int kBuckets = 2048;
      std::vector<DepositBucket> buckets(kBuckets);
      const float cell_sz = std::max(view->dx * 2.0f, 0.05f);
      const float max_v = std::max(settings.max_velocity, 0.1f);

      for (int64_t p = 0; p < n; ++p) {
        if ((io_particles.flags[p] & cuda::MPM_CUDA_PFLAG_DEAD) != 0u) {
          continue;
        }
        const float mass = io_particles.masses[p];
        if (!std::isfinite(mass) || mass <= 0.0f) {
          continue;
        }
        const float rho_p = std::max(materials[mat_slots[p]].density, 10.0f);
        const float3 vf(qvel[size_t(p)].x, qvel[size_t(p)].y, qvel[size_t(p)].z);
        float3 dv(0.0f);
        if (is_flip) {
          const float liq_frac = std::clamp(qliq[size_t(p)], 0.0f, 1.0f);
          if (liq_frac <= 0.01f) {
            continue;
          }
          const float ratio = view->fluid_density / rho_p;
          const float alpha = 1.0f - std::exp(-std::max(coupling_in->fluid_drag, 0.0f) * liq_frac *
                                              ratio * frame_dt);
          dv = (vf - io_particles.velocities[p]) * alpha +
               settings.gravity * (-coupling_in->buoyancy_scale * liq_frac * ratio * frame_dt);
        }
        else {
          const float temp = qtemp[size_t(p)];
          const float gas_frac = std::clamp(0.25f + 0.1f * std::max(temp, 0.0f), 0.0f, 5.0f);
          if (math::length_squared(vf) <= 1e-8f && gas_frac <= 0.01f) {
            continue;
          }
          const float ratio = 12.25f / rho_p;
          const float alpha = 1.0f - std::exp(-std::max(coupling_in->aero_drag, 0.0f) * gas_frac *
                                              ratio * frame_dt);
          dv = (vf - io_particles.velocities[p]) * alpha;
        }
        const float dv_len = math::length(dv);
        if (dv_len > max_v) {
          dv *= (max_v / dv_len);
        }
        if (std::isfinite(dv.x) && std::isfinite(dv.y) && std::isfinite(dv.z)) {
          io_particles.velocities[p] += dv;
          if (r_deposits != nullptr) {
            const float3 j = -mass * dv;
            const float jmag = math::length(j);
            if (jmag > 1e-12f) {
              const float3 &pos = io_particles.positions[p];
              const uint32_t hx = uint32_t(int(std::floor(pos.x / cell_sz))) * 73856093u;
              const uint32_t hy = uint32_t(int(std::floor(pos.y / cell_sz))) * 19349663u;
              const uint32_t hz = uint32_t(int(std::floor(pos.z / cell_sz))) * 83492791u;
              const uint32_t b = (hx ^ hy ^ hz) & uint32_t(kBuckets - 1);
              DepositBucket &bk = buckets[b];
              bk.wx += double(pos.x) * double(jmag);
              bk.wy += double(pos.y) * double(jmag);
              bk.wz += double(pos.z) * double(jmag);
              bk.wsum += double(jmag);
              bk.jx += double(j.x);
              bk.jy += double(j.y);
              bk.jz += double(j.z);
            }
          }
        }
      }
      if (r_deposits != nullptr) {
        const float rad = std::max(view->dx, dx);
        for (const DepositBucket &bk : buckets) {
          if (bk.wsum > 1e-12) {
            coupling::CouplingMomentumDeposit dep{};
            dep.pos = {float(bk.wx / bk.wsum), float(bk.wy / bk.wsum), float(bk.wz / bk.wsum)};
            dep.impulse = {float(bk.jx), float(bk.jy), float(bk.jz)};
            dep.radius = rad;
            r_deposits->push_back(dep);
          }
        }
      }
    };

    apply_cpu_field(
        coupling_in->flip_field, true, coupling_out ? &coupling_out->fluid_deposits : nullptr);
    apply_cpu_field(
        coupling_in->pyro_field, false, coupling_out ? &coupling_out->pyro_deposits : nullptr);
  }

  const bool track_cpu_rbd_wrenches =
      (coupling_out != nullptr && !colliders_io.colliders.empty() &&
       colliders_io.collider_rbd_ids.size() == colliders_io.colliders.size() &&
       colliders_io.collider_coms.size() == colliders_io.colliders.size());
  struct CpuWrenchAccum {
    double jx = 0.0, jy = 0.0, jz = 0.0;
    double tx = 0.0, ty = 0.0, tz = 0.0;
    int64_t count = 0;
  };
  std::vector<CpuWrenchAccum> cpu_wrench_accum(
      track_cpu_rbd_wrenches ? colliders_io.colliders.size() : 0);
  std::mutex cpu_wrench_mutex;

  /* Pre-classify global vs tagged forces. */
  Vector<cuda::MpmCudaForce> global_forces;
  Vector<cuda::MpmCudaForce> tagged_forces;
  for (const cuda::MpmCudaForce &f : forces) {
    if (!f.enable) {
      continue;
    }
    if (f.material_id_filter < 0) {
      global_forces.append(f);
    }
    else {
      tagged_forces.append(f);
    }
  }

  const float inv_dx = 1.0f / dx;
  const int min_sub = std::clamp(settings.min_substeps, 1, 2048);
  const int max_sub = std::clamp(std::max(min_sub, settings.max_substeps), 1, 2048);

  CpuSparseMpmGrid grid;
  grid.dx = dx;
  grid.inv_dx = inv_dx;
  grid.origin = grid_origin;

  float max_sound_speed = 1.0f;
  for (const cuda::MpmCudaMaterialParams &m : materials) {
    max_sound_speed = std::max(max_sound_speed, m.sound_speed);
  }

  float peak_pt_speed = max_collider_speed;
  for (int64_t p = 0; p < n; ++p) {
    if ((io_particles.flags[p] & cuda::MPM_CUDA_PFLAG_DEAD) != 0u) {
      continue;
    }
    peak_pt_speed = std::max(peak_pt_speed, math::length(io_particles.velocities[p]));
  }
  const float adv_rate = (peak_pt_speed * 1.05f) / std::max(settings.cfl_number, 0.05f);
  const float ac_rate = max_sound_speed * 1.08f;
  const float req_rate = std::max(adv_rate, ac_rate);
  int num_substeps = std::max(1, settings.fixed_substeps);
  if (settings.adaptive_substeps) {
    const int raw_subs = std::max(
        1, int(std::ceil((frame_dt * req_rate) / std::max(dx, 1.0e-5f))));
    if (raw_subs > max_sub && r_stats != nullptr) {
      r_stats->cfl_clamped = true;
    }
    num_substeps = std::clamp(raw_subs, min_sub, max_sub);
  }
  const float dt_sub = frame_dt / float(num_substeps);

  Vector<int32_t> p_carrier_bid;
  int substep = 0;
  float frame_max_speed = peak_pt_speed;
  int killed_count = 0;
  const float sim_time_base = settings.sim_frame * frame_dt;

  while (substep < num_substeps && dt_sub > 1.0e-9f) {
    const bool is_final_substep = (substep == num_substeps - 1);
    const float sim_time = sim_time_base + float(substep + 1) * dt_sub;

    /* 1. Build sparse 4x4x4 positive-octant bricks & symmetric 27-neighbor sleep state. */
    {
      ScopedTimerMs timer(r_stats ? &r_stats->topology_ms : nullptr);
      grid.build_for_particles(io_particles.positions.as_span(),
                               io_particles.flags.as_span(),
                               io_particles.sleep_counters.as_span(),
                               io_particles.velocities.as_span(),
                               mat_slots.as_span(),
                               Span<cuda::MpmCudaMaterialParams>(materials.data(),
                                                                 int64_t(materials.size())),
                               colliders_io,
                               settings,
                               p_carrier_bid);
    }
    if (grid.num_bricks == 0) {
      break;
    }

    /* 2. P2G: 8-color brick-parallel scatter with local 6x6x6 SoA accumulation (100% deterministic). */
    {
      ScopedTimerMs timer(r_stats ? &r_stats->p2g_ms : nullptr);
      const float apic_damp = std::clamp(settings.apic_damping, 0.0f, 1.0f);
      const float damp_s = (apic_damp <= 0.0f) ?
                               1.0f :
                               std::pow(std::max(1.0f - apic_damp, 0.0f), dt_sub * 240.0f);
      const float dt_4_inv_dx2 = 4.0f * dt_sub * inv_dx * inv_dx;

      Vector<int32_t> color_bricks[8];
      for (int b = 0; b < grid.num_bricks; ++b) {
        if (grid.brick_state[b] == 0 || grid.brick_p_count[b] == 0) {
          continue;
        }
        const int3 &bc = grid.brick_coords[b];
        const int color = (bc.x & 1) | ((bc.y & 1) << 1) | ((bc.z & 1) << 2);
        color_bricks[color].append(b);
      }

      for (int color = 0; color < 8; ++color) {
        const Span<int32_t> cb = color_bricks[color].as_span();
        if (cb.is_empty()) {
          continue;
        }
        threading::parallel_for(cb.index_range(), 4, [&](const IndexRange r) {
          float smem_m[216];
          float3 smem_p[216];
          for (const int64_t ci : r) {
            const int bid = cb[ci];
            std::memset(smem_m, 0, sizeof(smem_m));
            std::memset(smem_p, 0, sizeof(smem_p));

            const int3 bc = grid.brick_coords[bid];
            const int32_t p0 = grid.brick_p_offset[bid];
            const int32_t pcount = grid.brick_p_count[bid];

            for (int32_t k = 0; k < pcount; ++k) {
              const int32_t p = grid.binned_particles[p0 + k];
              const float3 xp = io_particles.positions[p];
              float3 vp = io_particles.velocities[p];
              const float mp_mass = io_particles.masses[p];
              const int ms = mat_slots[p];
              const cuda::MpmCudaMaterialParams &mat = materials[ms];

              /* Apply material-tagged forces on P2G. */
              if (!tagged_forces.is_empty()) {
                for (const cuda::MpmCudaForce &f : tagged_forces) {
                  if (f.material_id_filter == mat.material_id) {
                    vp += eval_mpm_force_accel(f, xp, vp, sim_time) * dt_sub;
                  }
                }
              }

              const Mat3 C = from_cuda_mat3(apic_c[p]);
              /* dt-invariant RPIC damping on symmetric part of C_p only. */
              Mat3 C_xfer;
              for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                  const float sym = 0.5f * (C(i, j) + C(j, i));
                  const float skew = 0.5f * (C(i, j) - C(j, i));
                  C_xfer(i, j) = skew + damp_s * sym;
                }
              }

              /* Kirchhoff stress tau_p / rho_0 (or liquid Tait EOS inline). */
              cuda::MpmCudaSymMat3 tau{};
              if (mat.model == cuda::MPM_CUDA_MAT_LIQUID) {
                const float J = std::max(io_particles.volume_ratios[p], 0.72f);
                const float j_inv7 = 1.0f / (J * J * J * J * J * J * J);
                const float press_raw = (mat.bulk_modulus / 7.0f) * (j_inv7 - 1.0f);
                const float press = std::min(std::max(-mat.tensile_clamp, press_raw),
                                             mat.bulk_modulus * 0.75f);
                const float p_term = -J * press;
                const float v_coeff = mat.dynamic_viscosity * J;
                tau.xx = p_term + v_coeff * 2.0f * C(0, 0);
                tau.yy = p_term + v_coeff * 2.0f * C(1, 1);
                tau.zz = p_term + v_coeff * 2.0f * C(2, 2);
                tau.xy = v_coeff * (C(0, 1) + C(1, 0));
                tau.xz = v_coeff * (C(0, 2) + C(2, 0));
                tau.yz = v_coeff * (C(1, 2) + C(2, 1));
              }
              else {
                const int32_t sslot = solid_slots[p];
                if (sslot >= 0) {
                  tau = stress_sym6[sslot];
                }
              }

              const float stress_scale = dt_4_inv_dx2 / mat.density;
              Mat3 Q = C_xfer;
              Q(0, 0) -= stress_scale * tau.xx;
              Q(1, 1) -= stress_scale * tau.yy;
              Q(2, 2) -= stress_scale * tau.zz;
              Q(0, 1) -= stress_scale * tau.xy;
              Q(1, 0) -= stress_scale * tau.xy;
              Q(0, 2) -= stress_scale * tau.xz;
              Q(2, 0) -= stress_scale * tau.xz;
              Q(1, 2) -= stress_scale * tau.yz;
              Q(2, 1) -= stress_scale * tau.yz;

              const float3 u = (xp - grid_origin) * inv_dx;
              const int bx_g = int(std::floor(u.x - 0.5f));
              const int by_g = int(std::floor(u.y - 0.5f));
              const int bz_g = int(std::floor(u.z - 0.5f));
              const int lx = bx_g - (bc.x << 2);
              const int ly = by_g - (bc.y << 2);
              const int lz = bz_g - (bc.z << 2);
              const float3 fx = u - float3(float(bx_g), float(by_g), float(bz_g));
              float3 w0, w1, w2;
              compute_bspline_weights(fx, w0, w1, w2);
              const float wx[3] = {w0.x, w1.x, w2.x};
              const float wy[3] = {w0.y, w1.y, w2.y};
              const float wz[3] = {w0.z, w1.z, w2.z};

              for (int kz = 0; kz < 3; ++kz) {
                const float dz_w = (float(bz_g + kz) - u.z) * dx;
                for (int ky = 0; ky < 3; ++ky) {
                  const float dy_w = (float(by_g + ky) - u.y) * dx;
                  const float wyz = wy[ky] * wz[kz];
                  for (int kx = 0; kx < 3; ++kx) {
                    const float dx_w = (float(bx_g + kx) - u.x) * dx;
                    const float w = wx[kx] * wyz;
                    const int hx = lx + kx;
                    const int hy = ly + ky;
                    const int hz = lz + kz;
                    const int hidx = hx + 6 * hy + 36 * hz;
                    const float wm = w * mp_mass;
                    const float3 dq(Q(0, 0) * dx_w + Q(0, 1) * dy_w + Q(0, 2) * dz_w,
                                    Q(1, 0) * dx_w + Q(1, 1) * dy_w + Q(1, 2) * dz_w,
                                    Q(2, 0) * dx_w + Q(2, 1) * dy_w + Q(2, 2) * dz_w);
                    smem_m[hidx] += wm;
                    smem_p[hidx] += wm * (vp + dq);
                  }
                }
              }
            }

            /* Flush 6x6x6 halo into the 8 octant bricks (disjoint for same color!). */
            for (int hz = 0; hz < 6; ++hz) {
              const int oz = (hz >= 4) ? 1 : 0;
              const int nz = hz & 3;
              for (int hy = 0; hy < 6; ++hy) {
                const int oy = (hy >= 4) ? 1 : 0;
                const int ny = hy & 3;
                for (int hx = 0; hx < 6; ++hx) {
                  const int hidx = hx + 6 * hy + 36 * hz;
                  if (smem_m[hidx] <= 0.0f) {
                    continue;
                  }
                  const int ox = (hx >= 4) ? 1 : 0;
                  const int nx = hx & 3;
                  const int dst_bid = grid.octant_lut[bid * 8 + (ox | (oy << 1) | (oz << 2))];
                  if (dst_bid >= 0) {
                    const int64_t node = int64_t(dst_bid) * 64 + int64_t(nx + 4 * ny + 16 * nz);
                    grid.node_mass[node] += smem_m[hidx];
                    grid.node_mom[node] += smem_p[hidx];
                  }
                }
              }
            }
          }
        });
      }
    }

    /* 3. Grid Update: momentum->velocity, gravity/forces, container walls, narrow-band SDF colliders. */
    {
      ScopedTimerMs timer(r_stats ? &r_stats->grid_update_ms : nullptr);
      const float vel_damp_fac = (settings.velocity_damping > 0.0f) ?
                                     std::exp(-settings.velocity_damping * dt_sub) :
                                     1.0f;
      const float max_v_grid = std::max(settings.max_velocity, 0.1f);
      const float brick_size = 4.0f * dx;
      const bool check_bounds = (container.bounds_mode != MpmBoundsMode::DynamicUnbounded);
      const uint8_t bmask = container.closed_bounds_mask;
      const float wall_pad = std::max(container.boundary_padding, 0.0f);
      const float wall_fric = std::clamp(container.boundary_friction, 0.0f, 1.0f);

      threading::parallel_for(IndexRange(grid.num_bricks), 16, [&](const IndexRange r) {
        for (const int64_t bid : r) {
          const int3 bc = grid.brick_coords[bid];
          const float3 bmin = grid_origin + float3(bc.x, bc.y, bc.z) * brick_size;
          const float3 bmax = bmin + float3(brick_size);

          /* Brick-AABB collider mask (culls entire 64-node brick). */
          uint32_t brick_col_mask = 0u;
          for (size_t ci = 0; ci < colliders_io.colliders.size() && ci < 32; ++ci) {
            const cuda::MpmCudaColliderMeta &cm = colliders_io.colliders[ci];
            if ((cm.flags & cuda::MPM_CUDA_COL_ENABLED) == 0u ||
                (cm.flags & cuda::MPM_CUDA_COL_KILL_PARTICLES) != 0u)
            {
              continue;
            }
            if (bmax.x >= cm.aabb_min_margin.x && bmin.x <= cm.aabb_max_inv_dx.x &&
                bmax.y >= cm.aabb_min_margin.y && bmin.y <= cm.aabb_max_inv_dx.y &&
                bmax.z >= cm.aabb_min_margin.z && bmin.z <= cm.aabb_max_inv_dx.z)
            {
              brick_col_mask |= (1u << uint32_t(ci));
            }
          }

          for (int loc = 0; loc < 64; ++loc) {
            const int64_t node = bid * 64 + loc;
            const float m = grid.node_mass[node];
            if (m <= 1.0e-12f) {
              grid.node_active[node] = 0;
              grid.node_vel[node] = float3(0.0f);
              continue;
            }
            grid.node_active[node] = 1;
            float3 v = grid.node_mom[node] / m;
            const int lx = loc & 3;
            const int ly = (loc >> 2) & 3;
            const int lz = (loc >> 4) & 3;
            const float3 node_pos = grid_origin +
                                    float3(float((bc.x << 2) + lx),
                                           float((bc.y << 2) + ly),
                                           float((bc.z << 2) + lz)) *
                                        dx;

            v += settings.gravity * dt_sub;
            for (const cuda::MpmCudaForce &f : global_forces) {
              v += eval_mpm_force_accel(f, node_pos, v, sim_time) * dt_sub;
            }
            v *= vel_damp_fac;

            /* Colliders (narrow-band 4x4x4 SDF query at exact margin). */
            if (brick_col_mask != 0u) {
              for (size_t ci = 0; ci < colliders_io.colliders.size() && ci < 32; ++ci) {
                if ((brick_col_mask & (1u << uint32_t(ci))) == 0u) {
                  continue;
                }
                float phi = 0.0f;
                float3 col_n(0.0f), col_v(0.0f);
                if (sample_collider_sdf_world(colliders_io, ci, node_pos, phi, col_n, col_v) &&
                    phi <= 0.0f)
                {
                  const cuda::MpmCudaColliderMeta &cm = colliders_io.colliders[ci];
                  const float3 v_before_col = v;
                  apply_boundary_velocity_collision(v,
                                                    col_v,
                                                    col_n,
                                                    cm.flags & 3u,
                                                    cm.lin_vel_friction.w,
                                                    cm.ang_vel_restitution.w,
                                                    cm.pivot_adhesion.w);
                  if (track_cpu_rbd_wrenches && colliders_io.collider_rbd_ids[ci] >= 0) {
                    const float3 j = (v_before_col - v) * grid.node_mass[node];
                    if (math::length_squared(j) > 1e-24f && std::isfinite(j.x) &&
                        std::isfinite(j.y) && std::isfinite(j.z))
                    {
                      const coupling::CouplingVec3 &c = colliders_io.collider_coms[ci];
                      const float3 r_arm = node_pos - float3(c.x, c.y, c.z);
                      const float3 tau = math::cross(r_arm, j);
                      std::lock_guard<std::mutex> lock(cpu_wrench_mutex);
                      CpuWrenchAccum &acc = cpu_wrench_accum[ci];
                      acc.jx += double(j.x);
                      acc.jy += double(j.y);
                      acc.jz += double(j.z);
                      acc.tx += double(tau.x);
                      acc.ty += double(tau.y);
                      acc.tz += double(tau.z);
                      acc.count += 1;
                    }
                  }
                }
              }
            }

            /* Container walls (exact sparse-grid boundary at domain_min + wall_pad). */
            if (check_bounds && bmask != 0u) {
              const float3 wmin = domain_min + float3(wall_pad);
              const float3 wmax = domain_max - float3(wall_pad);
              auto enforce_wall = [&](const bool hit, const float3 &n) {
                if (hit) {
                  apply_boundary_velocity_collision(
                      v, float3(0.0f), n, cuda::MPM_CUDA_COLLIDE_SEPARATING, wall_fric, 0.0f, 0.0f);
                }
              };
              enforce_wall((bmask & MPM_BOUND_X_NEG) && node_pos.x <= wmin.x, float3(1, 0, 0));
              enforce_wall((bmask & MPM_BOUND_X_POS) && node_pos.x >= wmax.x, float3(-1, 0, 0));
              enforce_wall((bmask & MPM_BOUND_Y_NEG) && node_pos.y <= wmin.y, float3(0, 1, 0));
              enforce_wall((bmask & MPM_BOUND_Y_POS) && node_pos.y >= wmax.y, float3(0, -1, 0));
              enforce_wall((bmask & MPM_BOUND_Z_NEG) && node_pos.z <= wmin.z, float3(0, 0, 1));
              enforce_wall((bmask & MPM_BOUND_Z_POS) && node_pos.z >= wmax.z, float3(0, 0, -1));
            }

            const float vlen = math::length(v);
            if (vlen > max_v_grid) {
              v *= (max_v_grid / vlen);
            }

            grid.node_vel[node] = v;
          }
        }
      });
    }

    /* 4. G2P & Constitutive Return Mapping (only on AWAKE bricks!). */
    std::atomic<int> sub_killed{0};
    {
      ScopedTimerMs g2p_timer(r_stats ? &r_stats->g2p_ms : nullptr);
      const float max_v = std::max(settings.max_velocity, 0.1f);
      const float inv_dx2_4 = 4.0f * inv_dx * inv_dx;
      const bool kill_out = container.kill_outside &&
                            (container.bounds_mode != MpmBoundsMode::DynamicUnbounded);

      threading::parallel_for(IndexRange(grid.num_bricks), 4, [&](const IndexRange r) {
        float3 preload_v[216];
        uint8_t preload_a[216];
        int local_killed = 0;

        for (const int64_t bid : r) {
          if (grid.brick_state[bid] != 2 || grid.brick_p_count[bid] == 0) {
            continue;
          }
          const int3 bc = grid.brick_coords[bid];
          /* Preload 6x6x6 velocity halo. */
          for (int hz = 0; hz < 6; ++hz) {
            const int oz = (hz >= 4) ? 1 : 0;
            const int nz = hz & 3;
            for (int hy = 0; hy < 6; ++hy) {
              const int oy = (hy >= 4) ? 1 : 0;
              const int ny = hy & 3;
              for (int hx = 0; hx < 6; ++hx) {
                const int ox = (hx >= 4) ? 1 : 0;
                const int nx = hx & 3;
                const int hidx = hx + 6 * hy + 36 * hz;
                const int src_bid = grid.octant_lut[bid * 8 + (ox | (oy << 1) | (oz << 2))];
                if (src_bid >= 0) {
                  const int64_t node = int64_t(src_bid) * 64 + int64_t(nx + 4 * ny + 16 * nz);
                  preload_v[hidx] = grid.node_vel[node];
                  preload_a[hidx] = grid.node_active[node];
                }
                else {
                  preload_v[hidx] = float3(0.0f);
                  preload_a[hidx] = 0;
                }
              }
            }
          }

          const int32_t p0 = grid.brick_p_offset[bid];
          const int32_t pcount = grid.brick_p_count[bid];
          for (int32_t k = 0; k < pcount; ++k) {
            const int32_t p = grid.binned_particles[p0 + k];
            const float3 xp = io_particles.positions[p];
            const float3 u = (xp - grid_origin) * inv_dx;
            const int bx_g = int(std::floor(u.x - 0.5f));
            const int by_g = int(std::floor(u.y - 0.5f));
            const int bz_g = int(std::floor(u.z - 0.5f));
            const int lx = bx_g - (bc.x << 2);
            const int ly = by_g - (bc.y << 2);
            const int lz = bz_g - (bc.z << 2);
            const float3 fx = u - float3(float(bx_g), float(by_g), float(bz_g));
            float3 w0, w1, w2;
            compute_bspline_weights(fx, w0, w1, w2);
            const float wx[3] = {w0.x, w1.x, w2.x};
            const float wy[3] = {w0.y, w1.y, w2.y};
            const float wz[3] = {w0.z, w1.z, w2.z};

            float3 vp_new(0.0f);
            Mat3 C_new = Mat3::zero();
            float w_active = 0.0f;

            for (int kz = 0; kz < 3; ++kz) {
              const float dz_w = (float(bz_g + kz) - u.z) * dx;
              for (int ky = 0; ky < 3; ++ky) {
                const float dy_w = (float(by_g + ky) - u.y) * dx;
                const float wyz = wy[ky] * wz[kz];
                for (int kx = 0; kx < 3; ++kx) {
                  const float dx_w = (float(bx_g + kx) - u.x) * dx;
                  const float w = wx[kx] * wyz;
                  const int hidx = (lx + kx) + 6 * (ly + ky) + 36 * (lz + kz);
                  if (preload_a[hidx] != 0) {
                    const float3 &vi = preload_v[hidx];
                    w_active += w;
                    vp_new += w * vi;
                    const float wi = w * inv_dx2_4;
                    C_new(0, 0) += wi * vi.x * dx_w;
                    C_new(0, 1) += wi * vi.x * dy_w;
                    C_new(0, 2) += wi * vi.x * dz_w;
                    C_new(1, 0) += wi * vi.y * dx_w;
                    C_new(1, 1) += wi * vi.y * dy_w;
                    C_new(1, 2) += wi * vi.y * dz_w;
                    C_new(2, 0) += wi * vi.z * dx_w;
                    C_new(2, 1) += wi * vi.z * dy_w;
                    C_new(2, 2) += wi * vi.z * dz_w;
                  }
                }
              }
            }

            /* Standard MLS-MPM / APIC transfer (no w_active renormalization). */
            UNUSED_VARS(w_active);

            const float3 vp_old = io_particles.velocities[p];
            const float sp = math::length(vp_new);
            if (sp > max_v) {
              vp_new *= (max_v / sp);
            }
            float3 xp_new = xp + vp_new * dt_sub;

            /* Particle-level collider fallback only on true penetration (phi < 0 = raw_phi < margin)
             * with full moving-collider surface velocity and Coulomb friction parity. */
            for (size_t ci = 0; ci < colliders_io.colliders.size(); ++ci) {
              const cuda::MpmCudaColliderMeta &cm = colliders_io.colliders[ci];
              if ((cm.flags & cuda::MPM_CUDA_COL_ENABLED) == 0u ||
                  (cm.flags & cuda::MPM_CUDA_COL_KILL_PARTICLES) != 0u)
              {
                continue;
              }
              float phi = 0.0f;
              float3 cn(0.0f), cv(0.0f);
              if (sample_collider_sdf_world(colliders_io, ci, xp_new, phi, cn, cv) && phi < 0.0f) {
                const float pen = std::min(-phi, dx);
                xp_new += cn * pen;
                const float3 v_before_col = vp_new;
                apply_boundary_velocity_collision(vp_new,
                                                  cv,
                                                  cn,
                                                  cm.flags & 3u,
                                                  cm.lin_vel_friction.w,
                                                  cm.ang_vel_restitution.w,
                                                  cm.pivot_adhesion.w);
                if (track_cpu_rbd_wrenches && colliders_io.collider_rbd_ids[ci] >= 0) {
                  const float3 j = (v_before_col - vp_new) * io_particles.masses[p];
                  if (math::length_squared(j) > 1e-24f && std::isfinite(j.x) &&
                      std::isfinite(j.y) && std::isfinite(j.z))
                  {
                    const coupling::CouplingVec3 &c = colliders_io.collider_coms[ci];
                    const float3 r_arm = xp_new - float3(c.x, c.y, c.z);
                    const float3 tau = math::cross(r_arm, j);
                    std::lock_guard<std::mutex> lock(cpu_wrench_mutex);
                    CpuWrenchAccum &acc = cpu_wrench_accum[ci];
                    acc.jx += double(j.x);
                    acc.jy += double(j.y);
                    acc.jz += double(j.z);
                    acc.tx += double(tau.x);
                    acc.ty += double(tau.y);
                    acc.tz += double(tau.z);
                    acc.count += 1;
                  }
                }
              }
            }

            /* Closed domain clamp (keeps particles inside closed walls at exact boundary_padding). */
            if (container.bounds_mode != MpmBoundsMode::DynamicUnbounded) {
              const float pad = container.boundary_padding;
              const uint8_t bmask = container.closed_bounds_mask;
              if ((bmask & MPM_BOUND_X_NEG) && xp_new.x < domain_min.x + pad) {
                xp_new.x = domain_min.x + pad;
                if (vp_new.x < 0.0f) {
                  vp_new.x = 0.0f;
                }
              }
              if ((bmask & MPM_BOUND_X_POS) && xp_new.x > domain_max.x - pad) {
                xp_new.x = domain_max.x - pad;
                if (vp_new.x > 0.0f) {
                  vp_new.x = 0.0f;
                }
              }
              if ((bmask & MPM_BOUND_Y_NEG) && xp_new.y < domain_min.y + pad) {
                xp_new.y = domain_min.y + pad;
                if (vp_new.y < 0.0f) {
                  vp_new.y = 0.0f;
                }
              }
              if ((bmask & MPM_BOUND_Y_POS) && xp_new.y > domain_max.y - pad) {
                xp_new.y = domain_max.y - pad;
                if (vp_new.y > 0.0f) {
                  vp_new.y = 0.0f;
                }
              }
              if ((bmask & MPM_BOUND_Z_NEG) && xp_new.z < domain_min.z + pad) {
                xp_new.z = domain_min.z + pad;
                if (vp_new.z < 0.0f) {
                  vp_new.z = 0.0f;
                }
              }
              if ((bmask & MPM_BOUND_Z_POS) && xp_new.z > domain_max.z - pad) {
                xp_new.z = domain_max.z - pad;
                if (vp_new.z > 0.0f) {
                  vp_new.z = 0.0f;
                }
              }
            }

            /* Kill outside open container bounds (2*dx safety margin on closed faces),
             * kill-colliders, or drain sinks. */
            bool dead = !is_finite_f3(xp_new) || !is_finite_f3(vp_new);
            if (!dead && kill_out) {
              const uint8_t bmask = container.closed_bounds_mask;
              const float m_xn = (bmask & MPM_BOUND_X_NEG) ? (2.0f * dx) : 0.0f;
              const float m_xp = (bmask & MPM_BOUND_X_POS) ? (2.0f * dx) : 0.0f;
              const float m_yn = (bmask & MPM_BOUND_Y_NEG) ? (2.0f * dx) : 0.0f;
              const float m_yp = (bmask & MPM_BOUND_Y_POS) ? (2.0f * dx) : 0.0f;
              const float m_zn = (bmask & MPM_BOUND_Z_NEG) ? (2.0f * dx) : 0.0f;
              const float m_zp = (bmask & MPM_BOUND_Z_POS) ? (2.0f * dx) : 0.0f;
              if (xp_new.x < domain_min.x - m_xn || xp_new.x > domain_max.x + m_xp ||
                  xp_new.y < domain_min.y - m_yn || xp_new.y > domain_max.y + m_yp ||
                  xp_new.z < domain_min.z - m_zn || xp_new.z > domain_max.z + m_zp)
              {
                dead = true;
              }
            }
            if (!dead) {
              for (size_t ci = 0; ci < colliders_io.colliders.size(); ++ci) {
                if ((colliders_io.colliders[ci].flags & cuda::MPM_CUDA_COL_KILL_PARTICLES) == 0u)
                {
                  continue;
                }
                float phi = 0.0f;
                float3 cn, cv;
                if (sample_collider_sdf_world(colliders_io, ci, xp_new, phi, cn, cv) &&
                    phi <= 0.0f)
                {
                  dead = true;
                  break;
                }
              }
            }
            if (!dead) {
              for (const cuda::MpmCudaDrainVolume &dv : drains) {
                if (point_inside_drain(dv, xp_new)) {
                  dead = true;
                  break;
                }
              }
            }

            if (dead) {
              io_particles.flags[p] |= cuda::MPM_CUDA_PFLAG_DEAD;
              ++local_killed;
              continue;
            }

            io_particles.positions[p] = xp_new;
            io_particles.velocities[p] = vp_new;
            apic_c[p] = to_cuda_mat3(C_new);

            const int ms = mat_slots[p];
            const cuda::MpmCudaMaterialParams &mp = materials[ms];
            if (settings.enable_block_sleeping && mp.enable_sleeping != 0) {
              const float s_vel = mp.sleep_velocity;
              const float s_acc = std::max(0.5f, 25.0f * s_vel);
              const float my_spd = math::length(vp_new);
              const float my_acc = math::length(vp_new - vp_old) / std::max(dt_sub, 1.0e-9f);
              uint8_t sc = io_particles.sleep_counters[p];
              if (my_spd > 2.0f * s_vel || my_acc > 3.0f * s_acc) {
                sc = 0;
              }
              else if (is_final_substep) {
                if (my_spd < s_vel && my_acc < s_acc) {
                  if (sc < 255) {
                    ++sc;
                  }
                }
                else if (sc > 0) {
                  --sc;
                }
              }
              io_particles.sleep_counters[p] = sc;
            }
            else {
              io_particles.sleep_counters[p] = 0;
            }

            const int32_t sslot = solid_slots[p];
            cuda::MpmCudaMat3 dummy_F;
            cuda::MpmCudaSymMat3 dummy_tau;
            cpu_evaluate_constitutive(p,
                                      mp,
                                      C_new,
                                      dt_sub,
                                      dx,
                                      io_particles.flags[p],
                                      io_particles.volume_ratios[p],
                                      io_particles.plastic_strains[p],
                                      (sslot >= 0) ? def_F[sslot] : dummy_F,
                                      (sslot >= 0) ? stress_sym6[sslot] : dummy_tau);
          }
        }
        if (local_killed > 0) {
          sub_killed.fetch_add(local_killed, std::memory_order_relaxed);
        }
      });
    }
    killed_count += sub_killed.load(std::memory_order_relaxed);
    ++substep;
  }
  for (int64_t p = 0; p < n; ++p) {
    if ((io_particles.flags[p] & cuda::MPM_CUDA_PFLAG_DEAD) == 0u) {
      frame_max_speed = std::max(frame_max_speed, math::length(io_particles.velocities[p]));
    }
  }

  /* Strip dead particles & compact solid SoA arrays. */
  if (killed_count > 0) {
    int64_t alive_n = 0;
    int32_t alive_s = 0;
    for (int64_t p = 0; p < n; ++p) {
      if ((io_particles.flags[p] & cuda::MPM_CUDA_PFLAG_DEAD) != 0u) {
        continue;
      }
      if (alive_n != p) {
        io_particles.positions[alive_n] = io_particles.positions[p];
        io_particles.velocities[alive_n] = io_particles.velocities[p];
        io_particles.ids[alive_n] = io_particles.ids[p];
        io_particles.material_ids[alive_n] = io_particles.material_ids[p];
        io_particles.radii[alive_n] = io_particles.radii[p];
        io_particles.masses[alive_n] = io_particles.masses[p];
        io_particles.volume_ratios[alive_n] = io_particles.volume_ratios[p];
        io_particles.plastic_strains[alive_n] = io_particles.plastic_strains[p];
        io_particles.flags[alive_n] = io_particles.flags[p];
        io_particles.sleep_counters[alive_n] = io_particles.sleep_counters[p];
        apic_c[alive_n] = apic_c[p];
      }
      const int32_t old_s = solid_slots[p];
      if (old_s >= 0) {
        if (alive_s != old_s) {
          def_F[alive_s] = def_F[old_s];
          stress_sym6[alive_s] = stress_sym6[old_s];
        }
        solid_slots[alive_n] = alive_s++;
      }
      else {
        solid_slots[alive_n] = -1;
      }
      ++alive_n;
    }
    io_particles.positions.resize(alive_n);
    io_particles.velocities.resize(alive_n);
    io_particles.ids.resize(alive_n);
    io_particles.material_ids.resize(alive_n);
    io_particles.radii.resize(alive_n);
    io_particles.masses.resize(alive_n);
    io_particles.volume_ratios.resize(alive_n);
    io_particles.plastic_strains.resize(alive_n);
    io_particles.flags.resize(alive_n);
    io_particles.sleep_counters.resize(alive_n);
    apic_c.resize(alive_n);
    solid_slots.resize(alive_n);
    def_F.resize(alive_s);
    stress_sym6.resize(alive_s);
  }

  io_particles.sim_frame += 1;
  io_particles.initialized = true;
  io_particles.resident_handle.reset();
  io_particles.input_pc_matches_resident = false;

  /* Export internal deformation gradient F_E & APIC affine C_p onto MpmParticleData for
   * lossless World PointCloud persistence (Simulation Zone disk bake / GPU<->CPU switch). */
  const int64_t final_n = io_particles.positions.size();
  io_particles.def_F_r0.resize(final_n);
  io_particles.def_F_r1.resize(final_n);
  io_particles.def_F_r2.resize(final_n);
  io_particles.apic_c_r0.resize(final_n);
  io_particles.apic_c_r1.resize(final_n);
  io_particles.apic_c_r2.resize(final_n);
  threading::parallel_for(IndexRange(final_n), 4096, [&](const IndexRange r) {
    for (const int64_t p : r) {
      const cuda::MpmCudaMat3 &C = apic_c[p];
      io_particles.apic_c_r0[p] = float3(C.m[0], C.m[1], C.m[2]);
      io_particles.apic_c_r1[p] = float3(C.m[3], C.m[4], C.m[5]);
      io_particles.apic_c_r2[p] = float3(C.m[6], C.m[7], C.m[8]);
      const int32_t ss = solid_slots[p];
      if (ss >= 0 && ss < def_F.size()) {
        const cuda::MpmCudaMat3 &F = def_F[ss];
        io_particles.def_F_r0[p] = float3(F.m[0], F.m[1], F.m[2]);
        io_particles.def_F_r1[p] = float3(F.m[3], F.m[4], F.m[5]);
        io_particles.def_F_r2[p] = float3(F.m[6], F.m[7], F.m[8]);
      }
      else {
        io_particles.def_F_r0[p] = float3(1.0f, 0.0f, 0.0f);
        io_particles.def_F_r1[p] = float3(0.0f, 1.0f, 0.0f);
        io_particles.def_F_r2[p] = float3(0.0f, 0.0f, 1.0f);
      }
    }
  });

  if (track_cpu_rbd_wrenches && coupling_out != nullptr) {
    const double inv_dt = 1.0 / double(std::max(frame_dt, 1e-6f));
    for (size_t ci = 0; ci < colliders_io.colliders.size(); ++ci) {
      const int32_t rbd_id = colliders_io.collider_rbd_ids[ci];
      const CpuWrenchAccum &acc = cpu_wrench_accum[ci];
      if (rbd_id >= 0 && acc.count > 0) {
        coupling::CouplingBodyWrench w{};
        w.collider_id = rbd_id;
        w.contact_count = int32_t(acc.count);
        w.com = colliders_io.collider_coms[ci];
        w.force = {float(acc.jx * inv_dt), float(acc.jy * inv_dt), float(acc.jz * inv_dt)};
        w.torque = {float(acc.tx * inv_dt), float(acc.ty * inv_dt), float(acc.tz * inv_dt)};
        coupling_out->rbd_wrenches.push_back(w);
      }
    }
  }

  /* Update persistent CPU cache entry. */
  cache_entry->eval_instance_key = settings.eval_instance_key;
  cache_entry->last_sim_frame = settings.sim_frame;
  cache_entry->next_id = io_particles.next_id;
  cache_entry->initialized = true;
  cache_entry->positions = io_particles.positions;
  cache_entry->velocities = io_particles.velocities;
  cache_entry->ids = io_particles.ids;
  cache_entry->material_ids = io_particles.material_ids;
  cache_entry->radii = io_particles.radii;
  cache_entry->masses = io_particles.masses;
  cache_entry->volume_ratios = io_particles.volume_ratios;
  cache_entry->plastic_strains = io_particles.plastic_strains;
  cache_entry->flags = io_particles.flags;
  cache_entry->sleep_counters = io_particles.sleep_counters;
  cache_entry->apic_c = std::move(apic_c);
  cache_entry->def_F = std::move(def_F);
  cache_entry->stress_sym6 = std::move(stress_sym6);
  cache_entry->solid_slots = std::move(solid_slots);

  /* Populate active brick boxes & solver stats. */
  if (r_active_bricks != nullptr) {
    r_active_bricks->clear();
    r_active_bricks->reserve(grid.num_bricks);
    const float bsize = 4.0f * dx;
    for (int b = 0; b < grid.num_bricks; ++b) {
      if (grid.brick_p_count[b] == 0) {
        continue;
      }
      MpmActiveBrickBox box;
      const int3 &bc = grid.brick_coords[b];
      box.bmin = grid_origin + float3(bc.x, bc.y, bc.z) * bsize;
      box.bmax = box.bmin + float3(bsize);
      box.state = int(grid.brick_state[b]);
      r_active_bricks->append(box);
    }
  }

  if (r_stats != nullptr) {
    r_stats->used_gpu = false;
    r_stats->particle_count = int(io_particles.positions.size());
    r_stats->solid_particle_count = int(cache_entry->def_F.size());
    r_stats->internal_substeps = substep;
    r_stats->particles_killed = killed_count;
    r_stats->max_speed = frame_max_speed;
    r_stats->active_bricks = grid.num_bricks;
    int awake = 0, cushion = 0, asleep = 0;
    for (int b = 0; b < grid.num_bricks; ++b) {
      if (grid.brick_state[b] == 2) {
        ++awake;
      }
      else if (grid.brick_state[b] == 1) {
        ++cushion;
      }
      else {
        ++asleep;
      }
    }
    r_stats->awake_bricks = awake;
    r_stats->cushion_bricks = cushion;
    r_stats->asleep_bricks = asleep;
  }
  UNUSED_VARS(r_error);
  return true;
}

/* -------------------------------------------------------------------- */
/** \name Zero-Readback PointCloudGpuDisplaySource Wrapper
 * \{ */

class MpmResidentPointCloudDisplaySource final : public bke::PointCloudGpuDisplaySource {
  std::shared_ptr<const MpmResidentHandle> handle_;
  float particle_radius_ = 0.01f;
  int surface_mode_ = 0;

#ifdef WITH_MPM_CUDA
  static cuda::MpmCudaViewportCamera to_cuda_cam(const bke::PointCloudGpuViewportCamera &cam,
                                                 const float default_rad,
                                                 const int surface_mode)
  {
    cuda::MpmCudaViewportCamera c{};
    c.w = cam.w;
    c.h = cam.h;
    std::memcpy(c.view_mat, cam.view_mat, sizeof(c.view_mat));
    std::memcpy(c.proj_mat, cam.proj_mat, sizeof(c.proj_mat));
    std::memcpy(c.inv_proj_mat, cam.inv_proj_mat, sizeof(c.inv_proj_mat));
    std::memcpy(c.sun_dir_view, cam.sun_dir_view, sizeof(c.sun_dir_view));
    std::memcpy(c.sun_color, cam.sun_color, sizeof(c.sun_color));
    std::memcpy(c.ambient_color, cam.ambient_color, sizeof(c.ambient_color));
    std::memcpy(c.base_color, cam.base_color, sizeof(c.base_color));
    c.roughness = cam.roughness;
    c.transmission = cam.transmission;
    c.ior = cam.ior;
    c.particle_radius = (cam.particle_radius > 1.0e-5f) ? cam.particle_radius : default_rad;
    c.has_material_override = cam.has_material_override ? 1 : 0;
    c.alpha_is_transmittance = cam.alpha_is_transmittance ? 1 : 0;
    c.reversed_z = cam.reversed_z ? 1 : 0;
    c.smooth_surface = surface_mode;
    return c;
  }
#endif

 public:
  MpmResidentPointCloudDisplaySource(std::shared_ptr<const MpmResidentHandle> handle,
                                     const float particle_radius,
                                     const int surface_mode)
      : handle_(std::move(handle)),
        particle_radius_(particle_radius),
        surface_mode_(surface_mode)
  {
  }

  bool get_desc(bke::PointCloudGpuDisplayDesc &r_desc) const override
  {
    if (!handle_) {
      return false;
    }
    const MpmResidentInfo info = mpm_resident_get_info(*handle_);
    r_desc.particle_count = info.particle_count;
    r_desc.particle_radius = (particle_radius_ > 1.0e-5f) ? particle_radius_ :
                                                            std::max(info.particle_radius, info.dx * 0.25f);
    r_desc.dx = info.dx;
    r_desc.bounds_min[0] = info.bounds_min.x;
    r_desc.bounds_min[1] = info.bounds_min.y;
    r_desc.bounds_min[2] = info.bounds_min.z;
    r_desc.bounds_max[0] = info.bounds_max.x;
    r_desc.bounds_max[1] = info.bounds_max.y;
    r_desc.bounds_max[2] = info.bounds_max.z;
    r_desc.snapshot_version = info.version;
    r_desc.has_velocity = true;
    r_desc.viscosity = 0.0f;
    return true;
  }

  bool materialize_particles(bke::PointCloudGpuMaterialized &r_out) const override
  {
    if (!handle_) {
      return false;
    }
    MpmExtractOptions opts;
    opts.export_velocity = true;
    MpmParticleData pd;
    std::string err;
    if (!mpm_resident_materialize_particles(*handle_, opts, pd, err)) {
      return false;
    }
    const MpmResidentInfo info = mpm_resident_get_info(*handle_);
    r_out.default_radius = (particle_radius_ > 1.0e-5f) ?
                               particle_radius_ :
                               std::max(info.particle_radius, info.dx * 0.25f);
    r_out.positions.assign(pd.positions.begin(), pd.positions.end());
    r_out.velocities.assign(pd.velocities.begin(), pd.velocities.end());
    r_out.radii.assign(pd.radii.begin(), pd.radii.end());
    return true;
  }

  bool materialize_into_pointcloud(PointCloud &r_pc) const override
  {
    if (!handle_) {
      return false;
    }
    MpmExtractOptions opts;
    opts.export_velocity = true;
    opts.export_material_id = true;
    opts.export_volume_ratio = true;
    opts.export_plastic_strain = true;
    MpmParticleData pd;
    std::string err;
    if (!mpm_resident_materialize_particles(*handle_, opts, pd, err)) {
      return false;
    }
    const int n = int(pd.positions.size());
    pointcloud_resize(r_pc, n);
    if (n == 0) {
      return true;
    }
    r_pc.positions_for_write().copy_from(pd.positions.as_span());
    r_pc.tag_positions_changed();

    bke::MutableAttributeAccessor dst = r_pc.attributes_for_write();
    if (pd.velocities.size() == n) {
      if (auto w = dst.lookup_or_add_for_write_span<float3>(mpm_names::attr_velocity,
                                                            bke::AttrDomain::Point))
      {
        w.span.copy_from(pd.velocities.as_span());
        w.finish();
      }
    }
    const MpmResidentInfo info = mpm_resident_get_info(*handle_);
    const float def_rad = (particle_radius_ > 1.0e-5f) ?
                              particle_radius_ :
                              std::max(info.particle_radius, info.dx * 0.25f);
    if (pd.radii.size() == n) {
      if (auto w = dst.lookup_or_add_for_write_span<float>(mpm_names::attr_radius,
                                                           bke::AttrDomain::Point))
      {
        w.span.copy_from(pd.radii.as_span());
        w.finish();
      }
    }
    else {
      dst.add_override(mpm_names::attr_radius,
                       bke::AttrDomain::Point,
                       bke::AttrType::Float,
                       bke::AttributeInitValue(def_rad));
    }
    if (pd.ids.size() == n) {
      if (auto w = dst.lookup_or_add_for_write_span<int>(mpm_names::attr_id,
                                                         bke::AttrDomain::Point))
      {
        for (int i = 0; i < n; ++i) {
          w.span[i] = int(std::clamp<int64_t>(
              pd.ids[i], std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
        }
        w.finish();
      }
    }
    if (pd.material_ids.size() == n) {
      if (auto w = dst.lookup_or_add_for_write_span<int>(mpm_names::attr_material_id,
                                                         bke::AttrDomain::Point))
      {
        w.span.copy_from(pd.material_ids.as_span());
        w.finish();
      }
    }
    if (pd.volume_ratios.size() == n) {
      if (auto w = dst.lookup_or_add_for_write_span<float>(mpm_names::attr_volume_ratio,
                                                           bke::AttrDomain::Point))
      {
        w.span.copy_from(pd.volume_ratios.as_span());
        w.finish();
      }
    }
    if (pd.plastic_strains.size() == n) {
      if (auto w = dst.lookup_or_add_for_write_span<float>(mpm_names::attr_plastic_strain,
                                                           bke::AttrDomain::Point))
      {
        w.span.copy_from(pd.plastic_strains.as_span());
        w.finish();
      }
    }
    return true;
  }

  bke::PointCloudGpuInteropOps get_interop_ops() const override
  {
    bke::PointCloudGpuInteropOps ops{};
#ifdef WITH_MPM_CUDA
    ops.vk_map_color = cuda::mpm_cuda_viewport_vk_map_color;
    ops.vk_unmap_color = cuda::mpm_cuda_viewport_vk_unmap_color;
    ops.vk_map_depth = cuda::mpm_cuda_viewport_vk_map_depth;
    ops.vk_unmap_depth = cuda::mpm_cuda_viewport_vk_unmap_depth;
    ops.gl_map_image = cuda::mpm_cuda_viewport_gl_map_image;
    ops.gl_unmap_image = cuda::mpm_cuda_viewport_gl_unmap_image;
#endif
    return ops;
  }

  bool draw_viewport_vk(const bke::PointCloudGpuViewportCamera &cam,
                        void *cuda_color,
                        const uint64_t wait_value,
                        void *cuda_depth) const override
  {
#ifdef WITH_MPM_CUDA
    if (!handle_) {
      return false;
    }
    const MpmResidentInfo info = mpm_resident_get_info(*handle_);
    const float rad = (particle_radius_ > 1.0e-5f) ? particle_radius_ : info.particle_radius;
    return cuda::mpm_cuda_viewport_draw_vk(
        *handle_, to_cuda_cam(cam, rad, surface_mode_), cuda_color, wait_value, cuda_depth);
#else
    UNUSED_VARS(cam, cuda_color, wait_value, cuda_depth);
    return false;
#endif
  }

  bool draw_viewport_gl(const bke::PointCloudGpuViewportCamera &cam,
                        void *gl_color,
                        void *gl_depth) const override
  {
#ifdef WITH_MPM_CUDA
    if (!handle_) {
      return false;
    }
    const MpmResidentInfo info = mpm_resident_get_info(*handle_);
    const float rad = (particle_radius_ > 1.0e-5f) ? particle_radius_ : info.particle_radius;
    return cuda::mpm_cuda_viewport_draw_gl(
        *handle_, to_cuda_cam(cam, rad, surface_mode_), gl_color, gl_depth);
#else
    UNUSED_VARS(cam, gl_color, gl_depth);
    return false;
#endif
  }

  bool draw_viewport_cpu(const bke::PointCloudGpuViewportCamera &cam,
                         float *out_rgba) const override
  {
#ifdef WITH_MPM_CUDA
    if (!handle_) {
      return false;
    }
    const MpmResidentInfo info = mpm_resident_get_info(*handle_);
    const float rad = (particle_radius_ > 1.0e-5f) ? particle_radius_ : info.particle_radius;
    return cuda::mpm_cuda_viewport_draw_cpu(
        *handle_, to_cuda_cam(cam, rad, surface_mode_), out_rgba);
#else
    UNUSED_VARS(cam, out_rgba);
    return false;
#endif
  }
};

/** \} */

}  // namespace

/* -------------------------------------------------------------------- */
/** \name Public GEO_mpm_solver.hh API Implementation
 * \{ */

bool mpm_solver_cuda_is_available(std::string *r_error)
{
#ifdef WITH_MPM_CUDA
  return cuda::mpm_solver_cuda_is_available(r_error);
#else
  if (r_error != nullptr) {
    *r_error = "WITH_MPM_CUDA is disabled at build time";
  }
  return false;
#endif
}

void mpm_solver_free_session_caches(const bool shutting_down)
{
  {
    std::lock_guard<std::mutex> lock(cpu_world_cache_mutex());
    cpu_world_caches().clear();
  }
  {
    std::lock_guard<std::mutex> lock(collider_sdf_cache_mutex());
    collider_sdf_caches().clear();
  }
#ifdef WITH_MPM_CUDA
  cuda::mpm_solver_cuda_free_session_caches(shutting_down);
#else
  UNUSED_VARS(shutting_down);
#endif
}

void mpm_solver_reset_cache_key(const uint64_t solver_cache_key,
                                const float sim_frame,
                                const bool evict_entry)
{
  if (solver_cache_key != 0ULL) {
    std::lock_guard<std::mutex> lock(cpu_world_cache_mutex());
    if (evict_entry) {
      cpu_world_caches().erase(solver_cache_key);
    }
    else if (auto it = cpu_world_caches().find(solver_cache_key);
             it != cpu_world_caches().end() && it->second)
    {
      it->second->initialized = false;
      it->second->last_sim_frame = sim_frame;
      it->second->positions.clear();
      it->second->velocities.clear();
      it->second->apic_c.clear();
      it->second->def_F.clear();
      it->second->stress_sym6.clear();
      it->second->solid_slots.clear();
    }
  }
#ifdef WITH_MPM_CUDA
  cuda::mpm_solver_cuda_reset_cache_key(solver_cache_key, sim_frame, evict_entry);
#else
  UNUSED_VARS(sim_frame);
#endif
}

void mpm_material_resolve_derived(const MpmMaterialDesc &desc,
                                  float &r_mu,
                                  float &r_lambda,
                                  float &r_alpha_dp,
                                  float &r_sound_speed)
{
  const float E = std::max(desc.youngs_modulus, 1.0f);
  const float nu = std::clamp(desc.poissons_ratio, -0.49f, 0.495f);
  const float rho = std::max(desc.density, 1.0f);

  r_mu = E / (2.0f * (1.0f + nu));
  r_lambda = (E * nu) / ((1.0f + nu) * (1.0f - 2.0f * nu));

  const float phi_rad = std::clamp(desc.friction_angle_deg, 0.0f, 89.0f) * (float(M_PI) / 180.0f);
  const float sin_phi = std::sin(phi_rad);
  r_alpha_dp = std::sqrt(2.0f / 3.0f) * (2.0f * sin_phi) / std::max(3.0f - sin_phi, 1.0e-4f);

  if (desc.preset == MpmMaterialPreset::Liquid) {
    const float kappa = std::max(desc.bulk_modulus, 1.0f);
    /* Exact acoustic wave speed for p = (K / 7) * (J^-7 - 1) is sqrt(K / rho). */
    r_sound_speed = std::sqrt(kappa / rho);
  }
  else {
    const float K = r_lambda + (2.0f / 3.0f) * r_mu;
    r_sound_speed = std::sqrt(std::max((K + (4.0f / 3.0f) * r_mu) / rho, 1.0f));
  }
}

bool mpm_sample_source_particles(const MpmSourceDesc &source,
                                 const float default_separation,
                                 const uint32_t frame_seed,
                                 Vector<float3> &r_positions,
                                 Vector<float3> &r_velocities,
                                 Vector<float> &r_radii)
{
  r_positions.clear();
  r_velocities.clear();
  r_radii.clear();

  if (source.geometry.is_empty() || source.emit_mode == MpmEmitMode::Drain) {
    return true;
  }

  const bke::GeometrySet realized = realize_copy(source.geometry);
  const float sep = (source.particle_separation_override > 1.0e-5f) ?
                        source.particle_separation_override :
                        ((default_separation > 1.0e-5f) ? default_separation : 0.02f);
  const float radius = 0.5f * sep;
  const int max_p = std::clamp(source.max_particles, 1, 20000000);
  const uint32_t seed = uint32_t(source.seed) ^ frame_seed;
  const float jitter = std::clamp(source.jitter, 0.0f, 1.0f);

  /* Case 1: Direct Points sampling from PointCloud or Mesh vertices. */
  if (source.fill_method == MpmFillMethod::Points) {
    if (const PointCloud *pc = realized.get_pointcloud()) {
      const int64_t n = std::min<int64_t>(pc->totpoint, max_p);
      const Span<float3> pos = pc->positions();
      const bke::AttributeAccessor attrs = pc->attributes();
      bke::AttributeReader<float3> vel_r = attrs.lookup<float3>(mpm_names::attr_velocity,
                                                                bke::AttrDomain::Point);
      if (!vel_r) {
        vel_r = attrs.lookup<float3>(mpm_names::attr_velocity_houdini, bke::AttrDomain::Point);
      }
      const bke::AttributeReader<float> rad_r = attrs.lookup<float>(mpm_names::attr_radius,
                                                                    bke::AttrDomain::Point);
      r_positions.resize(n);
      r_velocities.resize(n);
      r_radii.resize(n);
      threading::parallel_for(IndexRange(n), 2048, [&](const IndexRange r) {
        for (const int64_t i : r) {
          r_positions[i] = pos[i];
          r_velocities[i] = source.initial_velocity + (vel_r ? vel_r.varray[i] : float3(0.0f));
          r_radii[i] = rad_r ? std::max(rad_r.varray[i], 1.0e-5f) : radius;
        }
      });
      return true;
    }
    if (const Mesh *mesh = realized.get_mesh()) {
      const int64_t n = std::min<int64_t>(mesh->verts_num, max_p);
      const Span<float3> pos = mesh->vert_positions();
      const bke::AttributeAccessor attrs = mesh->attributes();
      bke::AttributeReader<float3> vel_r = attrs.lookup<float3>(mpm_names::attr_velocity,
                                                                bke::AttrDomain::Point);
      if (!vel_r) {
        vel_r = attrs.lookup<float3>(mpm_names::attr_velocity_houdini, bke::AttrDomain::Point);
      }
      r_positions.resize(n);
      r_velocities.resize(n);
      r_radii.resize(n, radius);
      threading::parallel_for(IndexRange(n), 2048, [&](const IndexRange r) {
        for (const int64_t i : r) {
          r_positions[i] = pos[i];
          r_velocities[i] = source.initial_velocity + (vel_r ? vel_r.varray[i] : float3(0.0f));
        }
      });
      return true;
    }
    return true;
  }

  /* Case 2: Volume / Surface sampling from Mesh (or Volume SDF). */
  const Mesh *src_mesh = realized.get_mesh();
  const Volume *src_vol = realized.get_volume();

  /* Optional vertex velocity inheritance KDTree for source Mesh. */
  std::unique_ptr<KDTree<float3>> vel_kdtree;
  Vector<float3> mesh_vels;
  if (src_mesh != nullptr && src_mesh->verts_num > 0) {
    const bke::AttributeAccessor attrs = src_mesh->attributes();
    bke::AttributeReader<float3> vel_r = attrs.lookup<float3>(mpm_names::attr_velocity,
                                                              bke::AttrDomain::Point);
    if (!vel_r) {
      vel_r = attrs.lookup<float3>(mpm_names::attr_velocity_houdini, bke::AttrDomain::Point);
    }
    if (vel_r) {
      mesh_vels.resize(src_mesh->verts_num);
      vel_r.varray.materialize(mesh_vels.as_mutable_span());
      vel_kdtree = std::make_unique<KDTree<float3>>(src_mesh->vert_positions());
    }
  }

  const float surf_thick = std::max(source.surface_thickness, sep);
  const bool bcc = (source.packing == MpmPackingMode::BCCLattice);
  const float step = bcc ? (sep * 1.25992104989f) : sep; /* cbrt(2) for BCC equal density */

#ifdef WITH_OPENVDB
  openvdb::FloatGrid::ConstPtr grid_ptr;
  bke::VolumeTreeAccessToken vol_tok;
  bool is_fog = false;

  if (src_mesh != nullptr && src_mesh->verts_num > 0 && !src_mesh->corner_tris().is_empty()) {
    const Span<float3> positions = src_mesh->vert_positions();
    const Span<int> cverts = src_mesh->corner_verts();
    const Span<int3> ctris = src_mesh->corner_tris();
    std::vector<openvdb::Vec3s> vdb_pts(positions.size());
    std::vector<openvdb::Vec3I> vdb_tris(ctris.size());
    for (int64_t i = 0; i < positions.size(); ++i) {
      vdb_pts[size_t(i)] = openvdb::Vec3s(positions[i].x, positions[i].y, positions[i].z);
    }
    for (int64_t i = 0; i < ctris.size(); ++i) {
      const int3 &t = ctris[i];
      vdb_tris[size_t(i)] = openvdb::Vec3I(cverts[t.x], cverts[t.y], cverts[t.z]);
    }
    const float vdx = std::max(sep, 1.0e-4f);
    const float band_vox = (source.fill_method == MpmFillMethod::Surface) ?
                               std::max(3.5f, surf_thick / vdx + 2.0f) :
                               3.5f;
    openvdb::math::Transform::Ptr xform = openvdb::math::Transform::createLinearTransform(
        double(vdx));
    openvdb::FloatGrid::Ptr ls = openvdb::tools::meshToLevelSet<openvdb::FloatGrid>(
        *xform, vdb_pts, vdb_tris, band_vox);
    if (ls && source.fill_method == MpmFillMethod::Surface && surf_thick > 3.0f * vdx) {
      ls = openvdb::tools::levelSetRebuild(*ls, 0.0f, 3.0f, band_vox);
    }
    grid_ptr = ls;
  }
  else if (src_vol != nullptr) {
    const int num_g = BKE_volume_num_grids(src_vol);
    for (int gi = 0; gi < num_g; ++gi) {
      const bke::VolumeGridData *vg = BKE_volume_grid_get(src_vol, gi);
      if (vg != nullptr && vg->grid_type() == VOLUME_GRID_FLOAT) {
        grid_ptr = openvdb::gridConstPtrCast<openvdb::FloatGrid>(vg->grid_ptr(vol_tok));
        if (grid_ptr) {
          is_fog = (grid_ptr->getGridClass() == openvdb::GRID_FOG_VOLUME);
          break;
        }
      }
    }
  }

  if (grid_ptr) {
    const openvdb::CoordBBox ibox = grid_ptr->evalActiveVoxelBoundingBox();
    if (!ibox.empty()) {
      const openvdb::Vec3d w0 = grid_ptr->indexToWorld(ibox.min());
      const openvdb::Vec3d w1 = grid_ptr->indexToWorld(ibox.max());
      const float vox = float(grid_ptr->voxelSize()[0]);
      const float3 wmin(float(w0.x()) - vox, float(w0.y()) - vox, float(w0.z()) - vox);
      const float3 wmax(float(w1.x()) + vox, float(w1.y()) + vox, float(w1.z()) + vox);

      const int nx = std::max(1, int(std::ceil((wmax.x - wmin.x) / step)) + 1);
      const int ny = std::max(1, int(std::ceil((wmax.y - wmin.y) / step)) + 1);
      const int nz = std::max(1, int(std::ceil((wmax.z - wmin.z) / step)) + 1);

      const int64_t total_cand = int64_t(nx) * int64_t(ny) * int64_t(nz) * (bcc ? 2ll : 1ll);
      if (total_cand <= 40'000'000ll) {
        Vector<Vector<float3>> slice_pts(nz);
        threading::parallel_for(IndexRange(nz), 1, [&](const IndexRange zr) {
          const openvdb::tools::GridSampler<openvdb::FloatGrid::ConstAccessor,
                                            openvdb::tools::BoxSampler>
              sampler(grid_ptr->getConstAccessor(), grid_ptr->transform());
          for (const int iz : zr) {
            Vector<float3> &local = slice_pts[iz];
            const int num_sub = bcc ? 2 : 1;
            for (int sub = 0; sub < num_sub; ++sub) {
              const float off = bcc ? ((sub == 0) ? 0.25f : 0.75f) : 0.5f;
              const float z = wmin.z + (float(iz) + off) * step;
              for (int iy = 0; iy < ny; ++iy) {
                const float y = wmin.y + (float(iy) + off) * step;
                for (int ix = 0; ix < nx; ++ix) {
                  float3 p(wmin.x + (float(ix) + off) * step, y, z);
                  if (jitter > 0.0f) {
                    const float3 j = hash_jitter_f3(
                        ix, iy, iz, seed ^ uint32_t(sub * 0x9e3779b9u));
                    p += j * ((bcc ? 0.5f * step : step) * jitter);
                  }
                  const float val = sampler.wsSample(openvdb::Vec3R(p.x, p.y, p.z));
                  bool accept = false;
                  if (is_fog) {
                    accept = (source.fill_method == MpmFillMethod::Surface) ?
                                 (val >= 0.25f && val <= 0.75f) :
                                 (val > 0.5f);
                  }
                  else {
                    accept = (source.fill_method == MpmFillMethod::Surface) ?
                                 (val <= 0.25f * sep && val >= -surf_thick) :
                                 (val <= 0.0f);
                  }
                  if (accept) {
                    local.append(p);
                  }
                }
              }
            }
          }
        });

        int64_t total_out = 0;
        for (const Vector<float3> &s : slice_pts) {
          total_out += s.size();
        }
        total_out = std::min<int64_t>(total_out, max_p);
        r_positions.reserve(total_out);
        for (const Vector<float3> &s : slice_pts) {
          for (const float3 &p : s) {
            if (r_positions.size() >= total_out) {
              break;
            }
            r_positions.append(p);
          }
          if (r_positions.size() >= total_out) {
            break;
          }
        }
      }
    }
  }
#endif

  /* Fallback if non-OpenVDB or fallback PointCloud inside Volume/Surface mode. */
  if (r_positions.is_empty()) {
    if (const PointCloud *pc = realized.get_pointcloud()) {
      const int64_t n = std::min<int64_t>(pc->totpoint, max_p);
      r_positions.resize(n);
      r_positions.as_mutable_span().copy_from(pc->positions().take_front(n));
    }
    else if (src_mesh != nullptr && src_mesh->verts_num > 0) {
      /* Bounding-box / BVH fallback when OpenVDB is disabled. */
      const Bounds<float3> b = *src_mesh->bounds_min_max();
      const int nx = std::max(1, int(std::ceil((b.max.x - b.min.x) / step)));
      const int ny = std::max(1, int(std::ceil((b.max.y - b.min.y) / step)));
      const int nz = std::max(1, int(std::ceil((b.max.z - b.min.z) / step)));
      if (int64_t(nx) * ny * nz <= 1'000'000ll) {
        for (int iz = 0; iz < nz && r_positions.size() < max_p; ++iz) {
          for (int iy = 0; iy < ny && r_positions.size() < max_p; ++iy) {
            for (int ix = 0; ix < nx && r_positions.size() < max_p; ++ix) {
              float3 p = b.min + float3(float(ix) + 0.5f, float(iy) + 0.5f, float(iz) + 0.5f) * step;
              if (jitter > 0.0f) {
                p += hash_jitter_f3(ix, iy, iz, seed) * (step * jitter);
              }
              r_positions.append(p);
            }
          }
        }
      }
    }
  }

  const int64_t final_n = r_positions.size();
  r_radii.resize(final_n, radius);
  r_velocities.resize(final_n);
  if (vel_kdtree) {
    threading::parallel_for(IndexRange(final_n), 2048, [&](const IndexRange r) {
      for (const int64_t i : r) {
        const int nearest_idx = vel_kdtree->find_nearest(r_positions[i]);
        if (nearest_idx >= 0) {
          r_velocities[i] = source.initial_velocity + mesh_vels[nearest_idx];
        }
        else {
          r_velocities[i] = source.initial_velocity;
        }
      }
    });
  }
  else {
    r_velocities.fill(source.initial_velocity);
  }
  return true;
}

bool mpm_solver_step(const MpmSolverSettings &settings,
                     const MpmContainerDesc &container,
                     const Span<MpmMaterialDesc> materials,
                     const Span<MpmSourceDesc> sources,
                     const Span<MpmColliderDesc> colliders,
                     const Span<MpmForceDesc> forces,
                     MpmParticleData &io_particles,
                     const float frame_dt,
                     Vector<MpmActiveBrickBox> *r_active_bricks,
                     MpmSolverStats *r_stats,
                     std::string &r_error)
{
  return mpm_solver_step(settings,
                         container,
                         materials,
                         sources,
                         colliders,
                         forces,
                         io_particles,
                         frame_dt,
                         r_active_bricks,
                         r_stats,
                         r_error,
                         nullptr,
                         nullptr);
}

bool mpm_solver_step(const MpmSolverSettings &settings,
                     const MpmContainerDesc &container,
                     const Span<MpmMaterialDesc> materials,
                     const Span<MpmSourceDesc> sources,
                     const Span<MpmColliderDesc> colliders,
                     const Span<MpmForceDesc> forces,
                     MpmParticleData &io_particles,
                     const float frame_dt,
                     Vector<MpmActiveBrickBox> *r_active_bricks,
                     MpmSolverStats *r_stats,
                     std::string &r_error,
                     const MpmCouplingInputs *coupling_in,
                     MpmCouplingOutputs *coupling_out)
{
  r_error.clear();
  if (r_stats != nullptr) {
    *r_stats = MpmSolverStats{};
  }
  ScopedTimerMs total_timer(r_stats ? &r_stats->total_ms : nullptr);

  const float effective_dt = std::max(0.0f, frame_dt * std::max(settings.time_scale, 0.0f));
  const float default_sep = (container.particle_separation > 1.0e-5f) ?
                                container.particle_separation :
                                0.02f;
  const float dx = std::max(1.0e-4f, container.effective_dx());

  float3 domain_min, domain_max, grid_origin;
  resolve_container_bounds(container, domain_min, domain_max, grid_origin);

  /* Build resolved material list + material_id -> slot lookup. */
  std::vector<cuda::MpmCudaMaterialParams> cuda_materials;
  std::unordered_map<int, int> mat_id_to_slot;
  auto register_material = [&](const MpmMaterialDesc &md) -> int {
    auto it = mat_id_to_slot.find(md.material_id);
    if (it != mat_id_to_slot.end()) {
      return md.material_id;
    }
    if (cuda_materials.size() >= size_t(cuda::MPM_CUDA_MAX_MATERIALS)) {
      return cuda_materials.back().material_id;
    }
    const int slot = int(cuda_materials.size());
    cuda_materials.push_back(build_cuda_material_params(md));
    mat_id_to_slot[md.material_id] = slot;
    return md.material_id;
  };

  for (const MpmMaterialDesc &md : materials) {
    register_material(md);
  }
  Vector<int> source_resolved_mat_id(sources.size(), 0);
  for (int64_t si = 0; si < sources.size(); ++si) {
    const MpmSourceDesc &src = sources[si];
    if (src.has_explicit_material) {
      MpmMaterialDesc md = src.material;
      auto it = mat_id_to_slot.find(md.material_id);
      if (it != mat_id_to_slot.end()) {
        const cuda::MpmCudaMaterialParams cand = build_cuda_material_params(md);
        const cuda::MpmCudaMaterialParams &existing = cuda_materials[size_t(it->second)];
        const bool same_mat = (cand.model == existing.model && cand.density == existing.density &&
                               cand.youngs_modulus == existing.youngs_modulus &&
                               cand.poissons_ratio == existing.poissons_ratio &&
                               cand.cohesion == existing.cohesion &&
                               cand.friction_angle_rad == existing.friction_angle_rad &&
                               cand.bulk_modulus == existing.bulk_modulus);
        if (!same_mat) {
          int next_mid = 0;
          while (mat_id_to_slot.find(next_mid) != mat_id_to_slot.end()) {
            ++next_mid;
          }
          md.material_id = next_mid;
        }
      }
      source_resolved_mat_id[si] = register_material(md);
    }
  }
  if (cuda_materials.empty()) {
    MpmMaterialDesc default_mat;
    register_material(default_mat);
  }
  for (int64_t si = 0; si < sources.size(); ++si) {
    if (!sources[si].has_explicit_material) {
      source_resolved_mat_id[si] = cuda_materials[0].material_id;
    }
  }

  /* Detect frame reset (Frame <= 1 or uninitialized). */
  const bool is_reset = !io_particles.initialized || (settings.sim_frame <= 1.0f && io_particles.sim_frame == 0);
  if (is_reset && settings.use_persistent_cache && settings.solver_cache_key != 0ULL) {
    mpm_solver_reset_cache_key(settings.solver_cache_key, settings.sim_frame, false);
  }

  /* Sample sources (`InitialFill` on reset, `Continuous` every frame). */
  cuda::MpmCudaEmitBatch emit_batch;
  const uint32_t frame_seed = settings.random_seed ^
                              uint32_t(std::max(0, int(settings.sim_frame)) * 2654435761u);
  for (int64_t si = 0; si < sources.size(); ++si) {
    const MpmSourceDesc &src = sources[si];
    if (src.emit_mode == MpmEmitMode::Drain) {
      continue;
    }
    if (src.emit_mode == MpmEmitMode::InitialFill && !is_reset) {
      continue;
    }
    Vector<float3> s_pos, s_vel;
    Vector<float> s_rad;
    if (!mpm_sample_source_particles(
            src, default_sep, frame_seed ^ uint32_t(si * 73856093u), s_pos, s_vel, s_rad))
    {
      r_error = "MPM Source particle sampling failed";
      return false;
    }
    if (s_pos.is_empty()) {
      continue;
    }
    const int src_mat_id = source_resolved_mat_id[si];
    const int mat_slot = mat_id_to_slot[src_mat_id];
    const float src_sep = (src.particle_separation_override > 1.0e-5f) ?
                              src.particle_separation_override :
                              default_sep;
    const float p_mass = cuda_materials[size_t(mat_slot)].density * src_sep * src_sep * src_sep;

    const size_t old_sz = emit_batch.positions.size();
    const size_t add_sz = size_t(s_pos.size());
    emit_batch.positions.resize(old_sz + add_sz);
    emit_batch.velocities.resize(old_sz + add_sz);
    emit_batch.material_ids.resize(old_sz + add_sz, src_mat_id);
    emit_batch.radii.resize(old_sz + add_sz);
    emit_batch.masses.resize(old_sz + add_sz, p_mass);
    emit_batch.ids.resize(old_sz + add_sz);

    for (size_t k = 0; k < add_sz; ++k) {
      emit_batch.positions[old_sz + k] = to_cuda_v3(s_pos[int64_t(k)]);
      emit_batch.velocities[old_sz + k] = to_cuda_v3(s_vel[int64_t(k)]);
      emit_batch.radii[old_sz + k] = s_rad[int64_t(k)];
      emit_batch.ids[old_sz + k] = io_particles.next_id++;
    }
  }

  /* Build tagged/untagged CUDA force descriptors. */
  std::unordered_map<std::string, int> tag_to_mat_id;
  for (const MpmMaterialDesc &md : materials) {
    if (!md.tag.empty()) {
      tag_to_mat_id[md.tag] = md.material_id;
    }
  }
  for (int64_t si = 0; si < sources.size(); ++si) {
    const MpmSourceDesc &src = sources[si];
    if (src.has_explicit_material && !src.material.tag.empty()) {
      tag_to_mat_id[src.material.tag] = source_resolved_mat_id[si];
    }
  }

  std::vector<cuda::MpmCudaForce> cuda_forces;
  for (const MpmForceDesc &fd : forces) {
    if (!fd.enable) {
      continue;
    }
    cuda::MpmCudaForce cf{};
    cf.kind = int32_t(fd.type);
    cf.enable = 1;
    cf.material_id_filter = -1;
    if (!fd.material_tag.empty()) {
      auto it = tag_to_mat_id.find(fd.material_tag);
      if (it == tag_to_mat_id.end()) {
        continue;
      }
      cf.material_id_filter = it->second;
    }
    cf.use_falloff = fd.enable_falloff ? 1 : 0;
    cf.vector = to_cuda_v3(fd.vector);
    cf.center = to_cuda_v3(fd.center);
    cf.axis = to_cuda_v3(fd.axis);
    cf.strength = fd.strength;
    cf.frequency = fd.frequency;
    cf.speed = fd.speed;
    cf.falloff_radius = fd.falloff_radius;
    cf.falloff_power = fd.falloff_power;
    cuda_forces.push_back(cf);
  }

  /* Build collider narrow-band 4x4x4 SDF bricks & drain volumes (zero-copy when CUDA already
   * holds matching SDF bricks in persistent VRAM). */
  cuda::MpmCudaCollidersIO colliders_io;
  Vector<std::shared_ptr<CachedColliderSdf>> resolved_col_sdfs;
  float max_col_speed = 0.0f;
  const uint64_t cuda_col_skip_key =
      (settings.device != MpmDeviceMode::CPU && settings.use_persistent_cache) ?
          settings.solver_cache_key :
          0ULL;
  {
    ScopedTimerMs col_timer(r_stats ? &r_stats->collider_ms : nullptr);
    build_colliders_io(colliders,
                       dx,
                       effective_dt,
                       cuda_col_skip_key,
                       coupling_in,
                       colliders_io,
                       resolved_col_sdfs,
                       max_col_speed);
  }
  std::vector<cuda::MpmCudaDrainVolume> drains;
  build_drain_volumes(sources, dx, drains);

  /* Primary GPU CUDA Dispatch (`Auto` or `CUDA`). */
  std::string fallback_reason;
  if (settings.device != MpmDeviceMode::CPU) {
#ifdef WITH_MPM_CUDA
    std::string cuda_err;
    if (cuda::mpm_solver_cuda_is_available(&cuda_err)) {
      cuda::MpmCudaSolverConfig cfg{};
      cfg.domain_min = to_cuda_v3(domain_min);
      cfg.domain_max = to_cuda_v3(domain_max);
      cfg.grid_origin = to_cuda_v3(grid_origin);
      cfg.bounds_mode = int32_t(container.bounds_mode);
      cfg.closed_bounds_mask = container.closed_bounds_mask;
      cfg.kill_outside = container.kill_outside;
      cfg.boundary_friction = container.boundary_friction;
      cfg.boundary_padding = container.boundary_padding;

      cfg.particle_separation = default_sep;
      cfg.grid_scale = (container.grid_scale > 0.25f) ? container.grid_scale : 2.0f;
      cfg.dx = dx;

      cfg.time_scale = 1.0f; /* `effective_dt` already scaled. */
      cfg.adaptive_substeps = settings.adaptive_substeps;
      cfg.cfl_number = settings.cfl_number;
      cfg.min_substeps = settings.min_substeps;
      cfg.max_substeps = settings.max_substeps;
      cfg.fixed_substeps = settings.fixed_substeps;
      cfg.max_velocity = settings.max_velocity;

      cfg.gravity = to_cuda_v3(settings.gravity);
      cfg.apic_damping = settings.apic_damping;
      cfg.velocity_damping = settings.velocity_damping;

      cfg.enable_block_sleeping = settings.enable_block_sleeping;
      cfg.global_sleep_velocity = cuda_materials[0].sleep_velocity;
      cfg.global_sleep_frames = cuda_materials[0].sleep_frames;
      cfg.deterministic_mode = settings.deterministic_mode;

      cfg.max_particles_cap = settings.max_particles_cap;
      cfg.random_seed = settings.random_seed;

      const bool has_resident = (io_particles.resident_handle != nullptr) &&
                                io_particles.input_pc_matches_resident && !is_reset;

      float max_init_spd = max_col_speed;
      for (const cuda::MpmCudaVec3 &ev : emit_batch.velocities) {
        max_init_spd = std::max(max_init_spd, math::length(from_cuda_v3(ev)));
      }
      if (!has_resident) {
        for (const float3 &iv : io_particles.velocities) {
          max_init_spd = std::max(max_init_spd, math::length(iv));
        }
      }
      cfg.max_init_speed = max_init_spd;

      cfg.solver_cache_key = settings.solver_cache_key;
      cfg.eval_instance_key = settings.eval_instance_key;
      cfg.sim_frame = settings.sim_frame;
      cfg.use_persistent_cache = settings.use_persistent_cache;
      cfg.export_cpu_pointcloud = settings.export_cpu_pointcloud;
      cfg.export_velocity = true;
      cfg.export_material_id = true;
      cfg.export_volume_ratio = true;
      cfg.export_plastic_strain = true;
      cfg.export_active_bricks = (r_active_bricks != nullptr);
      cfg.export_internal_state = settings.export_cpu_pointcloud &&
                                  (!settings.use_persistent_cache ||
                                   settings.device == MpmDeviceMode::CPU);
      cfg.input_resident_handle = io_particles.resident_handle.get();
      cfg.input_pc_matches_resident = io_particles.input_pc_matches_resident;

      cuda::MpmCudaParticlesIO cuda_io;
      cuda_io.next_id = io_particles.next_id;
      cuda_io.sim_frame = io_particles.sim_frame;
      cuda_io.initialized = io_particles.initialized && !is_reset;

      if (!has_resident && !io_particles.positions.is_empty()) {
        const size_t np = size_t(io_particles.positions.size());
        const bool had_def_F = (size_t(io_particles.def_F_r0.size()) == np &&
                                size_t(io_particles.def_F_r1.size()) == np &&
                                size_t(io_particles.def_F_r2.size()) == np);
        const bool had_apic_c = (size_t(io_particles.apic_c_r0.size()) == np &&
                                 size_t(io_particles.apic_c_r1.size()) == np &&
                                 size_t(io_particles.apic_c_r2.size()) == np);
        cuda_io.positions.resize(np);
        cuda_io.velocities.resize(np);
        cuda_io.ids.resize(np);
        cuda_io.material_ids.resize(np);
        cuda_io.radii.resize(np);
        cuda_io.masses.resize(np);
        cuda_io.volume_ratios.resize(np, 1.0f);
        cuda_io.plastic_strains.resize(np, 0.0f);
        cuda_io.flags.resize(np, cuda::MPM_CUDA_PFLAG_NONE);
        cuda_io.sleep_counters.resize(np, 0);
        if (had_apic_c) {
          cuda_io.apic_c.resize(np);
        }
        if (had_def_F) {
          cuda_io.solid_slots.assign(np, -1);
          cuda_io.def_F.reserve(np);
          cuda_io.stress_sym6.reserve(np);
        }
        for (size_t i = 0; i < np; ++i) {
          const int64_t idx = int64_t(i);
          cuda_io.positions[i] = to_cuda_v3(io_particles.positions[idx]);
          cuda_io.velocities[i] = (idx < io_particles.velocities.size()) ?
                                      to_cuda_v3(io_particles.velocities[idx]) :
                                      cuda::MpmCudaVec3{0.0f, 0.0f, 0.0f};
          cuda_io.ids[i] = (idx < io_particles.ids.size()) ? io_particles.ids[idx] : int64_t(i);
          cuda_io.material_ids[i] = (idx < io_particles.material_ids.size()) ?
                                        io_particles.material_ids[idx] :
                                        cuda_materials[0].material_id;
          cuda_io.radii[i] = (idx < io_particles.radii.size()) ? io_particles.radii[idx] :
                                                                 0.5f * default_sep;
          auto it = mat_id_to_slot.find(cuda_io.material_ids[i]);
          const int ms = (it != mat_id_to_slot.end()) ? it->second : 0;
          const cuda::MpmCudaMaterialParams &mp = cuda_materials[size_t(ms)];
          cuda_io.masses[i] = (idx < io_particles.masses.size() && io_particles.masses[idx] > 0.0f) ?
                                  io_particles.masses[idx] :
                                  mp.density * default_sep * default_sep * default_sep;
          if (idx < io_particles.volume_ratios.size()) {
            cuda_io.volume_ratios[i] = io_particles.volume_ratios[idx];
          }
          else if (mp.model == cuda::MPM_CUDA_MAT_SAND_DP) {
            cuda_io.volume_ratios[i] = 0.0f;
          }
          if (idx < io_particles.plastic_strains.size()) {
            cuda_io.plastic_strains[i] = io_particles.plastic_strains[idx];
          }
          if (idx < io_particles.flags.size()) {
            cuda_io.flags[i] = io_particles.flags[idx];
          }
          if (idx < io_particles.sleep_counters.size()) {
            cuda_io.sleep_counters[i] = io_particles.sleep_counters[idx];
          }
          if (had_apic_c) {
            const float3 &r0 = io_particles.apic_c_r0[idx];
            const float3 &r1 = io_particles.apic_c_r1[idx];
            const float3 &r2 = io_particles.apic_c_r2[idx];
            cuda_io.apic_c[i] = cuda::MpmCudaMat3{
                {r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z}};
          }
          if (had_def_F && mp.model != cuda::MPM_CUDA_MAT_LIQUID) {
            const float3 &r0 = io_particles.def_F_r0[idx];
            const float3 &r1 = io_particles.def_F_r1[idx];
            const float3 &r2 = io_particles.def_F_r2[idx];
            const cuda::MpmCudaMat3 F_m{
                {r0.x, r0.y, r0.z, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z}};
            cuda_io.solid_slots[i] = int32_t(cuda_io.def_F.size());
            cuda_io.def_F.push_back(F_m);
            cuda_io.stress_sym6.push_back(cpu_stress_from_F(mp, F_m, cuda_io.volume_ratios[i]));
          }
        }
      }

      std::vector<cuda::MpmCudaActiveBrickBounds> cuda_bricks;
      cuda::MpmCudaStepStats cuda_stats{};
      cuda::MpmCudaCouplingInputs cuda_coup_in{};
      cuda::MpmCudaCouplingOutputs cuda_coup_out{};
      const bool use_cuda_coupling = (coupling_in != nullptr || coupling_out != nullptr);
      if (coupling_in != nullptr) {
        cuda_coup_in.flip_field = coupling_in->flip_field;
        cuda_coup_in.pyro_field = coupling_in->pyro_field;
        cuda_coup_in.fluid_drag = coupling_in->fluid_drag;
        cuda_coup_in.buoyancy_scale = coupling_in->buoyancy_scale;
        cuda_coup_in.aero_drag = coupling_in->aero_drag;
        cuda_coup_in.want_rbd_wrenches = (coupling_out != nullptr && !colliders_io.colliders.empty());
        cuda_coup_in.want_fluid_deposits = (coupling_out != nullptr &&
                                            coupling_in->flip_field != nullptr);
        cuda_coup_in.want_pyro_deposits = (coupling_out != nullptr &&
                                           coupling_in->pyro_field != nullptr);
      }
      if (cuda::mpm_solver_cuda_step(cfg,
                                     cuda_materials,
                                     cuda_forces,
                                     colliders_io,
                                     drains,
                                     emit_batch,
                                     effective_dt,
                                     cuda_io,
                                     (r_active_bricks != nullptr) ? &cuda_bricks : nullptr,
                                     &cuda_stats,
                                     cuda_err,
                                     use_cuda_coupling ? &cuda_coup_in : nullptr,
                                     (coupling_out != nullptr) ? &cuda_coup_out : nullptr))
      {
        if (coupling_out != nullptr) {
          coupling_out->rbd_wrenches = std::move(cuda_coup_out.rbd_wrenches);
          coupling_out->fluid_deposits = std::move(cuda_coup_out.fluid_deposits);
          coupling_out->pyro_deposits = std::move(cuda_coup_out.pyro_deposits);
        }
        io_particles.next_id = cuda_io.next_id;
        io_particles.sim_frame = cuda_io.sim_frame;
        io_particles.initialized = cuda_io.initialized;
        io_particles.resident_handle = std::move(cuda_stats.resident_handle);
        io_particles.input_pc_matches_resident = (io_particles.resident_handle != nullptr);

        if (settings.export_cpu_pointcloud || !io_particles.resident_handle) {
          const int64_t out_n = int64_t(cuda_io.positions.size());
          io_particles.positions.resize(out_n);
          io_particles.velocities.resize(out_n);
          io_particles.ids.resize(out_n);
          io_particles.material_ids.resize(out_n);
          io_particles.radii.resize(out_n);
          io_particles.masses.resize(out_n);
          io_particles.volume_ratios.resize(out_n);
          io_particles.plastic_strains.resize(out_n);
          io_particles.flags.resize(out_n);
          io_particles.sleep_counters.resize(out_n);
          threading::parallel_for(IndexRange(out_n), 4096, [&](const IndexRange r) {
            for (const int64_t i : r) {
              const size_t si = size_t(i);
              io_particles.positions[i] = from_cuda_v3(cuda_io.positions[si]);
              io_particles.velocities[i] = (si < cuda_io.velocities.size()) ?
                                               from_cuda_v3(cuda_io.velocities[si]) :
                                               float3(0.0f);
              io_particles.ids[i] = (si < cuda_io.ids.size()) ? cuda_io.ids[si] : i;
              io_particles.material_ids[i] = (si < cuda_io.material_ids.size()) ?
                                                 cuda_io.material_ids[si] :
                                                 0;
              io_particles.radii[i] = (si < cuda_io.radii.size()) ? cuda_io.radii[si] :
                                                                    0.5f * default_sep;
              io_particles.masses[i] = (si < cuda_io.masses.size()) ? cuda_io.masses[si] : 0.0f;
              io_particles.volume_ratios[i] = (si < cuda_io.volume_ratios.size()) ?
                                                  cuda_io.volume_ratios[si] :
                                                  1.0f;
              io_particles.plastic_strains[i] = (si < cuda_io.plastic_strains.size()) ?
                                                    cuda_io.plastic_strains[si] :
                                                    0.0f;
              io_particles.flags[i] = (si < cuda_io.flags.size()) ? cuda_io.flags[si] : 0;
              io_particles.sleep_counters[i] = (si < cuda_io.sleep_counters.size()) ?
                                                   cuda_io.sleep_counters[si] :
                                                   0;
            }
          });
          if (int64_t(cuda_io.apic_c.size()) == out_n) {
            io_particles.apic_c_r0.resize(out_n);
            io_particles.apic_c_r1.resize(out_n);
            io_particles.apic_c_r2.resize(out_n);
            threading::parallel_for(IndexRange(out_n), 4096, [&](const IndexRange r) {
              for (const int64_t i : r) {
                const cuda::MpmCudaMat3 &C = cuda_io.apic_c[size_t(i)];
                io_particles.apic_c_r0[i] = float3(C.m[0], C.m[1], C.m[2]);
                io_particles.apic_c_r1[i] = float3(C.m[3], C.m[4], C.m[5]);
                io_particles.apic_c_r2[i] = float3(C.m[6], C.m[7], C.m[8]);
              }
            });
          }
          else {
            io_particles.apic_c_r0.clear();
            io_particles.apic_c_r1.clear();
            io_particles.apic_c_r2.clear();
          }
          if (int64_t(cuda_io.solid_slots.size()) == out_n && !cuda_io.def_F.empty()) {
            io_particles.def_F_r0.resize(out_n);
            io_particles.def_F_r1.resize(out_n);
            io_particles.def_F_r2.resize(out_n);
            threading::parallel_for(IndexRange(out_n), 4096, [&](const IndexRange r) {
              for (const int64_t i : r) {
                const int32_t ss = cuda_io.solid_slots[size_t(i)];
                if (ss >= 0 && size_t(ss) < cuda_io.def_F.size()) {
                  const cuda::MpmCudaMat3 &F = cuda_io.def_F[size_t(ss)];
                  io_particles.def_F_r0[i] = float3(F.m[0], F.m[1], F.m[2]);
                  io_particles.def_F_r1[i] = float3(F.m[3], F.m[4], F.m[5]);
                  io_particles.def_F_r2[i] = float3(F.m[6], F.m[7], F.m[8]);
                }
                else {
                  io_particles.def_F_r0[i] = float3(1.0f, 0.0f, 0.0f);
                  io_particles.def_F_r1[i] = float3(0.0f, 1.0f, 0.0f);
                  io_particles.def_F_r2[i] = float3(0.0f, 0.0f, 1.0f);
                }
              }
            });
          }
          else {
            io_particles.def_F_r0.clear();
            io_particles.def_F_r1.clear();
            io_particles.def_F_r2.clear();
          }
        }
        else {
          io_particles.positions.clear();
          io_particles.velocities.clear();
          io_particles.ids.clear();
          io_particles.material_ids.clear();
          io_particles.radii.clear();
          io_particles.masses.clear();
          io_particles.volume_ratios.clear();
          io_particles.plastic_strains.clear();
          io_particles.flags.clear();
          io_particles.sleep_counters.clear();
          io_particles.def_F_r0.clear();
          io_particles.def_F_r1.clear();
          io_particles.def_F_r2.clear();
          io_particles.apic_c_r0.clear();
          io_particles.apic_c_r1.clear();
          io_particles.apic_c_r2.clear();
        }

        if (r_active_bricks != nullptr) {
          r_active_bricks->resize(int64_t(cuda_bricks.size()));
          for (size_t i = 0; i < cuda_bricks.size(); ++i) {
            (*r_active_bricks)[int64_t(i)] = {from_cuda_v3(cuda_bricks[i].bmin),
                                              from_cuda_v3(cuda_bricks[i].bmax),
                                              cuda_bricks[i].state};
          }
        }
        if (r_stats != nullptr) {
          r_stats->topology_ms = cuda_stats.topology_ms;
          r_stats->p2g_ms = cuda_stats.p2g_ms;
          r_stats->grid_update_ms = cuda_stats.grid_update_ms;
          r_stats->g2p_ms = cuda_stats.g2p_ms;
          r_stats->constitutive_ms = cuda_stats.constitutive_ms;
          r_stats->collider_ms += cuda_stats.collider_ms;
          r_stats->particle_count = cuda_stats.particle_count;
          r_stats->solid_particle_count = cuda_stats.solid_particle_count;
          r_stats->active_bricks = cuda_stats.active_bricks;
          r_stats->awake_bricks = cuda_stats.awake_bricks;
          r_stats->cushion_bricks = cuda_stats.cushion_bricks;
          r_stats->asleep_bricks = cuda_stats.asleep_bricks;
          r_stats->internal_substeps = cuda_stats.internal_substeps;
          r_stats->particles_emitted = cuda_stats.particles_emitted;
          r_stats->particles_killed = cuda_stats.particles_killed;
          r_stats->max_speed = cuda_stats.max_speed;
          r_stats->used_gpu = true;
          r_stats->cache_hit = cuda_stats.cache_hit;
          r_stats->brick_pool_overflow = cuda_stats.brick_pool_overflow;
          r_stats->cfl_clamped = cuda_stats.cfl_clamped;
        }
        return true;
      }
      fallback_reason = cuda_err.empty() ? "CUDA MPM step failed" : cuda_err;
    }
    else {
      fallback_reason = cuda_err.empty() ? "CUDA device unavailable" : cuda_err;
    }
#else
    fallback_reason = "WITH_MPM_CUDA disabled at build time";
#endif
  }

  /* If transitioning from resident CUDA handle to CPU (fallback or explicit Device=CPU switch),
   * materialize full host particles including internal F_E / C_p state first. */
#ifdef WITH_MPM_CUDA
  if (io_particles.resident_handle != nullptr && io_particles.positions.is_empty()) {
    MpmExtractOptions mat_opts;
    mat_opts.export_velocity = true;
    mat_opts.export_material_id = true;
    mat_opts.export_volume_ratio = true;
    mat_opts.export_plastic_strain = true;
    mat_opts.export_internal_state = true;
    std::string mat_err;
    mpm_resident_materialize_particles(
        *io_particles.resident_handle, mat_opts, io_particles, mat_err);
  }
#endif

  if (colliders_io.sdf_bricks_omitted && !resolved_col_sdfs.is_empty()) {
    materialize_colliders_sdf_pool(resolved_col_sdfs.as_span(), colliders_io);
  }

  const bool ok = run_cpu_mpm_step(settings,
                                   container,
                                   domain_min,
                                   domain_max,
                                   grid_origin,
                                   dx,
                                   default_sep,
                                   cuda_materials,
                                   mat_id_to_slot,
                                   cuda_forces,
                                   colliders_io,
                                   drains,
                                   max_col_speed,
                                   emit_batch,
                                   effective_dt,
                                   is_reset,
                                   io_particles,
                                   r_active_bricks,
                                   r_stats,
                                   r_error,
                                   coupling_in,
                                   coupling_out);
  if (ok && settings.device == MpmDeviceMode::CUDA && !fallback_reason.empty() && r_error.empty()) {
    r_error = "MPM switched to CPU fallback: " + fallback_reason;
  }
  return ok;
}

MpmResidentInfo mpm_resident_get_info(const MpmResidentHandle &handle)
{
  MpmResidentInfo info;
#ifdef WITH_MPM_CUDA
  const cuda::MpmCudaResidentHandleMeta m = cuda::mpm_cuda_resident_get_meta(handle);
  info.device_id = m.device_id;
  info.solver_cache_key = m.solver_cache_key;
  info.eval_instance_key = m.eval_instance_key;
  info.sim_frame = m.sim_frame;
  info.version = m.version;
  info.particle_count = m.particle_count;
  info.solid_particle_count = m.solid_particle_count;
  info.next_id = m.next_id;
  info.dx = m.dx;
  info.particle_radius = m.particle_radius;
  info.bounds_min = from_cuda_v3(m.bounds_min);
  info.bounds_max = from_cuda_v3(m.bounds_max);
#else
  UNUSED_VARS(handle);
#endif
  return info;
}

bool mpm_resident_materialize_particles(const MpmResidentHandle &handle,
                                        const MpmExtractOptions &options,
                                        MpmParticleData &r_particles,
                                        std::string &r_error)
{
#ifdef WITH_MPM_CUDA
  cuda::MpmCudaParticlesIO io;
  if (!cuda::mpm_cuda_resident_materialize_particles(handle,
                                                     options.export_velocity,
                                                     options.export_material_id,
                                                     options.export_volume_ratio,
                                                     options.export_plastic_strain,
                                                     options.material_id_filter,
                                                     io,
                                                     r_error,
                                                     options.export_internal_state))
  {
    return false;
  }
  const int64_t n = int64_t(io.positions.size());
  const bool copy_vel = options.export_velocity && int64_t(io.velocities.size()) == n;
  const bool copy_ids = int64_t(io.ids.size()) == n;
  const bool copy_rad = int64_t(io.radii.size()) == n;
  const bool copy_mass = int64_t(io.masses.size()) == n;
  const bool copy_mat = options.export_material_id && int64_t(io.material_ids.size()) == n;
  const bool copy_vol = options.export_volume_ratio && int64_t(io.volume_ratios.size()) == n;
  const bool copy_ps = options.export_plastic_strain && int64_t(io.plastic_strains.size()) == n;
  const bool copy_fl = int64_t(io.flags.size()) == n;
  const bool copy_sl = int64_t(io.sleep_counters.size()) == n;
  const bool copy_apic = options.export_internal_state && int64_t(io.apic_c.size()) == n;
  const bool copy_F = options.export_internal_state && int64_t(io.solid_slots.size()) == n &&
                      !io.def_F.empty();

  r_particles.positions.resize(n);
  if (copy_vel) {
    r_particles.velocities.resize(n);
  }
  else {
    r_particles.velocities.clear();
  }
  if (copy_ids) {
    r_particles.ids.resize(n);
  }
  if (copy_rad) {
    r_particles.radii.resize(n);
  }
  if (copy_mass) {
    r_particles.masses.resize(n);
  }
  if (copy_mat) {
    r_particles.material_ids.resize(n);
  }
  else {
    r_particles.material_ids.clear();
  }
  if (copy_vol) {
    r_particles.volume_ratios.resize(n);
  }
  else {
    r_particles.volume_ratios.clear();
  }
  if (copy_ps) {
    r_particles.plastic_strains.resize(n);
  }
  else {
    r_particles.plastic_strains.clear();
  }
  if (copy_fl) {
    r_particles.flags.resize(n);
  }
  if (copy_sl) {
    r_particles.sleep_counters.resize(n);
  }
  if (copy_apic) {
    r_particles.apic_c_r0.resize(n);
    r_particles.apic_c_r1.resize(n);
    r_particles.apic_c_r2.resize(n);
  }
  else {
    r_particles.apic_c_r0.clear();
    r_particles.apic_c_r1.clear();
    r_particles.apic_c_r2.clear();
  }
  if (copy_F) {
    r_particles.def_F_r0.resize(n);
    r_particles.def_F_r1.resize(n);
    r_particles.def_F_r2.resize(n);
  }
  else {
    r_particles.def_F_r0.clear();
    r_particles.def_F_r1.clear();
    r_particles.def_F_r2.clear();
  }

  threading::parallel_for(IndexRange(n), 4096, [&](const IndexRange r) {
    for (const int64_t i : r) {
      const size_t si = size_t(i);
      r_particles.positions[i] = from_cuda_v3(io.positions[si]);
      if (copy_vel) {
        r_particles.velocities[i] = from_cuda_v3(io.velocities[si]);
      }
      if (copy_ids) {
        r_particles.ids[i] = io.ids[si];
      }
      if (copy_rad) {
        r_particles.radii[i] = io.radii[si];
      }
      if (copy_mass) {
        r_particles.masses[i] = io.masses[si];
      }
      if (copy_mat) {
        r_particles.material_ids[i] = io.material_ids[si];
      }
      if (copy_vol) {
        r_particles.volume_ratios[i] = io.volume_ratios[si];
      }
      if (copy_ps) {
        r_particles.plastic_strains[i] = io.plastic_strains[si];
      }
      if (copy_fl) {
        r_particles.flags[i] = io.flags[si];
      }
      if (copy_sl) {
        r_particles.sleep_counters[i] = io.sleep_counters[si];
      }
      if (copy_apic) {
        const cuda::MpmCudaMat3 &C = io.apic_c[si];
        r_particles.apic_c_r0[i] = float3(C.m[0], C.m[1], C.m[2]);
        r_particles.apic_c_r1[i] = float3(C.m[3], C.m[4], C.m[5]);
        r_particles.apic_c_r2[i] = float3(C.m[6], C.m[7], C.m[8]);
      }
      if (copy_F) {
        const int32_t ss = io.solid_slots[si];
        if (ss >= 0 && size_t(ss) < io.def_F.size()) {
          const cuda::MpmCudaMat3 &F = io.def_F[size_t(ss)];
          r_particles.def_F_r0[i] = float3(F.m[0], F.m[1], F.m[2]);
          r_particles.def_F_r1[i] = float3(F.m[3], F.m[4], F.m[5]);
          r_particles.def_F_r2[i] = float3(F.m[6], F.m[7], F.m[8]);
        }
        else {
          r_particles.def_F_r0[i] = float3(1.0f, 0.0f, 0.0f);
          r_particles.def_F_r1[i] = float3(0.0f, 1.0f, 0.0f);
          r_particles.def_F_r2[i] = float3(0.0f, 0.0f, 1.0f);
        }
      }
    }
  });
  r_particles.next_id = io.next_id;
  r_particles.sim_frame = io.sim_frame;
  r_particles.initialized = io.initialized;
  return true;
#else
  UNUSED_VARS(handle, options, r_particles);
  r_error = "WITH_MPM_CUDA is disabled at build time";
  return false;
#endif
}

bool mpm_resident_materialize_active_bricks(const MpmResidentHandle &handle,
                                            Vector<MpmActiveBrickBox> &r_bricks,
                                            std::string &r_error)
{
#ifdef WITH_MPM_CUDA
  std::vector<cuda::MpmCudaActiveBrickBounds> tmp;
  if (!cuda::mpm_cuda_resident_materialize_active_bricks(handle, tmp, r_error)) {
    return false;
  }
  r_bricks.resize(int64_t(tmp.size()));
  for (size_t i = 0; i < tmp.size(); ++i) {
    r_bricks[int64_t(i)] = {from_cuda_v3(tmp[i].bmin), from_cuda_v3(tmp[i].bmax), tmp[i].state};
  }
  return true;
#else
  UNUSED_VARS(handle, r_bricks);
  r_error = "WITH_MPM_CUDA is disabled at build time";
  return false;
#endif
}

std::shared_ptr<const bke::PointCloudGpuDisplaySource> mpm_resident_create_display_source(
    std::shared_ptr<const MpmResidentHandle> handle,
    const float particle_radius,
    const int surface_mode)
{
  if (!handle) {
    return nullptr;
  }
  return std::make_shared<MpmResidentPointCloudDisplaySource>(
      std::move(handle), particle_radius, surface_mode);
}

/** \} */

}  // namespace blender::geometry
