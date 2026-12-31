/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Implementation of NeDO binary weight loader, symmetric CSR mesh graph builder,
 * exact CPU GNN forward pass, and CPU fallback NeDO physics solver.
 */

#include "deformable_nedo_weights.hh"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <unordered_map>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

namespace blender::geometry::nedo {

namespace {

constexpr float kTiny = 1.0e-30f; /* Safe above FTZ boundary, matches CUDA */
constexpr float kMinLogScale = -20.0f;
constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

struct Vec3 {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

static inline Vec3 to_v3(const cuda::DeformableCudaVec3 &v)
{
  return Vec3{v.x, v.y, v.z};
}

static inline cuda::DeformableCudaVec3 to_c3(const Vec3 &v)
{
  return cuda::DeformableCudaVec3{v.x, v.y, v.z};
}

static inline Vec3 operator+(const Vec3 &a, const Vec3 &b)
{
  return Vec3{a.x + b.x, a.y + b.y, a.z + b.z};
}

static inline Vec3 operator-(const Vec3 &a, const Vec3 &b)
{
  return Vec3{a.x - b.x, a.y - b.y, a.z - b.z};
}

static inline Vec3 operator-(const Vec3 &a)
{
  return Vec3{-a.x, -a.y, -a.z};
}

static inline Vec3 operator*(const Vec3 &a, const float s)
{
  return Vec3{a.x * s, a.y * s, a.z * s};
}

static inline Vec3 operator*(const float s, const Vec3 &a)
{
  return Vec3{a.x * s, a.y * s, a.z * s};
}

static inline Vec3 &operator+=(Vec3 &a, const Vec3 &b)
{
  a.x += b.x;
  a.y += b.y;
  a.z += b.z;
  return a;
}

static inline Vec3 &operator-=(Vec3 &a, const Vec3 &b)
{
  a.x -= b.x;
  a.y -= b.y;
  a.z -= b.z;
  return a;
}

static inline float dot3(const Vec3 &a, const Vec3 &b)
{
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline Vec3 cross3(const Vec3 &a, const Vec3 &b)
{
  return Vec3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

static inline float len2_3(const Vec3 &a)
{
  return dot3(a, a);
}

static inline float len3(const Vec3 &a)
{
  return std::sqrt(dot3(a, a));
}

static inline Vec3 norm3_safe(const Vec3 &a, const Vec3 &fallback)
{
  const float l2 = dot3(a, a);
  if (l2 > 1e-14f) {
    const float inv = 1.0f / std::sqrt(l2);
    return a * inv;
  }
  return fallback;
}

static inline float wrap_angle(float a)
{
  while (a > kPi) {
    a -= kTwoPi;
  }
  while (a < -kPi) {
    a += kTwoPi;
  }
  return a;
}

static inline Vec3 blender_to_nedo(const Vec3 &v)
{
  return Vec3{v.x, v.z, -v.y};
}

static inline Vec3 nedo_to_blender(const Vec3 &v)
{
  return Vec3{v.x, -v.z, v.y};
}

static inline float soft_clip(const float z)
{
  return 10.0f * std::tanh(z * 0.1f);
}

static inline float silu(const float z)
{
  return z / (1.0f + std::exp(-z));
}

static inline float gelu_erf(const float z)
{
  return 0.5f * z * (1.0f + std::erff(z * kInvSqrt2));
}

static inline void layer_norm_cpu(const float *x,
                                  const float *gamma,
                                  const float *beta,
                                  const uint32_t dim,
                                  const float eps,
                                  float *out)
{
  float mean = 0.0f;
  for (uint32_t c = 0; c < dim; ++c) {
    mean += x[c];
  }
  mean /= float(dim);

  float var = 0.0f;
  for (uint32_t c = 0; c < dim; ++c) {
    const float d = x[c] - mean;
    var += d * d;
  }
  var /= float(dim);

  const float inv_std = 1.0f / std::sqrt(var + eps);
  for (uint32_t c = 0; c < dim; ++c) {
    out[c] = (x[c] - mean) * inv_std * gamma[c] + beta[c];
  }
}

static inline void linear_cpu(const float *x,
                              const float *w,
                              const float *b,
                              const uint32_t in_dim,
                              const uint32_t out_dim,
                              float *out)
{
  for (uint32_t o = 0; o < out_dim; ++o) {
    const float *w_row = w + size_t(o) * size_t(in_dim);
    float acc = b[o];
    for (uint32_t i = 0; i < in_dim; ++i) {
      acc += w_row[i] * x[i];
    }
    out[o] = acc;
  }
}

static std::string get_executable_dir()
{
#ifdef _WIN32
  char buf[MAX_PATH * 2];
  const DWORD len = GetModuleFileNameA(nullptr, buf, sizeof(buf));
  if (len > 0 && len < sizeof(buf)) {
    std::filesystem::path p(buf);
    return p.parent_path().string();
  }
#endif
  return "";
}

static bool file_exists_regular(const std::filesystem::path &p)
{
  std::error_code ec;
  return std::filesystem::exists(p, ec) && std::filesystem::is_regular_file(p, ec);
}

/* -------------------------------------------------------------------- */
/** CPU BVH Closest-Triangle & DAT Separator Helpers */

static inline Vec3 cpu_closest_point_tri_feat(
    const Vec3 &p, const Vec3 &a, const Vec3 &b, const Vec3 &c, Vec3 &r_bary, int32_t &r_feat)
{
  const Vec3 ab = b - a;
  const Vec3 ac = c - a;
  const Vec3 ap = p - a;
  const float d1 = dot3(ab, ap);
  const float d2 = dot3(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) {
    r_bary = Vec3{1.0f, 0.0f, 0.0f};
    r_feat = 0;
    return a;
  }
  const Vec3 bp = p - b;
  const float d3 = dot3(ab, bp);
  const float d4 = dot3(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) {
    r_bary = Vec3{0.0f, 1.0f, 0.0f};
    r_feat = 1;
    return b;
  }
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    const float v = d1 / std::max(d1 - d3, 1e-12f);
    r_bary = Vec3{1.0f - v, v, 0.0f};
    r_feat = 3;
    return a + ab * v;
  }
  const Vec3 cp = p - c;
  const float d5 = dot3(ab, cp);
  const float d6 = dot3(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) {
    r_bary = Vec3{0.0f, 0.0f, 1.0f};
    r_feat = 2;
    return c;
  }
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    const float w = d2 / std::max(d2 - d6, 1e-12f);
    r_bary = Vec3{1.0f - w, 0.0f, w};
    r_feat = 5;
    return a + ac * w;
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float w = (d4 - d3) / std::max((d4 - d3) + (d5 - d6), 1e-12f);
    r_bary = Vec3{0.0f, 1.0f - w, w};
    r_feat = 4;
    return b + (c - b) * w;
  }
  const float denom = 1.0f / std::max(va + vb + vc, 1e-12f);
  const float v = vb * denom;
  const float w = vc * denom;
  r_bary = Vec3{1.0f - v - w, v, w};
  r_feat = 6;
  return a + ab * v + ac * w;
}

static inline Vec3 cpu_pseudo_normal(const cuda::DeformableCudaColliderTri &ct,
                                     const int32_t feat,
                                     const float substep_t,
                                     const bool is_static)
{
  if (is_static) {
    switch (feat) {
      case 0:
        return to_v3(ct.n_v0);
      case 1:
        return to_v3(ct.n_v1);
      case 2:
        return to_v3(ct.n_v2);
      case 3:
        return to_v3(ct.n_e01);
      case 4:
        return to_v3(ct.n_e12);
      case 5:
        return to_v3(ct.n_e20);
      default:
        return to_v3(ct.n_face);
    }
  }
  Vec3 n0, n1;
  switch (feat) {
    case 0:
      n0 = to_v3(ct.n_v0_prev);
      n1 = to_v3(ct.n_v0);
      break;
    case 1:
      n0 = to_v3(ct.n_v1_prev);
      n1 = to_v3(ct.n_v1);
      break;
    case 2:
      n0 = to_v3(ct.n_v2_prev);
      n1 = to_v3(ct.n_v2);
      break;
    case 3:
      n0 = to_v3(ct.n_e01_prev);
      n1 = to_v3(ct.n_e01);
      break;
    case 4:
      n0 = to_v3(ct.n_e12_prev);
      n1 = to_v3(ct.n_e12);
      break;
    case 5:
      n0 = to_v3(ct.n_e20_prev);
      n1 = to_v3(ct.n_e20);
      break;
    default:
      n0 = to_v3(ct.n_face_prev);
      n1 = to_v3(ct.n_face);
      break;
  }
  return norm3_safe(n0 * (1.0f - substep_t) + n1 * substep_t, n1);
}

static inline float cpu_point_aabb_dist2(const Vec3 &p, const cuda::DeformableCudaBvhNode &n)
{
  const float dx = std::max(std::max(n.bmin_x - p.x, 0.0f), p.x - n.bmax_x);
  const float dy = std::max(std::max(n.bmin_y - p.y, 0.0f), p.y - n.bmax_y);
  const float dz = std::max(std::max(n.bmin_z - p.z, 0.0f), p.z - n.bmax_z);
  return dx * dx + dy * dy + dz * dz;
}

static int32_t cpu_bvh_closest_tri(const Vec3 &p,
                                   const float substep_t,
                                   const float max_dist2,
                                   const cuda::DeformableCudaColliderMeta &meta,
                                   const cuda::DeformableCudaBvhNode *bvh_nodes,
                                   const cuda::DeformableCudaColliderTri *colliders,
                                   Vec3 &r_cp,
                                   Vec3 &r_pseudo_n,
                                   Vec3 &r_col_disp,
                                   float &r_dist2)
{
  if (meta.bvh_root < 0 || !bvh_nodes || !colliders) {
    return -1;
  }
  int32_t stack[64];
  int32_t sp = 0;
  stack[sp++] = meta.bvh_root;

  float best_d2 = max_dist2;
  int32_t best_tri = -1;
  Vec3 best_cp = p;
  Vec3 best_pn = Vec3{0.0f, 0.0f, 1.0f};
  Vec3 best_disp = Vec3{0.0f, 0.0f, 0.0f};

  while (sp > 0) {
    const int32_t ni = stack[--sp];
    const cuda::DeformableCudaBvhNode &node = bvh_nodes[ni];
    if (cpu_point_aabb_dist2(p, node) > best_d2) {
      continue;
    }
    if (node.left_or_tri >= 0) {
      const int32_t start = node.left_or_tri;
      const int32_t end = start + node.right_or_count;
      for (int32_t ti = start; ti < end; ++ti) {
        const cuda::DeformableCudaColliderTri &ct = colliders[ti];
        const Vec3 a0 = to_v3(ct.p0_prev), a1 = to_v3(ct.p0_curr);
        const Vec3 b0 = to_v3(ct.p1_prev), b1 = to_v3(ct.p1_curr);
        const Vec3 c0 = to_v3(ct.p2_prev), c1 = to_v3(ct.p2_curr);
        const Vec3 a = meta.is_static ? a1 : (a0 * (1.0f - substep_t) + a1 * substep_t);
        const Vec3 b = meta.is_static ? b1 : (b0 * (1.0f - substep_t) + b1 * substep_t);
        const Vec3 c = meta.is_static ? c1 : (c0 * (1.0f - substep_t) + c1 * substep_t);
        Vec3 bary;
        int32_t feat = 6;
        const Vec3 cp = cpu_closest_point_tri_feat(p, a, b, c, bary, feat);
        const Vec3 diff = p - cp;
        const float d2 = dot3(diff, diff);
        if (d2 < best_d2) {
          best_d2 = d2;
          best_tri = ti;
          best_cp = cp;
          if (!meta.is_static && feat == 6) {
            best_pn = norm3_safe(cross3(b - a, c - a), to_v3(ct.n_face));
          }
          else {
            best_pn = cpu_pseudo_normal(ct, feat, substep_t, meta.is_static != 0);
          }
          if (!meta.is_static) {
            best_disp = (a1 - a0) * bary.x + (b1 - b0) * bary.y + (c1 - c0) * bary.z;
          }
          else {
            best_disp = Vec3{0.0f, 0.0f, 0.0f};
          }
        }
      }
    }
    else {
      const int32_t left = ~node.left_or_tri;
      const int32_t right = node.right_or_count;
      const float dl = cpu_point_aabb_dist2(p, bvh_nodes[left]);
      const float dr = cpu_point_aabb_dist2(p, bvh_nodes[right]);
      if (dl <= dr) {
        if (dr <= best_d2 && sp < 64) {
          stack[sp++] = right;
        }
        if (dl <= best_d2 && sp < 64) {
          stack[sp++] = left;
        }
      }
      else {
        if (dl <= best_d2 && sp < 64) {
          stack[sp++] = left;
        }
        if (dr <= best_d2 && sp < 64) {
          stack[sp++] = right;
        }
      }
    }
  }

  r_cp = best_cp;
  r_pseudo_n = best_pn;
  r_col_disp = best_disp;
  r_dist2 = best_d2;
  return best_tri;
}

static inline Vec3 cpu_friction_grad(const Vec3 &relative,
                                     const Vec3 &normal,
                                     const float f_load,
                                     const float eps)
{
  const Vec3 tang = relative - normal * dot3(relative, normal);
  const float d = len3(tang);
  if (d <= 1e-12f || f_load <= 0.0f) {
    return Vec3{0.0f, 0.0f, 0.0f};
  }
  const float ratio = std::min(d / std::max(eps, 1e-7f), 1.0f);
  const float deriv = (d < eps) ? (f_load * ratio * (2.0f - ratio)) : f_load;
  Vec3 g = tang * (deriv / d);
  g -= normal * dot3(g, normal);
  return g;
}

static inline float cpu_contact_load(const float gap, const float radius, const float stiffness)
{
  const float pen = std::min(std::max(radius - gap, 0.0f), 2.0f * radius);
  if (pen <= 0.0f || radius <= 1e-9f) {
    return 0.0f;
  }
  return stiffness * (pen / radius) * pen;
}

struct NedoCpuResidentState {
  int32_t num_verts = 0;
  std::vector<cuda::DeformableCudaVec3> last_grad;   /* NeDO Y-up */
  std::vector<cuda::DeformableCudaVec3> last_update; /* NeDO Y-up */
  float log_scale[3] = {-9.21034037f, -9.21034037f, -9.21034037f};
  bool initialized = false;
};

static std::mutex g_weights_cache_mutex;
static std::unordered_map<std::string, std::shared_ptr<const NedoWeights>> g_weights_cache;
static std::atomic<uint64_t> g_weights_version_counter{1};

}  // namespace

NedoTensorLayout compute_nedo_tensor_layout(const NedoWeightsHeader &hdr)
{
  NedoTensorLayout lay;
  const size_t w = hdr.width;
  const size_t in_d = hdr.in_dim;
  const size_t out_d = hdr.out_dim;
  const size_t mlp_h = size_t(hdr.width) * size_t(hdr.mlp_mult);
  size_t off = 0;

  lay.enc0_w = off;
  off += w * in_d;
  lay.enc0_b = off;
  off += w;
  lay.enc2_w = off;
  off += w * w;
  lay.enc2_b = off;
  off += w;

  lay.blocks.resize(hdr.depth);
  for (uint32_t b = 0; b < hdr.depth; ++b) {
    NedoBlockOffsets &bo = lay.blocks[b];
    bo.norm1_w = off;
    off += w;
    bo.norm1_b = off;
    off += w;
    bo.proj_w = off;
    off += w * w;
    bo.proj_b = off;
    off += w;
    bo.norm2_w = off;
    off += w;
    bo.norm2_b = off;
    off += w;
    bo.mlp0_w = off;
    off += mlp_h * w;
    bo.mlp0_b = off;
    off += mlp_h;
    bo.mlp2_w = off;
    off += w * mlp_h;
    bo.mlp2_b = off;
    off += w;
  }

  lay.out_norm_w = off;
  off += w;
  lay.out_norm_b = off;
  off += w;

  lay.dir0_w = off;
  off += w * w;
  lay.dir0_b = off;
  off += w;
  lay.dir2_w = off;
  off += out_d * w;
  lay.dir2_b = off;
  off += out_d;

  lay.scl0_w = off;
  off += w * w;
  lay.scl0_b = off;
  off += w;
  lay.scl2_w = off;
  off += out_d * w;
  lay.scl2_b = off;
  off += out_d;

  lay.total_floats = off;
  return lay;
}

std::string resolve_default_nedo_weights_path(const std::string &user_path)
{
  if (!user_path.empty()) {
    std::filesystem::path up(user_path);
    if (file_exists_regular(up)) {
      return up.string();
    }
  }

  if (const char *env_path = std::getenv("BLENDER_NEDO_WEIGHTS")) {
    if (env_path[0] != '\0') {
      std::filesystem::path ep(env_path);
      if (file_exists_regular(ep)) {
        return ep.string();
      }
    }
  }

  const std::string exe_dir = get_executable_dir();
  if (!exe_dir.empty()) {
    const std::filesystem::path base(exe_dir);
    const std::filesystem::path candidates[] = {
        base / "nedo_weights.bin",
        base / "assets" / "nodes" / "nedo_weights.bin",
        base / "5.4" / "datafiles" / "assets" / "nodes" / "nedo_weights.bin",
        base / "5.4" / "datafiles" / "nedo_weights.bin",
        base / ".." / ".." / ".." / "Blender_Source" / "assets" / "nodes" / "nedo_weights.bin",
    };
    for (const auto &cand : candidates) {
      if (file_exists_regular(cand)) {
        std::error_code ec;
        auto canon = std::filesystem::weakly_canonical(cand, ec);
        return ec ? cand.string() : canon.string();
      }
    }
  }

  const std::filesystem::path source_asset("E:\\Blender_Source\\assets\\nodes\\nedo_weights.bin");
  if (file_exists_regular(source_asset)) {
    return source_asset.string();
  }

  return user_path.empty() ? source_asset.string() : user_path;
}

bool load_nedo_weights_from_file(const std::string &path,
                                 NedoWeights &r_weights,
                                 std::string &r_error)
{
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    r_error = "Failed to open NeDO weights file: " + path;
    return false;
  }

  const std::streamoff file_size = file.tellg();
  if (file_size < std::streamoff(sizeof(NedoWeightsHeader))) {
    r_error = "NeDO weights file is truncated (< 48-byte header): " + path;
    return false;
  }

  file.seekg(0, std::ios::beg);
  NedoWeightsHeader hdr{};
  file.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
  if (!file) {
    r_error = "Failed to read NeDO weights header: " + path;
    return false;
  }

  if (std::memcmp(hdr.magic, "NEDOWGT\0", 8) != 0) {
    r_error = "Invalid NeDO weights magic (expected NEDOWGT): " + path;
    return false;
  }
  if (hdr.version != 1) {
    r_error = "Unsupported NeDO weights format version: " + std::to_string(hdr.version);
    return false;
  }
  if (hdr.width == 0 || hdr.depth == 0 || hdr.in_dim != 9 || hdr.out_dim != 3 ||
      hdr.mlp_mult == 0)
  {
    r_error = "Invalid NeDO weights network dimensions in header: " + path;
    return false;
  }

  const NedoTensorLayout lay = compute_nedo_tensor_layout(hdr);
  const uint32_t expected_tensors = 14u + 10u * hdr.depth;
  if (hdr.num_tensors != expected_tensors || size_t(hdr.total_floats) != lay.total_floats) {
    r_error = "NeDO weights tensor count / float count mismatch in header: " + path;
    return false;
  }

  const size_t expected_bytes = sizeof(NedoWeightsHeader) + lay.total_floats * sizeof(float);
  if (size_t(file_size) < expected_bytes) {
    r_error = "NeDO weights file too small (expected " + std::to_string(expected_bytes) +
              " bytes): " + path;
    return false;
  }

  r_weights.header = hdr;
  r_weights.layout = lay;
  r_weights.raw_floats.resize(lay.total_floats);
  file.read(reinterpret_cast<char *>(r_weights.raw_floats.data()),
            std::streamsize(lay.total_floats * sizeof(float)));
  if (!file) {
    r_error = "Failed to read NeDO tensor payload: " + path;
    return false;
  }

  for (size_t i = 0; i < r_weights.raw_floats.size(); ++i) {
    if (!std::isfinite(r_weights.raw_floats[i])) {
      r_error = "NeDO weights contain NaN/Inf at float index " + std::to_string(i);
      return false;
    }
  }

  r_weights.version_id = g_weights_version_counter.fetch_add(1, std::memory_order_relaxed);
  r_weights.source_path = path;
  return true;
}

std::shared_ptr<const NedoWeights> get_cached_nedo_weights(const std::string &user_path,
                                                           std::string &r_resolved_path,
                                                           std::string &r_error)
{
  r_resolved_path = resolve_default_nedo_weights_path(user_path);
  {
    std::lock_guard<std::mutex> lock(g_weights_cache_mutex);
    auto it = g_weights_cache.find(r_resolved_path);
    if (it != g_weights_cache.end()) {
      return it->second;
    }
  }

  auto loaded = std::make_shared<NedoWeights>();
  if (!load_nedo_weights_from_file(r_resolved_path, *loaded, r_error)) {
    return nullptr;
  }

  {
    std::lock_guard<std::mutex> lock(g_weights_cache_mutex);
    g_weights_cache[r_resolved_path] = loaded;
  }
  return loaded;
}

namespace {

inline void sort_small_i32(int32_t *begin, int32_t *end)
{
  const ptrdiff_t len = end - begin;
  if (len <= 1) {
    return;
  }
  if (len <= 24) {
    for (ptrdiff_t i = 1; i < len; ++i) {
      const int32_t key = begin[i];
      ptrdiff_t j = i - 1;
      while (j >= 0 && begin[j] > key) {
        begin[j + 1] = begin[j];
        --j;
      }
      begin[j + 1] = key;
    }
    return;
  }
  std::sort(begin, end);
}

template<typename EmitEdgesFn>
void build_nedo_mesh_graph_flat_csr(const int32_t num_verts,
                                    const size_t approx_edges,
                                    EmitEdgesFn &&emit_edges,
                                    NedoMeshGraph &r_graph)
{
  r_graph.num_verts = num_verts;
  r_graph.row_ptr.assign(size_t(num_verts) + 1, 0);
  r_graph.neighbors.clear();
  r_graph.inv_degree.assign(size_t(num_verts), 1.0f);
  r_graph.edge_v0.clear();
  r_graph.edge_v1.clear();
  if (num_verts <= 0) {
    return;
  }

  /* Pass 1: count raw undirected edges bucketed by lo = min(u, v) (zero per-vertex heap allocs). */
  std::vector<int32_t> lo_off(size_t(num_verts) + 1, 0);
  emit_edges([&](const int32_t u, const int32_t v) {
    if (u >= 0 && v >= 0 && u < num_verts && v < num_verts && u != v) {
      const int32_t lo = (u < v) ? u : v;
      lo_off[size_t(lo) + 1]++;
    }
  });
  for (int32_t i = 0; i < num_verts; ++i) {
    lo_off[size_t(i) + 1] += lo_off[size_t(i)];
  }
  const int32_t total_raw = lo_off[size_t(num_verts)];

  /* Pass 2: scatter hi = max(u, v) into flat bucket array. */
  const size_t total_raw_sz = size_t(total_raw);
  std::vector<int32_t> lo_hi(total_raw_sz);
  std::vector<int32_t> cursor(lo_off.begin(), lo_off.end() - 1);
  emit_edges([&](const int32_t u, const int32_t v) {
    if (u >= 0 && v >= 0 && u < num_verts && v < num_verts && u != v) {
      const int32_t lo = (u < v) ? u : v;
      const int32_t hi = (u < v) ? v : u;
      lo_hi[size_t(cursor[size_t(lo)]++)] = hi;
    }
  });

  /* Pass 3: per-bucket insertion-sort & dedup -> canonical (lo, hi) order + exact CSR degrees. */
  std::vector<int32_t> deg(size_t(num_verts), 1); /* 1 for self-loop (i -> i). */
  r_graph.edge_v0.reserve(std::min(size_t(total_raw), std::max(approx_edges / 2, size_t(16))));
  r_graph.edge_v1.reserve(r_graph.edge_v0.capacity());
  for (int32_t u = 0; u < num_verts; ++u) {
    const int32_t b = lo_off[size_t(u)];
    const int32_t e = lo_off[size_t(u) + 1];
    if (b == e) {
      continue;
    }
    int32_t *ptr_b = lo_hi.data() + b;
    int32_t *ptr_e = lo_hi.data() + e;
    sort_small_i32(ptr_b, ptr_e);
    int32_t prev = -1;
    for (const int32_t *p = ptr_b; p < ptr_e; ++p) {
      const int32_t v = *p;
      if (v != prev) {
        r_graph.edge_v0.push_back(u);
        r_graph.edge_v1.push_back(v);
        deg[size_t(u)]++;
        deg[size_t(v)]++;
        prev = v;
      }
    }
  }

  /* Pass 4: prefix sum CSR row_ptr, scatter symmetric adjacency + self-loops, sort tiny rows. */
  size_t total_nnz = 0;
  for (int32_t i = 0; i < num_verts; ++i) {
    r_graph.row_ptr[size_t(i)] = int32_t(total_nnz);
    r_graph.inv_degree[size_t(i)] = 1.0f / float(deg[size_t(i)]);
    total_nnz += size_t(deg[size_t(i)]);
  }
  r_graph.row_ptr[size_t(num_verts)] = int32_t(total_nnz);
  r_graph.neighbors.resize(total_nnz);

  cursor.assign(r_graph.row_ptr.begin(), r_graph.row_ptr.end() - 1);
  for (int32_t i = 0; i < num_verts; ++i) {
    r_graph.neighbors[size_t(cursor[size_t(i)]++)] = i;
  }
  const size_t num_unique = r_graph.edge_v0.size();
  for (size_t ei = 0; ei < num_unique; ++ei) {
    const int32_t u = r_graph.edge_v0[ei];
    const int32_t v = r_graph.edge_v1[ei];
    r_graph.neighbors[size_t(cursor[size_t(u)]++)] = v;
    r_graph.neighbors[size_t(cursor[size_t(v)]++)] = u;
  }
  for (int32_t i = 0; i < num_verts; ++i) {
    sort_small_i32(r_graph.neighbors.data() + r_graph.row_ptr[size_t(i)],
                   r_graph.neighbors.data() + r_graph.row_ptr[size_t(i) + 1]);
  }
}

}  // namespace

void build_nedo_mesh_graph_from_edges(const int32_t num_verts,
                                      const std::vector<std::pair<int32_t, int32_t>> &edges,
                                      NedoMeshGraph &r_graph)
{
  build_nedo_mesh_graph_flat_csr(
      num_verts,
      edges.size(),
      [&](auto &&emit) {
        for (const auto &e : edges) {
          emit(e.first, e.second);
        }
      },
      r_graph);
}

void build_nedo_mesh_graph_from_view(const cuda::DeformableCudaHostView &view,
                                     NedoMeshGraph &r_graph)
{
  const int32_t n = view.num_verts;
  bool has_cross_diag = false;
  const size_t approx_edges = size_t(view.num_tris) * 3 + size_t(view.num_tets) * 6 +
                              size_t(view.num_rods) + size_t(view.num_constraints) +
                              size_t(view.num_xpbd_edges);
  build_nedo_mesh_graph_flat_csr(
      n,
      approx_edges,
      [&](auto &&emit) {
        for (int32_t ti = 0; ti < view.num_tris; ++ti) {
          const cuda::DeformableCudaClothTri &t = view.tris[ti];
          if ((t.flags & 1) != 0) {
            continue;
          }
          emit(t.v0, t.v1);
          emit(t.v1, t.v2);
          emit(t.v2, t.v0);
        }
        /* Include synthetic quad cross-diagonals (flags & 16) in the GNN CSR adjacency so
         * message-passing neighborhoods are 100% D4-symmetric ('/' == '\') on quad cloth! */
        if (view.xpbd_edges != nullptr && view.num_xpbd_edges > 0) {
          for (int32_t ei = 0; ei < view.num_xpbd_edges; ++ei) {
            const cuda::DeformableCudaXpbdEdge &e = view.xpbd_edges[ei];
            if ((e.flags & 1) == 0 && (e.flags & 16) != 0) {
              emit(e.v0, e.v1);
              has_cross_diag = true;
            }
          }
        }
        for (int32_t ti = 0; ti < view.num_tets; ++ti) {
          const cuda::DeformableCudaTet &t = view.tets[ti];
          if ((t.flags & 1) != 0) {
            continue;
          }
          emit(t.v0, t.v1);
          emit(t.v0, t.v2);
          emit(t.v0, t.v3);
          emit(t.v1, t.v2);
          emit(t.v1, t.v3);
          emit(t.v2, t.v3);
        }
        for (int32_t ri = 0; ri < view.num_rods; ++ri) {
          const cuda::DeformableCudaRod &r = view.rods[ri];
          emit(r.v0, r.v1);
        }
        for (int32_t ci = 0; ci < view.num_constraints; ++ci) {
          const cuda::DeformableCudaConstraint &c = view.constraints[ci];
          if ((c.flags & 1) != 0) {
            continue;
          }
          if (c.v0 >= 0 && c.v1 >= 0 && c.v0 < n && c.v1 < n && c.v0 != c.v1) {
            emit(c.v0, c.v1);
          }
        }
      },
      r_graph);

  /* Replace edge_v0/edge_v1 with surface-only triangle edges (excluding interior tet edges and
   * synthetic flags=16 cross-diagonals) so EE self-collision & DAT match XPBD cleanly. */
  if (view.num_tris > 0 && (view.num_tets > 0 || has_cross_diag) && n > 0) {
    std::vector<int32_t> lo_off(size_t(n) + 1, 0);
    for (int32_t ti = 0; ti < view.num_tris; ++ti) {
      const cuda::DeformableCudaClothTri &t = view.tris[ti];
      if ((t.flags & 1) != 0) {
        continue;
      }
      const int32_t vs[3] = {t.v0, t.v1, t.v2};
      for (int k = 0; k < 3; ++k) {
        const int32_t a = vs[k];
        const int32_t b = vs[(k + 1) % 3];
        if (a >= 0 && b >= 0 && a < n && b < n && a != b) {
          lo_off[size_t((a < b) ? a : b) + 1]++;
        }
      }
    }
    for (int32_t i = 0; i < n; ++i) {
      lo_off[size_t(i) + 1] += lo_off[size_t(i)];
    }
    const size_t total_surf_raw = size_t(lo_off[size_t(n)]);
    std::vector<int32_t> lo_hi(total_surf_raw);
    std::vector<int32_t> cursor(lo_off.begin(), lo_off.end() - 1);
    for (int32_t ti = 0; ti < view.num_tris; ++ti) {
      const cuda::DeformableCudaClothTri &t = view.tris[ti];
      if ((t.flags & 1) != 0) {
        continue;
      }
      const int32_t vs[3] = {t.v0, t.v1, t.v2};
      for (int k = 0; k < 3; ++k) {
        const int32_t a = vs[k];
        const int32_t b = vs[(k + 1) % 3];
        if (a >= 0 && b >= 0 && a < n && b < n && a != b) {
          const int32_t lo = (a < b) ? a : b;
          const int32_t hi = (a < b) ? b : a;
          lo_hi[size_t(cursor[size_t(lo)]++)] = hi;
        }
      }
    }
    r_graph.edge_v0.clear();
    r_graph.edge_v1.clear();
    r_graph.edge_v0.reserve(size_t(lo_off[size_t(n)]) / 2 + 16);
    r_graph.edge_v1.reserve(r_graph.edge_v0.capacity());
    for (int32_t u = 0; u < n; ++u) {
      const int32_t b = lo_off[size_t(u)];
      const int32_t e = lo_off[size_t(u) + 1];
      if (b == e) {
        continue;
      }
      int32_t *ptr_b = lo_hi.data() + b;
      int32_t *ptr_e = lo_hi.data() + e;
      sort_small_i32(ptr_b, ptr_e);
      int32_t prev = -1;
      for (const int32_t *p = ptr_b; p < ptr_e; ++p) {
        const int32_t v = *p;
        if (v != prev) {
          r_graph.edge_v0.push_back(u);
          r_graph.edge_v1.push_back(v);
          prev = v;
        }
      }
    }
  }
  else if (view.num_tris == 0 && view.num_rods > 0 && view.num_constraints > 0 && n > 0) {
    /* On pure Hair + bilateral constraints (e.g. dynamic silk web Weld/Stitch), keep bilateral
     * edges in GNN CSR `row_ptr/neighbors`, but restrict EE self-collision edges `edge_v0/edge_v1`
     * to real physical rod segments (never degenerate 0-length weld edges). */
    r_graph.edge_v0.clear();
    r_graph.edge_v1.clear();
    r_graph.edge_v0.reserve(size_t(view.num_rods));
    r_graph.edge_v1.reserve(size_t(view.num_rods));
    for (int32_t ri = 0; ri < view.num_rods; ++ri) {
      const int32_t a = view.rods[ri].v0;
      const int32_t b = view.rods[ri].v1;
      if (a >= 0 && b >= 0 && a < n && b < n && a != b) {
        r_graph.edge_v0.push_back(std::min(a, b));
        r_graph.edge_v1.push_back(std::max(a, b));
      }
    }
  }
}

void nedo_gnn_forward_cpu(const NedoWeights &weights,
                          const NedoMeshGraph &graph,
                          const cuda::DeformableCudaVec3 *grad,
                          const cuda::DeformableCudaVec3 *last_grad,
                          const cuda::DeformableCudaVec3 *last_update,
                          const uint8_t *pinned,
                          const float log_scale_in[3],
                          const float max_log_scale,
                          const bool clamp_max_log_scale,
                          cuda::DeformableCudaVec3 *r_update,
                          float r_next_log_scale[3],
                          float *r_grad_rms)
{
  const int32_t n = graph.num_verts;
  if (n <= 0) {
    return;
  }

  const uint32_t width = weights.header.width;
  const uint32_t depth = weights.header.depth;
  const uint32_t mlp_h = width * weights.header.mlp_mult;
  const float eps = weights.header.layer_norm_eps;
  const float *W = weights.raw_floats.data();
  const NedoTensorLayout &L = weights.layout;

  /* 1. Mask pinned vertices and compute overflow-safe free_rms. */
  std::vector<Vec3> raw_grad(static_cast<size_t>(n));
  float peak = 0.0f;
  int32_t num_free = 0;
  for (int32_t i = 0; i < n; ++i) {
    if (pinned && pinned[i] != 0) {
      raw_grad[size_t(i)] = Vec3{0.0f, 0.0f, 0.0f};
    }
    else {
      const Vec3 g = to_v3(grad[i]);
      raw_grad[size_t(i)] = g;
      peak = std::max(peak, std::max(std::fabs(g.x), std::max(std::fabs(g.y), std::fabs(g.z))));
      num_free++;
    }
  }

  const float denom_peak = (peak > 0.0f) ? peak : 1.0f;
  double sum_sq = 0.0;
  for (int32_t i = 0; i < n; ++i) {
    const Vec3 s = raw_grad[size_t(i)] * (1.0f / denom_peak);
    sum_sq += double(s.x) * double(s.x) + double(s.y) * double(s.y) + double(s.z) * double(s.z);
  }
  const float mean_sq = float(sum_sq / double(std::max(3 * num_free, 1)));
  const float grad_rms = std::max(peak * std::sqrt(std::max(mean_sq, kTiny)), kTiny);
  if (r_grad_rms) {
    *r_grad_rms = grad_rms;
  }

  const float inv_grad_rms = 1.0f / grad_rms;
  const float upd_scale[3] = {
      std::max(std::exp(log_scale_in[0]), kTiny),
      std::max(std::exp(log_scale_in[1]), kTiny),
      std::max(std::exp(log_scale_in[2]), kTiny),
  };

  /* 2. Input encoder: 9 -> width (SiLU) -> width. */
  std::vector<float> h(static_cast<size_t>(n) * static_cast<size_t>(width));
  std::vector<float> buf_n(static_cast<size_t>(n) * static_cast<size_t>(width));
  std::vector<float> tmp_w(static_cast<size_t>(width));
  std::vector<float> tmp_w2(static_cast<size_t>(width));
  std::vector<float> tmp_mlp(static_cast<size_t>(mlp_h));

  for (int32_t i = 0; i < n; ++i) {
    const bool is_pin = (pinned && pinned[i] != 0);
    const Vec3 rg = raw_grad[size_t(i)];
    const Vec3 lg = is_pin ? Vec3{0.0f, 0.0f, 0.0f} : to_v3(last_grad[i]);
    const Vec3 lu = is_pin ? Vec3{0.0f, 0.0f, 0.0f} : to_v3(last_update[i]);

    const float feat[9] = {
        soft_clip(rg.x * inv_grad_rms),
        soft_clip(rg.y * inv_grad_rms),
        soft_clip(rg.z * inv_grad_rms),
        soft_clip(lg.x * inv_grad_rms),
        soft_clip(lg.y * inv_grad_rms),
        soft_clip(lg.z * inv_grad_rms),
        soft_clip(lu.x / upd_scale[0]),
        soft_clip(lu.y / upd_scale[1]),
        soft_clip(lu.z / upd_scale[2]),
    };

    linear_cpu(feat, W + L.enc0_w, W + L.enc0_b, 9, width, tmp_w.data());
    for (uint32_t c = 0; c < width; ++c) {
      tmp_w[c] = silu(tmp_w[c]);
    }
    linear_cpu(
        tmp_w.data(), W + L.enc2_w, W + L.enc2_b, width, width, h.data() + size_t(i) * width);
  }

  /* 3. MeanGraphBlock(s). */
  for (uint32_t b = 0; b < depth; ++b) {
    const NedoBlockOffsets &bo = L.blocks[b];
    for (int32_t i = 0; i < n; ++i) {
      layer_norm_cpu(h.data() + size_t(i) * width,
                     W + bo.norm1_w,
                     W + bo.norm1_b,
                     width,
                     eps,
                     buf_n.data() + size_t(i) * width);
    }

    for (int32_t i = 0; i < n; ++i) {
      std::fill(tmp_w.begin(), tmp_w.end(), 0.0f);
      const int32_t start = graph.row_ptr[size_t(i)];
      const int32_t end = graph.row_ptr[size_t(i) + 1];
      const float inv_deg = graph.inv_degree[size_t(i)];
      for (int32_t e = start; e < end; ++e) {
        const float *nb = buf_n.data() + size_t(graph.neighbors[size_t(e)]) * width;
        for (uint32_t c = 0; c < width; ++c) {
          tmp_w[c] += nb[c];
        }
      }
      for (uint32_t c = 0; c < width; ++c) {
        tmp_w[c] *= inv_deg;
      }

      /* Residual projection. */
      linear_cpu(tmp_w.data(), W + bo.proj_w, W + bo.proj_b, width, width, tmp_w2.data());
      float *hi = h.data() + size_t(i) * width;
      for (uint32_t c = 0; c < width; ++c) {
        hi[c] += tmp_w2[c];
      }

      /* norm2 + MLP (exact erf GELU). */
      layer_norm_cpu(hi, W + bo.norm2_w, W + bo.norm2_b, width, eps, tmp_w.data());
      linear_cpu(tmp_w.data(), W + bo.mlp0_w, W + bo.mlp0_b, width, mlp_h, tmp_mlp.data());
      for (uint32_t c = 0; c < mlp_h; ++c) {
        tmp_mlp[c] = gelu_erf(tmp_mlp[c]);
      }
      linear_cpu(tmp_mlp.data(), W + bo.mlp2_w, W + bo.mlp2_b, mlp_h, width, tmp_w2.data());
      for (uint32_t c = 0; c < width; ++c) {
        hi[c] += tmp_w2[c];
      }
    }
  }

  /* 4. Output norm, global mean pool, and direction head. */
  std::vector<double> pool_d(static_cast<size_t>(width), 0.0);
  std::vector<Vec3> directions(static_cast<size_t>(n));

  for (int32_t i = 0; i < n; ++i) {
    layer_norm_cpu(h.data() + size_t(i) * width,
                   W + L.out_norm_w,
                   W + L.out_norm_b,
                   width,
                   eps,
                   tmp_w.data());
    for (uint32_t c = 0; c < width; ++c) {
      pool_d[c] += double(tmp_w[c]);
    }

    linear_cpu(tmp_w.data(), W + L.dir0_w, W + L.dir0_b, width, width, tmp_w2.data());
    for (uint32_t c = 0; c < width; ++c) {
      tmp_w2[c] = silu(tmp_w2[c]);
    }
    float dir3[3];
    linear_cpu(tmp_w2.data(), W + L.dir2_w, W + L.dir2_b, width, 3, dir3);
    directions[size_t(i)] = Vec3{std::tanh(dir3[0]), std::tanh(dir3[1]), std::tanh(dir3[2])};
  }

  /* 5. Scale head on global mean-pooled normed features. */
  for (uint32_t c = 0; c < width; ++c) {
    tmp_w[c] = float(pool_d[c] / double(n));
  }
  linear_cpu(tmp_w.data(), W + L.scl0_w, W + L.scl0_b, width, width, tmp_w2.data());
  for (uint32_t c = 0; c < width; ++c) {
    tmp_w2[c] = silu(tmp_w2[c]);
  }
  float scl_raw[3];
  linear_cpu(tmp_w2.data(), W + L.scl2_w, W + L.scl2_b, width, 3, scl_raw);

  float step_scale[3];
  for (int a = 0; a < 3; ++a) {
    const float ctrl = 2.0f * std::tanh(scl_raw[a] * 0.5f) - 1.0f;
    float nls = std::max(log_scale_in[a] + ctrl, kMinLogScale);
    if (clamp_max_log_scale) {
      nls = std::min(nls, max_log_scale);
    }
    r_next_log_scale[a] = nls;
    step_scale[a] = std::exp(nls);
  }

  for (int32_t i = 0; i < n; ++i) {
    const Vec3 &d = directions[size_t(i)];
    r_update[i] = cuda::DeformableCudaVec3{
        step_scale[0] * d.x,
        step_scale[1] * d.y,
        step_scale[2] * d.z,
    };
  }
}

/* -------------------------------------------------------------------- */
/** Full Pure-C++17 CPU NeDO Solver Fallback */

cuda::DeformableCudaStepResult deformable_nedo_cpu_step(std::shared_ptr<void> &cpu_handle,
                                                        const bool topology_dirty,
                                                        const cuda::DeformableCudaParams &params,
                                                        const NedoWeights &weights,
                                                        const NedoMeshGraph &graph,
                                                        cuda::DeformableCudaHostView &view)
{
  const auto t0 = std::chrono::steady_clock::now();
  cuda::DeformableCudaStepResult res;
  const int32_t n = view.num_verts;
  if (n <= 0 || !view.pos || !view.vel || !view.inv_mass) {
    res.success = true;
    return res;
  }

  if (!cpu_handle) {
    cpu_handle = std::make_shared<NedoCpuResidentState>();
  }
  auto *st = static_cast<NedoCpuResidentState *>(cpu_handle.get());
  if (!st->initialized || topology_dirty || st->num_verts != n) {
    st->num_verts = n;
    st->last_grad.assign(size_t(n), cuda::DeformableCudaVec3{0.0f, 0.0f, 0.0f});
    st->last_update.assign(size_t(n), cuda::DeformableCudaVec3{0.0f, 0.0f, 0.0f});
    const float init_ls = std::log(std::max(weights.header.initial_scale, 1e-8f));
    st->log_scale[0] = init_ls;
    st->log_scale[1] = init_ls;
    st->log_scale[2] = init_ls;
    st->initialized = true;
  }

  /* Substep count: respect params.nedo_enforce_min_rate (matches CUDA NeDO). */
  int32_t substeps = std::max(params.substeps, 1);
  if (params.nedo_enforce_min_rate != 0) {
    const int32_t min_substeps = std::max(
        1, std::min(4, int32_t(std::ceil(params.delta_time / (1.0f / 96.0f)))));
    substeps = std::max(substeps, min_substeps);
  }
  const float h = params.delta_time / float(substeps);
  const float inv_h = 1.0f / std::max(h, 1e-7f);
  const float inv_h2 = inv_h * inv_h;
  const int32_t iters = std::clamp(params.nedo_iterations, 1, 64);
  const bool use_dat = (params.nedo_enable_dat != 0);
  const float query_radius = std::clamp(params.nedo_query_radius, 0.015f, 0.025f);
  const float dat_gamma = std::clamp(params.nedo_dat_gamma, 0.1f, 0.99f);
  const float max_log_scale = std::log(0.5f * dat_gamma * query_radius);
  const float friction_eps = 0.01f * h;

  /* Identify pinned vertices (inv_mass == 0 or Pin constraints). */
  std::vector<uint8_t> pinned(static_cast<size_t>(n), 0);
  std::vector<Vec3> pin_target_prev(static_cast<size_t>(n));
  std::vector<Vec3> pin_target_curr(static_cast<size_t>(n));
  for (int32_t i = 0; i < n; ++i) {
    pin_target_prev[size_t(i)] = to_v3(view.pos[i]);
    pin_target_curr[size_t(i)] = to_v3(view.pos[i]);
    if (view.inv_mass[i] <= 0.0f) {
      pinned[size_t(i)] = 1;
    }
  }
  for (int32_t ci = 0; ci < view.num_constraints; ++ci) {
    const cuda::DeformableCudaConstraint &c = view.constraints[ci];
    if ((c.flags & 1) == 0 && c.kind == 0 && c.v0 >= 0 && c.v0 < n) {
      pinned[size_t(c.v0)] = 1;
      pin_target_prev[size_t(c.v0)] = to_v3(
          view.constraint_targets_prev ? view.constraint_targets_prev[ci] : c.target_prev);
      pin_target_curr[size_t(c.v0)] = to_v3(
          view.constraint_targets_curr ? view.constraint_targets_curr[ci] : c.target_curr);
    }
  }

  std::vector<Vec3> x_prev(static_cast<size_t>(n));
  std::vector<Vec3> x_cand(static_cast<size_t>(n));
  std::vector<Vec3> x_inert(static_cast<size_t>(n));
  std::vector<Vec3> grad_bl(static_cast<size_t>(n));
  std::vector<cuda::DeformableCudaVec3> grad_nedo(static_cast<size_t>(n));
  std::vector<cuda::DeformableCudaVec3> upd_nedo(static_cast<size_t>(n));
  std::vector<float> mass(static_cast<size_t>(n));
  for (int32_t i = 0; i < n; ++i) {
    mass[size_t(i)] = (view.inv_mass[i] > 0.0f) ? (1.0f / view.inv_mass[i]) : 0.0f;
  }

  const Vec3 grav = to_v3(params.gravity);
  const Vec3 wind_v = to_v3(params.wind_velocity);
  const Vec3 custom_f = to_v3(params.custom_force);
  int32_t total_contacts = 0;

  auto eval_cpu_extra_forces = [&](const Vec3 &p_cur,
                                   const Vec3 &v_cur,
                                   const float sim_t,
                                   const int32_t my_body,
                                   Vec3 &io_acc,
                                   Vec3 &io_vel,
                                   const bool apply_vel_drag) {
    if (params.turbulence_strength > 0.0f) {
      const float sc = std::max(params.turbulence_scale, 0.1f);
      const float sp = sim_t * std::max(params.turbulence_speed, 0.0f);
      const float px = p_cur.x * sc + sp;
      const float py = p_cur.y * sc - 0.7f * sp;
      const float pz = p_cur.z * sc + 0.5f * sp;
      const Vec3 turb{std::sin(py) * std::cos(pz) - std::cos(py) * std::sin(px),
                      std::sin(pz) * std::cos(px) - std::cos(pz) * std::sin(py),
                      std::sin(px) * std::cos(py) - std::cos(px) * std::sin(pz)};
      io_acc += turb * params.turbulence_strength;
    }
    if (view.num_extra_forces <= 0 || !view.extra_forces) {
      return;
    }
    for (int32_t fi = 0; fi < view.num_extra_forces; ++fi) {
      const auto &f = view.extra_forces[fi];
      if (f.body_id_filter >= 0 && f.body_id_filter != my_body) {
        continue;
      }
      const Vec3 to_p = p_cur - to_v3(f.center);
      const float dist = len3(to_p);
      float fall = 1.0f;
      if (f.falloff_radius > 1e-5f) {
        if (dist >= f.falloff_radius) {
          continue;
        }
        const float t = 1.0f - dist / f.falloff_radius;
        fall = t * t * (3.0f - 2.0f * t);
      }
      if (f.kind == 0 || f.kind == 5) {
        io_acc += to_v3(f.vec) * fall;
      }
      else if (f.kind == 1) {
        const float sc = std::max(f.scale, 0.1f);
        const float sp = sim_t * std::max(f.speed, 0.0f);
        const float px = p_cur.x * sc + sp;
        const float py = p_cur.y * sc - 0.7f * sp;
        const float pz = p_cur.z * sc + 0.5f * sp;
        const Vec3 turb{std::sin(py) * std::cos(pz) - std::cos(py) * std::sin(px),
                        std::sin(pz) * std::cos(px) - std::cos(pz) * std::sin(py),
                        std::sin(px) * std::cos(py) - std::cos(px) * std::sin(pz)};
        io_acc += turb * (f.strength * fall);
      }
      else if (f.kind == 2) {
        const Vec3 ax = norm3_safe(to_v3(f.axis), Vec3{0.0f, 0.0f, 1.0f});
        const Vec3 radial = to_p - ax * dot3(to_p, ax);
        const float rlen = len3(radial);
        if (rlen > 1e-5f) {
          const Vec3 rdir = radial * (1.0f / rlen);
          const Vec3 tangent = cross3(ax, rdir);
          const float core = rlen / (rlen + 0.15f);
          io_acc += tangent * (f.strength * fall * core) - rdir * (f.pull_strength * fall * core);
        }
      }
      else if (f.kind == 3) {
        const Vec3 rdir = (dist > 1e-5f) ? (to_p * (1.0f / dist)) : Vec3{0.0f, 0.0f, 1.0f};
        const float soft = 1.0f / (1.0f + dist * dist * 0.25f);
        io_acc += rdir * (f.strength * fall * soft);
      }
      else if (f.kind == 4 && apply_vel_drag) {
        const float drag_k = std::max(f.strength * fall, 0.0f);
        if (drag_k > 0.0f) {
          io_vel = io_vel * (1.0f / (1.0f + drag_k * h));
        }
      }
      else if (f.kind == 6) {
        const float drag_k = std::clamp(f.strength * fall, 0.0f, 20.0f);
        if (drag_k > 0.0f) {
          io_acc += (to_v3(f.vec) - v_cur) * drag_k;
        }
      }
    }
  };

  for (int32_t s = 0; s < substeps; ++s) {
    const float t_sub = float(s + 1) / float(substeps);
    const float inv_substeps = 1.0f / float(substeps);
    const float sim_t = params.sim_time + float(s) * h;

    /* 1. Predictor (matching CUDA NeDO & XPBD damping/air_resistance/extra_forces). */
    for (int32_t i = 0; i < n; ++i) {
      const Vec3 p = to_v3(view.pos[i]);
      const Vec3 v = to_v3(view.vel[i]);
      x_prev[size_t(i)] = p;
      if (pinned[size_t(i)]) {
        const Vec3 pt = pin_target_prev[size_t(i)] * (1.0f - t_sub) +
                        pin_target_curr[size_t(i)] * t_sub;
        x_inert[size_t(i)] = pt;
        x_cand[size_t(i)] = pt;
      }
      else {
        const float per_frame_d = std::clamp(
            params.global_damping + (view.damping ? view.damping[i] : 0.0f), 0.0f, 0.99f);
        const float damp = (per_frame_d > 0.0f) ? std::pow(1.0f - per_frame_d, 24.0f * h) : 1.0f;
        Vec3 v_damped = v * damp;
        Vec3 acc = grav + custom_f;
        const int32_t my_body = view.body_id ? view.body_id[i] : 0;
        eval_cpu_extra_forces(p, v_damped, sim_t, my_body, acc, v_damped, true);
        if (params.air_resistance > 0.0f) {
          const Vec3 v_rel = v_damped - wind_v;
          const float drag_scale = 1.0f / (1.0f + params.air_resistance * len3(v_rel) * h);
          v_damped = wind_v + v_rel * drag_scale;
        }
        const Vec3 inert = p + v_damped * h;
        x_inert[size_t(i)] = inert;
        x_cand[size_t(i)] = inert + acc * (h * h);
      }
    }

    /* 2. NeDO optimization iterations. */
    float bal_mass_scale = 0.0f;
    if (view.num_balloons > 0 && view.balloons != nullptr) {
      double bal_mass_sum = 0.0;
      for (int32_t bi = 0; bi < view.num_balloons; ++bi) {
        const cuda::DeformableCudaBalloon &bal = view.balloons[bi];
        const int32_t v_end = std::min(bal.vert_offset + bal.vert_count, n);
        for (int32_t vi = std::max(bal.vert_offset, 0); vi < v_end; ++vi) {
          if (!pinned[size_t(vi)]) {
            bal_mass_sum += double(mass[size_t(vi)]);
          }
        }
      }
      bal_mass_scale = float(
          std::clamp((bal_mass_sum / double(view.num_balloons)) / 0.50, 1e-5, 100.0));
    }
    const float mass_scale_cloth = (bal_mass_scale > 0.0f) ? bal_mass_scale : 1.0f;
    const float k_body = std::clamp(params.contact_stiffness * 0.1f, 1000.0f, 15000.0f) *
                         mass_scale_cloth;
    for (int32_t it = 0; it < iters; ++it) {
      /* 2a. Inertia + Gravity + Ground plane + BVH Colliders. */
      for (int32_t i = 0; i < n; ++i) {
        if (pinned[size_t(i)]) {
          grad_bl[size_t(i)] = Vec3{0.0f, 0.0f, 0.0f};
          continue;
        }
        const float m = mass[size_t(i)];
        const Vec3 xi = x_cand[size_t(i)];
        const Vec3 v_est = (xi - x_prev[size_t(i)]) * inv_h;
        Vec3 acc_ext = grav + custom_f;
        Vec3 v_dummy = v_est;
        const int32_t my_body = view.body_id ? view.body_id[i] : 0;
        eval_cpu_extra_forces(xi, v_est, sim_t, my_body, acc_ext, v_dummy, false);
        Vec3 g = (xi - x_inert[size_t(i)]) * (m * inv_h2) - acc_ext * m;
        if (params.air_drag > 0.0f) {
          g += (v_est - wind_v) * (m * std::min(params.air_drag, 20.0f));
        }

        /* Ground plane cubic contact + smoothed Coulomb friction. */
        if (params.ground_plane != 0) {
          const float r_i = (view.radius ? view.radius[i] : 0.002f) + params.collision_margin;
          const float c_rad = std::max(r_i, 0.002f);
          const float gap = xi.z - params.ground_height;
          const float k_gnd = std::max(k_body, 0.25f * m * inv_h2);
          const float load = cpu_contact_load(gap, c_rad, k_gnd);
          if (load > 0.0f) {
            const Vec3 gn{0.0f, 0.0f, 1.0f};
            g -= gn * load;
            g += cpu_friction_grad(xi - x_prev[size_t(i)], gn, params.ground_friction * load,
                                   friction_eps);
            if (it == iters - 1) {
              total_contacts++;
            }
          }
        }

        /* BVH Colliders cubic contact + friction. */
        for (int32_t ci = 0; ci < view.num_collider_metas; ++ci) {
          const cuda::DeformableCudaColliderMeta &meta = view.collider_metas[ci];
          const float r_i = (view.radius ? view.radius[i] : 0.002f) + meta.thickness +
                            params.collision_margin;
          const float query_r = std::max(r_i * 4.0f, 0.05f);
          if (xi.x < meta.aabb_min.x - query_r || xi.x > meta.aabb_max.x + query_r ||
              xi.y < meta.aabb_min.y - query_r || xi.y > meta.aabb_max.y + query_r ||
              xi.z < meta.aabb_min.z - query_r || xi.z > meta.aabb_max.z + query_r)
          {
            continue;
          }
          Vec3 cp, pn, col_disp;
          const float dx_a = meta.aabb_max.x - meta.aabb_min.x;
          const float dy_a = meta.aabb_max.y - meta.aabb_min.y;
          const float dz_a = meta.aabb_max.z - meta.aabb_min.z;
          const float closed_d2 = dx_a * dx_a + dy_a * dy_a + dz_a * dz_a + 1.0f;
          float d2 = (meta.is_closed != 0) ? std::max(query_r * query_r, closed_d2) :
                                             (query_r * query_r);
          const int32_t hit = cpu_bvh_closest_tri(
              xi, t_sub, d2, meta, view.bvh_nodes, view.collider_tris, cp, pn, col_disp, d2);
          if (hit >= 0) {
            const Vec3 diff = xi - cp;
            float signed_gap = dot3(diff, pn);
            Vec3 contact_n = pn;
            if (meta.is_closed == 0 && meta.double_sided != 0 && signed_gap < 0.0f) {
              signed_gap = -signed_gap;
              contact_n = -pn;
            }
            const float c_rad = std::max(r_i, 0.002f);
            const float k_col = std::max(k_body, 0.25f * m * inv_h2);
            const float load = cpu_contact_load(signed_gap, c_rad, k_col);
            if (load > 0.0f) {
              g -= contact_n * load;
              const Vec3 rel = (xi - x_prev[size_t(i)]) - col_disp * inv_substeps;
              const float mu_f = std::max(meta.friction_static,
                                          view.friction_static ? view.friction_static[i] : 0.4f);
              g += cpu_friction_grad(rel, contact_n, mu_f * load, friction_eps);
              if (it == iters - 1) {
                total_contacts++;
              }
            }
          }
        }

        grad_bl[size_t(i)] = g;
      }

      /* 2b. Cloth 2D Neo-Hookean stretching gradient (exact D4-symmetric dual-triangulation on quads). */
      auto accum_tri_stretch_cpu = [&](const int32_t v0,
                                       const int32_t v1,
                                       const int32_t v2,
                                       const float dm00,
                                       const float dm01,
                                       const float dm10,
                                       const float dm11,
                                       const float r_area,
                                       const float mu,
                                       const float bulk,
                                       const float slope) {
        const Vec3 a = x_cand[size_t(v1)] - x_cand[size_t(v0)];
        const Vec3 b = x_cand[size_t(v2)] - x_cand[size_t(v0)];
        const Vec3 f0 = a * dm00 + b * dm10;
        const Vec3 f1 = a * dm01 + b * dm11;
        const Vec3 cr = cross3(f0, f1);
        const float det = dot3(cr, cr);
        const float ratio = std::sqrt(std::max(det, 1e-20f));
        const float deriv = (det < 1e-20f) ? slope : ((bulk * (ratio - 1.0f) - mu) / (2.0f * ratio));
        const Vec3 p0 = (f0 * mu + cross3(f1, cr) * (2.0f * deriv)) * r_area;
        const Vec3 p1 = (f1 * mu + cross3(cr, f0) * (2.0f * deriv)) * r_area;
        const Vec3 g1 = p0 * dm00 + p1 * dm01;
        const Vec3 g2 = p0 * dm10 + p1 * dm11;
        grad_bl[size_t(v0)] += -(g1 + g2);
        grad_bl[size_t(v1)] += g1;
        grad_bl[size_t(v2)] += g2;
      };
      auto accum_cross_tri_cpu = [&](const int32_t v0,
                                     const int32_t v1,
                                     const int32_t v2,
                                     const float rls,
                                     const float mu,
                                     const float bulk,
                                     const float slope) {
        const Vec3 r0 = {view.rest_pos[v0].x, view.rest_pos[v0].y, view.rest_pos[v0].z};
        const Vec3 r1 = {view.rest_pos[v1].x, view.rest_pos[v1].y, view.rest_pos[v1].z};
        const Vec3 r2 = {view.rest_pos[v2].x, view.rest_pos[v2].y, view.rest_pos[v2].z};
        const Vec3 e1 = (r1 - r0) * rls;
        const Vec3 e2 = (r2 - r0) * rls;
        const float l1 = len3(e1);
        const float area2 = len3(cross3(e1, e2));
        if (l1 < 1e-6f || area2 < 1e-10f) {
          return;
        }
        const float u2 = dot3(e2, e1) / l1;
        const float v2_c = area2 / l1;
        accum_tri_stretch_cpu(v0,
                              v1,
                              v2,
                              1.0f / l1,
                              -u2 / (l1 * v2_c),
                              0.0f,
                              1.0f / v2_c,
                              0.25f * area2,
                              mu,
                              bulk,
                              slope);
      };
      for (int32_t ti = 0; ti < view.num_tris; ++ti) {
        const cuda::DeformableCudaClothTri &t = view.tris[ti];
        if ((t.flags & 3) != 0) {
          continue;
        }
        const float res_cond = (n > 6000) ? std::sqrt(6000.0f / float(n)) : 1.0f;
        const float c_scale = (view.num_balloons > 0) ? 0.0022f : (0.010f * res_cond);
        const float mu = std::clamp(t.mu * c_scale, 1.0f, 32.0f) * mass_scale_cloth;
        const float ka = std::clamp(t.lambda * c_scale, 2.0f, 64.0f) * mass_scale_cloth;
        const float bulk = ka + mu;
        const float slope = (bulk * (1e-10f - 1.0f) - mu) / 2e-10f;

        const int32_t qp = (t.flags >> 2) & 3;
        bool did_quad_sym = false;
        if (view.rest_pos != nullptr && qp == 1 && (ti + 1) < view.num_tris) {
          const cuda::DeformableCudaClothTri &tn = view.tris[ti + 1];
          if (((tn.flags & 3) == 0) && (((tn.flags >> 2) & 3) == 2) && tn.v0 == t.v0 &&
              tn.v1 == t.v2)
          {
            const Vec3 r0 = {view.rest_pos[t.v0].x, view.rest_pos[t.v0].y, view.rest_pos[t.v0].z};
            const Vec3 r1 = {view.rest_pos[t.v1].x, view.rest_pos[t.v1].y, view.rest_pos[t.v1].z};
            const Vec3 r2 = {view.rest_pos[t.v2].x, view.rest_pos[t.v2].y, view.rest_pos[t.v2].z};
            const float raw_a = 0.5f * len3(cross3(r1 - r0, r2 - r0));
            const float rls = (raw_a > 1e-10f) ? std::sqrt(std::max(t.rest_area / raw_a, 1e-4f)) :
                                                 1.0f;
            accum_tri_stretch_cpu(t.v0,
                                  t.v1,
                                  t.v2,
                                  t.dm_inv00,
                                  t.dm_inv01,
                                  t.dm_inv10,
                                  t.dm_inv11,
                                  0.5f * t.rest_area,
                                  mu,
                                  bulk,
                                  slope);
            accum_cross_tri_cpu(t.v1, t.v2, tn.v2, rls, mu, bulk, slope);
            did_quad_sym = true;
          }
        }
        else if (view.rest_pos != nullptr && qp == 2 && ti > 0) {
          const cuda::DeformableCudaClothTri &tp = view.tris[ti - 1];
          if (((tp.flags & 3) == 0) && (((tp.flags >> 2) & 3) == 1) && t.v0 == tp.v0 &&
              t.v1 == tp.v2)
          {
            const Vec3 r0 = {view.rest_pos[t.v0].x, view.rest_pos[t.v0].y, view.rest_pos[t.v0].z};
            const Vec3 r1 = {view.rest_pos[t.v1].x, view.rest_pos[t.v1].y, view.rest_pos[t.v1].z};
            const Vec3 r2 = {view.rest_pos[t.v2].x, view.rest_pos[t.v2].y, view.rest_pos[t.v2].z};
            const float raw_a = 0.5f * len3(cross3(r1 - r0, r2 - r0));
            const float rls = (raw_a > 1e-10f) ? std::sqrt(std::max(t.rest_area / raw_a, 1e-4f)) :
                                                 1.0f;
            accum_tri_stretch_cpu(t.v0,
                                  t.v1,
                                  t.v2,
                                  t.dm_inv00,
                                  t.dm_inv01,
                                  t.dm_inv10,
                                  t.dm_inv11,
                                  0.5f * t.rest_area,
                                  mu,
                                  bulk,
                                  slope);
            accum_cross_tri_cpu(t.v2, t.v0, tp.v1, rls, mu, bulk, slope);
            did_quad_sym = true;
          }
        }
        if (!did_quad_sym) {
          accum_tri_stretch_cpu(t.v0,
                                t.v1,
                                t.v2,
                                t.dm_inv00,
                                t.dm_inv01,
                                t.dm_inv10,
                                t.dm_inv11,
                                t.rest_area,
                                mu,
                                bulk,
                                slope);
        }
      }

      /* 2c. Dihedral bending gradient (exact NeDO formulation with rest_angle). */
      for (int32_t hi = 0; hi < view.num_hinges; ++hi) {
        const cuda::DeformableCudaHinge &hg = view.hinges[hi];
        if (hg.active == 0 || hg.stiffness <= 0.0f) {
          continue;
        }
        /* DihedralHinge: v0,v1 = shared edge; v2,v3 = opposite wing vertices.
         * NeDO bending(x0,x1,x2,x3): x0,x1 = wings (v2,v3); x2,x3 = edge (v0,v1). */
        const Vec3 x0 = x_cand[size_t(hg.v2)];
        const Vec3 x1 = x_cand[size_t(hg.v3)];
        const Vec3 x2 = x_cand[size_t(hg.v0)];
        const Vec3 x3 = x_cand[size_t(hg.v1)];
        const Vec3 a = x2 - x0, b = x3 - x0, c = x3 - x1, d = x2 - x1;
        const Vec3 first = cross3(a, b), second = cross3(c, d), edge = x3 - x2;
        const float al = len3(first), bl = len3(second), el = len3(edge);
        if (al >= 1e-6f && bl >= 1e-6f && el >= 1e-6f) {
          const Vec3 n1 = first * (1.0f / al);
          const Vec3 n2 = second * (1.0f / bl);
          const Vec3 tangent = edge * (1.0f / el);
          const Vec3 cr = cross3(n1, n2);
          const float cos_a = dot3(n1, n2);
          const float sin_a = dot3(tangent, cr);
          const float rest_ang = hg.rest_angle;
          const float angle = wrap_angle(std::atan2(sin_a, cos_a) - rest_ang);
          const float eff_bend_k = (bal_mass_scale > 0.0f) ?
                                       (std::min(hg.stiffness, 2e-4f) * bal_mass_scale) :
                                       std::clamp(hg.stiffness * 10.0f, 5e-4f, 0.05f);
          const float weight = eff_bend_k * hg.rest_edge_len;
          const float denom = std::max(cos_a * cos_a + sin_a * sin_a, 1e-12f);
          const float scale = weight * angle / denom;
          const float dc = -sin_a * scale;
          const float ds = cos_a * scale;
          auto proj_perp = [](const Vec3 &nv, const float l, const Vec3 &g) {
            return (g - nv * dot3(nv, g)) * (1.0f / l);
          };
          const Vec3 g1 = proj_perp(n1, al, n2 * dc + cross3(n2, tangent) * ds);
          const Vec3 g2 = proj_perp(n2, bl, n1 * dc + cross3(tangent, n1) * ds);
          const Vec3 ge = proj_perp(tangent, el, cr * ds);
          const Vec3 ga = cross3(b, g1), gb = cross3(g1, a);
          const Vec3 gc = cross3(d, g2), gd = cross3(g2, c);
          grad_bl[size_t(hg.v2)] += -ga - gb;
          grad_bl[size_t(hg.v3)] += -gc - gd;
          grad_bl[size_t(hg.v0)] += ga + gd - ge;
          grad_bl[size_t(hg.v1)] += gb + gc + ge;
        }
      }

      /* 2d. Tetrahedral Stable Neo-Hookean gradient (exact NeDO formulation with lame_shift). */
      for (int32_t ti = 0; ti < view.num_tets; ++ti) {
        const cuda::DeformableCudaTet &tet = view.tets[ti];
        if ((tet.flags & 1) != 0) {
          continue;
        }
        const Vec3 d0 = x_cand[size_t(tet.v1)] - x_cand[size_t(tet.v0)];
        const Vec3 d1 = x_cand[size_t(tet.v2)] - x_cand[size_t(tet.v0)];
        const Vec3 d2 = x_cand[size_t(tet.v3)] - x_cand[size_t(tet.v0)];
        /* Column-major dm_inv: dm_inv(r, c) = dm_inv[c * 3 + r]. */
        const Vec3 f0 = d0 * tet.dm_inv[0] + d1 * tet.dm_inv[1] + d2 * tet.dm_inv[2];
        const Vec3 f1 = d0 * tet.dm_inv[3] + d1 * tet.dm_inv[4] + d2 * tet.dm_inv[5];
        const Vec3 f2 = d0 * tet.dm_inv[6] + d1 * tet.dm_inv[7] + d2 * tet.dm_inv[8];
        const Vec3 c0 = cross3(f1, f2), c1 = cross3(f2, f0), c2 = cross3(f0, f1);
        const float mu = std::max(tet.mu, 1.0f);
        const float lam = std::max(tet.lambda + mu, 1.0f);
        const float pressure = lam * (dot3(f0, c0) - 1.0f - mu / lam);
        const Vec3 p0 = f0 * mu + c0 * pressure;
        const Vec3 p1 = f1 * mu + c1 * pressure;
        const Vec3 p2 = f2 * mu + c2 * pressure;
        const Vec3 g1 = (p0 * tet.dm_inv[0] + p1 * tet.dm_inv[3] + p2 * tet.dm_inv[6]) *
                        tet.rest_volume;
        const Vec3 g2 = (p0 * tet.dm_inv[1] + p1 * tet.dm_inv[4] + p2 * tet.dm_inv[7]) *
                        tet.rest_volume;
        const Vec3 g3 = (p0 * tet.dm_inv[2] + p1 * tet.dm_inv[5] + p2 * tet.dm_inv[8]) *
                        tet.rest_volume;
        grad_bl[size_t(tet.v0)] += -(g1 + g2 + g3);
        grad_bl[size_t(tet.v1)] += g1;
        grad_bl[size_t(tet.v2)] += g2;
        grad_bl[size_t(tet.v3)] += g3;
      }

      /* 2d2. Balloon closed-cavity pressure gradient. */
      for (int32_t bi = 0; bi < view.num_balloons; ++bi) {
        const cuda::DeformableCudaBalloon &bal = view.balloons[bi];
        if (bal.tri_count <= 0 || !view.tris) {
          continue;
        }
        const Vec3 pref = x_cand[size_t(bal.vert_offset)];
        double cur_v = 0.0;
        for (int32_t lt = 0; lt < bal.tri_count; ++lt) {
          const cuda::DeformableCudaClothTri &t = view.tris[bal.tri_offset + lt];
          if ((t.flags & 1) != 0) {
            continue;
          }
          const Vec3 a = x_cand[size_t(t.v0)] - pref;
          const Vec3 b = x_cand[size_t(t.v1)] - pref;
          const Vec3 c = x_cand[size_t(t.v2)] - pref;
          cur_v += double(dot3(a, cross3(b, c))) * (1.0 / 6.0);
        }
        const float v0 = std::max(bal.rest_volume, 1e-6f);
        const float sign = (cur_v < -0.25 * double(v0)) ? -1.0f : 1.0f;
        const float k_eff = std::clamp(bal.stiffness * 0.075f, 14.0f, 75.0f) * bal_mass_scale;
        const float scale = (sign * k_eff * ((sign * float(cur_v) - bal.overpressure * v0) / v0)) *
                            (1.0f / 6.0f);
        for (int32_t lt = 0; lt < bal.tri_count; ++lt) {
          const cuda::DeformableCudaClothTri &t = view.tris[bal.tri_offset + lt];
          if ((t.flags & 1) != 0) {
            continue;
          }
          const Vec3 a = x_cand[size_t(t.v0)] - pref;
          const Vec3 b = x_cand[size_t(t.v1)] - pref;
          const Vec3 c = x_cand[size_t(t.v2)] - pref;
          grad_bl[size_t(t.v0)] += cross3(b, c) * scale;
          grad_bl[size_t(t.v1)] += cross3(c, a) * scale;
          grad_bl[size_t(t.v2)] += cross3(a, b) * scale;
        }
      }

      /* 2d3. Hair / strand rod stretch + 3-point midpoint bending gradient. */
      for (int32_t ri = 0; ri < view.num_rods; ++ri) {
        const cuda::DeformableCudaRod &r = view.rods[ri];
        if (r.v0 < 0 || r.v1 < 0 || r.v0 >= n || r.v1 >= n) {
          continue;
        }
        const Vec3 x0 = x_cand[size_t(r.v0)];
        const Vec3 x1 = x_cand[size_t(r.v1)];
        const float k_s = std::clamp(r.stretch_stiffness, 50.0f, 800.0f);
        const Vec3 diff = x1 - x0;
        const float dist = len3(diff);
        if (dist > 1e-8f) {
          const Vec3 f = diff * (k_s * (dist - r.rest_length) / dist);
          grad_bl[size_t(r.v0)] -= f;
          grad_bl[size_t(r.v1)] += f;
        }
        if (r.next_seg >= 0 && r.next_seg < view.num_rods && r.bend_stiffness > 0.0f &&
            view.rest_pos != nullptr)
        {
          const int32_t v2 = view.rods[r.next_seg].v1;
          if (v2 >= 0 && v2 < n) {
            const float rl2 = len3(to_v3(view.rest_pos[v2]) - to_v3(view.rest_pos[r.v0]));
            if (rl2 > 1e-6f) {
              const Vec3 d2 = x_cand[size_t(v2)] - x0;
              const float l2 = len3(d2);
              if (l2 > 1e-7f) {
                const float k_b = std::min(r.bend_stiffness * 0.002f, 0.15f);
                const Vec3 fb = d2 * (k_b * (l2 - rl2) / l2);
                grad_bl[size_t(r.v0)] -= fb;
                grad_bl[size_t(v2)] += fb;
              }
            }
          }
        }
      }

      /* 2e. Bilateral constraints (Stitch / Distance / Tether / Glue / Attach). */
      for (int32_t ci = 0; ci < view.num_constraints; ++ci) {
        const cuda::DeformableCudaConstraint &c = view.constraints[ci];
        if ((c.flags & 1) != 0 || c.kind == 0) {
          continue;
        }
        const float k_c = std::clamp(c.stiffness, 1.0f, 5000.0f);
        if (c.kind == 1 && c.v0 >= 0 && c.v0 < n) {
          const Vec3 tp = to_v3(
              view.constraint_targets_prev ? view.constraint_targets_prev[ci] : c.target_prev);
          const Vec3 tc = to_v3(
              view.constraint_targets_curr ? view.constraint_targets_curr[ci] : c.target_curr);
          const Vec3 target = tp * (1.0f - t_sub) + tc * t_sub;
          grad_bl[size_t(c.v0)] += (x_cand[size_t(c.v0)] - target) * k_c;
        }
        else if (c.v0 >= 0 && c.v1 >= 0 && c.v0 < n && c.v1 < n) {
          const Vec3 diff = x_cand[size_t(c.v0)] - x_cand[size_t(c.v1)];
          const float dist = len3(diff);
          if (c.kind == 4 && dist <= c.rest_length) {
            continue; /* Tether slack below rest length. */
          }
          if (dist > 1e-8f) {
            const Vec3 f = diff * (k_c * (dist - c.rest_length) / dist);
            grad_bl[size_t(c.v0)] += f;
            grad_bl[size_t(c.v1)] -= f;
          }
          else if (c.rest_length <= 1e-8f) {
            const Vec3 f = diff * k_c;
            grad_bl[size_t(c.v0)] += f;
            grad_bl[size_t(c.v1)] -= f;
          }
        }
      }

      /* 2f. Swizzle Blender Z-up -> NeDO Y-up, run GNN forward, swizzle back. */
      for (int32_t i = 0; i < n; ++i) {
        grad_nedo[size_t(i)] = to_c3(blender_to_nedo(grad_bl[size_t(i)]));
      }

      float next_ls[3];
      nedo_gnn_forward_cpu(weights,
                           graph,
                           grad_nedo.data(),
                           st->last_grad.data(),
                           st->last_update.data(),
                           pinned.data(),
                           st->log_scale,
                           max_log_scale,
                           use_dat,
                           upd_nedo.data(),
                           next_ls,
                           nullptr);

      const float trust_r = 0.5f * dat_gamma * query_radius;
      for (int32_t i = 0; i < n; ++i) {
        const Vec3 raw_g = pinned[size_t(i)] ? Vec3{0.0f, 0.0f, 0.0f} : to_v3(grad_nedo[size_t(i)]);
        st->last_grad[size_t(i)] = to_c3(raw_g);
        if (pinned[size_t(i)]) {
          st->last_update[size_t(i)] = cuda::DeformableCudaVec3{0.0f, 0.0f, 0.0f};
          continue;
        }
        Vec3 dx_bl = nedo_to_blender(to_v3(upd_nedo[size_t(i)]));
        if (use_dat) {
          const float dlen = len3(dx_bl);
          if (dlen > trust_r && dlen > 1e-12f) {
            dx_bl = dx_bl * (trust_r / dlen);
          }
        }
        const Vec3 prev_c = x_cand[size_t(i)];
        Vec3 next_c = prev_c + dx_bl;

        /* Safety BVH collider & ground clamp (matches CUDA NeDO). */
        const float r_i = (view.radius ? view.radius[i] : 0.002f) + params.collision_margin;
        for (int32_t ci = 0; ci < view.num_collider_metas; ++ci) {
          const cuda::DeformableCudaColliderMeta &meta = view.collider_metas[ci];
          const float min_gap = std::max(r_i + meta.thickness, 0.002f);
          const float q_r = std::max(min_gap * 4.0f, 0.08f);
          if (next_c.x < meta.aabb_min.x - q_r || next_c.x > meta.aabb_max.x + q_r ||
              next_c.y < meta.aabb_min.y - q_r || next_c.y > meta.aabb_max.y + q_r ||
              next_c.z < meta.aabb_min.z - q_r || next_c.z > meta.aabb_max.z + q_r)
          {
            continue;
          }
          Vec3 cp, pn, col_disp;
          const float dx_a = meta.aabb_max.x - meta.aabb_min.x;
          const float dy_a = meta.aabb_max.y - meta.aabb_min.y;
          const float dz_a = meta.aabb_max.z - meta.aabb_min.z;
          const float closed_d2 = dx_a * dx_a + dy_a * dy_a + dz_a * dz_a + 1.0f;
          float d2 = (meta.is_closed != 0) ? std::max(q_r * q_r, closed_d2) : (q_r * q_r);
          const int32_t hit = cpu_bvh_closest_tri(
              next_c, t_sub, d2, meta, view.bvh_nodes, view.collider_tris, cp, pn, col_disp, d2);
          if (hit >= 0) {
            const float dist = std::sqrt(std::max(d2, 0.0f));
            float sgap = (dot3(next_c - cp, pn) >= 0.0f) ? dist : -dist;
            Vec3 cn = pn;
            if (meta.is_closed == 0 && meta.double_sided != 0 && sgap < 0.0f) {
              if (dot3(x_prev[size_t(i)] - cp, pn) < 0.0f) {
                sgap = -sgap;
                cn = -pn;
              }
            }
            if (sgap < min_gap) {
              next_c += cn * std::min(min_gap - sgap, 0.14f);
            }
          }
        }
        if (params.ground_plane != 0) {
          if (next_c.z < params.ground_height + r_i) {
            next_c.z = params.ground_height + r_i;
          }
        }
        x_cand[size_t(i)] = next_c;
        st->last_update[size_t(i)] = to_c3(blender_to_nedo(next_c - prev_c));
      }
      st->log_scale[0] = std::max(next_ls[0], -14.0f);
      st->log_scale[1] = std::max(next_ls[1], -14.0f);
      st->log_scale[2] = std::max(next_ls[2], -14.0f);
    }

    /* 3. Finish substep: update velocity and positions (NeDO Solver.finish). */
    for (int32_t i = 0; i < n; ++i) {
      if (view.prev_vel) {
        view.prev_vel[i] = view.vel[i];
      }
      if (view.prev_pos) {
        view.prev_pos[i] = to_c3(x_prev[size_t(i)]);
      }
      Vec3 new_v = (x_cand[size_t(i)] - x_prev[size_t(i)]) * inv_h;
      const float vlen = len3(new_v);
      if (vlen > params.max_velocity && vlen > 1e-9f) {
        new_v = new_v * (params.max_velocity / vlen);
      }
      view.vel[i] = to_c3(new_v);
      view.pos[i] = to_c3(x_cand[size_t(i)]);
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  res.success = true;
  res.active_contacts = total_contacts;
  res.gpu_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
  return res;
}

namespace {

struct NedoUnifiedHandle {
  NedoMeshGraph graph;
  bool graph_valid = false;
  int32_t graph_num_verts = 0;
  std::shared_ptr<void> cuda_state;
  std::shared_ptr<void> cpu_state;
};

}  // namespace

cuda::DeformableCudaStepResult deformable_nedo_dispatch_step(
    std::shared_ptr<void> &nedo_handle,
    const bool topology_dirty,
    const bool allow_cuda,
    const std::string &weights_path,
    const cuda::DeformableCudaParams &params,
    cuda::DeformableCudaHostView &view,
    bool &r_used_cuda)
{
  cuda::DeformableCudaStepResult res;
  r_used_cuda = false;

  std::string resolved_path;
  std::string w_err;
  std::shared_ptr<const NedoWeights> weights = get_cached_nedo_weights(
      weights_path, resolved_path, w_err);
  if (!weights) {
    res.success = false;
    res.error = w_err;
    return res;
  }

  if (!nedo_handle) {
    nedo_handle = std::make_shared<NedoUnifiedHandle>();
  }
  auto *uh = static_cast<NedoUnifiedHandle *>(nedo_handle.get());
  const bool rebuild_graph = (!uh->graph_valid || topology_dirty ||
                              uh->graph_num_verts != view.num_verts);
  if (rebuild_graph) {
    build_nedo_mesh_graph_from_view(view, uh->graph);
    uh->graph_num_verts = view.num_verts;
    uh->graph_valid = true;
  }

#ifdef WITH_DEFORMABLE_CUDA
  if (allow_cuda && cuda::deformable_cuda_runtime_available()) {
    res = cuda::deformable_nedo_cuda_step(uh->cuda_state,
                                          topology_dirty || rebuild_graph,
                                          params,
                                          weights->as_view(),
                                          uh->graph.as_view(),
                                          view);
    if (res.success) {
      r_used_cuda = true;
      return res;
    }
    /* Fall back to CPU NeDO if CUDA step fails, preserving diagnostic message. */
    const std::string cuda_err = res.error;
    res = deformable_nedo_cpu_step(
        uh->cpu_state, topology_dirty || rebuild_graph, params, *weights, uh->graph, view);
    if (!cuda_err.empty()) {
      res.error = "NeDO CUDA fallback to CPU: " + cuda_err;
    }
    return res;
  }
#else
  (void)allow_cuda;
#endif

  return deformable_nedo_cpu_step(
      uh->cpu_state, topology_dirty || rebuild_graph, params, *weights, uh->graph, view);
}

}  // namespace blender::geometry::nedo
