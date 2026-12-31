/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Standalone CUDA translation unit for the NeDO (Neural Deformable Optimizer) solver.
 * Compiled independently by `nvcc.exe` without touching `deformable_solver_cuda.cu`.
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "deformable_cuda.hh"
#include "deformable_nedo_kernels.cuh"

namespace blender::geometry::cuda {

namespace {

using namespace nedo_cuda;

template<typename T> struct NedoCudaBuf {
  T *ptr = nullptr;
  size_t capacity = 0;

  ~NedoCudaBuf()
  {
    free();
  }

  void free()
  {
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
      capacity = 0;
    }
  }

  bool ensure(const size_t count)
  {
    if (count == 0) {
      return true;
    }
    if (count <= capacity && ptr != nullptr) {
      return true;
    }
    const size_t prev_cap = capacity;
    free();
    /* Geometric growth (2x on overflow, 1.25x initial headroom): eliminates repeated reallocs on S05 tearing! */
    const size_t alloc_count = (prev_cap == 0) ?
                                   std::max(count, count + (count >> 2)) :
                                   std::max(count, std::max(prev_cap * 2, count + (count >> 1)));
    if (cudaMalloc(&ptr, alloc_count * sizeof(T)) != cudaSuccess) {
      ptr = nullptr;
      capacity = 0;
      return false;
    }
    capacity = alloc_count;
    return true;
  }

  /** Allocate with 2x growth headroom for dynamic constraint buffers (avoids frequent realloc). */
  bool ensure_dynamic(const size_t count)
  {
    if (count == 0) {
      return true;
    }
    if (count <= capacity && ptr != nullptr) {
      return true;
    }
    const size_t prev_cap = capacity;
    free();
    const size_t alloc_count = std::max<size_t>(std::max(count * 2, prev_cap * 2), 4096);
    if (cudaMalloc(&ptr, alloc_count * sizeof(T)) != cudaSuccess) {
      ptr = nullptr;
      capacity = 0;
      return false;
    }
    capacity = alloc_count;
    return true;
  }

  void zero(const size_t count, cudaStream_t stream = nullptr)
  {
    if (count > 0 && ptr != nullptr) {
      if (stream) {
        cudaMemsetAsync(ptr, 0, count * sizeof(T), stream);
      }
      else {
        cudaMemset(ptr, 0, count * sizeof(T));
      }
    }
  }

  /** Grow capacity while preserving the first `keep_count` device elements (zeroes new tail). */
  bool resize_preserve(const size_t new_count, const size_t keep_count, cudaStream_t stream)
  {
    if (new_count == 0) {
      return true;
    }
    if (new_count <= capacity && ptr != nullptr) {
      if (new_count > keep_count) {
        cudaMemsetAsync(ptr + keep_count, 0, (new_count - keep_count) * sizeof(T), stream);
      }
      return true;
    }
    const size_t alloc_count = (capacity == 0) ?
                                   std::max(new_count, new_count + (new_count >> 2)) :
                                   std::max(new_count, std::max(capacity * 2, new_count + (new_count >> 1)));
    T *new_ptr = nullptr;
    if (cudaMalloc(&new_ptr, alloc_count * sizeof(T)) != cudaSuccess) {
      return false;
    }
    const size_t copy_n = std::min(keep_count, std::min(capacity, new_count));
    if (ptr != nullptr && copy_n > 0) {
      cudaMemcpyAsync(new_ptr, ptr, copy_n * sizeof(T), cudaMemcpyDeviceToDevice, stream);
    }
    if (new_count > copy_n) {
      cudaMemsetAsync(new_ptr + copy_n, 0, (new_count - copy_n) * sizeof(T), stream);
    }
    if (ptr != nullptr) {
      cudaStreamSynchronize(stream);
      cudaFree(ptr);
    }
    ptr = new_ptr;
    capacity = alloc_count;
    return true;
  }

  bool upload(const T *src, const size_t count, cudaStream_t stream = nullptr)
  {
    if (count == 0 || !src) {
      return true;
    }
    if (!ensure(count)) {
      return false;
    }
    if (stream) {
      return cudaMemcpyAsync(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice, stream) ==
             cudaSuccess;
    }
    return cudaMemcpy(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
  }

  bool upload_dynamic(const T *src, const size_t count, cudaStream_t stream = nullptr)
  {
    if (count == 0 || !src) {
      return true;
    }
    if (!ensure_dynamic(count)) {
      return false;
    }
    if (stream) {
      return cudaMemcpyAsync(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice, stream) ==
             cudaSuccess;
    }
    return cudaMemcpy(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
  }

  bool download(T *dst, const size_t count, cudaStream_t stream = nullptr) const
  {
    if (count == 0 || !dst || !ptr) {
      return true;
    }
    if (stream) {
      return cudaMemcpyAsync(dst, ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream) ==
             cudaSuccess;
    }
    return cudaMemcpy(dst, ptr, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
  }
};

struct NedoGpuWeights {
  uint64_t uploaded_version = 0;
  uint32_t width = 0;
  uint32_t depth = 0;
  float layer_norm_eps = 1e-5f;
  float initial_scale = 1e-4f;

  NedoCudaBuf<float> enc0_w_T;       /* [9, 96] */
  NedoCudaBuf<float> enc0_b;         /* [96] */
  NedoCudaBuf<__half> enc2_w_T;      /* [96, 96] */
  NedoCudaBuf<float> enc2_b;         /* [96] */
  NedoCudaBuf<float> norm1_w;        /* [96] */
  NedoCudaBuf<float> norm1_b;        /* [96] */
  NedoCudaBuf<__half> proj_w_T;      /* [96, 96] */
  NedoCudaBuf<float> proj_b;         /* [96] */
  NedoCudaBuf<float> norm2_w;        /* [96] */
  NedoCudaBuf<float> norm2_b;        /* [96] */
  NedoCudaBuf<__half> mlp0_chunks_T; /* [4, 96, 96] */
  NedoCudaBuf<float> mlp0_b;         /* [384] */
  NedoCudaBuf<__half> mlp2_chunks_T; /* [4, 96, 96] */
  NedoCudaBuf<float> mlp2_b;         /* [96] */
  NedoCudaBuf<float> out_norm_w;     /* [96] */
  NedoCudaBuf<float> out_norm_b;     /* [96] */
  NedoCudaBuf<__half> dir0_w_T;      /* [96, 96] */
  NedoCudaBuf<float> dir0_b;        /* [96] */
  NedoCudaBuf<float> dir2_w;        /* [3, 96] */
  NedoCudaBuf<float> dir2_b;        /* [3] */
  NedoCudaBuf<float> scl0_w_T;      /* [96, 96] */
  NedoCudaBuf<float> scl0_b;        /* [96] */
  NedoCudaBuf<float> scl2_w;        /* [3, 96] */
  NedoCudaBuf<float> scl2_b;        /* [3] */

  bool upload_from_view(const DeformableNedoWeightsView &w, cudaStream_t stream, std::string &err)
  {
    if (!w.raw_floats || w.width != 96 || w.depth != 1 || w.in_dim != 9 || w.out_dim != 3 ||
        w.mlp_mult != 4)
    {
      err = "CUDA NeDO kernel currently requires width=96, depth=1, in_dim=9, out_dim=3, mlp_mult=4";
      return false;
    }
    if (uploaded_version == w.version_id && w.version_id != 0 && enc0_w_T.ptr != nullptr) {
      return true;
    }

    auto transpose_mat = [](const float *src, const int rows, const int cols) {
      std::vector<float> dst(size_t(rows) * size_t(cols));
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          dst[size_t(c) * size_t(rows) + size_t(r)] = src[size_t(r) * size_t(cols) + size_t(c)];
        }
      }
      return dst;
    };

    const float *base = w.raw_floats;
    size_t off = 0;
    auto take = [&](const size_t n) -> const float * {
      const float *p = base + off;
      off += n;
      return p;
    };

    const float *p_enc0_w = take(96 * 9);
    const float *p_enc0_b = take(96);
    const float *p_enc2_w = take(96 * 96);
    const float *p_enc2_b = take(96);
    const float *p_norm1_w = take(96);
    const float *p_norm1_b = take(96);
    const float *p_proj_w = take(96 * 96);
    const float *p_proj_b = take(96);
    const float *p_norm2_w = take(96);
    const float *p_norm2_b = take(96);
    const float *p_mlp0_w = take(384 * 96);
    const float *p_mlp0_b = take(384);
    const float *p_mlp2_w = take(96 * 384);
    const float *p_mlp2_b = take(96);
    const float *p_out_norm_w = take(96);
    const float *p_out_norm_b = take(96);
    const float *p_dir0_w = take(96 * 96);
    const float *p_dir0_b = take(96);
    const float *p_dir2_w = take(3 * 96);
    const float *p_dir2_b = take(3);
    const float *p_scl0_w = take(96 * 96);
    const float *p_scl0_b = take(96);
    const float *p_scl2_w = take(3 * 96);
    const float *p_scl2_b = take(3);

    if (off > w.total_floats) {
      err = "NeDO weights buffer smaller than expected tensor payload";
      return false;
    }

    auto t_enc0 = transpose_mat(p_enc0_w, 96, 9);
    auto t_enc2 = transpose_mat(p_enc2_w, 96, 96);
    auto t_proj = transpose_mat(p_proj_w, 96, 96);
    auto t_dir0 = transpose_mat(p_dir0_w, 96, 96);
    auto t_scl0 = transpose_mat(p_scl0_w, 96, 96);

    /* Pack MLP0 [384, 96] into 4 contiguous chunks of [96(in), 96(out)]. */
    std::vector<float> t_mlp0(4 * 96 * 96);
    for (int ch = 0; ch < 4; ++ch) {
      for (int k = 0; k < 96; ++k) {
        for (int j = 0; j < 96; ++j) {
          t_mlp0[(ch * 96 + k) * 96 + j] = p_mlp0_w[(ch * 96 + j) * 96 + k];
        }
      }
    }

    /* Pack MLP2 [96, 384] into 4 contiguous chunks of [96(in), 96(out)]. */
    std::vector<float> t_mlp2(4 * 96 * 96);
    for (int ch = 0; ch < 4; ++ch) {
      for (int j = 0; j < 96; ++j) {
        for (int o = 0; o < 96; ++o) {
          t_mlp2[(ch * 96 + j) * 96 + o] = p_mlp2_w[o * 384 + (ch * 96 + j)];
        }
      }
    }

    auto to_half = [](const std::vector<float> &src) {
      std::vector<__half> dst(src.size());
      for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = __float2half(src[i]);
      }
      return dst;
    };
    auto h_enc2 = to_half(t_enc2);
    auto h_proj = to_half(t_proj);
    auto h_mlp0 = to_half(t_mlp0);
    auto h_mlp2 = to_half(t_mlp2);
    auto h_dir0 = to_half(t_dir0);

    bool ok = true;
    ok &= enc0_w_T.upload(t_enc0.data(), t_enc0.size(), stream);
    ok &= enc0_b.upload(p_enc0_b, 96, stream);
    ok &= enc2_w_T.upload(h_enc2.data(), h_enc2.size(), stream);
    ok &= enc2_b.upload(p_enc2_b, 96, stream);
    ok &= norm1_w.upload(p_norm1_w, 96, stream);
    ok &= norm1_b.upload(p_norm1_b, 96, stream);
    ok &= proj_w_T.upload(h_proj.data(), h_proj.size(), stream);
    ok &= proj_b.upload(p_proj_b, 96, stream);
    ok &= norm2_w.upload(p_norm2_w, 96, stream);
    ok &= norm2_b.upload(p_norm2_b, 96, stream);
    ok &= mlp0_chunks_T.upload(h_mlp0.data(), h_mlp0.size(), stream);
    ok &= mlp0_b.upload(p_mlp0_b, 384, stream);
    ok &= mlp2_chunks_T.upload(h_mlp2.data(), h_mlp2.size(), stream);
    ok &= mlp2_b.upload(p_mlp2_b, 96, stream);
    ok &= out_norm_w.upload(p_out_norm_w, 96, stream);
    ok &= out_norm_b.upload(p_out_norm_b, 96, stream);
    ok &= dir0_w_T.upload(h_dir0.data(), h_dir0.size(), stream);
    ok &= dir0_b.upload(p_dir0_b, 96, stream);
    ok &= dir2_w.upload(p_dir2_w, 3 * 96, stream);
    ok &= dir2_b.upload(p_dir2_b, 3, stream);
    ok &= scl0_w_T.upload(t_scl0.data(), t_scl0.size(), stream);
    ok &= scl0_b.upload(p_scl0_b, 96, stream);
    ok &= scl2_w.upload(p_scl2_w, 3 * 96, stream);
    ok &= scl2_b.upload(p_scl2_b, 3, stream);

    if (!ok) {
      err = "cudaMalloc/cudaMemcpy failed uploading NeDO weights";
      return false;
    }

    /* Synchronize before host temporary vectors go out of scope. */
    cudaStreamSynchronize(stream);
    uploaded_version = w.version_id;
    width = w.width;
    depth = w.depth;
    layer_norm_eps = w.layer_norm_eps;
    initial_scale = w.initial_scale;
    return true;
  }
};

/** Pinned host staging buffer for zero-overhead async DMA (H2D/D2H) without implicit syncs. */
template<typename T> struct NedoPinnedBuf {
  T *ptr = nullptr;
  size_t capacity = 0;

  ~NedoPinnedBuf()
  {
    free();
  }

  void free()
  {
    if (ptr) {
      cudaFreeHost(ptr);
      ptr = nullptr;
      capacity = 0;
    }
  }

  bool ensure(const size_t count)
  {
    if (count == 0) {
      return true;
    }
    if (count <= capacity && ptr != nullptr) {
      return true;
    }
    const size_t prev_cap = capacity;
    free();
    const size_t alloc_count = (prev_cap == 0) ?
                                   std::max<size_t>(count + (count >> 2), 16) :
                                   std::max<size_t>(count * 2, prev_cap * 2);
    if (cudaHostAlloc(&ptr, alloc_count * sizeof(T), cudaHostAllocDefault) != cudaSuccess) {
      ptr = nullptr;
      capacity = 0;
      return false;
    }
    capacity = alloc_count;
    return true;
  }
};

struct NedoFrameGraphKey {
  int32_t n = 0;
  int32_t substeps = 0;
  int32_t eff_gnn_iters = 0;
  int32_t num_tris = 0;
  int32_t num_hinges = 0;
  int32_t num_tets = 0;
  int32_t num_balloons = 0;
  int32_t num_rods = 0;
  int32_t num_grains = 0;
  int32_t num_edges = 0;
  int32_t num_xpbd_edges = 0;
  int32_t num_xpbd_edge_colors = 0;
  int32_t edge_color_slots = 0;
  int32_t num_xpbd_bends = 0;
  int32_t num_xpbd_bend_colors = 0;
  int32_t bend_color_slots = 0;
  int32_t num_xpbd_tets = 0;
  int32_t num_xpbd_tet_colors = 0;
  int32_t cons_grid_cap = 0;
  int32_t num_constraints_exact = 0;
  int32_t num_xpbd_cons_colors_exact = 0;
  int32_t num_collider_metas = 0;
  int32_t num_collider_pts = 0;
  int32_t params_iterations = 0;
  int32_t params_smoothing_iterations = 0;
  int32_t bp_sorted_cap = 0;
  int32_t bp_large_cap = 0;
  int32_t use_bdf2 = 0;
  int32_t absorb_col_catapult = 0;
  int32_t ground_plane = 0;
  uint64_t topo_version = 0;
  uint64_t cons_topo_version = 0;
  uint64_t balloons_version = 0;
  uint64_t weights_version = 0;

  bool use_dat = false;
  bool run_gnn_pass = false;
  bool use_self_col = false;
  bool use_ee_self_col = false;
  bool use_grains = false;
  bool is_cloth_shell = false;
  bool init_multi_island_cloth = false;
  bool has_animated_collider = false;
  bool any_collider_bounce = false;
  bool use_colored_edges = false;
  bool use_colored_bends = false;
  bool use_padded_tear_colors = false;
  bool use_colored_tets = false;
  bool use_colored_cons = false;
  bool use_cloth_cheb = false;
  bool fuse_edge_colors = false;
  bool fuse_bend_colors = false;
  bool use_jacobi_bend = false;
  bool fuse_cons_colors = false;
  bool fuse_tet_colors = false;
  bool has_cloth_aero = false;
  bool has_cloth_aero_tris = false;
  bool has_rod_aero = false;
  bool has_sdf = false;
  bool has_rest_pos = false;
  bool has_island_id = false;
  bool has_radius = false;
  bool has_damping = false;
  bool has_body_id = false;
  bool has_fric_s = false;
  bool has_fric_d = false;
  bool has_cohesion = false;
  bool has_grain_kr = false;
  bool has_grain_wr = false;
  bool has_grain_ka = false;
  bool has_grain_shock = false;
  bool has_col_group = false;
  bool has_is_grain = false;
  bool has_self_col_flag = false;

  float h = 0.0f;
  float cloth_stiff_scale = 0.0f;
  float mass_scale_cloth = 0.0f;
  float bal_mass_scale = 0.0f;
  float rod_mass_scale = 0.0f;
  float k_body = 0.0f;
  float k_cloth = 0.0f;
  float collision_margin = 0.0f;
  float layer_shock = 0.0f;
  float ground_height = 0.0f;
  float ground_friction = 0.0f;
  float static_threshold = 0.0f;
  float dynamic_scale = 0.0f;
  float global_damping = 0.0f;
  float air_resistance = 0.0f;
  float air_drag = 0.0f;
  float air_lift = 0.0f;
  float turbulence_strength = 0.0f;
  float turbulence_scale = 0.0f;
  float turbulence_speed = 0.0f;
  float max_velocity = 0.0f;
  float max_acceleration = 0.0f;
  float max_log_scale = 0.0f;
  float dat_gamma = 0.0f;
  float dat_trust_radius = 0.0f;
  float inv_grain_cell = 0.0f;
  float balloon_rolling_damp = 0.0f;
  float verlet_qr = 0.0f;
  float bp_inv_cell = 0.0f;

  /* Device buffer pointer guards (catch any reallocation cleanly). */
  const void *p_pos = nullptr;
  const void *p_rest_pos = nullptr;
  const void *p_island_id = nullptr;
  const void *p_xcand = nullptr;
  const void *p_xprev = nullptr;
  const void *p_xprop = nullptr;
  const void *p_xballistic = nullptr;
  const void *p_max_pen_accum = nullptr;
  const void *p_tris = nullptr;
  const void *p_hinges = nullptr;
  const void *p_edges = nullptr;
  const void *p_bends = nullptr;
  const void *p_tets = nullptr;
  const void *p_tet_quats = nullptr;
  const void *p_l_tet = nullptr;
  const void *p_bal = nullptr;
  const void *p_pressure_grad = nullptr;
  const void *p_l_balloons = nullptr;
  const void *p_is_balloon = nullptr;
  const void *p_rods = nullptr;
  const void *p_cons = nullptr;
  const void *p_cons_idx = nullptr;
  const void *p_l_cons = nullptr;
  const void *p_stitch_partner = nullptr;
  const void *p_vcons_off = nullptr;
  const void *p_vcons_idx = nullptr;
  const void *p_cheb_prev = nullptr;
  const void *p_cheb_curr = nullptr;
  const void *p_col_metas = nullptr;
  const void *p_col_hot_curr = nullptr;
  const void *p_col_hot_prev = nullptr;
  const void *p_col_tris = nullptr;
  const void *p_col_pts = nullptr;
  const void *p_bvh = nullptr;
  const void *p_sdf = nullptr;
  const void *p_inside_mask = nullptr;
  const void *p_extra_forces = nullptr;
  const void *p_tri_aabb_lo = nullptr;
  const void *p_tri_aabb_hi = nullptr;
  const void *p_edge_aabb_lo = nullptr;
  const void *p_edge_aabb_hi = nullptr;
  const void *p_edge_meta = nullptr;
  const void *p_edge_v_packed = nullptr;
  const void *p_bp_sorted_lo = nullptr;
  const void *p_bp_sorted_hi = nullptr;
  const void *p_bp_sorted_meta = nullptr;
  const void *p_tri_meta = nullptr;
  const void *p_tri_v_packed = nullptr;
  const void *p_bp_large_tris = nullptr;
  const void *p_grain_kr = nullptr;
  const void *p_grain_wr = nullptr;
  const void *p_grain_ka = nullptr;
  const void *p_grain_shock = nullptr;
  const void *p_col_group = nullptr;

  bool operator==(const NedoFrameGraphKey &o) const
  {
    return std::memcmp(this, &o, sizeof(NedoFrameGraphKey)) == 0;
  }
};

static void configure_nedo_kernel_carveout_once()
{
  static bool configured = false;
  if (configured) {
    return;
  }
  configured = true;
  /* Unlock full 100 KB SMEM/SM on Ada (sm_89) for GNN WMMA & SMEM-stack BVH kernels! */
  cudaFuncSetAttribute(
      kernel_nedo_encode_96, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(
      kernel_nedo_graph_mlp_dir_96, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(
      kernel_nedo_project_colliders, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(kernel_nedo_project_cloth_tris_colliders,
                       cudaFuncAttributePreferredSharedMemoryCarveout,
                       100);
  cudaFuncSetAttribute(
      kernel_nedo_grad_vertex, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaFuncSetAttribute(
      kernel_nedo_build_collider_sdf, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

struct DeformableNedoCudaResidentState {
  NedoGpuWeights weights;

  /* Pinned host staging buffers for zero-sync async DMA. */
  NedoPinnedBuf<DeformableCudaVec3> h_pos;
  NedoPinnedBuf<DeformableCudaVec3> h_prev_pos;
  NedoPinnedBuf<DeformableCudaVec3> h_vel;
  NedoPinnedBuf<DeformableCudaVec3> h_prev_vel;
  NedoPinnedBuf<int32_t> h_contacts;
  NedoPinnedBuf<DeformableCudaConstraint> h_constraints;
  NedoPinnedBuf<DeformableCudaColliderMeta> h_metas;
  NedoPinnedBuf<NedoFrameScalars> h_frame_scalars;
  NedoPinnedBuf<DeformableCudaVec3> h_cons_tgt_prev;
  NedoPinnedBuf<DeformableCudaVec3> h_cons_tgt_curr;
  NedoPinnedBuf<DeformableCudaVec3> h_cons_tgt_norm;

  /* Per-frame dynamic scalar device buffer. */
  NedoCudaBuf<NedoFrameScalars> d_frame_scalars;

  /* Particle & solver buffers. */
  NedoCudaBuf<DeformableCudaVec3> pos;
  NedoCudaBuf<DeformableCudaVec3> prev_pos;
  NedoCudaBuf<DeformableCudaVec3> vel;
  NedoCudaBuf<DeformableCudaVec3> prev_vel;
  NedoCudaBuf<float> inv_mass;
  NedoCudaBuf<float> radius;
  NedoCudaBuf<float> damping;
  NedoCudaBuf<float> friction_static;
  NedoCudaBuf<float> friction_dynamic;
  NedoCudaBuf<float> cohesion;
  NedoCudaBuf<float> grain_kr;
  NedoCudaBuf<float> grain_wr;
  NedoCudaBuf<float> grain_ka;
  NedoCudaBuf<float> grain_shock_scale;
  NedoCudaBuf<int32_t> collision_group;
  NedoCudaBuf<uint8_t> self_collide_flag;
  NedoCudaBuf<uint8_t> is_grain_flag;
  NedoCudaBuf<uint8_t> is_balloon_flag;
  NedoCudaBuf<uint32_t> collider_inside_mask;
  NedoCudaBuf<int32_t> body_id;
  NedoCudaBuf<int32_t> grain_indices;
  NedoCudaBuf<DeformableCudaForce> extra_forces;

  /* Solver working buffers (`x_prev`, `x_cand`, `x_prop`, `ref_pos`, `cheb_*` are 16B float4!). */
  NedoCudaBuf<uint8_t> pinned;
  NedoCudaBuf<DeformableCudaVec3> pin_target_prev;
  NedoCudaBuf<DeformableCudaVec3> pin_target_curr;
  NedoCudaBuf<DeformableCudaVec3> pin_target_sub;
  NedoCudaBuf<DeformableCudaVec3> plast_pos;
  NedoCudaBuf<uint8_t> fallback;
  NedoCudaBuf<uint8_t> in_contact;
  NedoCudaBuf<float4> x_prev; /* xyz = prev_pos, w = radius */
  NedoCudaBuf<DeformableCudaVec3> x_inert;
  NedoCudaBuf<DeformableCudaVec3> x_ballistic;
  NedoCudaBuf<float4> x_cand; /* xyz = curr_pos, w = eff_inv_mass (0 if pinned) */
  NedoCudaBuf<float4> x_prop; /* xyz = prop_pos, w = eff_inv_mass */
  NedoCudaBuf<float4> ref_pos;
  NedoCudaBuf<DeformableCudaVec3> grad_bl;
  NedoCudaBuf<DeformableCudaVec3> raw_grad_nedo;
  NedoCudaBuf<DeformableCudaVec3> direction;
  NedoCudaBuf<DeformableCudaVec3> dir_tmp;
  NedoCudaBuf<DeformableCudaVec3> dat_disp;
  NedoCudaBuf<float> dat_frac;

  /* Persistent NeDO history (in NeDO Y-up frame). */
  NedoCudaBuf<DeformableCudaVec3> last_grad;
  NedoCudaBuf<DeformableCudaVec3> last_update;
  NedoCudaBuf<float> log_scale;     /* [3] */
  NedoCudaBuf<float> log_scale_tmp; /* [3] */

  /* GNN intermediate activations & reductions. */
  NedoCudaBuf<__half> H0;         /* [(N + 16) * 96] padded for tail-warp WMMA loads */
  NedoCudaBuf<__half> V;          /* [N * 96] */
  NedoCudaBuf<double> pool_accum; /* [96] */
  NedoCudaBuf<NedoRmsStats> rms_stats;

  /* Mesh CSR graph & surface edges. */
  NedoCudaBuf<int32_t> row_ptr;
  NedoCudaBuf<int32_t> neighbors;
  NedoCudaBuf<float> inv_degree;
  NedoCudaBuf<int32_t> edge_v0;
  NedoCudaBuf<int32_t> edge_v1;
  NedoCudaBuf<float> edge_rest_len;
  NedoCudaBuf<float4> edge_dx_accum;
  NedoCudaBuf<float> max_pen_accum;
  NedoCudaBuf<DeformableCudaVec3> rest_pos;
  NedoCudaBuf<int32_t> island_id;

  /* Elastic elements & constraints (including colored GS XPBD arrays & multipliers). */
  NedoCudaBuf<DeformableCudaClothTri> tris;
  NedoCudaBuf<DeformableCudaXpbdEdge> xpbd_edges;
  NedoCudaBuf<float> L_edge;
  NedoCudaBuf<int32_t> d_xpbd_edge_color_offsets;
  NedoCudaBuf<int32_t> d_num_edge_colors;
  std::vector<int32_t> h_xpbd_edge_color_offsets;
  NedoCudaBuf<DeformableCudaXpbdBend> xpbd_bends;
  NedoCudaBuf<float> L_bend;
  NedoCudaBuf<int32_t> d_xpbd_bend_color_offsets;
  NedoCudaBuf<int32_t> d_num_bend_colors;
  std::vector<int32_t> h_xpbd_bend_color_offsets;
  NedoCudaBuf<DeformableCudaHinge> hinges;
  NedoCudaBuf<DeformableCudaTet> tets;
  NedoCudaBuf<DeformableCudaXpbdTet> xpbd_tets;
  NedoCudaBuf<float4> tet_quats;
  NedoCudaBuf<float> L_tet;
  NedoCudaBuf<int32_t> d_xpbd_tet_color_offsets;
  std::vector<int32_t> h_xpbd_tet_color_offsets;
  NedoCudaBuf<DeformableCudaBalloon> balloons;
  NedoCudaBuf<double> balloon_vol;
  NedoCudaBuf<double> balloon_denom;
  NedoCudaBuf<DeformableCudaVec3> pressure_grad;
  NedoCudaBuf<float> L_balloons;
  NedoCudaBuf<DeformableCudaRod> rods;
  NedoCudaBuf<DeformableCudaConstraint> constraints;
  NedoCudaBuf<DeformableCudaVec3> cons_targets_prev;
  NedoCudaBuf<DeformableCudaVec3> cons_targets_curr;
  NedoCudaBuf<DeformableCudaVec3> cons_targets_normal;
  NedoCudaBuf<int32_t> xpbd_cons_color_indices;
  NedoCudaBuf<int32_t> d_xpbd_cons_color_offsets;
  std::vector<int32_t> h_xpbd_cons_color_offsets;
  NedoCudaBuf<int32_t> d_num_cons_colors;
  NedoCudaBuf<int32_t> stitch_partner;
  NedoCudaBuf<int32_t> vert_cons_offsets;
  NedoCudaBuf<int32_t> vert_cons_indices;
  NedoCudaBuf<float> L_cons;
  NedoCudaBuf<float> d_substep_t;

  /* Monotone-Safeguarded Chebyshev acceleration buffers (float4 LDG.128/STG.128). */
  NedoCudaBuf<float4> cheb_prev;
  NedoCudaBuf<float4> cheb_curr;
  NedoCudaBuf<int32_t> d_cheb_base_iter;

  /* Colliders (cold full structs + GPU-unpacked compact 48B hot tris) & cached 64^3 3D SDF. */
  NedoCudaBuf<DeformableCudaColliderMeta> collider_metas;
  NedoCudaBuf<DeformableCudaColliderTri> collider_tris;
  NedoCudaBuf<DeformableCudaColliderPt> collider_pts;
  NedoCudaBuf<NedoColTriHotCurr> col_tri_hot_curr;
  NedoCudaBuf<NedoColTriHotPrev> col_tri_hot_prev;
  NedoCudaBuf<DeformableCudaBvhNode> bvh_nodes;
  NedoCudaBuf<float> sdf_data;
  std::vector<uint64_t> cached_sdf_hashes;
  std::vector<DeformableCudaColliderMeta> cached_sdf_metas;

  /* Compact Counting-Sort VT + EE Broadphase (65536 cells) + Grain 64^3 hash. */
  NedoCudaBuf<int32_t> cell_head;  /* Grains 64^3 hash */
  NedoCudaBuf<int32_t> entry_next; /* Grains linked list */
  NedoCudaBuf<float4> tri_aabb_lo;
  NedoCudaBuf<float4> tri_aabb_hi;
  NedoCudaBuf<int2> tri_meta;
  NedoCudaBuf<int4> tri_v_packed;
  NedoCudaBuf<float4> edge_aabb_lo;
  NedoCudaBuf<float4> edge_aabb_hi;
  NedoCudaBuf<int2> edge_meta;
  NedoCudaBuf<int4> edge_v_packed;
  NedoCudaBuf<int32_t> bp_cell_count;   /* [kTriHashSize] */
  NedoCudaBuf<int32_t> bp_cell_offsets; /* [kTriHashSize + 1] */
  NedoCudaBuf<int32_t> bp_cell_cursor;  /* [kTriHashSize] */
  NedoCudaBuf<int32_t> bp_block_sums;   /* [128] */
  NedoCudaBuf<float4> bp_sorted_lo;     /* [bp_sorted_cap] */
  NedoCudaBuf<float4> bp_sorted_hi;     /* [bp_sorted_cap] */
  NedoCudaBuf<int2> bp_sorted_meta;     /* [bp_sorted_cap] pure int2 (ti, isl) */
  NedoCudaBuf<int32_t> bp_large_tris;   /* [bp_large_cap >= num_tris] */
  NedoCudaBuf<int32_t> bp_large_tri_count;
  NedoCudaBuf<float> bp_max_ext;
  NedoCudaBuf<float> bp_inv_cell_dev;
  int32_t bp_sorted_cap = 0;
  int32_t bp_large_cap = 0;

  NedoCudaBuf<int2> vt_pairs;
  NedoCudaBuf<int32_t> vt_count;
  NedoCudaBuf<int2> ee_pairs;
  NedoCudaBuf<int32_t> ee_count;
  NedoCudaBuf<int32_t> contact_counter;
  NedoCudaBuf<int32_t> needs_refresh;
  int32_t *h_refresh = nullptr;

  /* Cached host mass-scale factors (recomputed only when topology/state/tris/balloons change). */
  bool mass_scales_valid = false;
  float cached_bal_mass_scale = 0.0f;
  float cached_cloth_mass_scale = 1.0f;
  float cached_rod_mass_scale = 1.0f;

  int32_t num_verts = 0;
  int32_t num_edges = 0;
  int32_t num_xpbd_edges = 0;
  int32_t num_xpbd_edge_colors = 0;
  int32_t max_xpbd_edge_batch = 0;
  int32_t num_xpbd_bends = 0;
  int32_t num_xpbd_bend_colors = 0;
  int32_t max_xpbd_bend_batch = 0;
  int32_t num_xpbd_tets = 0;
  int32_t num_xpbd_tet_colors = 0;
  int32_t max_xpbd_tet_batch = 0;
  int32_t num_xpbd_cons_colors = 0;
  int32_t max_xpbd_cons_batch = 0;
  int32_t cons_grid_cap_hwm = 0;
  int32_t edge_color_slots_hwm = 0;
  int32_t bend_color_slots_hwm = 0;
  int32_t topo_stable_frames = 0;
  bool had_live_topo_change = false;
  bool padded_tear_graph_ready = false;
  uint64_t topo_version = 0;
  uint64_t cons_topo_version = 0;
  uint64_t balloons_version = 0;
  bool init_multi_island_cloth = false;
  bool has_cloth_aero_tris = false;
  bool has_breakable_cons = false;
  bool has_bilateral_cons = false;
  bool collider_sides_initialized = false;
  bool initialized = false;
  bool snapshot_valid = false;
  bool use_wmma = false;
  bool coop_supported = false;
  int32_t coop_num_sms = 0;
  int32_t coop_max_bpsm_cheb = 0;
  int32_t coop_max_bpsm_nocheb = 0;
  float snapshot_qr = 0.0f;
  cudaStream_t stream = nullptr;
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_kernel_end = nullptr;
  cudaEvent_t ev_end = nullptr;

  /* Whole-Frame Cached CUDA Graph (captures pins + all substeps: predict, BP, FEM, GNN, DAT,
   * XPBD cloth/tet/balloon/hair/grains, post-VT restoration, colliders, finish_substep!). */
  cudaGraphExec_t frame_graph_exec = nullptr;
  NedoFrameGraphKey frame_graph_key{};
  bool frame_graph_valid = false;

  void invalidate_graphs()
  {
    if (frame_graph_exec) {
      cudaGraphExecDestroy(frame_graph_exec);
      frame_graph_exec = nullptr;
    }
    frame_graph_valid = false;
    padded_tear_graph_ready = false;
  }

  DeformableNedoCudaResidentState()
  {
    std::memset(&frame_graph_key, 0, sizeof(frame_graph_key));
    int dev = 0;
    int cc_major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess)
    {
      use_wmma = (cc_major >= 7);
      int coop_attr = 0;
      int sms = 0;
      if (cudaDeviceGetAttribute(&coop_attr, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess &&
          cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
          coop_attr != 0 && sms > 0)
      {
        int bpsm_c = 0;
        int bpsm_nc = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &bpsm_c, kernel_nedo_xpbd_cloth_chunk_coop<true>, 128, 0) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &bpsm_nc, kernel_nedo_xpbd_cloth_chunk_coop<false>, 128, 0) == cudaSuccess &&
            bpsm_c > 0 && bpsm_nc > 0)
        {
          coop_supported = true;
          coop_num_sms = sms;
          coop_max_bpsm_cheb = bpsm_c;
          coop_max_bpsm_nocheb = bpsm_nc;
        }
      }
    }
    configure_nedo_kernel_carveout_once();
    cudaFuncSetAttribute(kernel_nedo_xpbd_cloth_chunk_coop<true>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         0);
    cudaFuncSetAttribute(kernel_nedo_xpbd_cloth_chunk_coop<false>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         0);
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_kernel_end);
    cudaEventCreate(&ev_end);
    cudaMallocHost(&h_refresh, sizeof(int32_t));
    if (h_refresh) {
      *h_refresh = 0;
    }
    h_contacts.ensure(1);
    h_frame_scalars.ensure(1);
    d_frame_scalars.ensure(1);
  }

  ~DeformableNedoCudaResidentState()
  {
    invalidate_graphs();
    if (h_refresh) {
      cudaFreeHost(h_refresh);
    }
    if (ev_start) {
      cudaEventDestroy(ev_start);
    }
    if (ev_kernel_end) {
      cudaEventDestroy(ev_kernel_end);
    }
    if (ev_end) {
      cudaEventDestroy(ev_end);
    }
    if (stream) {
      cudaStreamDestroy(stream);
    }
  }
};

template<bool SWEPT>
static void launch_nedo_compact_vt_broadphase(DeformableNedoCudaResidentState *st,
                                              const int32_t n,
                                              const int32_t num_tris,
                                              const float query_radius,
                                              const float collision_margin,
                                              const float base_cell_size,
                                              const float4 *d_x_prev,
                                              const float4 *d_x_curr,
                                              const bool has_rest_pos,
                                              const bool has_island_id)
{
  cudaMemsetAsync(st->vt_count.ptr, 0, sizeof(int32_t), st->stream);
  if (num_tris <= 0) {
    return;
  }
  cudaMemsetAsync(st->bp_cell_count.ptr, 0, size_t(kTriHashSize) * sizeof(int32_t), st->stream);
  cudaMemsetAsync(st->bp_large_tri_count.ptr, 0, sizeof(int32_t), st->stream);

  const int b_tri = (num_tris + 255) / 256;
  const float base_inv_cell = 1.0f / std::max(base_cell_size, 0.005f);
  const float *d_inv_cell_ptr = nullptr;

  if constexpr (SWEPT) {
    cudaMemsetAsync(st->bp_max_ext.ptr, 0, sizeof(float), st->stream);
    kernel_nedo_tri_bp_pack_swept<<<b_tri, 256, 0, st->stream>>>(
        num_tris,
        st->tris.ptr,
        d_x_prev,
        d_x_curr,
        has_island_id ? st->island_id.ptr : nullptr,
        st->tri_aabb_lo.ptr,
        st->tri_aabb_hi.ptr,
        st->tri_meta.ptr,
        st->tri_v_packed.ptr,
        st->bp_max_ext.ptr);
    kernel_nedo_tri_bp_finalize_cell<<<1, 1, 0, st->stream>>>(
        base_cell_size, st->bp_max_ext.ptr, st->bp_inv_cell_dev.ptr);
    d_inv_cell_ptr = st->bp_inv_cell_dev.ptr;
    kernel_nedo_tri_bp_count_from_aabbs<<<b_tri, 256, 0, st->stream>>>(num_tris,
                                                                       d_inv_cell_ptr,
                                                                       st->bp_large_cap,
                                                                       st->tri_aabb_lo.ptr,
                                                                       st->tri_aabb_hi.ptr,
                                                                       st->bp_cell_count.ptr,
                                                                       st->bp_large_tris.ptr,
                                                                       st->bp_large_tri_count.ptr);
  }
  else {
    kernel_nedo_tri_bp_count_static<<<b_tri, 256, 0, st->stream>>>(
        num_tris,
        st->tris.ptr,
        d_x_curr,
        has_island_id ? st->island_id.ptr : nullptr,
        base_inv_cell,
        st->bp_large_cap,
        st->tri_aabb_lo.ptr,
        st->tri_aabb_hi.ptr,
        st->tri_meta.ptr,
        st->tri_v_packed.ptr,
        st->bp_cell_count.ptr,
        st->bp_large_tris.ptr,
        st->bp_large_tri_count.ptr);
  }

  kernel_nedo_scan_blocks<<<128, 256, 0, st->stream>>>(
      st->bp_cell_count.ptr, st->bp_cell_offsets.ptr, st->bp_block_sums.ptr);
  kernel_nedo_scan_block_sums<<<1, 128, 0, st->stream>>>(
      st->bp_block_sums.ptr, st->bp_cell_offsets.ptr);
  kernel_nedo_scan_add_offsets<<<128, 256, 0, st->stream>>>(
      st->bp_block_sums.ptr, st->bp_cell_offsets.ptr, st->bp_cell_cursor.ptr);

  kernel_nedo_tri_bp_scatter<<<b_tri, 256, 0, st->stream>>>(num_tris,
                                                            d_inv_cell_ptr,
                                                            base_inv_cell,
                                                            st->bp_sorted_cap,
                                                            st->tri_aabb_lo.ptr,
                                                            st->tri_aabb_hi.ptr,
                                                            st->tri_meta.ptr,
                                                            st->bp_cell_cursor.ptr,
                                                            st->bp_sorted_lo.ptr,
                                                            st->bp_sorted_hi.ptr,
                                                            st->bp_sorted_meta.ptr);

  const int b_v = (n + 255) / 256;
  kernel_nedo_tri_bp_query_vt<SWEPT><<<b_v, 256, 0, st->stream>>>(
      n,
      d_x_prev,
      d_x_curr,
      has_rest_pos ? st->rest_pos.ptr : nullptr,
      has_island_id ? st->island_id.ptr : nullptr,
      st->self_collide_flag.ptr,
      st->tri_v_packed.ptr,
      st->row_ptr.ptr,
      st->neighbors.ptr,
      query_radius,
      collision_margin,
      d_inv_cell_ptr,
      base_inv_cell,
      st->bp_sorted_cap,
      st->bp_large_cap,
      st->bp_cell_offsets.ptr,
      st->bp_sorted_lo.ptr,
      st->bp_sorted_hi.ptr,
      st->bp_sorted_meta.ptr,
      st->tri_aabb_lo.ptr,
      st->tri_aabb_hi.ptr,
      st->tri_meta.ptr,
      st->bp_large_tris.ptr,
      st->bp_large_tri_count.ptr,
      st->vt_pairs.ptr,
      st->vt_count.ptr,
      (st->cons_grid_cap_hwm > 0) ? st->stitch_partner.ptr : nullptr,
      (st->cons_grid_cap_hwm > 0) ? st->constraints.ptr : nullptr,
      (st->cons_grid_cap_hwm > 0) ? st->vert_cons_offsets.ptr : nullptr,
      (st->cons_grid_cap_hwm > 0) ? st->vert_cons_indices.ptr : nullptr);
}

static void launch_nedo_build_tri_grid_only(DeformableNedoCudaResidentState *st,
                                            const int32_t num_tris,
                                            const float base_cell_size,
                                            const float4 *d_x_curr,
                                            const bool has_island_id)
{
  if (num_tris <= 0) {
    return;
  }
  cudaMemsetAsync(st->bp_cell_count.ptr, 0, size_t(kTriHashSize) * sizeof(int32_t), st->stream);
  cudaMemsetAsync(st->bp_large_tri_count.ptr, 0, sizeof(int32_t), st->stream);
  const int b_tri = (num_tris + 255) / 256;
  const float base_inv_cell = 1.0f / std::max(base_cell_size, 0.005f);
  kernel_nedo_tri_bp_count_static<<<b_tri, 256, 0, st->stream>>>(
      num_tris,
      st->tris.ptr,
      d_x_curr,
      has_island_id ? st->island_id.ptr : nullptr,
      base_inv_cell,
      st->bp_large_cap,
      st->tri_aabb_lo.ptr,
      st->tri_aabb_hi.ptr,
      st->tri_meta.ptr,
      st->tri_v_packed.ptr,
      st->bp_cell_count.ptr,
      st->bp_large_tris.ptr,
      st->bp_large_tri_count.ptr);
  kernel_nedo_scan_blocks<<<128, 256, 0, st->stream>>>(
      st->bp_cell_count.ptr, st->bp_cell_offsets.ptr, st->bp_block_sums.ptr);
  kernel_nedo_scan_block_sums<<<1, 128, 0, st->stream>>>(
      st->bp_block_sums.ptr, st->bp_cell_offsets.ptr);
  kernel_nedo_scan_add_offsets<<<128, 256, 0, st->stream>>>(
      st->bp_block_sums.ptr, st->bp_cell_offsets.ptr, st->bp_cell_cursor.ptr);
  kernel_nedo_tri_bp_scatter<<<b_tri, 256, 0, st->stream>>>(num_tris,
                                                            nullptr,
                                                            base_inv_cell,
                                                            st->bp_sorted_cap,
                                                            st->tri_aabb_lo.ptr,
                                                            st->tri_aabb_hi.ptr,
                                                            st->tri_meta.ptr,
                                                            st->bp_cell_cursor.ptr,
                                                            st->bp_sorted_lo.ptr,
                                                            st->bp_sorted_hi.ptr,
                                                            st->bp_sorted_meta.ptr);
}

template<bool SWEPT>
static void launch_nedo_compact_ee_broadphase(DeformableNedoCudaResidentState *st,
                                              const int32_t num_edges,
                                              const float query_radius,
                                              const float collision_margin,
                                              const float base_cell_size,
                                              const int32_t allow_endpoints,
                                              const float4 *d_x_prev,
                                              const float4 *d_x_curr,
                                              const bool has_rest_pos,
                                              const bool has_island_id)
{
  cudaMemsetAsync(st->ee_count.ptr, 0, sizeof(int32_t), st->stream);
  if (num_edges <= 0) {
    return;
  }
  cudaMemsetAsync(st->bp_cell_count.ptr, 0, size_t(kTriHashSize) * sizeof(int32_t), st->stream);
  cudaMemsetAsync(st->bp_large_tri_count.ptr, 0, sizeof(int32_t), st->stream);

  const int b_e = (num_edges + 255) / 256;
  const float base_inv_cell = 1.0f / std::max(base_cell_size, 0.005f);
  const float *d_inv_cell_ptr = nullptr;

  if constexpr (SWEPT) {
    cudaMemsetAsync(st->bp_max_ext.ptr, 0, sizeof(float), st->stream);
    kernel_nedo_edge_bp_pack_swept<<<b_e, 256, 0, st->stream>>>(
        num_edges,
        st->edge_v0.ptr,
        st->edge_v1.ptr,
        d_x_prev,
        d_x_curr,
        has_island_id ? st->island_id.ptr : nullptr,
        st->self_collide_flag.ptr,
        st->edge_aabb_lo.ptr,
        st->edge_aabb_hi.ptr,
        st->edge_meta.ptr,
        st->edge_v_packed.ptr,
        st->bp_max_ext.ptr);
    kernel_nedo_tri_bp_finalize_cell<<<1, 1, 0, st->stream>>>(
        base_cell_size, st->bp_max_ext.ptr, st->bp_inv_cell_dev.ptr);
    d_inv_cell_ptr = st->bp_inv_cell_dev.ptr;
    kernel_nedo_tri_bp_count_from_aabbs<<<b_e, 256, 0, st->stream>>>(num_edges,
                                                                     d_inv_cell_ptr,
                                                                     st->bp_large_cap,
                                                                     st->edge_aabb_lo.ptr,
                                                                     st->edge_aabb_hi.ptr,
                                                                     st->bp_cell_count.ptr,
                                                                     st->bp_large_tris.ptr,
                                                                     st->bp_large_tri_count.ptr);
  }
  else {
    kernel_nedo_edge_bp_count_static<<<b_e, 256, 0, st->stream>>>(
        num_edges,
        st->edge_v0.ptr,
        st->edge_v1.ptr,
        d_x_prev,
        d_x_curr,
        has_island_id ? st->island_id.ptr : nullptr,
        st->self_collide_flag.ptr,
        base_inv_cell,
        st->bp_large_cap,
        st->edge_aabb_lo.ptr,
        st->edge_aabb_hi.ptr,
        st->edge_meta.ptr,
        st->edge_v_packed.ptr,
        st->bp_cell_count.ptr,
        st->bp_large_tris.ptr,
        st->bp_large_tri_count.ptr);
  }

  kernel_nedo_scan_blocks<<<128, 256, 0, st->stream>>>(
      st->bp_cell_count.ptr, st->bp_cell_offsets.ptr, st->bp_block_sums.ptr);
  kernel_nedo_scan_block_sums<<<1, 128, 0, st->stream>>>(
      st->bp_block_sums.ptr, st->bp_cell_offsets.ptr);
  kernel_nedo_scan_add_offsets<<<128, 256, 0, st->stream>>>(
      st->bp_block_sums.ptr, st->bp_cell_offsets.ptr, st->bp_cell_cursor.ptr);

  kernel_nedo_tri_bp_scatter<<<b_e, 256, 0, st->stream>>>(num_edges,
                                                          d_inv_cell_ptr,
                                                          base_inv_cell,
                                                          st->bp_sorted_cap,
                                                          st->edge_aabb_lo.ptr,
                                                          st->edge_aabb_hi.ptr,
                                                          st->edge_meta.ptr,
                                                          st->bp_cell_cursor.ptr,
                                                          st->bp_sorted_lo.ptr,
                                                          st->bp_sorted_hi.ptr,
                                                          st->bp_sorted_meta.ptr);

  kernel_nedo_edge_bp_query_ee<SWEPT><<<b_e, 256, 0, st->stream>>>(
      num_edges,
      d_x_prev,
      d_x_curr,
      has_rest_pos ? st->rest_pos.ptr : nullptr,
      has_island_id ? st->island_id.ptr : nullptr,
      st->edge_v_packed.ptr,
      query_radius,
      collision_margin,
      allow_endpoints,
      d_inv_cell_ptr,
      base_inv_cell,
      st->bp_sorted_cap,
      st->bp_large_cap,
      st->bp_cell_offsets.ptr,
      st->bp_sorted_lo.ptr,
      st->bp_sorted_hi.ptr,
      st->bp_sorted_meta.ptr,
      st->edge_aabb_lo.ptr,
      st->edge_aabb_hi.ptr,
      st->edge_meta.ptr,
      st->bp_large_tris.ptr,
      st->bp_large_tri_count.ptr,
      st->ee_pairs.ptr,
      st->ee_count.ptr,
      (st->cons_grid_cap_hwm > 0) ? st->stitch_partner.ptr : nullptr,
      (st->cons_grid_cap_hwm > 0) ? st->constraints.ptr : nullptr,
      (st->cons_grid_cap_hwm > 0) ? st->vert_cons_offsets.ptr : nullptr,
      (st->cons_grid_cap_hwm > 0) ? st->vert_cons_indices.ptr : nullptr);
}

static void launch_nedo_gnn_pass(DeformableNedoCudaResidentState *st,
                                 const int32_t n,
                                 const DeformableCudaVec3 *d_grad_in,
                                 const int32_t swizzle_z_up,
                                 const float max_log_scale,
                                 const int32_t clamp_max_log_scale,
                                 const NedoFrameScalars *d_scalars,
                                 const float local_sign_x = 1.0f,
                                 const float local_sign_z = 1.0f,
                                 const int32_t active_only_pool = 1)
{
  const int b_v256 = (n + 255) / 256;
  /* 6 warps/block (192 threads) * (16 WMMA = 96 verts/blk, or 4 fallback = 24 verts/blk). */
  const int verts_per_block = st->use_wmma ? 96 : 24;
  const int b_warp = (n + verts_per_block - 1) / verts_per_block;

  kernel_nedo_rms_init<<<1, 128, 0, st->stream>>>(st->rms_stats.ptr, st->pool_accum.ptr);
  kernel_nedo_rms_pass1<<<b_v256, 256, 0, st->stream>>>(
      n, d_grad_in, st->pinned.ptr, swizzle_z_up, st->raw_grad_nedo.ptr, st->rms_stats.ptr);
  kernel_nedo_rms_pass2<<<b_v256, 256, 0, st->stream>>>(
      n, st->raw_grad_nedo.ptr, st->rms_stats.ptr);

  kernel_nedo_encode_96<<<b_warp, 192, 0, st->stream>>>(n,
                                                        st->raw_grad_nedo.ptr,
                                                        st->last_grad.ptr,
                                                        st->last_update.ptr,
                                                        st->pinned.ptr,
                                                        st->log_scale.ptr,
                                                        st->rms_stats.ptr,
                                                        d_scalars,
                                                        local_sign_x,
                                                        local_sign_z,
                                                        st->weights.enc0_w_T.ptr,
                                                        st->weights.enc0_b.ptr,
                                                        st->weights.enc2_w_T.ptr,
                                                        st->weights.enc2_b.ptr,
                                                        st->weights.norm1_w.ptr,
                                                        st->weights.norm1_b.ptr,
                                                        st->weights.layer_norm_eps,
                                                        st->H0.ptr,
                                                        st->V.ptr);

  kernel_nedo_graph_mlp_dir_96<<<b_warp, 192, 0, st->stream>>>(n,
                                                               st->row_ptr.ptr,
                                                               st->neighbors.ptr,
                                                               st->inv_degree.ptr,
                                                               st->H0.ptr,
                                                               st->V.ptr,
                                                               st->weights.proj_w_T.ptr,
                                                               st->weights.proj_b.ptr,
                                                               st->weights.norm2_w.ptr,
                                                               st->weights.norm2_b.ptr,
                                                               st->weights.mlp0_chunks_T.ptr,
                                                               st->weights.mlp0_b.ptr,
                                                               st->weights.mlp2_chunks_T.ptr,
                                                               st->weights.mlp2_b.ptr,
                                                               st->weights.out_norm_w.ptr,
                                                               st->weights.out_norm_b.ptr,
                                                               st->weights.dir0_w_T.ptr,
                                                               st->weights.dir0_b.ptr,
                                                               st->weights.dir2_w.ptr,
                                                               st->weights.dir2_b.ptr,
                                                               st->weights.layer_norm_eps,
                                                               st->raw_grad_nedo.ptr,
                                                               st->rms_stats.ptr,
                                                               active_only_pool,
                                                               st->pool_accum.ptr,
                                                               st->direction.ptr);

  kernel_nedo_scale_head_96<<<1, 32, 0, st->stream>>>(n,
                                                      st->pool_accum.ptr,
                                                      st->weights.scl0_w_T.ptr,
                                                      st->weights.scl0_b.ptr,
                                                      st->weights.scl2_w.ptr,
                                                      st->weights.scl2_b.ptr,
                                                      max_log_scale,
                                                      clamp_max_log_scale,
                                                      st->rms_stats.ptr,
                                                      active_only_pool,
                                                      st->log_scale.ptr);
}

/** Exact X-mirror-equivariant GNN pass: runs (+X, sz) -> dir_tmp/log_scale_tmp and
 * (-X, sz) -> direction/log_scale from identical input log_scale & RMS stats! */
static void launch_nedo_gnn_pass_sym_x(DeformableNedoCudaResidentState *st,
                                       const int32_t n,
                                       const DeformableCudaVec3 *d_grad_in,
                                       const int32_t swizzle_z_up,
                                       const float max_log_scale,
                                       const int32_t clamp_max_log_scale,
                                       const NedoFrameScalars *d_scalars,
                                       const float local_sign_z,
                                       const int32_t active_only_pool = 1)
{
  const int b_v256 = (n + 255) / 256;
  const int verts_per_block = st->use_wmma ? 96 : 24;
  const int b_warp = (n + verts_per_block - 1) / verts_per_block;

  kernel_nedo_rms_init<<<1, 128, 0, st->stream>>>(st->rms_stats.ptr, st->pool_accum.ptr);
  kernel_nedo_rms_pass1<<<b_v256, 256, 0, st->stream>>>(
      n, d_grad_in, st->pinned.ptr, swizzle_z_up, st->raw_grad_nedo.ptr, st->rms_stats.ptr);
  kernel_nedo_rms_pass2<<<b_v256, 256, 0, st->stream>>>(
      n, st->raw_grad_nedo.ptr, st->rms_stats.ptr);

  /* Pass 1: (+X, local_sign_z) -> dir_tmp, log_scale_tmp (leaves input st->log_scale intact!). */
  kernel_nedo_encode_96<<<b_warp, 192, 0, st->stream>>>(n,
                                                        st->raw_grad_nedo.ptr,
                                                        st->last_grad.ptr,
                                                        st->last_update.ptr,
                                                        st->pinned.ptr,
                                                        st->log_scale.ptr,
                                                        st->rms_stats.ptr,
                                                        d_scalars,
                                                        1.0f,
                                                        local_sign_z,
                                                        st->weights.enc0_w_T.ptr,
                                                        st->weights.enc0_b.ptr,
                                                        st->weights.enc2_w_T.ptr,
                                                        st->weights.enc2_b.ptr,
                                                        st->weights.norm1_w.ptr,
                                                        st->weights.norm1_b.ptr,
                                                        st->weights.layer_norm_eps,
                                                        st->H0.ptr,
                                                        st->V.ptr);

  kernel_nedo_graph_mlp_dir_96<<<b_warp, 192, 0, st->stream>>>(n,
                                                               st->row_ptr.ptr,
                                                               st->neighbors.ptr,
                                                               st->inv_degree.ptr,
                                                               st->H0.ptr,
                                                               st->V.ptr,
                                                               st->weights.proj_w_T.ptr,
                                                               st->weights.proj_b.ptr,
                                                               st->weights.norm2_w.ptr,
                                                               st->weights.norm2_b.ptr,
                                                               st->weights.mlp0_chunks_T.ptr,
                                                               st->weights.mlp0_b.ptr,
                                                               st->weights.mlp2_chunks_T.ptr,
                                                               st->weights.mlp2_b.ptr,
                                                               st->weights.out_norm_w.ptr,
                                                               st->weights.out_norm_b.ptr,
                                                               st->weights.dir0_w_T.ptr,
                                                               st->weights.dir0_b.ptr,
                                                               st->weights.dir2_w.ptr,
                                                               st->weights.dir2_b.ptr,
                                                               st->weights.layer_norm_eps,
                                                               st->raw_grad_nedo.ptr,
                                                               st->rms_stats.ptr,
                                                               active_only_pool,
                                                               st->pool_accum.ptr,
                                                               st->dir_tmp.ptr);

  cudaMemcpyAsync(st->log_scale_tmp.ptr,
                  st->log_scale.ptr,
                  3 * sizeof(float),
                  cudaMemcpyDeviceToDevice,
                  st->stream);
  kernel_nedo_scale_head_96<<<1, 32, 0, st->stream>>>(n,
                                                      st->pool_accum.ptr,
                                                      st->weights.scl0_w_T.ptr,
                                                      st->weights.scl0_b.ptr,
                                                      st->weights.scl2_w.ptr,
                                                      st->weights.scl2_b.ptr,
                                                      max_log_scale,
                                                      clamp_max_log_scale,
                                                      st->rms_stats.ptr,
                                                      active_only_pool,
                                                      st->log_scale_tmp.ptr);

  /* Pass 2: (-X, local_sign_z) -> direction, log_scale (resets BOTH pool_accum AND active_count!). */
  kernel_nedo_pool_reset<<<1, 128, 0, st->stream>>>(st->rms_stats.ptr, st->pool_accum.ptr);
  kernel_nedo_encode_96<<<b_warp, 192, 0, st->stream>>>(n,
                                                        st->raw_grad_nedo.ptr,
                                                        st->last_grad.ptr,
                                                        st->last_update.ptr,
                                                        st->pinned.ptr,
                                                        st->log_scale.ptr,
                                                        st->rms_stats.ptr,
                                                        d_scalars,
                                                        -1.0f,
                                                        local_sign_z,
                                                        st->weights.enc0_w_T.ptr,
                                                        st->weights.enc0_b.ptr,
                                                        st->weights.enc2_w_T.ptr,
                                                        st->weights.enc2_b.ptr,
                                                        st->weights.norm1_w.ptr,
                                                        st->weights.norm1_b.ptr,
                                                        st->weights.layer_norm_eps,
                                                        st->H0.ptr,
                                                        st->V.ptr);

  kernel_nedo_graph_mlp_dir_96<<<b_warp, 192, 0, st->stream>>>(n,
                                                               st->row_ptr.ptr,
                                                               st->neighbors.ptr,
                                                               st->inv_degree.ptr,
                                                               st->H0.ptr,
                                                               st->V.ptr,
                                                               st->weights.proj_w_T.ptr,
                                                               st->weights.proj_b.ptr,
                                                               st->weights.norm2_w.ptr,
                                                               st->weights.norm2_b.ptr,
                                                               st->weights.mlp0_chunks_T.ptr,
                                                               st->weights.mlp0_b.ptr,
                                                               st->weights.mlp2_chunks_T.ptr,
                                                               st->weights.mlp2_b.ptr,
                                                               st->weights.out_norm_w.ptr,
                                                               st->weights.out_norm_b.ptr,
                                                               st->weights.dir0_w_T.ptr,
                                                               st->weights.dir0_b.ptr,
                                                               st->weights.dir2_w.ptr,
                                                               st->weights.dir2_b.ptr,
                                                               st->weights.layer_norm_eps,
                                                               st->raw_grad_nedo.ptr,
                                                               st->rms_stats.ptr,
                                                               active_only_pool,
                                                               st->pool_accum.ptr,
                                                               st->direction.ptr);

  kernel_nedo_scale_head_96<<<1, 32, 0, st->stream>>>(n,
                                                      st->pool_accum.ptr,
                                                      st->weights.scl0_w_T.ptr,
                                                      st->weights.scl0_b.ptr,
                                                      st->weights.scl2_w.ptr,
                                                      st->weights.scl2_b.ptr,
                                                      max_log_scale,
                                                      clamp_max_log_scale,
                                                      st->rms_stats.ptr,
                                                      active_only_pool,
                                                      st->log_scale.ptr);
}

}  // namespace

std::shared_ptr<void> deformable_nedo_cuda_create_handle()
{
  return std::make_shared<DeformableNedoCudaResidentState>();
}

DeformableCudaStepResult deformable_nedo_cuda_step(std::shared_ptr<void> &handle,
                                                   const bool topology_dirty,
                                                   const DeformableCudaParams &params,
                                                   const DeformableNedoWeightsView &weights,
                                                   const DeformableNedoGraphView &graph,
                                                   DeformableCudaHostView &view)
{
  DeformableCudaStepResult res;
  const int32_t n = view.num_verts;
  if (n <= 0 || !view.pos || !view.vel || !view.inv_mass) {
    res.success = true;
    return res;
  }

  if (!handle) {
    handle = deformable_nedo_cuda_create_handle();
  }
  auto *st = static_cast<DeformableNedoCudaResidentState *>(handle.get());
  cudaEventRecord(st->ev_start, st->stream);

  /* 1. Upload NeDO weights (cached by version_id). */
  if (!st->weights.upload_from_view(weights, st->stream, res.error)) {
    return res;
  }

  /* 2. Upload topology / initial state when needed. */
  const bool need_upload = (!st->initialized || topology_dirty || st->num_verts != n);
  auto next_cons_cap = [](const int32_t cnt) -> int32_t {
    if (cnt <= 0) {
      return 0;
    }
    int32_t cap = 4096;
    while (cap < cnt && cap < (1 << 24)) {
      cap <<= 1;
    }
    return cap;
  };
  auto upload_cons_colors = [&]() -> bool {
    bool cok = true;
    const size_t c_cnt = size_t(std::max(view.num_constraints, 0));
    const int32_t req_cap = next_cons_cap(view.num_constraints);
    if (req_cap > st->cons_grid_cap_hwm) {
      st->cons_grid_cap_hwm = req_cap;
    }
    const size_t l_cap = size_t(std::max(st->cons_grid_cap_hwm, 4096));
    const size_t ci_cnt = size_t(std::max(view.xpbd_cons_color_indices_count, 0));
    const int32_t nc = (view.num_xpbd_cons_colors > 0 && view.xpbd_cons_color_offsets != nullptr) ?
                           view.num_xpbd_cons_colors :
                           0;
    const size_t vci_cnt = size_t(std::max(view.vert_cons_indices_count, 0));
    const size_t vco_cnt = (view.vert_cons_offsets != nullptr) ? (size_t(n) + 1) : 0;
    const bool will_realloc =
        (c_cnt > st->constraints.capacity) || (l_cap > st->L_cons.capacity) ||
        (ci_cnt > st->xpbd_cons_color_indices.capacity) ||
        (size_t(nc + 1) > st->d_xpbd_cons_color_offsets.capacity) ||
        (vco_cnt > st->vert_cons_offsets.capacity) ||
        (vci_cnt > st->vert_cons_indices.capacity);
    if (will_realloc) {
      cudaStreamSynchronize(st->stream);
    }
    if (c_cnt > 0 && view.constraints != nullptr) {
      cok &= st->constraints.upload_dynamic(view.constraints, c_cnt, st->stream);
      cok &= st->L_cons.ensure_dynamic(l_cap);
    }
    if (vco_cnt > 0) {
      cok &= st->vert_cons_offsets.upload_dynamic(view.vert_cons_offsets, vco_cnt, st->stream);
    }
    else if (st->vert_cons_offsets.ptr != nullptr && st->vert_cons_offsets.capacity >= size_t(n) + 1)
    {
      st->vert_cons_offsets.zero(size_t(n) + 1, st->stream);
    }
    if (vci_cnt > 0 && view.vert_cons_indices != nullptr) {
      cok &= st->vert_cons_indices.upload_dynamic(
          view.vert_cons_indices, std::max(vci_cnt, size_t(0)), st->stream);
    }
    if (ci_cnt > 0 && view.xpbd_cons_color_indices != nullptr) {
      cok &= st->xpbd_cons_color_indices.upload_dynamic(
          view.xpbd_cons_color_indices, ci_cnt, st->stream);
    }
    st->num_xpbd_cons_colors = nc;
    st->max_xpbd_cons_batch = 0;
    if (nc > 0) {
      cok &= st->d_xpbd_cons_color_offsets.upload_dynamic(
          view.xpbd_cons_color_offsets, size_t(nc + 1), st->stream);
      st->h_xpbd_cons_color_offsets.assign(view.xpbd_cons_color_offsets,
                                           view.xpbd_cons_color_offsets + nc + 1);
      int32_t max_b = 0;
      for (int32_t c = 0; c < nc; ++c) {
        max_b = std::max(max_b, view.xpbd_cons_color_offsets[c + 1] - view.xpbd_cons_color_offsets[c]);
      }
      st->max_xpbd_cons_batch = max_b;
    }
    else {
      st->h_xpbd_cons_color_offsets.clear();
    }
    cok &= st->d_num_cons_colors.ensure(1);
    if (st->d_num_cons_colors.ptr != nullptr) {
      kernel_nedo_set_i32<<<1, 1, 0, st->stream>>>(st->d_num_cons_colors.ptr, nc);
    }
    st->cons_topo_version++;
    st->has_breakable_cons = false;
    if (view.num_constraints > 0 && view.constraints != nullptr) {
      for (int32_t ci = 0; ci < view.num_constraints; ++ci) {
        const DeformableCudaConstraint &cc = view.constraints[ci];
        if ((cc.flags & 2) != 0) {
          st->has_breakable_cons = true;
        }
        if (cc.v1 >= 0) {
          st->has_bilateral_cons = true;
        }
      }
      if (st->has_breakable_cons) {
        st->h_constraints.ensure(size_t(view.num_constraints));
      }
    }
    return cok;
  };

  auto refresh_cloth_aero_tris_flag = [&]() {
    st->has_cloth_aero_tris = false;
    if (view.num_tris > 0 && view.tris != nullptr) {
      for (int32_t ti = 0; ti < view.num_tris; ++ti) {
        if ((view.tris[ti].flags & 3) == 0) {
          st->has_cloth_aero_tris = true;
          break;
        }
      }
    }
  };

  auto refresh_balloon_flags = [&]() {
    st->is_balloon_flag.ensure(size_t(n));
    st->is_balloon_flag.zero(size_t(n), st->stream);
    if (view.num_balloons > 0 && st->balloons.ptr != nullptr) {
      kernel_nedo_mark_balloons<<<view.num_balloons, 256, 0, st->stream>>>(
          view.num_balloons, n, st->balloons.ptr, st->is_balloon_flag.ptr);
    }
  };

  bool live_topo_mutated_this_frame = false;

  if (need_upload) {
    /* Distinguish live tearing vertex splits (n >= old_n mid-simulation) from fresh resets:
     * NEVER reset learned `log_scale` or existing vertices' GNN history on tearing splits! */
    const bool preserve_history = (st->initialized && n >= st->num_verts &&
                                   params.sim_time > params.delta_time * 0.5f);
    const size_t old_n = preserve_history ? size_t(st->num_verts) : 0;
    if (preserve_history) {
      live_topo_mutated_this_frame = true;
    }
    else {
      st->had_live_topo_change = false;
      st->padded_tear_graph_ready = false;
      st->topo_stable_frames = 0;
      st->cons_grid_cap_hwm = 0;
      st->has_bilateral_cons = false;
      st->edge_color_slots_hwm = 0;
      st->bend_color_slots_hwm = 0;
      st->collider_sides_initialized = false;
    }

    if (!preserve_history) {
      cudaStreamSynchronize(st->stream);
      st->invalidate_graphs();
    }
    else if (size_t(n) > st->pos.capacity ||
             (view.num_rods > 0 && size_t(view.num_rods) > st->rods.capacity) ||
             (view.num_xpbd_edges > 0 && size_t(view.num_xpbd_edges) > st->xpbd_edges.capacity) ||
             (view.num_tris > 0 && size_t(view.num_tris) > st->tris.capacity))
    {
      cudaStreamSynchronize(st->stream);
    }

    bool ok = true;
    ok &= st->h_pos.ensure(size_t(n));
    ok &= st->h_prev_pos.ensure(size_t(n));
    ok &= st->h_vel.ensure(size_t(n));
    ok &= st->h_prev_vel.ensure(size_t(n));
    ok &= st->pos.upload(view.pos, size_t(n), st->stream);
    ok &= st->prev_pos.upload(view.prev_pos ? view.prev_pos : view.pos, size_t(n), st->stream);
    ok &= st->vel.upload(view.vel, size_t(n), st->stream);
    ok &= st->prev_vel.upload(view.prev_vel ? view.prev_vel : view.vel, size_t(n), st->stream);
    ok &= st->inv_mass.upload(view.inv_mass, size_t(n), st->stream);
    if (view.radius) {
      ok &= st->radius.upload(view.radius, size_t(n), st->stream);
    }
    if (view.damping) {
      ok &= st->damping.upload(view.damping, size_t(n), st->stream);
    }
    if (view.friction_static) {
      ok &= st->friction_static.upload(view.friction_static, size_t(n), st->stream);
    }
    if (view.friction_dynamic) {
      ok &= st->friction_dynamic.upload(view.friction_dynamic, size_t(n), st->stream);
    }
    if (view.cohesion) {
      ok &= st->cohesion.upload(view.cohesion, size_t(n), st->stream);
    }
    if (view.grain_kr) {
      ok &= st->grain_kr.upload(view.grain_kr, size_t(n), st->stream);
    }
    if (view.grain_wr) {
      ok &= st->grain_wr.upload(view.grain_wr, size_t(n), st->stream);
    }
    if (view.grain_ka) {
      ok &= st->grain_ka.upload(view.grain_ka, size_t(n), st->stream);
    }
    if (view.grain_shock_scale) {
      ok &= st->grain_shock_scale.upload(view.grain_shock_scale, size_t(n), st->stream);
    }
    if (view.collision_group) {
      ok &= st->collision_group.upload(view.collision_group, size_t(n), st->stream);
    }
    if (view.self_collide_flag) {
      ok &= st->self_collide_flag.upload(view.self_collide_flag, size_t(n), st->stream);
    }
    if (view.is_grain_flag) {
      ok &= st->is_grain_flag.upload(view.is_grain_flag, size_t(n), st->stream);
    }
    if (view.body_id) {
      ok &= st->body_id.upload(view.body_id, size_t(n), st->stream);
    }
    if (view.num_grains > 0 && view.grain_indices) {
      ok &= st->grain_indices.upload(view.grain_indices, size_t(view.num_grains), st->stream);
    }

    ok &= st->collider_inside_mask.ensure(size_t(n));
    if (view.collider_inside_mask && !view.init_collider_sides && st->collider_sides_initialized) {
      ok &= st->collider_inside_mask.upload(view.collider_inside_mask, size_t(n), st->stream);
    }
    else {
      st->collider_inside_mask.zero(size_t(n), st->stream);
    }

    ok &= st->pinned.ensure(size_t(n));
    ok &= st->pin_target_prev.ensure(size_t(n));
    ok &= st->pin_target_curr.ensure(size_t(n));
    ok &= st->pin_target_sub.ensure(size_t(n));
    ok &= st->plast_pos.ensure(size_t(n));
    ok &= st->fallback.ensure(size_t(n));
    ok &= st->in_contact.ensure(size_t(n));
    ok &= st->pressure_grad.ensure(size_t(n));
    ok &= st->x_prev.ensure(size_t(n));
    ok &= st->x_inert.ensure(size_t(n));
    ok &= st->x_ballistic.ensure(size_t(n));
    ok &= st->x_cand.ensure(size_t(n));
    ok &= st->x_prop.ensure(size_t(n));
    ok &= st->ref_pos.ensure(size_t(n));
    ok &= st->grad_bl.ensure(size_t(n));
    ok &= st->raw_grad_nedo.ensure(size_t(n));
    ok &= st->direction.ensure(size_t(n));
    ok &= st->dir_tmp.ensure(size_t(n));
    ok &= st->dat_disp.ensure(size_t(n));
    ok &= st->dat_frac.ensure(size_t(n));
    ok &= st->cheb_prev.ensure(size_t(n));
    ok &= st->cheb_curr.ensure(size_t(n));
    ok &= st->stitch_partner.ensure(size_t(n));
    ok &= st->d_cheb_base_iter.ensure(1);
    ok &= st->d_substep_t.ensure(1);

    if (preserve_history) {
      ok &= st->last_grad.resize_preserve(size_t(n), old_n, st->stream);
      ok &= st->last_update.resize_preserve(size_t(n), old_n, st->stream);
      ok &= st->log_scale.ensure(3);
      ok &= st->log_scale_tmp.ensure(3);
    }
    else {
      ok &= st->last_grad.ensure(size_t(n));
      ok &= st->last_update.ensure(size_t(n));
      ok &= st->log_scale.ensure(3);
      ok &= st->log_scale_tmp.ensure(3);
    }
    /* Pad H0 by +16 vertices so tail-warp WMMA loads from H0 (L2 n2 reuse) are always in-bounds. */
    ok &= st->H0.ensure(size_t(n + 16) * 96);
    st->H0.zero(size_t(n + 16) * 96, st->stream);
    ok &= st->V.ensure(size_t(n) * 96);
    ok &= st->pool_accum.ensure(96);
    ok &= st->rms_stats.ensure(1);

    ok &= st->row_ptr.upload(graph.row_ptr, size_t(n) + 1, st->stream);
    const int32_t nnz = (graph.row_ptr != nullptr) ? graph.row_ptr[n] : 0;
    ok &= st->neighbors.upload(graph.neighbors, size_t(nnz), st->stream);
    ok &= st->inv_degree.upload(graph.inv_degree, size_t(n), st->stream);
    if (view.rest_pos) {
      ok &= st->rest_pos.upload(view.rest_pos, size_t(n), st->stream);
    }
    if (view.island_id) {
      ok &= st->island_id.upload(view.island_id, size_t(n), st->stream);
    }
    st->num_edges = graph.num_edges;
    if (graph.num_edges > 0) {
      ok &= st->edge_v0.upload(graph.edge_v0, size_t(graph.num_edges), st->stream);
      ok &= st->edge_v1.upload(graph.edge_v1, size_t(graph.num_edges), st->stream);
      ok &= st->edge_rest_len.ensure(size_t(graph.num_edges));
      const int b_e_init = (graph.num_edges + 255) / 256;
      kernel_nedo_init_edge_rest_len<<<b_e_init, 256, 0, st->stream>>>(
          graph.num_edges,
          n,
          st->edge_v0.ptr,
          st->edge_v1.ptr,
          view.rest_pos ? st->rest_pos.ptr : st->pos.ptr,
          st->edge_rest_len.ptr);
    }
    ok &= st->edge_dx_accum.ensure(size_t(n));
    st->edge_dx_accum.zero(size_t(n), st->stream);
    ok &= st->max_pen_accum.ensure(size_t(n));
    st->max_pen_accum.zero(size_t(n), st->stream);

    if (view.num_tris > 0) {
      ok &= st->tris.upload(view.tris, size_t(view.num_tris), st->stream);
    }
    refresh_cloth_aero_tris_flag();

    /* Colored XPBD Edges. */
    st->num_xpbd_edges = (view.num_xpbd_edges > 0 && view.xpbd_edges != nullptr) ?
                             view.num_xpbd_edges :
                             0;
    st->num_xpbd_edge_colors = 0;
    st->max_xpbd_edge_batch = 0;
    if (st->num_xpbd_edges > 0) {
      ok &= st->xpbd_edges.upload(view.xpbd_edges, size_t(st->num_xpbd_edges), st->stream);
      ok &= st->L_edge.ensure(size_t(st->num_xpbd_edges) * 2);
      if (view.num_xpbd_edge_colors > 0 && view.xpbd_edge_color_offsets != nullptr) {
        st->num_xpbd_edge_colors = view.num_xpbd_edge_colors;
        ok &= st->d_xpbd_edge_color_offsets.upload_dynamic(
            view.xpbd_edge_color_offsets, size_t(view.num_xpbd_edge_colors + 1), st->stream);
        st->h_xpbd_edge_color_offsets.assign(
            view.xpbd_edge_color_offsets,
            view.xpbd_edge_color_offsets + view.num_xpbd_edge_colors + 1);
        int32_t max_b = 0;
        for (int32_t c = 0; c < view.num_xpbd_edge_colors; ++c) {
          max_b = std::max(
              max_b, view.xpbd_edge_color_offsets[c + 1] - view.xpbd_edge_color_offsets[c]);
        }
        st->max_xpbd_edge_batch = max_b;
      }
      else {
        st->h_xpbd_edge_color_offsets.clear();
      }
      ok &= st->d_num_edge_colors.ensure(1);
      if (st->d_num_edge_colors.ptr != nullptr) {
        kernel_nedo_set_i32<<<1, 1, 0, st->stream>>>(st->d_num_edge_colors.ptr,
                                                     st->num_xpbd_edge_colors);
      }
    }

    /* Colored XPBD Dihedral Bends. */
    st->num_xpbd_bends = (view.num_xpbd_bends > 0 && view.xpbd_bends != nullptr) ?
                             view.num_xpbd_bends :
                             0;
    st->num_xpbd_bend_colors = 0;
    st->max_xpbd_bend_batch = 0;
    if (st->num_xpbd_bends > 0) {
      ok &= st->xpbd_bends.upload(view.xpbd_bends, size_t(st->num_xpbd_bends), st->stream);
      ok &= st->L_bend.ensure(size_t(st->num_xpbd_bends));
      if (view.num_xpbd_bend_colors > 0 && view.xpbd_bend_color_offsets != nullptr) {
        st->num_xpbd_bend_colors = view.num_xpbd_bend_colors;
        ok &= st->d_xpbd_bend_color_offsets.upload_dynamic(
            view.xpbd_bend_color_offsets, size_t(view.num_xpbd_bend_colors + 1), st->stream);
        st->h_xpbd_bend_color_offsets.assign(
            view.xpbd_bend_color_offsets,
            view.xpbd_bend_color_offsets + view.num_xpbd_bend_colors + 1);
        int32_t max_b = 0;
        for (int32_t c = 0; c < view.num_xpbd_bend_colors; ++c) {
          max_b = std::max(
              max_b, view.xpbd_bend_color_offsets[c + 1] - view.xpbd_bend_color_offsets[c]);
        }
        st->max_xpbd_bend_batch = max_b;
      }
      else {
        st->h_xpbd_bend_color_offsets.clear();
      }
      ok &= st->d_num_bend_colors.ensure(1);
      if (st->d_num_bend_colors.ptr != nullptr) {
        kernel_nedo_set_i32<<<1, 1, 0, st->stream>>>(st->d_num_bend_colors.ptr,
                                                     st->num_xpbd_bend_colors);
      }
    }

    if (view.num_hinges > 0) {
      ok &= st->hinges.upload(view.hinges, size_t(view.num_hinges), st->stream);
    }
    if (view.num_tets > 0) {
      ok &= st->tets.upload(view.tets, size_t(view.num_tets), st->stream);
    }

    /* Colored XPBD Tets (TETARAPNORMVOL + persistent Mueller quaternions). */
    st->num_xpbd_tets = (view.num_xpbd_tets > 0 && view.xpbd_tets != nullptr) ? view.num_xpbd_tets :
                                                                                0;
    st->num_xpbd_tet_colors = 0;
    st->max_xpbd_tet_batch = 0;
    if (st->num_xpbd_tets > 0) {
      ok &= st->xpbd_tets.upload(view.xpbd_tets, size_t(st->num_xpbd_tets), st->stream);
      ok &= st->L_tet.ensure(size_t(st->num_xpbd_tets) * 2);
      ok &= st->tet_quats.ensure(size_t(st->num_xpbd_tets));
      if (view.num_xpbd_tet_colors > 0 && view.xpbd_tet_color_offsets != nullptr) {
        st->num_xpbd_tet_colors = view.num_xpbd_tet_colors;
        ok &= st->d_xpbd_tet_color_offsets.upload(
            view.xpbd_tet_color_offsets, size_t(view.num_xpbd_tet_colors + 1), st->stream);
        st->h_xpbd_tet_color_offsets.assign(
            view.xpbd_tet_color_offsets,
            view.xpbd_tet_color_offsets + view.num_xpbd_tet_colors + 1);
        int32_t max_b = 0;
        for (int32_t c = 0; c < view.num_xpbd_tet_colors; ++c) {
          max_b = std::max(
              max_b, view.xpbd_tet_color_offsets[c + 1] - view.xpbd_tet_color_offsets[c]);
        }
        st->max_xpbd_tet_batch = max_b;
      }
      else {
        st->h_xpbd_tet_color_offsets.clear();
      }
      const int b_xtet = (st->num_xpbd_tets + 255) / 256;
      kernel_nedo_xpbd_init_tet_rotations<<<b_xtet, 256, 0, st->stream>>>(
          st->num_xpbd_tets, st->xpbd_tets.ptr, st->pos.ptr, st->tet_quats.ptr);
    }

    if (view.num_balloons > 0 && view.balloons) {
      ok &= st->balloons.upload(view.balloons, size_t(view.num_balloons), st->stream);
      ok &= st->balloon_vol.ensure(size_t(view.num_balloons));
      ok &= st->balloon_denom.ensure(size_t(view.num_balloons));
      ok &= st->L_balloons.ensure(size_t(view.num_balloons));
    }
    refresh_balloon_flags();
    if (view.num_rods > 0 && view.rods) {
      ok &= st->rods.upload(view.rods, size_t(view.num_rods), st->stream);
    }
    ok &= upload_cons_colors();

    /* Compact Counting-Sort VT + EE Broadphase buffers + Grain 64^3 hash (100% lossless zero-overflow!). */
    const size_t n_tri_alloc = size_t(std::max(view.num_tris, 1));
    const size_t n_edge_alloc = size_t(std::max(st->num_edges, 1));
    const int32_t max_prim = std::max(view.num_tris, st->num_edges);
    st->bp_sorted_cap = std::max<int32_t>(max_prim * 8, 65536);
    st->bp_large_cap = std::max<int32_t>(max_prim, 1024);
    ok &= st->tri_aabb_lo.ensure(n_tri_alloc);
    ok &= st->tri_aabb_hi.ensure(n_tri_alloc);
    ok &= st->tri_meta.ensure(n_tri_alloc);
    ok &= st->tri_v_packed.ensure(n_tri_alloc);
    ok &= st->edge_aabb_lo.ensure(n_edge_alloc);
    ok &= st->edge_aabb_hi.ensure(n_edge_alloc);
    ok &= st->edge_meta.ensure(n_edge_alloc);
    ok &= st->edge_v_packed.ensure(n_edge_alloc);
    ok &= st->bp_cell_count.ensure(kTriHashSize);
    ok &= st->bp_cell_offsets.ensure(kTriHashSize + 1);
    ok &= st->bp_cell_cursor.ensure(kTriHashSize);
    ok &= st->bp_block_sums.ensure(128);
    ok &= st->bp_sorted_lo.ensure(size_t(st->bp_sorted_cap));
    ok &= st->bp_sorted_hi.ensure(size_t(st->bp_sorted_cap));
    ok &= st->bp_sorted_meta.ensure(size_t(st->bp_sorted_cap));
    ok &= st->bp_large_tris.ensure(size_t(st->bp_large_cap));
    ok &= st->bp_large_tri_count.ensure(1);
    ok &= st->bp_max_ext.ensure(1);
    ok &= st->bp_inv_cell_dev.ensure(1);

    if (view.num_grains > 0) {
      ok &= st->cell_head.ensure(kHashSize);
      ok &= st->entry_next.ensure(size_t(std::max(view.num_grains, 1)));
    }
    ok &= st->vt_pairs.ensure(kMaxVtPairs);
    ok &= st->vt_count.ensure(1);
    ok &= st->ee_pairs.ensure(kMaxEePairs);
    ok &= st->ee_count.ensure(1);
    ok &= st->contact_counter.ensure(1);
    ok &= st->needs_refresh.ensure(1);

    if (!ok) {
      res.error = "CUDA allocation/upload failed initializing NeDO solver buffers";
      return res;
    }

    /* Update multi-island flag on every topology upload (e.g. if S05 tearing splits islands!). */
    st->init_multi_island_cloth = (view.num_islands >= 2);
    /* Reset NeDO history ONLY on fresh init / frame 1 / shrink (preserve on live tear splits!). */
    if (!preserve_history) {
      cudaMemsetAsync(st->last_grad.ptr, 0, size_t(n) * sizeof(DeformableCudaVec3), st->stream);
      cudaMemsetAsync(st->last_update.ptr, 0, size_t(n) * sizeof(DeformableCudaVec3), st->stream);
      const float init_ls = std::log(std::max(weights.initial_scale, 1e-8f));
      const float h_ls[3] = {init_ls, init_ls, init_ls};
      st->log_scale.upload(h_ls, 3, st->stream);
    }
    cudaMemcpyAsync(st->plast_pos.ptr,
                    st->prev_pos.ptr,
                    size_t(n) * sizeof(DeformableCudaVec3),
                    cudaMemcpyDeviceToDevice,
                    st->stream);
    cudaMemsetAsync(st->fallback.ptr, 1, size_t(n) * sizeof(uint8_t), st->stream);
    st->in_contact.zero(size_t(n), st->stream);
    st->pressure_grad.zero(size_t(n), st->stream);

    st->num_verts = n;
    st->initialized = true;
    st->snapshot_valid = false;
    st->mass_scales_valid = false;
    st->topo_version++;
    st->balloons_version++;
  }
  else {
    if (view.state_dirty) {
      st->pos.upload(view.pos, size_t(n), st->stream);
      cudaMemcpyAsync(st->prev_pos.ptr,
                      st->pos.ptr,
                      size_t(n) * sizeof(DeformableCudaVec3),
                      cudaMemcpyDeviceToDevice,
                      st->stream);
      cudaMemcpyAsync(st->plast_pos.ptr,
                      st->pos.ptr,
                      size_t(n) * sizeof(DeformableCudaVec3),
                      cudaMemcpyDeviceToDevice,
                      st->stream);
      cudaMemsetAsync(st->fallback.ptr, 1, size_t(n) * sizeof(uint8_t), st->stream);
      if (view.vel) {
        st->vel.upload(view.vel, size_t(n), st->stream);
        cudaMemcpyAsync(st->prev_vel.ptr,
                        st->vel.ptr,
                        size_t(n) * sizeof(DeformableCudaVec3),
                        cudaMemcpyDeviceToDevice,
                        st->stream);
      }
      if (view.inv_mass) {
        st->inv_mass.upload(view.inv_mass, size_t(n), st->stream);
      }
      st->snapshot_valid = false;
      st->mass_scales_valid = false;
    }
    if (view.tris_dirty && view.num_tris > 0) {
      const int32_t max_prim = std::max(view.num_tris, st->num_edges);
      const int32_t need_cap = std::max<int32_t>(max_prim * 8, 65536);
      const int32_t need_large = std::max<int32_t>(max_prim, 1024);
      const size_t n_tri_alloc = size_t(view.num_tris);
      if (n_tri_alloc > st->tris.capacity || n_tri_alloc > st->tri_aabb_lo.capacity ||
          n_tri_alloc > st->tri_aabb_hi.capacity || n_tri_alloc > st->tri_meta.capacity ||
          n_tri_alloc > st->tri_v_packed.capacity || need_cap > st->bp_sorted_cap ||
          need_large > st->bp_large_cap)
      {
        cudaStreamSynchronize(st->stream);
        st->invalidate_graphs();
      }
      st->tris.upload(view.tris, n_tri_alloc, st->stream);
      st->tri_aabb_lo.ensure(n_tri_alloc);
      st->tri_aabb_hi.ensure(n_tri_alloc);
      st->tri_meta.ensure(n_tri_alloc);
      st->tri_v_packed.ensure(n_tri_alloc);
      if (need_cap > st->bp_sorted_cap) {
        st->bp_sorted_cap = need_cap;
        st->bp_sorted_lo.ensure(size_t(need_cap));
        st->bp_sorted_hi.ensure(size_t(need_cap));
        st->bp_sorted_meta.ensure(size_t(need_cap));
      }
      if (need_large > st->bp_large_cap) {
        st->bp_large_cap = need_large;
        st->bp_large_tris.ensure(size_t(need_large));
      }
      refresh_cloth_aero_tris_flag();
      st->snapshot_valid = false;
      st->mass_scales_valid = false;
    }
    if (view.xpbd_edges_dirty && view.num_xpbd_edges > 0 && view.xpbd_edges != nullptr) {
      live_topo_mutated_this_frame = true;
      st->num_xpbd_edges = view.num_xpbd_edges;
      st->xpbd_edges.upload(view.xpbd_edges, size_t(st->num_xpbd_edges), st->stream);
      st->L_edge.ensure(size_t(st->num_xpbd_edges) * 2);
      if (view.num_xpbd_edge_colors > 0 && view.xpbd_edge_color_offsets != nullptr) {
        st->num_xpbd_edge_colors = view.num_xpbd_edge_colors;
        st->d_xpbd_edge_color_offsets.upload_dynamic(
            view.xpbd_edge_color_offsets, size_t(view.num_xpbd_edge_colors + 1), st->stream);
        st->h_xpbd_edge_color_offsets.assign(
            view.xpbd_edge_color_offsets,
            view.xpbd_edge_color_offsets + view.num_xpbd_edge_colors + 1);
        int32_t max_b = 0;
        for (int32_t c = 0; c < view.num_xpbd_edge_colors; ++c) {
          max_b = std::max(
              max_b, view.xpbd_edge_color_offsets[c + 1] - view.xpbd_edge_color_offsets[c]);
        }
        st->max_xpbd_edge_batch = max_b;
      }
      st->d_num_edge_colors.ensure(1);
      if (st->d_num_edge_colors.ptr != nullptr) {
        kernel_nedo_set_i32<<<1, 1, 0, st->stream>>>(st->d_num_edge_colors.ptr,
                                                     st->num_xpbd_edge_colors);
      }
      st->topo_version++;
    }
    if (view.xpbd_bends_dirty && view.num_xpbd_bends > 0 && view.xpbd_bends != nullptr) {
      live_topo_mutated_this_frame = true;
      st->num_xpbd_bends = view.num_xpbd_bends;
      st->xpbd_bends.upload(view.xpbd_bends, size_t(st->num_xpbd_bends), st->stream);
      st->L_bend.ensure(size_t(st->num_xpbd_bends));
      if (view.num_xpbd_bend_colors > 0 && view.xpbd_bend_color_offsets != nullptr) {
        st->num_xpbd_bend_colors = view.num_xpbd_bend_colors;
        st->d_xpbd_bend_color_offsets.upload_dynamic(
            view.xpbd_bend_color_offsets, size_t(view.num_xpbd_bend_colors + 1), st->stream);
        st->h_xpbd_bend_color_offsets.assign(
            view.xpbd_bend_color_offsets,
            view.xpbd_bend_color_offsets + view.num_xpbd_bend_colors + 1);
        int32_t max_b = 0;
        for (int32_t c = 0; c < view.num_xpbd_bend_colors; ++c) {
          max_b = std::max(
              max_b, view.xpbd_bend_color_offsets[c + 1] - view.xpbd_bend_color_offsets[c]);
        }
        st->max_xpbd_bend_batch = max_b;
      }
      st->d_num_bend_colors.ensure(1);
      if (st->d_num_bend_colors.ptr != nullptr) {
        kernel_nedo_set_i32<<<1, 1, 0, st->stream>>>(st->d_num_bend_colors.ptr,
                                                     st->num_xpbd_bend_colors);
      }
      st->topo_version++;
    }
    if (view.hinges_dirty && view.num_hinges > 0) {
      if (size_t(view.num_hinges) > st->hinges.capacity) {
        cudaStreamSynchronize(st->stream);
        st->invalidate_graphs();
      }
      st->hinges.upload(view.hinges, size_t(view.num_hinges), st->stream);
      st->topo_version++;
    }
    if (view.balloons_dirty && view.num_balloons > 0 && view.balloons) {
      if (size_t(view.num_balloons) > st->balloons.capacity ||
          size_t(view.num_balloons) > st->L_balloons.capacity)
      {
        cudaStreamSynchronize(st->stream);
        st->invalidate_graphs();
      }
      st->balloons.upload(view.balloons, size_t(view.num_balloons), st->stream);
      st->balloon_vol.ensure(size_t(view.num_balloons));
      st->balloon_denom.ensure(size_t(view.num_balloons));
      st->L_balloons.ensure(size_t(view.num_balloons));
      refresh_balloon_flags();
      st->balloons_version++;
      st->mass_scales_valid = false;
    }
    if (view.constraints_dirty) {
      upload_cons_colors();
    }
    else if (view.constraint_targets_dirty && view.num_constraints > 0) {
      /* Compact target-only upload (matches XPBD & #39 host contract: zero full constraint repack!). */
      if (view.constraint_targets_prev && view.constraint_targets_curr) {
        const size_t nc_t = size_t(view.num_constraints);
        st->h_cons_tgt_prev.ensure(nc_t);
        st->h_cons_tgt_curr.ensure(nc_t);
        std::memcpy(st->h_cons_tgt_prev.ptr,
                    view.constraint_targets_prev,
                    nc_t * sizeof(DeformableCudaVec3));
        std::memcpy(st->h_cons_tgt_curr.ptr,
                    view.constraint_targets_curr,
                    nc_t * sizeof(DeformableCudaVec3));
        st->cons_targets_prev.upload_dynamic(st->h_cons_tgt_prev.ptr, nc_t, st->stream);
        st->cons_targets_curr.upload_dynamic(st->h_cons_tgt_curr.ptr, nc_t, st->stream);
        const DeformableCudaVec3 *d_norm = nullptr;
        if (view.constraint_targets_normal) {
          st->h_cons_tgt_norm.ensure(nc_t);
          std::memcpy(st->h_cons_tgt_norm.ptr,
                      view.constraint_targets_normal,
                      nc_t * sizeof(DeformableCudaVec3));
          st->cons_targets_normal.upload_dynamic(st->h_cons_tgt_norm.ptr, nc_t, st->stream);
          d_norm = st->cons_targets_normal.ptr;
        }
        const int b_cu = (view.num_constraints + 255) / 256;
        kernel_nedo_update_constraint_targets<<<b_cu, 256, 0, st->stream>>>(
            view.num_constraints,
            st->cons_targets_prev.ptr,
            st->cons_targets_curr.ptr,
            d_norm,
            st->constraints.ptr);
      }
      else if (view.constraints != nullptr) {
        st->constraints.upload_dynamic(view.constraints, size_t(view.num_constraints), st->stream);
      }
    }
    if (view.damping_dirty && view.damping) {
      st->damping.upload(view.damping, size_t(n), st->stream);
    }
  }

  if (live_topo_mutated_this_frame) {
    st->had_live_topo_change = true;
    st->topo_stable_frames = 0;
  }
  else {
    st->topo_stable_frames++;
  }

  /* Upload per-frame extra effector forces (Turbulence, Vortex, Radial, Drag, Custom). */
  if (view.num_extra_forces > 0 && view.extra_forces != nullptr) {
    st->extra_forces.upload_dynamic(view.extra_forces, size_t(view.num_extra_forces), st->stream);
  }

  /* 3. Upload BVH colliders, collider_pts, unpack 48B hot tris on GPU & reuse cached 64^3 3D SDF. */
  if ((view.colliders_dirty || need_upload) && view.num_collider_metas > 0 &&
      view.collider_metas != nullptr)
  {
    const size_t n_metas = size_t(view.num_collider_metas);
    const size_t n_ct = size_t(std::max(view.num_collider_tris, 0));
    const size_t n_cp = size_t(std::max(view.num_collider_pts, 0));
    const size_t n_bvh = size_t(std::max(view.num_bvh_nodes, 0));
    if (n_metas > st->collider_metas.capacity || n_ct > st->collider_tris.capacity ||
        n_cp > st->collider_pts.capacity || n_bvh > st->bvh_nodes.capacity)
    {
      cudaStreamSynchronize(st->stream);
      st->invalidate_graphs();
    }
    st->h_metas.ensure(n_metas);
    std::memcpy(st->h_metas.ptr, view.collider_metas, n_metas * sizeof(DeformableCudaColliderMeta));
    DeformableCudaColliderMeta *metas_p = st->h_metas.ptr;

    if (view.num_collider_tris > 0) {
      st->collider_tris.upload(view.collider_tris, n_ct, st->stream);
      st->col_tri_hot_curr.ensure(n_ct);
      st->col_tri_hot_prev.ensure(n_ct);
      const int b_ct = (view.num_collider_tris + 255) / 256;
      kernel_nedo_unpack_col_tris<<<b_ct, 256, 0, st->stream>>>(view.num_collider_tris,
                                                                st->collider_tris.ptr,
                                                                st->col_tri_hot_curr.ptr,
                                                                st->col_tri_hot_prev.ptr);
    }
    if (view.num_collider_pts > 0 && view.collider_pts != nullptr) {
      st->collider_pts.upload(view.collider_pts, n_cp, st->stream);
    }
    if (view.num_bvh_nodes > 0) {
      st->bvh_nodes.upload(view.bvh_nodes, n_bvh, st->stream);
    }

    std::vector<uint64_t> cur_static_hashes;
    bool any_deforming_closed = false;
    for (size_t ci = 0; ci < n_metas; ++ci) {
      const auto &m = metas_p[ci];
      if ((m.is_static || m.sdf_has_rigid_xform) && m.tri_count > 0) {
        cur_static_hashes.push_back(m.geom_hash);
      }
      else if (m.is_closed && m.tri_count >= 128) {
        any_deforming_closed = true;
      }
    }
    const bool sdf_cache_hit =
        (!any_deforming_closed && !cur_static_hashes.empty() && st->sdf_data.ptr != nullptr &&
         cur_static_hashes == st->cached_sdf_hashes &&
         cur_static_hashes.size() == st->cached_sdf_metas.size());

    if (sdf_cache_hit) {
      size_t si = 0;
      for (size_t ci = 0; ci < n_metas; ++ci) {
        auto &m = metas_p[ci];
        if ((m.is_static || m.sdf_has_rigid_xform) && m.tri_count > 0) {
          const auto &cm = st->cached_sdf_metas[si++];
          m.sdf_offset = cm.sdf_offset;
          m.sdf_nx = cm.sdf_nx;
          m.sdf_ny = cm.sdf_ny;
          m.sdf_nz = cm.sdf_nz;
          m.sdf_origin = cm.sdf_origin;
          m.sdf_inv_step = cm.sdf_inv_step;
          m.sdf_diag = cm.sdf_diag;
        }
        else {
          m.sdf_offset = -1;
          m.sdf_nx = m.sdf_ny = m.sdf_nz = 0;
        }
      }
      st->collider_metas.upload(metas_p, n_metas, st->stream);
    }
    else {
      const int32_t sdf_res = 64;
      size_t total_sdf_floats = 0;
      st->cached_sdf_hashes = cur_static_hashes;
      st->cached_sdf_metas.clear();
      for (size_t ci = 0; ci < n_metas; ++ci) {
        auto &m = metas_p[ci];
        const bool is_cached_kind = (m.is_static || m.sdf_has_rigid_xform) && m.tri_count > 0;
        const bool is_deform_kind = (!is_cached_kind && m.is_closed && m.tri_count >= 128);
        if (is_cached_kind || is_deform_kind) {
          const float ex = std::max(m.aabb_max.x - m.aabb_min.x, 1e-3f);
          const float ey = std::max(m.aabb_max.y - m.aabb_min.y, 1e-3f);
          const float ez = std::max(m.aabb_max.z - m.aabb_min.z, 1e-3f);
          const float pad = std::max(0.08f * std::max({ex, ey, ez}), 0.08f);
          m.sdf_origin = {m.aabb_min.x - pad, m.aabb_min.y - pad, m.aabb_min.z - pad};
          const float sx = ex + 2.0f * pad;
          const float sy = ey + 2.0f * pad;
          const float sz = ez + 2.0f * pad;
          const int32_t RES = is_cached_kind ? sdf_res : 48;
          m.sdf_nx = RES;
          m.sdf_ny = RES;
          m.sdf_nz = RES;
          const float dx = sx / float(RES - 1);
          const float dy = sy / float(RES - 1);
          const float dz = sz / float(RES - 1);
          m.sdf_inv_step = {1.0f / dx, 1.0f / dy, 1.0f / dz};
          m.sdf_diag = std::sqrt(dx * dx + dy * dy + dz * dz) * 1.15f;
          m.sdf_offset = int32_t(total_sdf_floats);
          total_sdf_floats += size_t(RES) * size_t(RES) * size_t(RES);
          if (is_cached_kind) {
            if (m.sdf_has_rigid_xform) {
              m.sdf_has_rigid_xform = 0;
            }
            st->cached_sdf_metas.push_back(m);
          }
        }
        else {
          m.sdf_offset = -1;
          m.sdf_nx = m.sdf_ny = m.sdf_nz = 0;
        }
      }
      st->collider_metas.upload(metas_p, n_metas, st->stream);
      if (total_sdf_floats > 0) {
        if (total_sdf_floats > st->sdf_data.capacity) {
          cudaStreamSynchronize(st->stream);
          st->invalidate_graphs();
        }
        if (st->sdf_data.ensure(total_sdf_floats)) {
          for (size_t ci = 0; ci < n_metas; ++ci) {
            const auto &m = metas_p[ci];
            if (m.sdf_offset >= 0) {
              const int32_t total_vox = m.sdf_nx * m.sdf_ny * m.sdf_nz;
              const int32_t grid_vox128 = (total_vox + 127) / 128;
              kernel_nedo_build_collider_sdf<<<grid_vox128, 128, 0, st->stream>>>(
                  m,
                  st->bvh_nodes.ptr,
                  st->col_tri_hot_curr.ptr,
                  st->col_tri_hot_prev.ptr,
                  st->collider_tris.ptr,
                  st->sdf_data.ptr);
            }
          }
        }
      }
    }
  }
  const float *sdf_ptr = (view.num_collider_metas > 0 && st->sdf_data.ptr != nullptr) ?
                             st->sdf_data.ptr :
                             nullptr;

  /* Initialize closed-collider inside/outside side bitmask strictly on simulation start/reset. */
  if (view.init_collider_sides || !st->collider_sides_initialized) {
    if (view.num_collider_metas > 0 && st->collider_metas.ptr != nullptr &&
        st->bvh_nodes.ptr != nullptr && st->col_tri_hot_curr.ptr != nullptr)
    {
      const int b_init128 = (n + 127) / 128;
      kernel_nedo_init_collider_sides<<<b_init128, 128, 0, st->stream>>>(
          n,
          view.num_collider_metas,
          st->pos.ptr,
          st->collider_metas.ptr,
          st->bvh_nodes.ptr,
          st->col_tri_hot_curr.ptr,
          st->col_tri_hot_prev.ptr,
          st->collider_tris.ptr,
          st->collider_inside_mask.ptr);
      if (view.collider_inside_mask) {
        st->collider_inside_mask.download(view.collider_inside_mask, size_t(n), st->stream);
        cudaStreamSynchronize(st->stream);
      }
    }
    else {
      st->collider_inside_mask.zero(size_t(n), st->stream);
      if (view.collider_inside_mask) {
        std::fill(view.collider_inside_mask, view.collider_inside_mask + n, 0u);
      }
    }
    st->collider_sides_initialized = true;
  }

  /* 4. Substep Discipline & Cached Mass Scales (recomputed ONLY on topology/state/tris/balloon change!). */
  bool has_animated_collider = false;
  bool any_collider_bounce = false;
  for (int32_t ci = 0; ci < view.num_collider_metas; ++ci) {
    if (view.collider_metas[ci].is_static == 0) {
      has_animated_collider = true;
    }
    if (view.collider_metas[ci].bounce > 1e-4f) {
      any_collider_bounce = true;
    }
  }
  /* Multi-body safe: real cloth exists whenever non-collision-only cloth tris exist (even if
   * softbody tets or grains coexist in the same scene!). */
  const bool is_cloth_shell = (st->has_cloth_aero_tris && view.num_balloons == 0 &&
                               st->num_edges > 0);
  const bool use_self_col = (params.enable_self_collision != 0 && view.num_tris > 0 &&
                             !(view.num_tets > 0 && !st->has_cloth_aero_tris && view.num_islands <= 1) &&
                             !(view.num_balloons > 0 && view.num_islands <= 1));
  const bool use_ee_self_col = (use_self_col && st->num_edges > 0);
  int32_t substeps = std::max(params.substeps, 1);
  if (params.nedo_enforce_min_rate != 0) {
    const float target_dt = 1.0f / 96.0f;
    const int32_t min_substeps = std::max(
        1, std::min(4, int32_t(std::ceil(params.delta_time / target_dt))));
    substeps = std::max(substeps, min_substeps);
  }
  else if (substeps == 1) {
    const bool multi_island_cloth_stack = (is_cloth_shell && use_self_col &&
                                           st->init_multi_island_cloth &&
                                           view.num_collider_metas > 0);
    if (has_animated_collider || multi_island_cloth_stack) {
      substeps = 2;
    }
  }
  const float h = params.delta_time / float(substeps);
  const float inv_h = 1.0f / std::max(h, 1e-7f);
  const float inv_h2 = inv_h * inv_h;
  const int32_t iters = std::clamp(params.nedo_iterations, 1, 64);
  const bool use_dat = (params.nedo_enable_dat != 0);
  const bool use_grains = (params.enable_self_collision != 0 && view.num_grains > 0 &&
                           view.grain_indices != nullptr);
  const bool is_pure_grains = (use_grains && view.num_tris == 0 && view.num_tets == 0 &&
                               view.num_rods == 0);
  const int32_t eff_gnn_iters = (!is_pure_grains && substeps == 1) ? std::min(iters, 2) : 1;
  /* Match XPBD BDF1 inertia on cloth shells (`!is_cloth_shell`) so BDF2's 1.5x elastic wave
   * amplification never fights BDF1 XPBD/Chebyshev on hanging curtains (S01/S03/S04/S05)! */
  const int32_t use_bdf2 =
      (params.second_order_integration != 0 && !use_grains && view.num_balloons == 0 &&
       !is_cloth_shell) ?
          1 :
          0;
  const float eff_qr = std::clamp(params.nedo_query_radius, 0.015f, 0.025f);
  const float broadphase_qr = std::max(
      eff_qr, 2.0f * std::max(view.max_surface_radius, 0.005f) + params.collision_margin + 0.008f);
  const float dat_gamma = std::clamp(params.nedo_dat_gamma, 0.1f, 0.99f);
  const float grain_step_cap = (use_grains && view.max_grain_radius > 0.0f) ?
                                   std::max(0.50f * view.max_grain_radius, 0.005f) :
                                   1e9f;
  const float trust_radius = std::min(0.5f * dat_gamma * eff_qr, grain_step_cap);
  const float dat_trust_radius = std::min(0.5f * dat_gamma * broadphase_qr, grain_step_cap);
  const float max_log_scale = std::log(trust_radius);
  const float inv_grain_cell = 1.0f / std::max(view.grain_cell_size, 0.01f);
  const float friction_eps = 0.01f * h;

  if (!st->mass_scales_valid) {
    float bal_ms = 0.0f;
    if (view.num_balloons > 0 && view.balloons != nullptr && view.inv_mass != nullptr) {
      double bal_mass_sum = 0.0;
      for (int32_t bi = 0; bi < view.num_balloons; ++bi) {
        const DeformableCudaBalloon &bal = view.balloons[bi];
        const int32_t v_end = std::min(bal.vert_offset + bal.vert_count, n);
        for (int32_t vi = std::max(bal.vert_offset, 0); vi < v_end; ++vi) {
          if (view.inv_mass[vi] > 1e-12f) {
            bal_mass_sum += 1.0 / double(view.inv_mass[vi]);
          }
        }
      }
      const double avg_bal_mass = bal_mass_sum / double(view.num_balloons);
      bal_ms = float(std::clamp(avg_bal_mass / 0.50, 1e-5, 100.0));
    }
    float cloth_ms = 1.0f;
    if (bal_ms > 0.0f) {
      cloth_ms = bal_ms;
    }
    else if (view.num_tris > 0 && view.num_tets == 0 && view.tris != nullptr &&
             view.inv_mass != nullptr)
    {
      double total_area = 0.0;
      double total_mass = 0.0;
      std::vector<uint8_t> seen_v(size_t(n), 0);
      for (int32_t ti = 0; ti < view.num_tris; ++ti) {
        const DeformableCudaClothTri &tr = view.tris[ti];
        if ((tr.flags & 3) != 0) {
          continue;
        }
        total_area += double(tr.rest_area);
        const int32_t vs[3] = {tr.v0, tr.v1, tr.v2};
        for (int k = 0; k < 3; ++k) {
          const int32_t vi = vs[k];
          if (vi >= 0 && vi < n && !seen_v[vi]) {
            seen_v[vi] = 1;
            if (view.inv_mass[vi] > 1e-12f) {
              total_mass += 1.0 / double(view.inv_mass[vi]);
            }
          }
        }
      }
      if (total_area > 1e-6 && total_mass > 1e-9) {
        const double avg_areal_mass = total_mass / total_area;
        cloth_ms = float(std::clamp(avg_areal_mass / 0.15, 1e-4, 100.0));
      }
    }
    float rod_ms = 1.0f;
    if (view.num_rods > 0 && view.rods != nullptr && view.inv_mass != nullptr) {
      double rod_mass_sum = 0.0;
      int32_t rod_free_cnt = 0;
      for (int32_t ri = 0; ri < view.num_rods; ++ri) {
        const int32_t v1 = view.rods[ri].v1;
        if (v1 >= 0 && v1 < n && view.inv_mass[v1] > 1e-12f) {
          rod_mass_sum += 1.0 / double(view.inv_mass[v1]);
          rod_free_cnt++;
        }
      }
      if (rod_free_cnt > 0) {
        const double avg_rod_m = rod_mass_sum / double(rod_free_cnt);
        rod_ms = float(std::clamp(avg_rod_m / 0.0005, 0.05, 500.0));
      }
    }
    st->cached_bal_mass_scale = bal_ms;
    st->cached_cloth_mass_scale = cloth_ms;
    st->cached_rod_mass_scale = rod_ms;
    st->mass_scales_valid = true;
  }
  const float bal_mass_scale = st->cached_bal_mass_scale;
  const float mass_scale_cloth = st->cached_cloth_mass_scale;
  const float rod_mass_scale = st->cached_rod_mass_scale;

  const float k_body = std::clamp(params.contact_stiffness * 0.04f, 1000.0f, 2500.0f) *
                       mass_scale_cloth;
  const float k_cloth = std::clamp(params.contact_stiffness * 0.015f, 300.0f, 800.0f) *
                        mass_scale_cloth;
  const float res_cond = (n > 6000) ? std::sqrt(6000.0f / float(n)) : 1.0f;
  const float cloth_stiff_scale = (view.num_balloons > 0) ? 0.0022f : (0.010f * res_cond);
  const int32_t absorb_col_catapult = (has_animated_collider || use_grains) ? 1 : 0;
  const float min_base_damping = 0.0f;

  /* Tight compact counting-sort broadphase base cell size (<=2x2x2 cells/tri, 0 overflow!). */
  const float verlet_qr =
      (is_cloth_shell && st->init_multi_island_cloth) ?
          std::max(2.0f * std::max(view.max_surface_radius, 0.004f) + params.collision_margin +
                       0.005f,
                   0.018f) :
          std::max(2.0f * std::max(view.max_surface_radius, 0.004f) + params.collision_margin +
                       0.006f,
                   0.018f);
  const float bp_cell_size = std::max({2.0f * verlet_qr, view.tri_cell_size * 1.15f, 0.036f});
  const float bp_inv_cell = 1.0f / bp_cell_size;

  const int b_v = (n + 255) / 256;
  const int b_v128 = (n + 127) / 128;
  const int b_tri = (view.num_tris > 0) ? ((view.num_tris + 255) / 256) : 0;
  const int b_tri128 = (view.num_tris > 0) ? ((view.num_tris + 127) / 128) : 0;
  const int b_hg = (view.num_hinges > 0) ? ((view.num_hinges + 255) / 256) : 0;
  const int b_tet = (view.num_tets > 0) ? ((view.num_tets + 255) / 256) : 0;
  const int b_rod = (view.num_rods > 0) ? ((view.num_rods + 255) / 256) : 0;
  const int b_gr = (view.num_grains > 0) ? ((view.num_grains + 255) / 256) : 0;
  const int pair_grid = 512;

  const bool prof_enabled = (std::getenv("VELLUM_PROFILE") != nullptr);
  const bool prof_detail = (std::getenv("VELLUM_PROF_DETAIL") != nullptr);
  enum ProfCat { PROF_BP = 0, PROF_FEM = 1, PROF_GNN = 2, PROF_COL = 3, PROF_DAT = 4, PROF_NUM = 5 };
  struct ProfSpan {
    ProfCat cat;
    cudaEvent_t a;
    cudaEvent_t b;
  };
  std::vector<ProfSpan> prof_spans;
  if (prof_detail) {
    prof_spans.reserve(size_t(substeps) * size_t(iters) * 5 + 16);
  }
  auto prof_begin = [&](cudaEvent_t &ev_a) {
    if (prof_detail) {
      cudaEventCreate(&ev_a);
      cudaEventRecord(ev_a, st->stream);
    }
  };
  auto prof_end = [&](const ProfCat cat, cudaEvent_t ev_a) {
    if (prof_detail) {
      cudaEvent_t ev_b = nullptr;
      cudaEventCreate(&ev_b);
      cudaEventRecord(ev_b, st->stream);
      prof_spans.push_back({cat, ev_a, ev_b});
    }
  };

  const bool use_colored_edges = (st->num_xpbd_edges > 0 && st->xpbd_edges.ptr != nullptr &&
                                  st->num_xpbd_edge_colors > 0 &&
                                  st->d_xpbd_edge_color_offsets.ptr != nullptr &&
                                  !st->h_xpbd_edge_color_offsets.empty());
  const bool use_colored_bends = (st->num_xpbd_bends > 0 && st->xpbd_bends.ptr != nullptr &&
                                  st->num_xpbd_bend_colors > 0 &&
                                  st->d_xpbd_bend_color_offsets.ptr != nullptr &&
                                  !st->h_xpbd_bend_color_offsets.empty());
  const bool use_colored_tets = (st->num_xpbd_tets > 0 && st->xpbd_tets.ptr != nullptr &&
                                 st->num_xpbd_tet_colors > 0 &&
                                 st->d_xpbd_tet_color_offsets.ptr != nullptr &&
                                 !st->h_xpbd_tet_color_offsets.empty());
  /* Keep S10 bilateral constraint graph key 100% invariant across add/remove/0-count transitions! */
  const bool have_cons_buffers = (st->cons_grid_cap_hwm > 0 && st->constraints.ptr != nullptr &&
                                  st->L_cons.ptr != nullptr);
  const bool use_colored_cons =
      (have_cons_buffers && st->xpbd_cons_color_indices.ptr != nullptr &&
       st->d_xpbd_cons_color_offsets.ptr != nullptr && st->d_num_cons_colors.ptr != nullptr &&
       (st->num_xpbd_cons_colors > 0 || view.num_constraints == 0));
  const bool has_mesh_colliders = (view.num_collider_metas > 0);
  const bool has_colliders_or_ground = (view.num_collider_metas > 0 || params.ground_plane != 0);
  const bool has_cloth_aero = (st->has_cloth_aero_tris &&
                               (params.air_drag > 0.0f || params.air_lift > 0.0f));
  const bool has_rod_aero = (b_rod > 0 && params.air_drag > 0.0f);
  const float balloon_rolling_damp = (view.num_balloons > 0) ? 0.25f : 0.0f;
  const float inv_substeps = 1.0f / float(substeps);

  const bool fuse_edge_colors =
      (use_colored_edges && st->num_xpbd_edge_colors > 1 && st->num_xpbd_edge_colors <= 128 &&
       ((st->num_xpbd_edges <= 8192 && st->max_xpbd_edge_batch <= 1024) ||
        st->max_xpbd_edge_batch <= 256));
  const bool use_jacobi_bend = (use_colored_bends && st->num_xpbd_bend_colors > 64);
  const bool fuse_bend_colors = (use_colored_bends && !use_jacobi_bend &&
                                 st->num_xpbd_bend_colors > 1 &&
                                 st->num_xpbd_bend_colors <= 128 &&
                                 st->max_xpbd_bend_batch <= 256);
  const bool fuse_cons_colors = (use_colored_cons && st->num_xpbd_cons_colors <= 128 &&
                                 st->max_xpbd_cons_batch <= 4096 &&
                                 st->d_num_cons_colors.ptr != nullptr);
  const bool fuse_tet_colors = (use_colored_tets && st->num_xpbd_tet_colors > 1 &&
                                st->num_xpbd_tet_colors <= 128 &&
                                st->max_xpbd_tet_batch <= 128);

  /* Fixed-topology padded color slots on live tearing (S05): keeps graph node count 100% constant
   * across tear frames so 0.2ms cudaGraphExecUpdate hits every single tear frame! */
  const bool use_padded_tear_colors =
      (st->had_live_topo_change && st->d_num_edge_colors.ptr != nullptr &&
       (!use_colored_bends || st->d_num_bend_colors.ptr != nullptr));
  if (use_padded_tear_colors) {
    if (st->num_xpbd_edge_colors > st->edge_color_slots_hwm) {
      st->edge_color_slots_hwm = std::max(st->num_xpbd_edge_colors + 8, 16);
      st->padded_tear_graph_ready = false;
    }
    if (st->num_xpbd_bend_colors > st->bend_color_slots_hwm) {
      st->bend_color_slots_hwm = std::max(st->num_xpbd_bend_colors + 12, 32);
      st->padded_tear_graph_ready = false;
    }
  }
  const int32_t edge_color_slots =
      use_padded_tear_colors ? st->edge_color_slots_hwm : st->num_xpbd_edge_colors;
  const int32_t bend_color_slots =
      use_padded_tear_colors ? st->bend_color_slots_hwm : st->num_xpbd_bend_colors;
  const size_t n_graph_copy =
      use_padded_tear_colors ?
          std::min({st->x_cand.capacity,
                    st->x_prop.capacity,
                    st->ref_pos.capacity,
                    st->edge_dx_accum.capacity,
                    st->max_pen_accum.capacity,
                    st->cheb_prev.capacity}) :
          size_t(n);
  const size_t l_edge_zero_cnt =
      use_padded_tear_colors ? st->L_edge.capacity : (size_t(st->num_xpbd_edges) * 2);
  const size_t l_bend_zero_cnt =
      use_padded_tear_colors ? st->L_bend.capacity : size_t(st->num_xpbd_bends);

  const int32_t cons_grid_cap =
      have_cons_buffers ? (fuse_cons_colors ? st->cons_grid_cap_hwm : view.num_constraints) : 0;
  if (cons_grid_cap > 0 && st->L_cons.capacity < size_t(cons_grid_cap)) {
    cudaStreamSynchronize(st->stream);
    st->invalidate_graphs();
    st->L_cons.ensure_dynamic(size_t(cons_grid_cap));
  }
  const int b_con_cap = (cons_grid_cap > 0) ? ((cons_grid_cap + 255) / 256) : 0;

  /* 5. Update per-frame dynamic scalars via tiny 64B pinned async H2D BEFORE whole-frame graph! */
  NedoFrameScalars &fs = st->h_frame_scalars.ptr[0];
  fs.sim_time = params.sim_time;
  /* Fixed sign_xz_base = +1.0: NEVER alternate sign across frames (eliminates Nyquist jitter!). */
  fs.sign_xz_base = 1.0f;
  fs.num_constraints = view.num_constraints;
  fs.num_extra_forces = (view.num_extra_forces > 0 && view.extra_forces != nullptr) ?
                            view.num_extra_forces :
                            0;
  fs.substep_counter_start = params.substep_counter_start;
  fs.gravity = params.gravity;
  fs.wind_velocity = params.wind_velocity;
  fs.custom_force = params.custom_force;
  cudaMemcpyAsync(st->d_frame_scalars.ptr,
                  st->h_frame_scalars.ptr,
                  sizeof(NedoFrameScalars),
                  cudaMemcpyHostToDevice,
                  st->stream);

  const int32_t eff_smooth_iters = std::clamp(params.smoothing_iterations, 2, 10);
  /* Cap post-GNN cloth Jacobi smoothing cleanly (<=2-3 passes) so fine neural wrinkles aren't
   * ironed out and sharp 1-hop folds aren't dragged through adjacent faces! */
  const int32_t cloth_smooth_iters =
      (params.smoothing_iterations <= 0) ?
          0 :
          std::min(params.smoothing_iterations, use_self_col ? 2 : 3);
  /* Run the 2D-cloth-trained NeDO GNN on cloth, hair, and grains; bypass cloth-GNN perturbation on
   * 3D volumetric tet softbodies (S06) and 64-degree UV-sphere pressurized balloons (S07) where
   * neural steps double-inflate poles or shove coarse tets across sharp bars! */
  const bool run_gnn_pass = (view.num_balloons == 0 && !use_colored_tets);
  /* Always honor full user-requested iteration count as Symmetric-GS Chebyshev macro steps
   * (matches XPBD `eff_iters = 60` -> 20 SGS iters/chunk on S04, 15/chunk on S01/S03/S05 so
   * 100-row 10k cloth converges tightly without sagging under moving colliders!).
   * Disable Chebyshev ONLY on high-substep vertex-to-vertex bilateral stitch cloth (S10 Zipper:
   * substeps >= 4 with v1 >= 0 stitches, running 240 alternating GS iters/frame). */
  const bool use_cloth_cheb = !(substeps >= 4 && st->has_bilateral_cons);
  const int32_t cloth_total_iters = std::max(params.iterations, 60);
  const int32_t cloth_num_chunks =
      (is_cloth_shell && use_colored_edges) ?
          ((has_mesh_colliders || use_self_col) ?
               ((substeps == 1) ? (use_self_col ? 10 : 4) : 3) :
               1) :
          0;
  const int32_t cloth_sgs_iters = cloth_total_iters;
  const int32_t min_cloth_cheb_chunk = (substeps == 1 && use_self_col) ? 6 : 15;
  const int32_t cloth_chunk_iters =
      (cloth_num_chunks > 0) ?
          (use_cloth_cheb ?
               std::max((cloth_sgs_iters + cloth_num_chunks - 1) / cloth_num_chunks,
                        min_cloth_cheb_chunk) :
               std::max((cloth_total_iters + cloth_num_chunks - 1) / cloth_num_chunks, 20)) :
          0;
  /* Double L1-hot single-CTA symmetric TetARAP sweeps on volumetric softbodies (matches XPBD
   * `avbd_tet_sweeps = 2`: V/V0 >= 0.985 and crisp impact resistance against bars on S06!). */
  const int32_t tet_total_iters = std::max(params.iterations * 2, 160);
  const int32_t tet_num_chunks = use_colored_tets ? 4 : 0;
  const int32_t tet_chunk_iters =
      (tet_num_chunks > 0) ? std::max((tet_total_iters + tet_num_chunks - 1) / tet_num_chunks, 40) :
                             0;
  const bool use_graphed_balloon = (view.num_balloons > 0 && view.balloons != nullptr &&
                                    view.num_tris > 0 && use_colored_edges);
  const int32_t bal_total_iters = std::max(params.iterations, 60);
  const int32_t bal_num_chunks = use_graphed_balloon ? ((substeps == 1) ? 4 : 3) : 0;
  const int32_t bal_chunk_iters =
      (bal_num_chunks > 0) ? std::max((bal_total_iters + bal_num_chunks - 1) / bal_num_chunks, 10) :
                             0;
  const bool use_graphed_hair = (b_rod > 0 && use_colored_edges && !is_cloth_shell &&
                                 view.num_balloons == 0 && !use_colored_tets);
  const int32_t hair_total_iters = std::max(params.iterations, 60);
  const int32_t hair_num_chunks = use_graphed_hair ? (has_mesh_colliders ? 4 : 2) : 0;
  const int32_t hair_chunk_iters =
      (hair_num_chunks > 0) ?
          std::max((hair_total_iters + hair_num_chunks - 1) / hair_num_chunks, 10) :
          0;
  const int32_t grain_passes = std::max(params.iterations, 80);

  auto run_project_colliders = [&](float4 *d_target_pos,
                                   const float t_sub_val,
                                   const int32_t absorb_cat,
                                   const int32_t apply_fric,
                                   const float roll_damp) {
    if (!has_colliders_or_ground) {
      return;
    }
    kernel_nedo_project_colliders<<<b_v128, 128, 0, st->stream>>>(
        n,
        view.is_grain_flag ? st->is_grain_flag.ptr : nullptr,
        (view.num_balloons > 0) ? st->is_balloon_flag.ptr : nullptr,
        st->collider_inside_mask.ptr,
        view.friction_static ? st->friction_static.ptr : nullptr,
        view.friction_dynamic ? st->friction_dynamic.ptr : nullptr,
        st->x_ballistic.ptr,
        st->x_prev.ptr,
        d_target_pos,
        view.num_collider_metas,
        st->collider_metas.ptr,
        st->bvh_nodes.ptr,
        st->col_tri_hot_curr.ptr,
        st->col_tri_hot_prev.ptr,
        st->collider_tris.ptr,
        sdf_ptr,
        st->d_frame_scalars.ptr,
        t_sub_val,
        inv_substeps,
        h * h,
        k_body,
        params.collision_margin,
        params.ground_plane,
        params.ground_height,
        params.ground_friction,
        params.static_threshold,
        params.dynamic_scale,
        absorb_cat,
        apply_fric,
        roll_damp,
        st->in_contact.ptr);
  };

  auto run_project_cloth_tris_colliders = [&](const float t_sub_val) {
    if (b_tri128 == 0 || view.num_collider_metas <= 0) {
      return;
    }
    cudaMemsetAsync(st->edge_dx_accum.ptr, 0, n_graph_copy * sizeof(float4), st->stream);
    cudaMemsetAsync(st->max_pen_accum.ptr, 0, n_graph_copy * sizeof(float), st->stream);
    kernel_nedo_project_cloth_tris_colliders<<<b_tri128, 128, 0, st->stream>>>(
        view.num_tris,
        t_sub_val,
        inv_substeps,
        params.collision_margin,
        params.static_threshold,
        params.dynamic_scale,
        view.num_collider_metas,
        st->collider_metas.ptr,
        st->bvh_nodes.ptr,
        st->col_tri_hot_curr.ptr,
        st->col_tri_hot_prev.ptr,
        st->collider_tris.ptr,
        sdf_ptr,
        st->tris.ptr,
        st->x_cand.ptr,
        st->x_prev.ptr,
        st->edge_dx_accum.ptr,
        st->max_pen_accum.ptr,
        st->in_contact.ptr);
    kernel_nedo_apply_contact_dx<<<b_v, 256, 0, st->stream>>>(
        n, st->x_cand.ptr, st->edge_dx_accum.ptr, st->max_pen_accum.ptr, 0.12f);
  };

  auto run_project_collider_pts_tris = [&](const float t_sub_val) {
    if (view.num_collider_pts <= 0 || st->collider_pts.ptr == nullptr || view.num_tris <= 0) {
      return;
    }
    launch_nedo_build_tri_grid_only(
        st, view.num_tris, bp_cell_size, st->x_cand.ptr, view.island_id != nullptr);
    cudaMemsetAsync(st->edge_dx_accum.ptr, 0, n_graph_copy * sizeof(float4), st->stream);
    cudaMemsetAsync(st->max_pen_accum.ptr, 0, n_graph_copy * sizeof(float), st->stream);
    kernel_nedo_project_collider_pts_tris<<<view.num_collider_pts, 64, 0, st->stream>>>(
        view.num_collider_pts,
        t_sub_val,
        inv_substeps,
        params.collision_margin,
        params.static_threshold,
        params.dynamic_scale,
        nullptr,
        bp_inv_cell,
        st->bp_sorted_cap,
        st->bp_large_cap,
        st->collider_pts.ptr,
        st->tris.ptr,
        st->bp_cell_offsets.ptr,
        st->bp_sorted_lo.ptr,
        st->bp_sorted_hi.ptr,
        st->bp_sorted_meta.ptr,
        st->tri_aabb_lo.ptr,
        st->tri_aabb_hi.ptr,
        st->tri_v_packed.ptr,
        st->bp_large_tris.ptr,
        st->bp_large_tri_count.ptr,
        st->x_cand.ptr,
        st->x_prev.ptr,
        st->edge_dx_accum.ptr,
        st->max_pen_accum.ptr,
        st->in_contact.ptr);
    kernel_nedo_apply_contact_dx<<<b_v, 256, 0, st->stream>>>(
        n, st->x_cand.ptr, st->edge_dx_accum.ptr, st->max_pen_accum.ptr, 0.12f);
  };

  auto run_jacobi_smooth = [&](const int32_t smooth_passes) {
    if (smooth_passes <= 0 || (!use_colored_edges && !use_colored_cons)) {
      return;
    }
    const int g_e_all = (st->num_xpbd_edges > 0) ? ((st->num_xpbd_edges + 255) / 256) : 0;
    cudaMemsetAsync(st->edge_dx_accum.ptr, 0, n_graph_copy * sizeof(float4), st->stream);
    for (int32_t sp = 0; sp < smooth_passes; ++sp) {
      if (use_colored_edges && g_e_all > 0) {
        kernel_nedo_xpbd_distance_jacobi<<<g_e_all, 256, 0, st->stream>>>(
            st->num_xpbd_edges,
            h,
            st->xpbd_edges.ptr,
            st->L_edge.ptr,
            st->x_cand.ptr,
            st->x_prev.ptr,
            st->edge_dx_accum.ptr);
      }
      if (use_colored_cons && b_con_cap > 0) {
        kernel_nedo_xpbd_bilateral_jacobi<<<b_con_cap, 256, 0, st->stream>>>(
            st->d_frame_scalars.ptr,
            h,
            st->d_substep_t.ptr,
            st->constraints.ptr,
            st->L_cons.ptr,
            st->x_cand.ptr,
            st->x_prev.ptr,
            st->edge_dx_accum.ptr);
      }
      kernel_nedo_apply_jacobi_smooth_dx<<<b_v, 256, 0, st->stream>>>(
          n, st->x_cand.ptr, st->edge_dx_accum.ptr);
    }
  };

  /* Adaptive c_block (64/128/256) eliminates SM wave starvation on 20-SM Ada GPUs! */
  auto pick_c_block = [](const int32_t c_count) -> int {
    return (c_count <= 20 * 64) ? 64 : ((c_count <= 20 * 128) ? 128 : 256);
  };

  auto emit_colored_edge_pass = [&](const bool reverse_order = false) {
    if (!use_colored_edges) {
      return;
    }
    if (fuse_edge_colors) {
      kernel_nedo_xpbd_distance_fused_colors<<<1, 512, 0, st->stream>>>(
          st->num_xpbd_edge_colors,
          st->d_xpbd_edge_color_offsets.ptr,
          h,
          st->xpbd_edges.ptr,
          st->L_edge.ptr,
          st->x_cand.ptr,
          st->x_prev.ptr,
          reverse_order ? 1 : 0);
    }
    else if (use_padded_tear_colors) {
      for (int32_t ci = 0; ci < edge_color_slots; ++ci) {
        const int32_t c = reverse_order ? (edge_color_slots - 1 - ci) : ci;
        const int32_t c_count = (c < st->num_xpbd_edge_colors) ?
                                    (st->h_xpbd_edge_color_offsets[size_t(c + 1)] -
                                     st->h_xpbd_edge_color_offsets[size_t(c)]) :
                                    0;
        const int g_c = (c_count > 0) ? ((c_count + 127) / 128) : 1;
        kernel_nedo_xpbd_distance_color_dev<<<g_c, 128, 0, st->stream>>>(
            c,
            st->d_num_edge_colors.ptr,
            st->d_xpbd_edge_color_offsets.ptr,
            h,
            st->xpbd_edges.ptr,
            st->L_edge.ptr,
            st->x_cand.ptr,
            st->x_prev.ptr);
      }
    }
    else {
      /* Collapse consecutive small edge-color batches (c_count <= 256, e.g. 64-degree UV-sphere
       * poles on S07) into single-CTA fused sweeps matching XPBD! */
      const int32_t nc = st->num_xpbd_edge_colors;
      if (!reverse_order) {
        int32_t c = 0;
        while (c < nc) {
          const int32_t c_start = st->h_xpbd_edge_color_offsets[size_t(c)];
          const int32_t c_count = st->h_xpbd_edge_color_offsets[size_t(c + 1)] - c_start;
          if (c_count <= 0) {
            ++c;
            continue;
          }
          if (c_count <= 256 && st->d_xpbd_edge_color_offsets.ptr != nullptr) {
            int32_t run_end = c + 1;
            int32_t run_max = c_count;
            while (run_end < nc && (run_end - c) < 128) {
              const int32_t nxt = st->h_xpbd_edge_color_offsets[size_t(run_end + 1)] -
                                  st->h_xpbd_edge_color_offsets[size_t(run_end)];
              if (nxt > 256) {
                break;
              }
              run_max = std::max(run_max, nxt);
              ++run_end;
            }
            if (run_end - c >= 2) {
              const int32_t cta_t = (run_max <= 128) ? 128 : 256;
              kernel_nedo_xpbd_distance_fused_colors<<<1, cta_t, 0, st->stream>>>(
                  run_end - c,
                  st->d_xpbd_edge_color_offsets.ptr + c,
                  h,
                  st->xpbd_edges.ptr,
                  st->L_edge.ptr,
                  st->x_cand.ptr,
                  st->x_prev.ptr,
                  0);
              c = run_end;
              continue;
            }
          }
          const int c_blk = pick_c_block(c_count);
          const int g_c = (c_count + c_blk - 1) / c_blk;
          kernel_nedo_xpbd_distance_color<<<g_c, c_blk, 0, st->stream>>>(
              c_start, c_count, h, st->xpbd_edges.ptr, st->L_edge.ptr, st->x_cand.ptr, st->x_prev.ptr);
          ++c;
        }
      }
      else {
        int32_t c = nc - 1;
        while (c >= 0) {
          const int32_t c_start = st->h_xpbd_edge_color_offsets[size_t(c)];
          const int32_t c_count = st->h_xpbd_edge_color_offsets[size_t(c + 1)] - c_start;
          if (c_count <= 0) {
            --c;
            continue;
          }
          if (c_count <= 256 && st->d_xpbd_edge_color_offsets.ptr != nullptr) {
            int32_t run_beg = c;
            int32_t run_max = c_count;
            while (run_beg > 0 && (c - run_beg + 1) < 128) {
              const int32_t prv = st->h_xpbd_edge_color_offsets[size_t(run_beg)] -
                                  st->h_xpbd_edge_color_offsets[size_t(run_beg - 1)];
              if (prv > 256) {
                break;
              }
              run_max = std::max(run_max, prv);
              --run_beg;
            }
            if (c - run_beg + 1 >= 2) {
              const int32_t cta_t = (run_max <= 128) ? 128 : 256;
              kernel_nedo_xpbd_distance_fused_colors<<<1, cta_t, 0, st->stream>>>(
                  c - run_beg + 1,
                  st->d_xpbd_edge_color_offsets.ptr + run_beg,
                  h,
                  st->xpbd_edges.ptr,
                  st->L_edge.ptr,
                  st->x_cand.ptr,
                  st->x_prev.ptr,
                  1);
              c = run_beg - 1;
              continue;
            }
          }
          const int c_blk = pick_c_block(c_count);
          const int g_c = (c_count + c_blk - 1) / c_blk;
          kernel_nedo_xpbd_distance_color<<<g_c, c_blk, 0, st->stream>>>(
              c_start, c_count, h, st->xpbd_edges.ptr, st->L_edge.ptr, st->x_cand.ptr, st->x_prev.ptr);
          --c;
        }
      }
    }
  };

  auto emit_colored_bend_pass = [&](const bool reverse_order = false) {
    if (!use_colored_bends) {
      return;
    }
    if (use_jacobi_bend) {
      const int g_b = (st->num_xpbd_bends + 255) / 256;
      kernel_nedo_xpbd_bend_jacobi<<<g_b, 256, 0, st->stream>>>(st->num_xpbd_bends,
                                                                h,
                                                                st->xpbd_bends.ptr,
                                                                st->L_bend.ptr,
                                                                st->x_cand.ptr,
                                                                st->x_prev.ptr,
                                                                st->edge_dx_accum.ptr);
      kernel_nedo_xpbd_apply_bend_jacobi<<<b_v, 256, 0, st->stream>>>(
          n, st->x_cand.ptr, st->edge_dx_accum.ptr);
    }
    else if (fuse_bend_colors) {
      kernel_nedo_xpbd_bend_fused_colors<<<1, 512, 0, st->stream>>>(
          st->num_xpbd_bend_colors,
          st->d_xpbd_bend_color_offsets.ptr,
          h,
          st->xpbd_bends.ptr,
          st->L_bend.ptr,
          st->x_cand.ptr,
          st->x_prev.ptr,
          reverse_order ? 1 : 0);
    }
    else if (use_padded_tear_colors) {
      for (int32_t ci = 0; ci < bend_color_slots; ++ci) {
        const int32_t c = reverse_order ? (bend_color_slots - 1 - ci) : ci;
        const int32_t c_count = (c < st->num_xpbd_bend_colors) ?
                                    (st->h_xpbd_bend_color_offsets[size_t(c + 1)] -
                                     st->h_xpbd_bend_color_offsets[size_t(c)]) :
                                    0;
        const int g_c = (c_count > 0) ? ((c_count + 127) / 128) : 1;
        kernel_nedo_xpbd_bend_color_dev<<<g_c, 128, 0, st->stream>>>(
            c,
            st->d_num_bend_colors.ptr,
            st->d_xpbd_bend_color_offsets.ptr,
            h,
            st->xpbd_bends.ptr,
            st->L_bend.ptr,
            st->x_cand.ptr,
            st->x_prev.ptr);
      }
    }
    else {
      const int32_t nc = st->num_xpbd_bend_colors;
      for (int32_t ci = 0; ci < nc; ++ci) {
        const int32_t c = reverse_order ? (nc - 1 - ci) : ci;
        const int32_t c_start = st->h_xpbd_bend_color_offsets[size_t(c)];
        const int32_t c_count = st->h_xpbd_bend_color_offsets[size_t(c + 1)] - c_start;
        if (c_count > 0) {
          const int c_blk = pick_c_block(c_count);
          const int g_c = (c_count + c_blk - 1) / c_blk;
          kernel_nedo_xpbd_bend_color<<<g_c, c_blk, 0, st->stream>>>(
              c_start, c_count, h, st->xpbd_bends.ptr, st->L_bend.ptr, st->x_cand.ptr, st->x_prev.ptr);
        }
      }
    }
  };

  auto emit_colored_cons_pass = [&]() {
    if (!use_colored_cons) {
      return;
    }
    if (fuse_cons_colors) {
      kernel_nedo_xpbd_bilateral_fused_colors<<<1, 256, 0, st->stream>>>(
          st->d_num_cons_colors.ptr,
          st->d_xpbd_cons_color_offsets.ptr,
          h,
          st->d_substep_t.ptr,
          st->xpbd_cons_color_indices.ptr,
          st->constraints.ptr,
          st->L_cons.ptr,
          st->x_cand.ptr,
          st->x_prev.ptr);
    }
    else {
      for (int32_t c = 0; c < st->num_xpbd_cons_colors; ++c) {
        const int32_t c_start = st->h_xpbd_cons_color_offsets[size_t(c)];
        const int32_t c_count = st->h_xpbd_cons_color_offsets[size_t(c + 1)] - c_start;
        if (c_count > 0) {
          const int c_blk = pick_c_block(c_count);
          const int g_c = (c_count + c_blk - 1) / c_blk;
          kernel_nedo_xpbd_bilateral_color<<<g_c, c_blk, 0, st->stream>>>(
              c_start,
              c_count,
              h,
              st->d_substep_t.ptr,
              st->xpbd_cons_color_indices.ptr,
              st->constraints.ptr,
              st->L_cons.ptr,
              st->x_cand.ptr,
              st->x_prev.ptr);
        }
      }
    }
  };

  auto emit_colored_tet_pass = [&](const int32_t fused_iters = 1) {
    if (!use_colored_tets) {
      return;
    }
    if (fuse_tet_colors) {
      kernel_nedo_xpbd_tet_arap_fused_colors<<<1, 512, 0, st->stream>>>(
          st->num_xpbd_tet_colors,
          st->d_xpbd_tet_color_offsets.ptr,
          h,
          st->xpbd_tets.ptr,
          st->tet_quats.ptr,
          st->L_tet.ptr,
          st->x_cand.ptr,
          st->x_prev.ptr,
          fused_iters);
    }
    else {
      for (int32_t fit = 0; fit < fused_iters; ++fit) {
        const bool rev = ((fit & 1) != 0);
        for (int32_t ci = 0; ci < st->num_xpbd_tet_colors; ++ci) {
          const int32_t c = rev ? (st->num_xpbd_tet_colors - 1 - ci) : ci;
          const int32_t c_start = st->h_xpbd_tet_color_offsets[size_t(c)];
          const int32_t c_count = st->h_xpbd_tet_color_offsets[size_t(c + 1)] - c_start;
          if (c_count > 0) {
            const int c_blk = pick_c_block(c_count);
            const int g_c = (c_count + c_blk - 1) / c_blk;
            kernel_nedo_xpbd_tet_arap_color<<<g_c, c_blk, 0, st->stream>>>(
                c_start,
                c_count,
                h,
                st->xpbd_tets.ptr,
                st->tet_quats.ptr,
                st->L_tet.ptr,
                st->x_cand.ptr,
                st->x_prev.ptr);
          }
        }
      }
    }
  };

  /* Whole-Frame Emission Lambda (captured into 1 single CUDA Graph on normal & S05 tear frames!). */
  auto emit_full_frame = [&]() {
    cudaMemsetAsync(st->contact_counter.ptr, 0, sizeof(int32_t), st->stream);

    kernel_nedo_build_pins<<<b_v, 256, 0, st->stream>>>(
        n, st->inv_mass.ptr, st->pos.ptr, st->pinned.ptr, st->pin_target_prev.ptr,
        st->pin_target_curr.ptr);
    if (b_con_cap > 0) {
      kernel_nedo_apply_pin_constraints<<<b_con_cap, 256, 0, st->stream>>>(
          st->d_frame_scalars.ptr,
          n,
          st->constraints.ptr,
          st->pinned.ptr,
          st->pin_target_prev.ptr,
          st->pin_target_curr.ptr);
    }

    for (int32_t s = 0; s < substeps; ++s) {
      const float t_sub = float(s + 1) / float(substeps);
      const float sub_time_offset = float(s) * h;

      /* 5a. Adaptive BDF2/BDF1 predictor (packs float4 x_prev & x_prop, stores exact x_ballistic!). */
      kernel_nedo_predict<<<b_v, 256, 0, st->stream>>>(
          n,
          st->pos.ptr,
          st->prev_pos.ptr,
          st->vel.ptr,
          st->prev_vel.ptr,
          st->inv_mass.ptr,
          view.radius ? st->radius.ptr : nullptr,
          view.damping ? st->damping.ptr : nullptr,
          view.body_id ? st->body_id.ptr : nullptr,
          st->pinned.ptr,
          st->pin_target_prev.ptr,
          st->pin_target_curr.ptr,
          st->extra_forces.ptr,
          st->d_frame_scalars.ptr,
          h,
          sub_time_offset,
          t_sub,
          s,
          use_bdf2,
          params.global_damping,
          min_base_damping,
          params.air_resistance,
          params.turbulence_strength,
          params.turbulence_scale,
          params.turbulence_speed,
          st->plast_pos.ptr,
          st->fallback.ptr,
          st->in_contact.ptr,
          st->x_prev.ptr,
          st->x_inert.ptr,
          st->x_ballistic.ptr,
          st->x_prop.ptr,
          st->pin_target_sub.ptr);

      /* Exact XPBD/AVBD cloth & hair aerodynamic wind drag + lift impulse (S03 & S08 parity!). */
      if (has_cloth_aero || has_rod_aero) {
        st->edge_dx_accum.zero(n_graph_copy, st->stream);
        if (has_cloth_aero) {
          kernel_nedo_aero_wind_tris<<<b_tri, 256, 0, st->stream>>>(view.num_tris,
                                                                    h,
                                                                    st->d_frame_scalars.ptr,
                                                                    params.air_drag,
                                                                    params.air_lift,
                                                                    st->tris.ptr,
                                                                    st->pos.ptr,
                                                                    st->vel.ptr,
                                                                    st->inv_mass.ptr,
                                                                    st->pinned.ptr,
                                                                    st->edge_dx_accum.ptr);
        }
        if (has_rod_aero) {
          kernel_nedo_aero_wind_rods<<<b_rod, 256, 0, st->stream>>>(
              view.num_rods,
              h,
              st->d_frame_scalars.ptr,
              params.air_drag,
              st->rods.ptr,
              st->pos.ptr,
              st->vel.ptr,
              st->inv_mass.ptr,
              view.radius ? st->radius.ptr : nullptr,
              st->pinned.ptr,
              st->edge_dx_accum.ptr);
        }
        kernel_nedo_apply_aero_dx<<<b_v, 256, 0, st->stream>>>(
            n, st->pinned.ptr, st->edge_dx_accum.ptr, st->x_inert.ptr, st->x_ballistic.ptr, st->x_prop.ptr);
      }

      /* Keep predicted target outside collider surface before GNN/cloth/balloon/hair (skip on
       * pure volumetric softbodies `use_colored_tets` so F10 impact enters TetARAP + friction
       * cleanly without frictionless pre-chunk splay, matching XPBD!). */
      if (!use_colored_tets) {
        run_project_colliders(st->x_prop.ptr, t_sub, 0, 0, 0.0f);
      }

      /* Start each substep from the unthrottled collider-safe ballistic prediction (`x_cand = x_prop`). */
      cudaMemcpyAsync(st->x_cand.ptr,
                      st->x_prop.ptr,
                      n_graph_copy * sizeof(float4),
                      cudaMemcpyDeviceToDevice,
                      st->stream);

      auto run_self_vt_ee_passes = [&](const int32_t num_passes,
                                       const int32_t fric_start_pass,
                                       const bool do_col_after,
                                       const int32_t allow_ee_endpts) {
        for (int32_t sp = 0; sp < num_passes; ++sp) {
          const int32_t do_fric = (sp >= fric_start_pass) ? 1 : 0;
          if (use_self_col) {
            cudaMemsetAsync(st->edge_dx_accum.ptr, 0, n_graph_copy * sizeof(float4), st->stream);
            cudaMemsetAsync(st->max_pen_accum.ptr, 0, n_graph_copy * sizeof(float), st->stream);
            kernel_nedo_project_self_vt<<<pair_grid, 256, 0, st->stream>>>(
                st->vt_count.ptr,
                st->vt_pairs.ptr,
                st->tris.ptr,
                st->x_cand.ptr,
                st->x_prev.ptr,
                view.rest_pos ? st->rest_pos.ptr : nullptr,
                view.island_id ? st->island_id.ptr : nullptr,
                st->in_contact.ptr,
                view.friction_static ? st->friction_static.ptr : nullptr,
                view.friction_dynamic ? st->friction_dynamic.ptr : nullptr,
                params.collision_margin,
                params.layer_shock,
                params.ground_plane,
                params.ground_height,
                params.static_threshold,
                params.dynamic_scale,
                do_fric,
                st->edge_dx_accum.ptr,
                st->max_pen_accum.ptr,
                have_cons_buffers ? st->stitch_partner.ptr : nullptr,
                have_cons_buffers ? st->constraints.ptr : nullptr,
                have_cons_buffers ? st->vert_cons_offsets.ptr : nullptr,
                have_cons_buffers ? st->vert_cons_indices.ptr : nullptr);
            kernel_nedo_apply_contact_dx<<<b_v, 256, 0, st->stream>>>(
                n, st->x_cand.ptr, st->edge_dx_accum.ptr, st->max_pen_accum.ptr, 0.12f);
          }
          if (use_ee_self_col || allow_ee_endpts != 0) {
            cudaMemsetAsync(st->edge_dx_accum.ptr, 0, n_graph_copy * sizeof(float4), st->stream);
            cudaMemsetAsync(st->max_pen_accum.ptr, 0, n_graph_copy * sizeof(float), st->stream);
            kernel_nedo_project_self_ee<<<pair_grid, 256, 0, st->stream>>>(
                st->ee_count.ptr,
                st->ee_pairs.ptr,
                st->edge_v0.ptr,
                st->edge_v1.ptr,
                st->x_cand.ptr,
                st->x_prev.ptr,
                view.rest_pos ? st->rest_pos.ptr : nullptr,
                view.island_id ? st->island_id.ptr : nullptr,
                st->in_contact.ptr,
                view.friction_static ? st->friction_static.ptr : nullptr,
                view.friction_dynamic ? st->friction_dynamic.ptr : nullptr,
                params.collision_margin,
                params.layer_shock,
                params.ground_plane,
                params.ground_height,
                params.static_threshold,
                params.dynamic_scale,
                allow_ee_endpts,
                do_fric,
                st->edge_dx_accum.ptr,
                st->max_pen_accum.ptr,
                have_cons_buffers ? st->stitch_partner.ptr : nullptr,
                have_cons_buffers ? st->constraints.ptr : nullptr,
                have_cons_buffers ? st->vert_cons_offsets.ptr : nullptr,
                have_cons_buffers ? st->vert_cons_indices.ptr : nullptr);
            kernel_nedo_apply_contact_dx<<<b_v, 256, 0, st->stream>>>(
                n, st->x_cand.ptr, st->edge_dx_accum.ptr, st->max_pen_accum.ptr, 0.12f);
          }
          if (do_col_after) {
            run_project_colliders(st->x_cand.ptr, t_sub, 0, 0, 0.0f);
          }
        }
      };

      /* Refresh active stitch-partner exclusion table before VT/EE broadphase (CUDA Graph safe). */
      if ((use_self_col || (use_graphed_hair && params.enable_self_collision != 0)) &&
          have_cons_buffers && st->stitch_partner.ptr != nullptr)
      {
        kernel_nedo_fill_i32<<<b_v, 256, 0, st->stream>>>(n, st->stitch_partner.ptr, -1);
        if (b_con_cap > 0) {
          kernel_nedo_build_stitch_partner<<<b_con_cap, 256, 0, st->stream>>>(
              cons_grid_cap,
              n,
              params.collision_margin,
              st->d_frame_scalars.ptr,
              st->constraints.ptr,
              st->x_prev.ptr,
              st->stitch_partner.ptr);
        }
      }

      /* Compact Counting-Sort VT + EE Broadphase (NEVER skipped on substeps >= 4 S10 zip-up!). */
      if (use_self_col) {
        cudaEvent_t ev_bp = nullptr;
        prof_begin(ev_bp);
        if (is_cloth_shell && st->init_multi_island_cloth) {
          launch_nedo_compact_vt_broadphase<true>(st,
                                                  n,
                                                  view.num_tris,
                                                  verlet_qr,
                                                  params.collision_margin,
                                                  bp_cell_size,
                                                  st->x_prev.ptr,
                                                  st->x_cand.ptr,
                                                  view.rest_pos != nullptr,
                                                  view.island_id != nullptr);
          if (use_ee_self_col) {
            launch_nedo_compact_ee_broadphase<true>(st,
                                                    st->num_edges,
                                                    verlet_qr,
                                                    params.collision_margin,
                                                    bp_cell_size,
                                                    0,
                                                    st->x_prev.ptr,
                                                    st->x_cand.ptr,
                                                    view.rest_pos != nullptr,
                                                    view.island_id != nullptr);
          }
          else {
            cudaMemsetAsync(st->ee_count.ptr, 0, sizeof(int32_t), st->stream);
          }
          run_self_vt_ee_passes(2, 0, true, 0);
        }
        else {
          launch_nedo_compact_vt_broadphase<false>(st,
                                                   n,
                                                   view.num_tris,
                                                   verlet_qr,
                                                   params.collision_margin,
                                                   bp_cell_size,
                                                   st->x_prev.ptr,
                                                   st->x_cand.ptr,
                                                   view.rest_pos != nullptr,
                                                   view.island_id != nullptr);
          if (use_ee_self_col) {
            launch_nedo_compact_ee_broadphase<false>(st,
                                                     st->num_edges,
                                                     verlet_qr,
                                                     params.collision_margin,
                                                     bp_cell_size,
                                                     0,
                                                     st->x_prev.ptr,
                                                     st->x_cand.ptr,
                                                     view.rest_pos != nullptr,
                                                     view.island_id != nullptr);
          }
          else {
            cudaMemsetAsync(st->ee_count.ptr, 0, sizeof(int32_t), st->stream);
          }
        }
        cudaMemcpyAsync(st->ref_pos.ptr,
                        st->x_cand.ptr,
                        n_graph_copy * sizeof(float4),
                        cudaMemcpyDeviceToDevice,
                        st->stream);
        prof_end(PROF_BP, ev_bp);
      }
      else if (use_dat) {
        cudaMemcpyAsync(st->ref_pos.ptr,
                        st->x_cand.ptr,
                        n_graph_copy * sizeof(float4),
                        cudaMemcpyDeviceToDevice,
                        st->stream);
        cudaMemsetAsync(st->vt_count.ptr, 0, sizeof(int32_t), st->stream);
        cudaMemsetAsync(st->ee_count.ptr, 0, sizeof(int32_t), st->stream);
      }

      /* 5b. NeDO Neural Optimization Iterations (captured inside Whole-Frame Graph!). */
      for (int32_t it = 0; it < (run_gnn_pass ? eff_gnn_iters : 0); ++it) {
        const int32_t count_c = (s == substeps - 1 && it == eff_gnn_iters - 1) ? 1 : 0;

        cudaEvent_t ev_fem = nullptr;
        prof_begin(ev_fem);
        kernel_nedo_grad_vertex<<<b_v128, 128, 0, st->stream>>>(
            n,
            st->x_cand.ptr,
            st->x_inert.ptr,
            st->x_prev.ptr,
            st->fallback.ptr,
            st->collider_inside_mask.ptr,
            view.friction_static ? st->friction_static.ptr : nullptr,
            view.body_id ? st->body_id.ptr : nullptr,
            view.is_grain_flag ? st->is_grain_flag.ptr : nullptr,
            st->extra_forces.ptr,
            st->d_frame_scalars.ptr,
            inv_h2,
            inv_h,
            sub_time_offset,
            t_sub,
            s,
            use_bdf2,
            inv_substeps,
            friction_eps,
            k_body,
            params.collision_margin,
            params.ground_plane,
            params.ground_height,
            params.ground_friction,
            params.static_threshold,
            params.dynamic_scale,
            params.air_drag,
            params.air_resistance,
            params.turbulence_strength,
            params.turbulence_scale,
            params.turbulence_speed,
            (has_cloth_aero || has_rod_aero) ? 1 : 0,
            view.num_collider_metas,
            st->collider_metas.ptr,
            st->bvh_nodes.ptr,
            st->col_tri_hot_curr.ptr,
            st->col_tri_hot_prev.ptr,
            st->collider_tris.ptr,
            sdf_ptr,
            count_c,
            st->contact_counter.ptr,
            st->grad_bl.ptr);

        if (b_tri > 0) {
          kernel_nedo_grad_cloth_stretch<<<b_tri, 256, 0, st->stream>>>(
              view.num_tris,
              st->tris.ptr,
              view.rest_pos ? st->rest_pos.ptr : nullptr,
              st->x_cand.ptr,
              cloth_stiff_scale,
              mass_scale_cloth,
              st->grad_bl.ptr);
        }

        if (b_hg > 0) {
          kernel_nedo_grad_hinge_bend<<<b_hg, 256, 0, st->stream>>>(
              view.num_hinges,
              st->hinges.ptr,
              st->x_cand.ptr,
              (view.num_balloons > 0) ? st->is_balloon_flag.ptr : nullptr,
              bal_mass_scale,
              mass_scale_cloth,
              st->grad_bl.ptr);
        }

        if (b_tet > 0) {
          kernel_nedo_grad_tet_snh<<<b_tet, 256, 0, st->stream>>>(
              view.num_tets, st->tets.ptr, st->x_cand.ptr, st->grad_bl.ptr);
        }

        if (view.num_balloons > 0 && view.balloons && view.num_tris > 0) {
          cudaMemsetAsync(
              st->balloon_vol.ptr, 0, size_t(view.num_balloons) * sizeof(double), st->stream);
          for (int32_t bi = 0; bi < view.num_balloons; ++bi) {
            const DeformableCudaBalloon &bal = view.balloons[bi];
            if (bal.tri_count <= 0) {
              continue;
            }
            const int b_btri = (bal.tri_count + 255) / 256;
            kernel_nedo_balloon_volume<<<b_btri, 256, 0, st->stream>>>(
                bal, st->tris.ptr, st->x_cand.ptr, st->balloon_vol.ptr + bi);
            kernel_nedo_grad_balloon_pressure<<<b_btri, 256, 0, st->stream>>>(
                bal,
                st->tris.ptr,
                st->x_cand.ptr,
                st->balloon_vol.ptr + bi,
                bal_mass_scale,
                st->grad_bl.ptr);
          }
        }

        if (b_rod > 0) {
          kernel_nedo_grad_rods<<<b_rod, 256, 0, st->stream>>>(
              view.num_rods,
              n,
              st->rods.ptr,
              st->x_cand.ptr,
              st->x_prev.ptr,
              view.rest_pos ? st->rest_pos.ptr : nullptr,
              st->d_frame_scalars.ptr,
              inv_h,
              rod_mass_scale,
              has_rod_aero ? 0.0f : params.air_drag,
              0.0f,
              st->grad_bl.ptr);
        }

        /* Skip raw penalty bilateral stitch forces in GNN when exact colored XPBD solves them
         * analytically: avoids 2000-5000N stitch spikes blinding GNN RMS normalization on S10! */
        if (b_con_cap > 0 && !use_colored_cons) {
          kernel_nedo_grad_constraints<<<b_con_cap, 256, 0, st->stream>>>(
              st->d_frame_scalars.ptr,
              n,
              st->constraints.ptr,
              st->x_cand.ptr,
              st->x_prev.ptr,
              t_sub,
              inv_h,
              st->grad_bl.ptr);
        }

        if (use_grains && b_gr > 0) {
          cudaMemsetAsync(st->cell_head.ptr, 0xFF, kHashSize * sizeof(int32_t), st->stream);
          kernel_nedo_hash_insert_grains<<<b_gr, 256, 0, st->stream>>>(view.num_grains,
                                                                       st->grain_indices.ptr,
                                                                       st->x_cand.ptr,
                                                                       inv_grain_cell,
                                                                       st->cell_head.ptr,
                                                                       st->entry_next.ptr);
          kernel_nedo_grad_grains<<<b_gr, 256, 0, st->stream>>>(
              view.num_grains,
              st->grain_indices.ptr,
              st->x_cand.ptr,
              st->x_prev.ptr,
              view.friction_static ? st->friction_static.ptr : nullptr,
              view.cohesion ? st->cohesion.ptr : nullptr,
              inv_grain_cell,
              inv_h2,
              params.collision_margin,
              friction_eps,
              st->cell_head.ptr,
              st->entry_next.ptr,
              count_c,
              st->contact_counter.ptr,
              st->grad_bl.ptr);
        }

        const bool run_self_iter = ((it & 1) == 0) || (it + 1 == eff_gnn_iters);
        if (use_self_col && run_self_iter) {
          kernel_nedo_grad_self_vt<<<pair_grid, 256, 0, st->stream>>>(
              st->vt_count.ptr,
              st->vt_pairs.ptr,
              st->tris.ptr,
              st->x_cand.ptr,
              st->x_prev.ptr,
              view.rest_pos ? st->rest_pos.ptr : nullptr,
              view.island_id ? st->island_id.ptr : nullptr,
              view.friction_static ? st->friction_static.ptr : nullptr,
              k_cloth,
              params.collision_margin,
              friction_eps,
              count_c,
              st->contact_counter.ptr,
              st->grad_bl.ptr);
          if (use_ee_self_col) {
            kernel_nedo_grad_self_ee<<<pair_grid, 256, 0, st->stream>>>(
                st->ee_count.ptr,
                st->ee_pairs.ptr,
                st->edge_v0.ptr,
                st->edge_v1.ptr,
                st->x_cand.ptr,
                st->x_prev.ptr,
                view.rest_pos ? st->rest_pos.ptr : nullptr,
                view.island_id ? st->island_id.ptr : nullptr,
                view.friction_static ? st->friction_static.ptr : nullptr,
                k_cloth,
                params.collision_margin,
                friction_eps,
                count_c,
                st->contact_counter.ptr,
                st->grad_bl.ptr);
          }
        }
        prof_end(PROF_FEM, ev_fem);

        /* Exact X-mirror equivariance (averages +X and -X GNN passes) + alternating Z_nedo
         * (= -Y_bl) reflection cancels ALL lateral MLP bias in both X and Y_bl on every substep! */
        const float local_sign_z =
            (eff_gnn_iters >= 2) ? (((it & 1) == 0) ? 1.0f : -1.0f) :
            ((substeps >= 2) ? (((s & 1) == 0) ? 1.0f : -1.0f) : 1.0f);
        cudaEvent_t ev_gnn = nullptr;
        prof_begin(ev_gnn);
        launch_nedo_gnn_pass_sym_x(st,
                                   n,
                                   st->grad_bl.ptr,
                                   1,
                                   max_log_scale,
                                   use_dat ? 1 : 0,
                                   st->d_frame_scalars.ptr,
                                   local_sign_z,
                                   1);

        kernel_nedo_propose_positions_sym_x<<<b_v, 256, 0, st->stream>>>(
            n,
            st->x_cand.ptr,
            st->dir_tmp.ptr,
            st->direction.ptr,
            st->log_scale_tmp.ptr,
            st->log_scale.ptr,
            st->pinned.ptr,
            st->rms_stats.ptr,
            st->d_frame_scalars.ptr,
            local_sign_z,
            st->pin_target_sub.ptr,
            st->x_prop.ptr);
        kernel_nedo_avg_log_scale<<<1, 32, 0, st->stream>>>(
            st->log_scale_tmp.ptr, st->log_scale.ptr, st->rms_stats.ptr);
        prof_end(PROF_GNN, ev_gnn);

        cudaEvent_t ev_col = nullptr;
        prof_begin(ev_col);
        run_project_colliders(st->x_prop.ptr, t_sub, 0, 0, 0.0f);
        prof_end(PROF_COL, ev_col);

        cudaEvent_t ev_dat = nullptr;
        prof_begin(ev_dat);
        if (use_dat) {
          kernel_nedo_dat_init<<<b_v, 256, 0, st->stream>>>(n,
                                                            st->x_cand.ptr,
                                                            st->x_prop.ptr,
                                                            st->dat_disp.ptr,
                                                            st->dat_frac.ptr,
                                                            st->needs_refresh.ptr);
          if (use_self_col && run_self_iter) {
            kernel_nedo_dat_vt<<<pair_grid, 256, 0, st->stream>>>(st->vt_count.ptr,
                                                                  st->vt_pairs.ptr,
                                                                  st->tris.ptr,
                                                                  st->x_cand.ptr,
                                                                  st->dat_disp.ptr,
                                                                  dat_gamma,
                                                                  st->dat_frac.ptr);
            if (use_ee_self_col) {
              kernel_nedo_dat_ee<<<pair_grid, 256, 0, st->stream>>>(st->ee_count.ptr,
                                                                    st->ee_pairs.ptr,
                                                                    st->edge_v0.ptr,
                                                                    st->edge_v1.ptr,
                                                                    st->x_cand.ptr,
                                                                    st->dat_disp.ptr,
                                                                    dat_gamma,
                                                                    st->dat_frac.ptr);
            }
          }
        }

        kernel_nedo_accept_update<<<b_v, 256, 0, st->stream>>>(n,
                                                               st->pinned.ptr,
                                                               st->raw_grad_nedo.ptr,
                                                               st->ref_pos.ptr,
                                                               st->x_prop.ptr,
                                                               st->dat_disp.ptr,
                                                               st->dat_frac.ptr,
                                                               use_dat ? 1 : 0,
                                                               dat_trust_radius,
                                                               st->x_cand.ptr,
                                                               st->last_grad.ptr,
                                                               st->last_update.ptr,
                                                               st->needs_refresh.ptr);
        prof_end(PROF_DAT, ev_dat);
      }

      /* Post-GNN Zero-Atomic Colored Gauss-Seidel XPBD + Monotone Chebyshev + VT/EE Self-Collision
       * (ALL captured directly into the Whole-Frame CUDA Graph -> 0 WDDM launch bubbles!). */
      if (is_cloth_shell) {
        if (use_colored_edges) {
          st->L_edge.zero(l_edge_zero_cnt, st->stream);
          if (use_colored_bends) {
            st->L_bend.zero(l_bend_zero_cnt, st->stream);
            if (use_jacobi_bend) {
              st->edge_dx_accum.zero(n_graph_copy, st->stream);
            }
          }
          if (use_colored_cons && cons_grid_cap > 0) {
            st->L_cons.zero(size_t(cons_grid_cap), st->stream);
          }
          kernel_nedo_set_f32<<<1, 1, 0, st->stream>>>(st->d_substep_t.ptr, t_sub);
          if (use_cloth_cheb) {
            kernel_nedo_chebyshev_init<<<b_v, 256, 0, st->stream>>>(
                n, st->x_cand.ptr, st->cheb_prev.ptr, st->cheb_curr.ptr, st->d_cheb_base_iter.ptr);
          }

          /* Match XPBD Strang-split Symmetric-GS Chebyshev spectral radius & omega_cap! */
          const float cheb_rho = (st->num_xpbd_edges >= 15000) ? 0.992f :
                                 (st->num_xpbd_edges >= 4000)  ? 0.988f :
                                                                 0.982f;
          const float cheb_omega_cap = (st->num_xpbd_edges >= 15000) ? 0.76f :
                                       (st->num_xpbd_edges >= 4000)  ? 0.72f :
                                                                       0.65f;
          const bool can_coop_cloth =
              st->coop_supported && !use_jacobi_bend &&
              st->d_num_edge_colors.ptr != nullptr && st->d_xpbd_edge_color_offsets.ptr != nullptr &&
              st->num_xpbd_edge_colors <= 128 &&
              (!use_colored_bends ||
               (st->d_num_bend_colors.ptr != nullptr &&
                st->d_xpbd_bend_color_offsets.ptr != nullptr &&
                st->num_xpbd_bend_colors <= 128)) &&
              (!use_colored_cons ||
               (st->d_num_cons_colors.ptr != nullptr &&
                st->d_xpbd_cons_color_offsets.ptr != nullptr &&
                st->num_xpbd_cons_colors <= 128));
          const int32_t coop_max_work = std::max(
              {st->max_xpbd_edge_batch,
               use_colored_bends ? st->max_xpbd_bend_batch : 0,
               use_colored_cons ? st->max_xpbd_cons_batch : 0});
          const int32_t coop_bpsm =
              use_cloth_cheb ? st->coop_max_bpsm_cheb : st->coop_max_bpsm_nocheb;
          const int32_t coop_sms = st->coop_num_sms;
          const int32_t coop_raw_blks = std::max(coop_sms, (coop_max_work + 127) / 128);
          const int32_t coop_bpsm_req =
              (can_coop_cloth && coop_sms > 0) ?
                  std::clamp((coop_raw_blks + coop_sms - 1) / coop_sms, 1, coop_bpsm) :
                  0;
          const int32_t coop_grid_blocks = coop_bpsm_req * coop_sms;
          for (int32_t ch = 0; ch < cloth_num_chunks; ++ch) {
            if (can_coop_cloth && coop_grid_blocks > 0) {
              NedoCoopClothChunkParams cp{};
              cp.n = n;
              cp.chunk_iters = cloth_chunk_iters;
              cp.is_last_chunk = (ch == cloth_num_chunks - 1) ? 1 : 0;
              cp.h = h;
              cp.cheb_rho = cheb_rho;
              cp.cheb_omega_cap = cheb_omega_cap;
              cp.d_num_edge_colors = st->d_num_edge_colors.ptr;
              cp.edge_color_offsets = st->d_xpbd_edge_color_offsets.ptr;
              cp.d_num_bend_colors = use_colored_bends ? st->d_num_bend_colors.ptr : nullptr;
              cp.bend_color_offsets =
                  use_colored_bends ? st->d_xpbd_bend_color_offsets.ptr : nullptr;
              cp.d_num_cons_colors = use_colored_cons ? st->d_num_cons_colors.ptr : nullptr;
              cp.cons_color_offsets =
                  use_colored_cons ? st->d_xpbd_cons_color_offsets.ptr : nullptr;
              cp.d_substep_t = st->d_substep_t.ptr;
              cp.edges = st->xpbd_edges.ptr;
              cp.L_edge = st->L_edge.ptr;
              cp.bends = use_colored_bends ? st->xpbd_bends.ptr : nullptr;
              cp.L_bend = use_colored_bends ? st->L_bend.ptr : nullptr;
              cp.cons_indices = use_colored_cons ? st->xpbd_cons_color_indices.ptr : nullptr;
              cp.constraints = use_colored_cons ? st->constraints.ptr : nullptr;
              cp.L_cons = use_colored_cons ? st->L_cons.ptr : nullptr;
              cp.x_cand = st->x_cand.ptr;
              cp.x_prev = st->x_prev.ptr;
              cp.d_cheb_base_iter = st->d_cheb_base_iter.ptr;
              cp.is_grain_flag = view.is_grain_flag ? st->is_grain_flag.ptr : nullptr;
              cp.in_contact = st->in_contact.ptr;
              cp.cheb_prev = st->cheb_prev.ptr;
              cp.cheb_curr = st->cheb_curr.ptr;
              void *kargs[] = {&cp};
              if (use_cloth_cheb) {
                cudaLaunchCooperativeKernel(
                    (void *)kernel_nedo_xpbd_cloth_chunk_coop<true>,
                    dim3(coop_grid_blocks),
                    dim3(128),
                    kargs,
                    0,
                    st->stream);
              }
              else {
                cudaLaunchCooperativeKernel(
                    (void *)kernel_nedo_xpbd_cloth_chunk_coop<false>,
                    dim3(coop_grid_blocks),
                    dim3(128),
                    kargs,
                    0,
                    st->stream);
              }
            }
            else {
            for (int32_t k = 0; k < cloth_chunk_iters; ++k) {
              if (use_cloth_cheb) {
                const bool is_pol = (ch == cloth_num_chunks - 1 && k >= cloth_chunk_iters - 4);
                /* True Symmetric Gauss-Seidel (1 Forward + 1 Backward sweep inside EVERY Chebyshev
                 * step!) guarantees strictly real non-negative eigenvalues and zero directional drift! */
                emit_colored_edge_pass(false);
                emit_colored_bend_pass((k & 1) != 0);
                emit_colored_cons_pass();
                emit_colored_edge_pass(true);
                kernel_nedo_chebyshev_step<<<b_v, 256, 0, st->stream>>>(
                    n,
                    k,
                    cheb_rho,
                    st->d_cheb_base_iter.ptr,
                    view.is_grain_flag ? st->is_grain_flag.ptr : nullptr,
                    st->x_cand.ptr,
                    st->cheb_prev.ptr,
                    st->cheb_curr.ptr,
                    cheb_omega_cap,
                    uint8_t(is_pol ? 1 : 0),
                    st->in_contact.ptr);
              }
              else {
                /* High-substep dynamic-stitch cloth (S10): pure alternating GS without Chebyshev
                 * extrapolation prevents bottom-hem overshoot & upward bounce on 1.45m snaps! */
                emit_colored_edge_pass((k & 1) != 0);
                emit_colored_bend_pass((k & 1) != 0);
                emit_colored_cons_pass();
              }
            }
            }
            if (ch + 1 < cloth_num_chunks) {
              run_project_cloth_tris_colliders(t_sub);
              run_project_collider_pts_tris(t_sub);
              run_project_colliders(st->x_cand.ptr, t_sub, 0, 2, 0.0f);
              if (use_self_col) {
                /* Mid-substep swept broadphase rebuild:
                 * - Dynamic-stitch cloth (!use_cloth_cheb, S10): ch == 0 (catches 20-35cm snaps).
                 * - Substeps == 1 cloth (S01/S05, 10 chunks): rebuild every 3 chunks (ch = 0, 3, 6)
                 *   so fast 42-90mm/frame folds never run stale broadphase across chunks! */
                const bool rebuild_mid_bp =
                    (!use_cloth_cheb && ch == 0) || (substeps == 1 && ((ch % 3) == 0));
                if (rebuild_mid_bp) {
                  launch_nedo_compact_vt_broadphase<true>(st,
                                                          n,
                                                          view.num_tris,
                                                          verlet_qr,
                                                          params.collision_margin,
                                                          bp_cell_size,
                                                          st->x_prev.ptr,
                                                          st->x_cand.ptr,
                                                          view.rest_pos != nullptr,
                                                          view.island_id != nullptr);
                  if (use_ee_self_col) {
                    launch_nedo_compact_ee_broadphase<true>(st,
                                                            st->num_edges,
                                                            verlet_qr,
                                                            params.collision_margin,
                                                            bp_cell_size,
                                                            0,
                                                            st->x_prev.ptr,
                                                            st->x_cand.ptr,
                                                            view.rest_pos != nullptr,
                                                            view.island_id != nullptr);
                  }
                }
                run_self_vt_ee_passes(2, 0, true, 0);
              }
              if (use_cloth_cheb) {
                kernel_nedo_chebyshev_sync_after_col<<<b_v, 256, 0, st->stream>>>(
                    n,
                    cloth_chunk_iters,
                    st->x_cand.ptr,
                    st->cheb_prev.ptr,
                    st->cheb_curr.ptr,
                    st->d_cheb_base_iter.ptr);
              }
            }
          }
          /* Capped Houdini post-solve Jacobi smoothing removes GS checkerboard while preserving
           * fine neural creases (always guarded by post-smoothing VT+EE + collider projection!). */
          run_jacobi_smooth(cloth_smooth_iters);
        }
        else {
          const bool use_sym_edges = (st->num_xpbd_edges > 0 && st->xpbd_edges.ptr != nullptr);
          const int b_edge = use_sym_edges ? ((st->num_xpbd_edges + 255) / 256) :
                                             ((st->num_edges + 255) / 256);
          cudaMemcpyAsync(st->cheb_prev.ptr,
                          st->x_cand.ptr,
                          n_graph_copy * sizeof(float4),
                          cudaMemcpyDeviceToDevice,
                          st->stream);
          const float cheb_rho = 0.92f;
          float omega_c = 1.0f;
          for (int ep = 0; ep < 24; ++ep) {
            omega_c = (ep == 0) ? 1.0f :
                      (ep == 1) ? (2.0f / (2.0f - cheb_rho * cheb_rho)) :
                                  std::min(4.0f / (4.0f - cheb_rho * cheb_rho * omega_c), 1.55f);
            cudaMemsetAsync(st->edge_dx_accum.ptr, 0, n_graph_copy * sizeof(float4), st->stream);
            if (use_sym_edges) {
              kernel_nedo_accum_xpbd_edge_stretch<<<b_edge, 256, 0, st->stream>>>(
                  st->num_xpbd_edges, h * h, st->xpbd_edges.ptr, st->x_cand.ptr, st->edge_dx_accum.ptr);
            }
            else {
              kernel_nedo_accum_edge_stretch<<<b_edge, 256, 0, st->stream>>>(
                  st->num_edges,
                  st->edge_v0.ptr,
                  st->edge_v1.ptr,
                  st->edge_rest_len.ptr,
                  st->x_cand.ptr,
                  st->edge_dx_accum.ptr);
            }
            if (b_con_cap > 0) {
              kernel_nedo_accum_bilateral_cons<<<b_con_cap, 256, 0, st->stream>>>(
                  st->d_frame_scalars.ptr,
                  n,
                  h * h,
                  t_sub,
                  st->constraints.ptr,
                  st->x_cand.ptr,
                  st->edge_dx_accum.ptr);
            }
            kernel_nedo_apply_dx_chebyshev<<<b_v, 256, 0, st->stream>>>(
                n, 0.75f, omega_c, st->edge_dx_accum.ptr, st->cheb_prev.ptr, st->x_cand.ptr);
          }
          if (b_hg > 0) {
            for (int bp = 0; bp < 8; ++bp) {
              cudaMemsetAsync(st->edge_dx_accum.ptr, 0, n_graph_copy * sizeof(float4), st->stream);
              kernel_nedo_accum_hinge_bend<<<b_hg, 256, 0, st->stream>>>(
                  view.num_hinges, st->hinges.ptr, st->x_cand.ptr, st->x_prev.ptr, h, st->edge_dx_accum.ptr);
              kernel_nedo_apply_dx_accum<<<b_v, 256, 0, st->stream>>>(
                  n, 0.85f, st->edge_dx_accum.ptr, st->x_cand.ptr);
            }
          }
        }

        run_project_cloth_tris_colliders(t_sub);
        run_project_collider_pts_tris(t_sub);
        run_project_colliders(st->x_cand.ptr, t_sub, 0, 2, 0.0f);

        if (use_self_col) {
          /* Fresh swept VT + EE broadphase on post-XPBD positions so zero pairs are stale! */
          launch_nedo_compact_vt_broadphase<true>(st,
                                                  n,
                                                  view.num_tris,
                                                  verlet_qr,
                                                  params.collision_margin,
                                                  bp_cell_size,
                                                  st->x_prev.ptr,
                                                  st->x_cand.ptr,
                                                  view.rest_pos != nullptr,
                                                  view.island_id != nullptr);
          if (use_ee_self_col) {
            launch_nedo_compact_ee_broadphase<true>(st,
                                                    st->num_edges,
                                                    verlet_qr,
                                                    params.collision_margin,
                                                    bp_cell_size,
                                                    0,
                                                    st->x_prev.ptr,
                                                    st->x_cand.ptr,
                                                    view.rest_pos != nullptr,
                                                    view.island_id != nullptr);
          }
          /* Interleaved VT+EE (friction active on ALL passes!) + 1 gentle Jacobi smooth restore,
           * ALWAYS ENDING ON PURE VT+EE + COLLIDER PASSES so tight creases stay cleanly separated! */
          const int32_t final_vt_passes = (substeps == 1) ? 6 : 4;
          for (int32_t sp = 0; sp < final_vt_passes; ++sp) {
            run_self_vt_ee_passes(1, 0, true, 0);
            if (sp == 0 && cloth_smooth_iters > 0 && (use_colored_edges || use_colored_cons)) {
              run_jacobi_smooth(1);
            }
          }
        }
        /* Final bilateral stitch/pin polish before final collider projection so stitched seams
         * close cleanly to exact rest_length without Jacobi valence dilution. */
        if (use_colored_cons) {
          emit_colored_cons_pass();
          emit_colored_cons_pass();
          run_project_colliders(st->x_cand.ptr, t_sub, 0, 2, 0.0f);
        }
        run_project_cloth_tris_colliders(t_sub);
        run_project_collider_pts_tris(t_sub);
      }

      /* Post-GNN Colored Polar-Decomposition TETARAPNORMVOL Softbody Polish. */
      if (use_colored_tets) {
        st->L_tet.zero(size_t(st->num_xpbd_tets) * 2, st->stream);
        const int b_xtet = (st->num_xpbd_tets + 255) / 256;
        kernel_nedo_xpbd_init_tet_rotations_f4<<<b_xtet, 256, 0, st->stream>>>(
            st->num_xpbd_tets, st->xpbd_tets.ptr, st->x_cand.ptr, st->tet_quats.ptr);
        if (use_colored_cons && cons_grid_cap > 0) {
          st->L_cons.zero(size_t(cons_grid_cap), st->stream);
        }
        kernel_nedo_set_f32<<<1, 1, 0, st->stream>>>(st->d_substep_t.ptr, t_sub);
        for (int32_t ch = 0; ch < tet_num_chunks; ++ch) {
          if (fuse_tet_colors && !use_colored_cons) {
            emit_colored_tet_pass(tet_chunk_iters);
          }
          else {
            for (int32_t k = 0; k < tet_chunk_iters; ++k) {
              emit_colored_tet_pass(1);
              emit_colored_cons_pass();
            }
          }
          run_project_cloth_tris_colliders(t_sub);
          run_project_collider_pts_tris(t_sub);
          run_project_colliders(st->x_cand.ptr, t_sub, 0, 2, 0.0f);
        }
        /* Match XPBD post-chunk softbody polish: gentle Jacobi tet smoothing (<=4 passes) +
         * 2 final TetARAP volume-restoration sweeps + final surface/sharp-corner collider push! */
        const int32_t tet_smooth = std::min(eff_smooth_iters, 4);
        if (tet_smooth > 0) {
          cudaMemsetAsync(st->edge_dx_accum.ptr, 0, n_graph_copy * sizeof(float4), st->stream);
          for (int32_t sp = 0; sp < tet_smooth; ++sp) {
            kernel_nedo_xpbd_tet_arap_jacobi<<<b_xtet, 256, 0, st->stream>>>(
                st->num_xpbd_tets,
                h,
                st->xpbd_tets.ptr,
                st->tet_quats.ptr,
                st->L_tet.ptr,
                st->x_cand.ptr,
                st->x_prev.ptr,
                st->edge_dx_accum.ptr);
            kernel_nedo_apply_jacobi_smooth_dx<<<b_v, 256, 0, st->stream>>>(
                n, st->x_cand.ptr, st->edge_dx_accum.ptr);
          }
          emit_colored_tet_pass(2);
          run_project_cloth_tris_colliders(t_sub);
          run_project_collider_pts_tris(t_sub);
        }
      }
      else if (b_tet > 0) {
        for (int tp = 0; tp < 24; ++tp) {
          cudaMemsetAsync(st->edge_dx_accum.ptr, 0, n_graph_copy * sizeof(float4), st->stream);
          kernel_nedo_accum_tet_xpbd<<<b_tet, 256, 0, st->stream>>>(
              view.num_tets,
              st->tets.ptr,
              st->x_cand.ptr,
              view.rest_pos ? st->rest_pos.ptr : nullptr,
              h * h,
              st->edge_dx_accum.ptr);
          kernel_nedo_apply_dx_accum<<<b_v, 256, 0, st->stream>>>(
              n, 0.85f, st->edge_dx_accum.ptr, st->x_cand.ptr);
          if ((tp & 3) == 3) {
            run_project_cloth_tris_colliders(t_sub);
            run_project_collider_pts_tris(t_sub);
            run_project_colliders(st->x_cand.ptr, t_sub, 0, 0, 0.0f);
          }
        }
      }

      /* Post-GNN exact Houdini-64bit Fused Balloon Overpressure + Colored GS Membrane + Bend! */
      if (use_graphed_balloon) {
        st->L_edge.zero(l_edge_zero_cnt, st->stream);
        if (use_colored_bends) {
          st->L_bend.zero(l_bend_zero_cnt, st->stream);
          if (use_jacobi_bend) {
            st->edge_dx_accum.zero(n_graph_copy, st->stream);
          }
        }
        st->L_balloons.zero(size_t(view.num_balloons), st->stream);
        st->pressure_grad.zero(use_padded_tear_colors ? st->pressure_grad.capacity : size_t(n),
                               st->stream);
        if (use_colored_cons && cons_grid_cap > 0) {
          st->L_cons.zero(size_t(cons_grid_cap), st->stream);
        }
        kernel_nedo_set_f32<<<1, 1, 0, st->stream>>>(st->d_substep_t.ptr, t_sub);
        run_project_colliders(st->x_cand.ptr, t_sub, 0, 2, 0.0f);
        for (int32_t ch = 0; ch < bal_num_chunks; ++ch) {
          for (int32_t k = 0; k < bal_chunk_iters; ++k) {
            /* Solve balloon volume pressure BEFORE edge stretch & bend so every iteration
             * finishes with inextensible surface edges & smooth pole rings (zero pole blowout!). */
            kernel_nedo_xpbd_pressure_fused_balloons<<<view.num_balloons, 256, 0, st->stream>>>(
                view.num_balloons,
                st->balloons.ptr,
                h,
                st->tris.ptr,
                st->x_cand.ptr,
                st->x_prev.ptr,
                st->pressure_grad.ptr,
                st->L_balloons.ptr);
            emit_colored_edge_pass((k & 1) != 0);
            emit_colored_bend_pass();
            emit_colored_cons_pass();
          }
          run_project_cloth_tris_colliders(t_sub);
          run_project_collider_pts_tris(t_sub);
          run_project_colliders(st->x_cand.ptr, t_sub, 0, 2, 0.0f);
        }
        /* Full post-solve Jacobi edge smoothing with interleaved exact balloon pressure
         * preservation (matches XPBD S07!). */
        for (int32_t sp = 0; sp < eff_smooth_iters; ++sp) {
          run_jacobi_smooth(1);
          kernel_nedo_xpbd_pressure_fused_balloons<<<view.num_balloons, 256, 0, st->stream>>>(
              view.num_balloons,
              st->balloons.ptr,
              h,
              st->tris.ptr,
              st->x_cand.ptr,
              st->x_prev.ptr,
              st->pressure_grad.ptr,
              st->L_balloons.ptr);
        }
        run_project_cloth_tris_colliders(t_sub);
        run_project_collider_pts_tris(t_sub);
      }
      else if (view.num_balloons > 0 && view.balloons && view.num_tris > 0 && st->num_edges > 0) {
        const int b_edge = (st->num_edges + 255) / 256;
        for (int bp = 0; bp < 24; ++bp) {
          cudaMemsetAsync(st->edge_dx_accum.ptr, 0, n_graph_copy * sizeof(float4), st->stream);
          kernel_nedo_accum_edge_stretch<<<b_edge, 256, 0, st->stream>>>(st->num_edges,
                                                                         st->edge_v0.ptr,
                                                                         st->edge_v1.ptr,
                                                                         st->edge_rest_len.ptr,
                                                                         st->x_cand.ptr,
                                                                         st->edge_dx_accum.ptr);
          kernel_nedo_apply_dx_accum<<<b_v, 256, 0, st->stream>>>(
              n, 0.80f, st->edge_dx_accum.ptr, st->x_cand.ptr);

          cudaMemsetAsync(
              st->balloon_vol.ptr, 0, size_t(view.num_balloons) * sizeof(double), st->stream);
          cudaMemsetAsync(
              st->balloon_denom.ptr, 0, size_t(view.num_balloons) * sizeof(double), st->stream);
          cudaMemsetAsync(st->edge_dx_accum.ptr, 0, n_graph_copy * sizeof(float4), st->stream);
          for (int32_t bi = 0; bi < view.num_balloons; ++bi) {
            const DeformableCudaBalloon &bal = view.balloons[bi];
            if (bal.tri_count <= 0 || bal.vert_count <= 0) {
              continue;
            }
            const int b_btri = (bal.tri_count + 255) / 256;
            const int b_bvert = (bal.vert_count + 255) / 256;
            kernel_nedo_balloon_vol_grad<<<b_btri, 256, 0, st->stream>>>(
                bal, st->tris.ptr, st->x_cand.ptr, st->balloon_vol.ptr + bi, st->edge_dx_accum.ptr);
            kernel_nedo_balloon_vol_denom<<<b_bvert, 256, 0, st->stream>>>(
                bal,
                n,
                st->inv_mass.ptr,
                st->pinned.ptr,
                st->edge_dx_accum.ptr,
                st->balloon_denom.ptr + bi);
            kernel_nedo_balloon_vol_apply<<<b_bvert, 256, 0, st->stream>>>(
                bal,
                n,
                st->balloon_vol.ptr + bi,
                st->balloon_denom.ptr + bi,
                st->edge_dx_accum.ptr,
                h * h,
                st->x_cand.ptr);
          }

          if ((bp & 3) == 3) {
            run_project_cloth_tris_colliders(t_sub);
            run_project_collider_pts_tris(t_sub);
            run_project_colliders(st->x_cand.ptr, t_sub, 0, 0, 0.0f);
          }
        }
      }

      /* Post-GNN Hair/Strand Alternating Symmetric GS + Houdini Jacobi Smoothing + Self-Collision!
       * Chebyshev is intentionally disabled on 1D hair strands to prevent ramen-noodle crimping. */
      if (b_rod > 0) {
        if (use_graphed_hair) {
          st->L_edge.zero(l_edge_zero_cnt, st->stream);
          if (use_colored_cons && cons_grid_cap > 0) {
            st->L_cons.zero(size_t(cons_grid_cap), st->stream);
          }
          kernel_nedo_set_f32<<<1, 1, 0, st->stream>>>(st->d_substep_t.ptr, t_sub);
          for (int32_t ch = 0; ch < hair_num_chunks; ++ch) {
            for (int32_t k = 0; k < hair_chunk_iters; ++k) {
              emit_colored_edge_pass((k & 1) != 0);
              emit_colored_cons_pass();
            }
            if (ch + 1 < hair_num_chunks) {
              run_project_colliders(st->x_cand.ptr, t_sub, 0, 0, 0.0f);
            }
          }
          run_jacobi_smooth(eff_smooth_iters);
          if (params.enable_self_collision != 0 && st->num_edges > 0) {
            launch_nedo_compact_ee_broadphase<false>(st,
                                                     st->num_edges,
                                                     verlet_qr,
                                                     params.collision_margin,
                                                     bp_cell_size,
                                                     1,
                                                     st->x_prev.ptr,
                                                     st->x_cand.ptr,
                                                     view.rest_pos != nullptr,
                                                     view.island_id != nullptr);
            run_self_vt_ee_passes(2, 0, true, 1);
            /* Restore hair segment lengths via Jacobi smoothing after EE self-collision so
             * colliding tips never retain +/-40% compression/stretch kinks! */
            run_jacobi_smooth(std::max(eff_smooth_iters, 4));
            if (use_colored_cons) {
              emit_colored_cons_pass();
              emit_colored_cons_pass();
            }
          }
        }
        else {
          cudaMemcpyAsync(st->cheb_prev.ptr,
                          st->x_cand.ptr,
                          n_graph_copy * sizeof(float4),
                          cudaMemcpyDeviceToDevice,
                          st->stream);
          const float rod_rho = 0.94f;
          float omega_r = 1.0f;
          for (int rp = 0; rp < 24; ++rp) {
            omega_r = (rp == 0) ? 1.0f :
                      (rp == 1) ? (2.0f / (2.0f - rod_rho * rod_rho)) :
                                  std::min(4.0f / (4.0f - rod_rho * rod_rho * omega_r), 1.70f);
            cudaMemsetAsync(st->edge_dx_accum.ptr, 0, n_graph_copy * sizeof(float4), st->stream);
            kernel_nedo_accum_rod_stretch<<<b_rod, 256, 0, st->stream>>>(
                view.num_rods, n, st->rods.ptr, st->x_cand.ptr, st->edge_dx_accum.ptr);
            kernel_nedo_apply_dx_chebyshev<<<b_v, 256, 0, st->stream>>>(
                n, 0.85f, omega_r, st->edge_dx_accum.ptr, st->cheb_prev.ptr, st->x_cand.ptr);
          }
        }
      }

      /* Post-GNN Race-Free Houdini Granular Stacking Polish (80+ passes/substep + SOR repulsion!). */
      if (use_grains && b_gr > 0) {
        for (int gp = 0; gp < grain_passes; ++gp) {
          if ((gp & 7) == 0) {
            cudaMemsetAsync(st->cell_head.ptr, 0xFF, kHashSize * sizeof(int32_t), st->stream);
            kernel_nedo_hash_insert_grains<<<b_gr, 256, 0, st->stream>>>(view.num_grains,
                                                                         st->grain_indices.ptr,
                                                                         st->x_cand.ptr,
                                                                         inv_grain_cell,
                                                                         st->cell_head.ptr,
                                                                         st->entry_next.ptr);
          }
          cudaMemcpyAsync(st->x_prop.ptr,
                          st->x_cand.ptr,
                          n_graph_copy * sizeof(float4),
                          cudaMemcpyDeviceToDevice,
                          st->stream);
          kernel_nedo_polish_grains<<<b_gr, 256, 0, st->stream>>>(
              view.num_grains,
              st->grain_indices.ptr,
              st->x_cand.ptr,
              st->x_prev.ptr,
              view.friction_static ? st->friction_static.ptr : nullptr,
              view.friction_dynamic ? st->friction_dynamic.ptr : nullptr,
              view.cohesion ? st->cohesion.ptr : nullptr,
              view.grain_kr ? st->grain_kr.ptr : nullptr,
              view.grain_wr ? st->grain_wr.ptr : nullptr,
              view.grain_ka ? st->grain_ka.ptr : nullptr,
              view.grain_shock_scale ? st->grain_shock_scale.ptr : nullptr,
              view.collision_group ? st->collision_group.ptr : nullptr,
              st->d_frame_scalars.ptr,
              h,
              grain_passes,
              inv_grain_cell,
              params.collision_margin,
              params.layer_shock,
              params.ground_plane,
              params.ground_height,
              params.ground_friction,
              params.static_threshold,
              params.dynamic_scale,
              st->cell_head.ptr,
              st->entry_next.ptr,
              st->x_prop.ptr,
              st->in_contact.ptr);
          cudaMemcpyAsync(st->x_cand.ptr,
                          st->x_prop.ptr,
                          n_graph_copy * sizeof(float4),
                          cudaMemcpyDeviceToDevice,
                          st->stream);
          if (has_mesh_colliders && (gp & 7) == 7) {
            run_project_colliders(st->x_cand.ptr, t_sub, 0, 0, 0.0f);
          }
        }
        /* Support bilateral constraints even when coexisting with grains! */
        if (use_colored_cons && !is_cloth_shell && !use_colored_tets && !use_graphed_balloon &&
            !use_graphed_hair)
        {
          st->L_cons.zero(size_t(cons_grid_cap), st->stream);
          kernel_nedo_set_f32<<<1, 1, 0, st->stream>>>(st->d_substep_t.ptr, t_sub);
          for (int ci = 0; ci < 8; ++ci) {
            emit_colored_cons_pass();
          }
        }
      }

      /* Final post-iteration O(1) SDF/BVH rigid collider & ground safety clamp + Coulomb friction.
       * On volumetric tet softbodies (`use_colored_tets`) and cloth shells (`is_cloth_shell`,
       * including S04 animated sphere), use exact per-pass XPBD friction (mode 2) matching the
       * inter-chunk passes without `dn_load` bloat! */
      run_project_colliders(st->x_cand.ptr,
                            t_sub,
                            absorb_col_catapult,
                            (use_colored_tets || is_cloth_shell) ? 2 : 1,
                            balloon_rolling_damp);

      /* 5c. Finish substep: BDF2/BDF1 velocity update, bounce restitution & balloon rolling resistance. */
      kernel_nedo_finish_substep<<<b_v, 256, 0, st->stream>>>(
          n,
          st->x_cand.ptr,
          st->x_prev.ptr,
          st->plast_pos.ptr,
          st->in_contact.ptr,
          view.is_grain_flag ? st->is_grain_flag.ptr : nullptr,
          st->fallback.ptr,
          st->d_frame_scalars.ptr,
          s,
          use_bdf2,
          inv_h,
          params.max_velocity,
          params.max_acceleration,
          st->pos.ptr,
          st->prev_pos.ptr,
          st->vel.ptr,
          st->prev_vel.ptr);
      if (any_collider_bounce && view.num_collider_metas > 0) {
        kernel_nedo_collider_bounce<<<b_v128, 128, 0, st->stream>>>(
            n,
            t_sub,
            inv_substeps,
            inv_h,
            params.collision_margin,
            params.max_velocity,
            st->in_contact.ptr,
            st->collider_inside_mask.ptr,
            st->inv_mass.ptr,
            st->pinned.ptr,
            view.radius ? st->radius.ptr : nullptr,
            st->pos.ptr,
            st->prev_vel.ptr,
            view.num_collider_metas,
            st->collider_metas.ptr,
            st->bvh_nodes.ptr,
            st->col_tri_hot_curr.ptr,
            st->col_tri_hot_prev.ptr,
            st->collider_tris.ptr,
            st->vel.ptr);
      }
      if (view.num_balloons > 0 && params.ground_plane != 0) {
        kernel_nedo_balloon_rolling_resistance<<<view.num_balloons, 256, 0, st->stream>>>(
            view.num_balloons,
            st->balloons.ptr,
            h,
            params.ground_plane,
            params.ground_height,
            st->inv_mass.ptr,
            st->pinned.ptr,
            st->pos.ptr,
            st->vel.ptr);
      }
    }
  };

  /* Build Whole-Frame Graph Cache Key and launch 1 SINGLE cached CUDA Graph (unless detailed
   * per-stage CUDA event breakdown `VELLUM_PROF_DETAIL=1` is requested). */
  if (!prof_detail) {
    NedoFrameGraphKey key{};
    std::memset(&key, 0, sizeof(key));
    key.n = n;
    key.substeps = substeps;
    key.eff_gnn_iters = eff_gnn_iters;
    key.num_tris = view.num_tris;
    key.num_hinges = view.num_hinges;
    key.num_tets = view.num_tets;
    key.num_balloons = view.num_balloons;
    key.num_rods = view.num_rods;
    key.num_grains = view.num_grains;
    key.num_edges = st->num_edges;
    key.num_xpbd_edges = st->num_xpbd_edges;
    key.num_xpbd_edge_colors = st->num_xpbd_edge_colors;
    key.edge_color_slots = edge_color_slots;
    key.num_xpbd_bends = st->num_xpbd_bends;
    key.num_xpbd_bend_colors = st->num_xpbd_bend_colors;
    key.bend_color_slots = bend_color_slots;
    key.num_xpbd_tets = st->num_xpbd_tets;
    key.num_xpbd_tet_colors = st->num_xpbd_tet_colors;
    key.cons_grid_cap = cons_grid_cap;
    key.num_constraints_exact = fuse_cons_colors ? 0 : view.num_constraints;
    key.num_xpbd_cons_colors_exact = fuse_cons_colors ? 0 : st->num_xpbd_cons_colors;
    key.num_collider_metas = view.num_collider_metas;
    key.num_collider_pts = view.num_collider_pts;
    key.params_iterations = params.iterations;
    key.params_smoothing_iterations = params.smoothing_iterations;
    key.bp_sorted_cap = st->bp_sorted_cap;
    key.bp_large_cap = st->bp_large_cap;
    key.use_bdf2 = use_bdf2;
    key.absorb_col_catapult = absorb_col_catapult;
    key.ground_plane = params.ground_plane;
    key.topo_version = st->topo_version;
    key.cons_topo_version = fuse_cons_colors ? 0 : st->cons_topo_version;
    key.balloons_version = st->balloons_version;
    key.weights_version = st->weights.uploaded_version;

    key.use_dat = use_dat;
    key.run_gnn_pass = run_gnn_pass;
    key.use_self_col = use_self_col;
    key.use_ee_self_col = use_ee_self_col;
    key.use_grains = use_grains;
    key.is_cloth_shell = is_cloth_shell;
    key.init_multi_island_cloth = st->init_multi_island_cloth;
    key.has_animated_collider = has_animated_collider;
    key.any_collider_bounce = any_collider_bounce;
    key.use_colored_edges = use_colored_edges;
    key.use_colored_bends = use_colored_bends;
    key.use_padded_tear_colors = use_padded_tear_colors;
    key.use_colored_tets = use_colored_tets;
    key.use_colored_cons = use_colored_cons;
    key.use_cloth_cheb = use_cloth_cheb;
    key.fuse_edge_colors = fuse_edge_colors;
    key.fuse_bend_colors = fuse_bend_colors;
    key.use_jacobi_bend = use_jacobi_bend;
    key.fuse_cons_colors = fuse_cons_colors;
    key.fuse_tet_colors = fuse_tet_colors;
    key.has_cloth_aero = has_cloth_aero;
    key.has_cloth_aero_tris = st->has_cloth_aero_tris;
    key.has_rod_aero = has_rod_aero;
    key.has_sdf = (sdf_ptr != nullptr);
    key.has_rest_pos = (view.rest_pos != nullptr);
    key.has_island_id = (view.island_id != nullptr);
    key.has_radius = (view.radius != nullptr);
    key.has_damping = (view.damping != nullptr);
    key.has_body_id = (view.body_id != nullptr);
    key.has_fric_s = (view.friction_static != nullptr);
    key.has_fric_d = (view.friction_dynamic != nullptr);
    key.has_cohesion = (view.cohesion != nullptr);
    key.has_grain_kr = (view.grain_kr != nullptr);
    key.has_grain_wr = (view.grain_wr != nullptr);
    key.has_grain_ka = (view.grain_ka != nullptr);
    key.has_grain_shock = (view.grain_shock_scale != nullptr);
    key.has_col_group = (view.collision_group != nullptr);
    key.has_is_grain = (view.is_grain_flag != nullptr);
    key.has_self_col_flag = (view.self_collide_flag != nullptr);

    key.h = h;
    key.cloth_stiff_scale = cloth_stiff_scale;
    key.mass_scale_cloth = mass_scale_cloth;
    key.bal_mass_scale = bal_mass_scale;
    key.rod_mass_scale = rod_mass_scale;
    key.k_body = k_body;
    key.k_cloth = k_cloth;
    key.collision_margin = params.collision_margin;
    key.layer_shock = params.layer_shock;
    key.ground_height = params.ground_height;
    key.ground_friction = params.ground_friction;
    key.static_threshold = params.static_threshold;
    key.dynamic_scale = params.dynamic_scale;
    key.global_damping = params.global_damping;
    key.air_resistance = params.air_resistance;
    key.air_drag = params.air_drag;
    key.air_lift = params.air_lift;
    key.turbulence_strength = params.turbulence_strength;
    key.turbulence_scale = params.turbulence_scale;
    key.turbulence_speed = params.turbulence_speed;
    key.max_velocity = params.max_velocity;
    key.max_acceleration = params.max_acceleration;
    key.max_log_scale = max_log_scale;
    key.dat_gamma = dat_gamma;
    key.dat_trust_radius = dat_trust_radius;
    key.inv_grain_cell = inv_grain_cell;
    key.balloon_rolling_damp = balloon_rolling_damp;
    key.verlet_qr = verlet_qr;
    key.bp_inv_cell = bp_inv_cell;

    key.p_pos = st->pos.ptr;
    key.p_rest_pos = st->rest_pos.ptr;
    key.p_island_id = st->island_id.ptr;
    key.p_xcand = st->x_cand.ptr;
    key.p_xprev = st->x_prev.ptr;
    key.p_xprop = st->x_prop.ptr;
    key.p_xballistic = st->x_ballistic.ptr;
    key.p_max_pen_accum = st->max_pen_accum.ptr;
    key.p_tris = st->tris.ptr;
    key.p_hinges = st->hinges.ptr;
    key.p_edges = st->xpbd_edges.ptr;
    key.p_bends = st->xpbd_bends.ptr;
    key.p_tets = st->xpbd_tets.ptr;
    key.p_tet_quats = st->tet_quats.ptr;
    key.p_l_tet = st->L_tet.ptr;
    key.p_bal = st->balloons.ptr;
    key.p_pressure_grad = st->pressure_grad.ptr;
    key.p_l_balloons = st->L_balloons.ptr;
    key.p_is_balloon = st->is_balloon_flag.ptr;
    key.p_rods = st->rods.ptr;
    key.p_cons = st->constraints.ptr;
    key.p_cons_idx = st->xpbd_cons_color_indices.ptr;
    key.p_l_cons = st->L_cons.ptr;
    key.p_stitch_partner = have_cons_buffers ? st->stitch_partner.ptr : nullptr;
    key.p_vcons_off = have_cons_buffers ? st->vert_cons_offsets.ptr : nullptr;
    key.p_vcons_idx = have_cons_buffers ? st->vert_cons_indices.ptr : nullptr;
    key.p_cheb_prev = st->cheb_prev.ptr;
    key.p_cheb_curr = st->cheb_curr.ptr;
    key.p_col_metas = st->collider_metas.ptr;
    key.p_col_hot_curr = st->col_tri_hot_curr.ptr;
    key.p_col_hot_prev = st->col_tri_hot_prev.ptr;
    key.p_col_tris = st->collider_tris.ptr;
    key.p_col_pts = st->collider_pts.ptr;
    key.p_bvh = st->bvh_nodes.ptr;
    key.p_sdf = sdf_ptr;
    key.p_inside_mask = st->collider_inside_mask.ptr;
    key.p_extra_forces = st->extra_forces.ptr;
    key.p_tri_aabb_lo = st->tri_aabb_lo.ptr;
    key.p_tri_aabb_hi = st->tri_aabb_hi.ptr;
    key.p_edge_aabb_lo = st->edge_aabb_lo.ptr;
    key.p_edge_aabb_hi = st->edge_aabb_hi.ptr;
    key.p_edge_meta = st->edge_meta.ptr;
    key.p_edge_v_packed = st->edge_v_packed.ptr;
    key.p_bp_sorted_lo = st->bp_sorted_lo.ptr;
    key.p_bp_sorted_hi = st->bp_sorted_hi.ptr;
    key.p_bp_sorted_meta = st->bp_sorted_meta.ptr;
    key.p_tri_meta = st->tri_meta.ptr;
    key.p_tri_v_packed = st->tri_v_packed.ptr;
    key.p_bp_large_tris = st->bp_large_tris.ptr;
    key.p_grain_kr = st->grain_kr.ptr;
    key.p_grain_wr = st->grain_wr.ptr;
    key.p_grain_ka = st->grain_ka.ptr;
    key.p_grain_shock = st->grain_shock_scale.ptr;
    key.p_col_group = st->collision_group.ptr;

    if (!st->frame_graph_valid || !(st->frame_graph_key == key)) {
      /* On live tearing (S05), allow ONE instantiation of the fixed-slot padded graph so all
       * subsequent tear frames hit 0.2ms in-place cudaGraphExecUpdate instead of un-graphed fallback! */
      const bool need_initial_padded_graph =
          (use_padded_tear_colors && !st->padded_tear_graph_ready);
      const bool allow_graph_instantiate =
          (!st->had_live_topo_change || need_initial_padded_graph || st->topo_stable_frames >= 6);
      bool updated_in_place = false;
      cudaGraph_t raw_g = nullptr;
      if (st->frame_graph_exec != nullptr || allow_graph_instantiate) {
        if (cudaStreamBeginCapture(st->stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
          emit_full_frame();
          if (cudaStreamEndCapture(st->stream, &raw_g) == cudaSuccess && raw_g != nullptr) {
            if (st->frame_graph_exec != nullptr && !need_initial_padded_graph) {
#if CUDART_VERSION >= 12000
              cudaGraphExecUpdateResultInfo uinfo{};
              if (cudaGraphExecUpdate(st->frame_graph_exec, raw_g, &uinfo) == cudaSuccess &&
                  uinfo.result == cudaGraphExecUpdateSuccess)
              {
                st->frame_graph_key = key;
                st->frame_graph_valid = true;
                updated_in_place = true;
              }
              else {
                (void)cudaGetLastError();
              }
#else
              cudaGraphNode_t err_node = nullptr;
              cudaGraphExecUpdateResult ures = cudaGraphExecUpdateError;
              if (cudaGraphExecUpdate(st->frame_graph_exec, raw_g, &err_node, &ures) ==
                      cudaSuccess &&
                  ures == cudaGraphExecUpdateSuccess)
              {
                st->frame_graph_key = key;
                st->frame_graph_valid = true;
                updated_in_place = true;
              }
              else {
                (void)cudaGetLastError();
              }
#endif
            }
            if (!updated_in_place) {
              if (st->frame_graph_exec != nullptr) {
                cudaStreamSynchronize(st->stream);
                cudaGraphExecDestroy(st->frame_graph_exec);
                st->frame_graph_exec = nullptr;
              }
              st->frame_graph_valid = false;
              if (allow_graph_instantiate) {
                if (cudaGraphInstantiate(&st->frame_graph_exec, raw_g, nullptr, nullptr, 0) ==
                    cudaSuccess)
                {
                  st->frame_graph_key = key;
                  st->frame_graph_valid = true;
                  if (use_padded_tear_colors) {
                    st->padded_tear_graph_ready = true;
                  }
                }
                else {
                  (void)cudaGetLastError();
                }
              }
            }
            cudaGraphDestroy(raw_g);
          }
          else {
            (void)cudaGetLastError();
          }
        }
        else {
          (void)cudaGetLastError();
        }
      }
      else if (st->frame_graph_exec != nullptr) {
        cudaStreamSynchronize(st->stream);
        st->invalidate_graphs();
      }
    }

    if (st->frame_graph_valid && st->frame_graph_exec != nullptr) {
      cudaGraphLaunch(st->frame_graph_exec, st->stream);
    }
    else {
      emit_full_frame();
    }
  }
  else {
    emit_full_frame();
  }

  cudaEventRecord(st->ev_kernel_end, st->stream);

  /* 6. Pinned async D2H of pos/prev_pos/vel/prev_vel/contacts (+ breakable constraint flags!).
   *    Downloading prev_pos/prev_vel keeps host history fresh across S05 tearing uploads (~0.04ms). */
  st->pos.download(st->h_pos.ptr, size_t(n), st->stream);
  st->vel.download(st->h_vel.ptr, size_t(n), st->stream);
  if (view.prev_pos != nullptr) {
    st->prev_pos.download(st->h_prev_pos.ptr, size_t(n), st->stream);
  }
  if (view.prev_vel != nullptr) {
    st->prev_vel.download(st->h_prev_vel.ptr, size_t(n), st->stream);
  }
  if (st->has_breakable_cons && view.num_constraints > 0 && view.constraints != nullptr) {
    st->h_constraints.ensure(size_t(view.num_constraints));
    st->constraints.download(st->h_constraints.ptr, size_t(view.num_constraints), st->stream);
  }
  st->contact_counter.download(st->h_contacts.ptr, 1, st->stream);

  cudaEventRecord(st->ev_end, st->stream);
  const cudaError_t cerr = cudaStreamSynchronize(st->stream);
  if (cerr != cudaSuccess) {
    res.error = std::string("CUDA NeDO execution error: ") + cudaGetErrorString(cerr);
    return res;
  }

  std::memcpy(view.pos, st->h_pos.ptr, size_t(n) * sizeof(DeformableCudaVec3));
  std::memcpy(view.vel, st->h_vel.ptr, size_t(n) * sizeof(DeformableCudaVec3));
  if (view.prev_pos != nullptr) {
    std::memcpy(view.prev_pos, st->h_prev_pos.ptr, size_t(n) * sizeof(DeformableCudaVec3));
  }
  if (view.prev_vel != nullptr) {
    std::memcpy(view.prev_vel, st->h_prev_vel.ptr, size_t(n) * sizeof(DeformableCudaVec3));
  }
  if (st->has_breakable_cons && view.num_constraints > 0 && view.constraints != nullptr) {
    auto *dst_c = const_cast<DeformableCudaConstraint *>(view.constraints);
    for (int32_t ci = 0; ci < view.num_constraints; ++ci) {
      dst_c[ci].flags = st->h_constraints.ptr[ci].flags;
    }
  }
  const int32_t h_contacts = *st->h_contacts.ptr;

  float kern_ms = 0.0f, total_ms = 0.0f;
  cudaEventElapsedTime(&kern_ms, st->ev_start, st->ev_kernel_end);
  cudaEventElapsedTime(&total_ms, st->ev_start, st->ev_end);

  if (prof_enabled || prof_detail) {
    float h_ls[3] = {};
    NedoRmsStats h_st{};
    st->log_scale.download(h_ls, 3, st->stream);
    st->rms_stats.download(&h_st, 1, st->stream);
    cudaStreamSynchronize(st->stream);
    double cat_ms[PROF_NUM] = {};
    for (const ProfSpan &sp : prof_spans) {
      float dt_ms = 0.0f;
      cudaEventElapsedTime(&dt_ms, sp.a, sp.b);
      cat_ms[sp.cat] += double(dt_ms);
      cudaEventDestroy(sp.a);
      cudaEventDestroy(sp.b);
    }
    const double accounted = cat_ms[PROF_BP] + cat_ms[PROF_FEM] + cat_ms[PROF_GNN] +
                             cat_ms[PROF_COL] + cat_ms[PROF_DAT];
    const double other_ms = std::max(double(kern_ms) - accounted, 0.0);
    std::fprintf(stderr,
                 "[NEDO_PROF] n=%d sub=%d it=%d | ls=(%.2f,%.2f,%.2f) peak=%.3e free=%d act=%d | "
                 "bp=%.2fms fem=%.2fms gnn=%.2fms col=%.2fms "
                 "dat=%.2fms other=%.2fms | kern=%.2fms d2h=%.2fms total=%.2fms\n",
                 n,
                 substeps,
                 eff_gnn_iters,
                 double(h_ls[0]),
                 double(h_ls[1]),
                 double(h_ls[2]),
                 double(h_st.peak),
                 h_st.num_free,
                 h_st.active_count,
                 cat_ms[PROF_BP],
                 cat_ms[PROF_FEM],
                 cat_ms[PROF_GNN],
                 cat_ms[PROF_COL],
                 cat_ms[PROF_DAT],
                 other_ms,
                 double(kern_ms),
                 double(std::max(total_ms - kern_ms, 0.0f)),
                 double(total_ms));
  }

  res.success = true;
  res.active_contacts = h_contacts;
  res.kernel_ms = kern_ms;
  res.d2h_ms = std::max(total_ms - kern_ms, 0.0f);
  res.gpu_ms = total_ms;
  return res;
}

bool deformable_nedo_cuda_gnn_forward_raw(const DeformableNedoWeightsView &weights,
                                          const DeformableNedoGraphView &graph,
                                          const DeformableCudaVec3 *grad,
                                          const DeformableCudaVec3 *last_grad,
                                          const DeformableCudaVec3 *last_update,
                                          const uint8_t *pinned,
                                          const float log_scale_in[3],
                                          const float max_log_scale,
                                          const bool clamp_max_log_scale,
                                          DeformableCudaVec3 *r_update,
                                          float r_next_log_scale[3],
                                          float *r_grad_rms,
                                          std::string &r_error)
{
  const int32_t n = graph.num_verts;
  if (n <= 0) {
    return true;
  }

  DeformableNedoCudaResidentState st;
  if (!st.weights.upload_from_view(weights, st.stream, r_error)) {
    return false;
  }

  const int32_t nnz = graph.row_ptr[n];
  bool ok = true;
  ok &= st.grad_bl.upload(grad, size_t(n), st.stream);
  ok &= st.last_grad.upload(last_grad, size_t(n), st.stream);
  ok &= st.last_update.upload(last_update, size_t(n), st.stream);
  ok &= st.pinned.upload(pinned, size_t(n), st.stream);
  ok &= st.log_scale.upload(log_scale_in, 3, st.stream);
  ok &= st.row_ptr.upload(graph.row_ptr, size_t(n) + 1, st.stream);
  ok &= st.neighbors.upload(graph.neighbors, size_t(nnz), st.stream);
  ok &= st.inv_degree.upload(graph.inv_degree, size_t(n), st.stream);
  ok &= st.raw_grad_nedo.ensure(size_t(n));
  ok &= st.direction.ensure(size_t(n));
  ok &= st.dat_disp.ensure(size_t(n));
  ok &= st.H0.ensure(size_t(n + 16) * 96);
  st.H0.zero(size_t(n + 16) * 96, st.stream);
  ok &= st.V.ensure(size_t(n) * 96);
  ok &= st.pool_accum.ensure(96);
  ok &= st.rms_stats.ensure(1);
  if (!ok) {
    r_error = "CUDA allocation/upload failed in raw GNN verification";
    return false;
  }

  launch_nedo_gnn_pass(
      &st, n, st.grad_bl.ptr, 0, max_log_scale, clamp_max_log_scale ? 1 : 0, nullptr, 1.0f, 1.0f, 0);

  const int b_v = (n + 255) / 256;
  kernel_nedo_emit_raw_update<<<b_v, 256, 0, st.stream>>>(
      n, st.direction.ptr, st.log_scale.ptr, st.dat_disp.ptr);

  NedoRmsStats h_stats{};
  st.dat_disp.download(r_update, size_t(n), st.stream);
  st.log_scale.download(r_next_log_scale, 3, st.stream);
  st.rms_stats.download(&h_stats, 1, st.stream);

  const cudaError_t cerr = cudaStreamSynchronize(st.stream);
  if (cerr != cudaSuccess) {
    r_error = std::string("CUDA raw GNN forward error: ") + cudaGetErrorString(cerr);
    return false;
  }

  if (r_grad_rms) {
    const float mean_sq = float(h_stats.sum_sq / double(std::max(3 * h_stats.num_free, 1)));
    *r_grad_rms = std::max(h_stats.peak * std::sqrt(std::max(mean_sq, kTiny)), kTiny);
  }
  return true;
}

}  // namespace blender::geometry::cuda
