/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Host-side CUDA manager & GPU-resident state buffer for the Real-Time
 * AVBD/XPBD + Counting-Sort Grid + BVH/SDF Deformable Solver.
 */

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "deformable_cuda.hh"
#include "deformable_solver_cuda_kernels.cuh"
#include "deformable_xpbd_kernels.cuh"

namespace blender::geometry::cuda {

template<typename T> struct CudaBuf {
  T *ptr = nullptr;
  size_t capacity = 0;

  ~CudaBuf()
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
    free();
    const size_t alloc_count = std::max(count, count + (count >> 2));
    if (cudaMalloc(&ptr, alloc_count * sizeof(T)) != cudaSuccess) {
      ptr = nullptr;
      capacity = 0;
      return false;
    }
    capacity = alloc_count;
    return true;
  }

  /** 2x geometric growth (with 25% initial headroom) for dynamic/tearing buffers so
   *  per-frame add/remove or cloth tearing stays within capacity and NEVER invalidates Graphs! */
  bool ensure_geometric(const size_t count, const size_t min_cap = 256)
  {
    if (count == 0) {
      return true;
    }
    if (count <= capacity && ptr != nullptr) {
      return true;
    }
    const size_t initial_headroom = count + (count >> 2);
    const size_t grown = std::max({initial_headroom, min_cap, capacity * 2});
    free();
    if (cudaMalloc(&ptr, grown * sizeof(T)) != cudaSuccess) {
      ptr = nullptr;
      capacity = 0;
      return false;
    }
    capacity = grown;
    return true;
  }

  bool upload_geometric(const T *src,
                        const size_t count,
                        cudaStream_t stream = nullptr,
                        const size_t min_cap = 256)
  {
    if (count == 0 || !src) {
      return true;
    }
    if (!ensure_geometric(count, min_cap)) {
      return false;
    }
    if (stream != nullptr) {
      return cudaMemcpyAsync(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice, stream) ==
             cudaSuccess;
    }
    return cudaMemcpy(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
  }

  bool upload(const T *src, const size_t count, cudaStream_t stream = nullptr)
  {
    if (count == 0 || !src) {
      return true;
    }
    if (!ensure(count)) {
      return false;
    }
    if (stream != nullptr) {
      return cudaMemcpyAsync(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice, stream) ==
             cudaSuccess;
    }
    return cudaMemcpy(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess;
  }

  bool download(T *dst, const size_t count) const
  {
    if (count == 0 || !dst || !ptr) {
      return true;
    }
    return cudaMemcpy(dst, ptr, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess;
  }

  void zero(const size_t count, cudaStream_t stream = nullptr)
  {
    if (count > 0 && ptr) {
      cudaMemsetAsync(ptr, 0, count * sizeof(T), stream);
    }
  }
};

/** Page-locked (pinned) host staging buffer for full-bandwidth async PCIe DMA readback. */
template<typename T> struct PinnedBuf {
  T *ptr = nullptr;
  size_t capacity = 0;

  ~PinnedBuf()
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
    free();
    const size_t alloc_count = std::max(count, count + (count >> 2));
    if (cudaHostAlloc(&ptr, alloc_count * sizeof(T), cudaHostAllocDefault) != cudaSuccess) {
      ptr = nullptr;
      capacity = 0;
      return false;
    }
    capacity = alloc_count;
    return true;
  }

  /** 2x geometric growth for page-locked host staging buffers (uses cudaHostAlloc!). */
  bool ensure_geometric(const size_t count, const size_t min_cap = 256)
  {
    if (count == 0) {
      return true;
    }
    if (count <= capacity && ptr != nullptr) {
      return true;
    }
    const size_t initial_headroom = count + (count >> 2);
    const size_t grown = std::max({initial_headroom, min_cap, capacity * 2});
    free();
    if (cudaHostAlloc(&ptr, grown * sizeof(T), cudaHostAllocDefault) != cudaSuccess) {
      ptr = nullptr;
      capacity = 0;
      return false;
    }
    capacity = grown;
    return true;
  }
};

/** Stage host data into a reusable page-locked PinnedBuf and launch async DMA on stream. */
template<typename T>
static bool stage_h2d_async(PinnedBuf<T> &stage,
                            CudaBuf<T> &dst,
                            const T *src,
                            const size_t count,
                            cudaStream_t stream,
                            const bool geometric = false,
                            const size_t min_cap = 256)
{
  if (count == 0 || src == nullptr) {
    return true;
  }
  const bool dst_ok = geometric ? dst.ensure_geometric(count, min_cap) : dst.ensure(count);
  if (!dst_ok) {
    return false;
  }
  if (stage.ensure_geometric(count, min_cap)) {
    std::memcpy(stage.ptr, src, count * sizeof(T));
    return cudaMemcpyAsync(
               dst.ptr, stage.ptr, count * sizeof(T), cudaMemcpyHostToDevice, stream) ==
           cudaSuccess;
  }
  return cudaMemcpyAsync(dst.ptr, src, count * sizeof(T), cudaMemcpyHostToDevice, stream) ==
         cudaSuccess;
}

struct WholeFrameGraphKey {
  DeformableCudaParams static_params{};
  int32_t N = 0;
  int32_t T = 0;
  int32_t E = 0;
  int32_t E_ACT = 0;
  int32_t B = 0;
  int32_t TET = 0;
  int32_t R_RODS = 0;
  int32_t num_metas = 0;
  int32_t num_col_pts = 0;
  int32_t num_balloons = 0;
  int32_t num_extra_forces = 0;
  int32_t num_colors = 0;
  int32_t num_edge_colors = 0;
  int32_t num_bend_colors = 0;
  int32_t num_tet_colors = 0;
  int32_t num_hinges = 0;
  int32_t num_islands = 1;
  int32_t cons_mode = 0;
  int32_t cons_c_num = 0;
  int32_t cons_cap = 0;
  int32_t cons_idx_cap = 0;
  int32_t eff_iters = 0;
  int32_t col_passes = 0;
  int32_t post_col_passes = 0;
  int32_t pt_build_stride = 1;
  int32_t ee_build_stride = 1;
  int32_t avbd_edge_sweeps = 1;
  int32_t avbd_soft_bend_sweeps = 1;
  int32_t avbd_tet_sweeps = 1;
  int32_t avbd_bal_sweeps = 1;
  int32_t avbd_cons_sweeps = 1;
  uint32_t t_table_size = 0;
  uint32_t e_table_size = 0;
  float inv_t_cell = 0.0f;
  float inv_e_cell = 0.0f;
  float tri_compact_pad = 0.0f;
  float pt_sweep_pad = 0.0f;
  float edge_pad = 0.0f;
  float ee_extra_pad = 0.0f;
  bool dl_strain = false;
  bool has_moving_collider = false;
  bool any_bouncy_collider = false;
  bool pure_single_tet_body = false;
  bool use_tri_grid = false;
  bool use_edge_grid = false;
  bool use_chebyshev = false;
  bool use_jacobi_bend = false;
  bool use_soft_bend_avbd = false;
  bool half_rate_soft_bend = false;
  bool half_rate_xpbd_pressure = false;
  bool use_hard_kinematic_pins = false;
  bool fuse_avbd_vcolors = false;
  bool fuse_tet_colors = false;
  bool pure_fused_tet_chunk = false;
  const void *p_pos_im = nullptr;
  const void *p_pos = nullptr;
  const void *p_prev_r = nullptr;
  const void *p_plast_pos = nullptr;
  const void *p_rest_pos = nullptr;
  const void *p_x_tilde = nullptr;
  const void *p_vel = nullptr;
  const void *p_prev_vel = nullptr;
  const void *p_vlast_vel = nullptr;
  const void *p_fallback = nullptr;
  const void *p_im = nullptr;
  const void *p_radius = nullptr;
  const void *p_damping = nullptr;
  const void *p_fric_s = nullptr;
  const void *p_fric_d = nullptr;
  const void *p_body_id = nullptr;
  const void *p_island_id = nullptr;
  const void *p_col_group = nullptr;
  const void *p_self_col = nullptr;
  const void *p_is_grain = nullptr;
  const void *p_inside_mask = nullptr;
  const void *p_in_contact = nullptr;
  const void *p_stress = nullptr;
  const void *p_strain = nullptr;
  const void *p_tris = nullptr;
  const void *p_hinges = nullptr;
  const void *p_rods = nullptr;
  const void *p_edges = nullptr;
  const void *p_L_edge = nullptr;
  const void *p_bends = nullptr;
  const void *p_L_bend = nullptr;
  const void *p_tets = nullptr;
  const void *p_tet_quats = nullptr;
  const void *p_L_tet = nullptr;
  const void *p_cons = nullptr;
  const void *p_L_cons = nullptr;
  const void *p_cons_idx = nullptr;
  const void *p_cons_off = nullptr;
  const void *p_vcons_off = nullptr;
  const void *p_vcons_idx = nullptr;
  const void *p_vh_off = nullptr;
  const void *p_vh_idx = nullptr;
  const void *p_ve_off = nullptr;
  const void *p_ve_idx = nullptr;
  const void *p_edge_coff = nullptr;
  const void *p_bend_coff = nullptr;
  const void *p_tet_coff = nullptr;
  const void *p_avbd_coff = nullptr;
  const void *p_avbd_m_inv_h2 = nullptr;
  const void *p_hinge_prev_theta = nullptr;
  const void *p_cheb_prev = nullptr;
  const void *p_cheb_curr = nullptr;
  const void *p_balloons = nullptr;
  const void *p_is_balloon = nullptr;
  const void *p_pressure_grad = nullptr;
  const void *p_pressure_L = nullptr;
  const void *p_cverts = nullptr;
  const void *p_col_metas = nullptr;
  const void *p_bvh = nullptr;
  const void *p_col_pos_c = nullptr;
  const void *p_col_pos_p = nullptr;
  const void *p_col_norm = nullptr;
  const void *p_col_pts = nullptr;
  const void *p_sdf = nullptr;
  const void *p_extra_forces = nullptr;
  const void *p_active_ee = nullptr;
  const void *p_t_count = nullptr;
  const void *p_t_start = nullptr;
  const void *p_t_cursor = nullptr;
  const void *p_t_entries = nullptr;
  const void *p_t_aabb_lo = nullptr;
  const void *p_t_aabb_hi = nullptr;
  const void *p_t_tri_verts = nullptr;
  const void *p_t_cand_counts = nullptr;
  const void *p_t_ov = nullptr;
  const void *p_e_count = nullptr;
  const void *p_e_start = nullptr;
  const void *p_e_cursor = nullptr;
  const void *p_e_entries = nullptr;
  const void *p_e_aabb_lo = nullptr;
  const void *p_e_aabb_hi = nullptr;
  const void *p_e_bounds = nullptr;
  const void *p_e_info = nullptr;
  const void *p_e_ov = nullptr;
  const void *p_ee_pairs = nullptr;
  const void *p_t_cands = nullptr;
  const void *p_dx_accum = nullptr;
  const void *p_max_pen = nullptr;
  const void *p_scan_l1 = nullptr;
  const void *p_scan_off_l1 = nullptr;
  const void *p_scan_l2 = nullptr;
  const void *p_scan_off_l2 = nullptr;
  const void *p_frame_params = nullptr;
  const void *p_stitch_partner = nullptr;

  bool operator==(const WholeFrameGraphKey &o) const
  {
    return std::memcmp(&static_params, &o.static_params, sizeof(static_params)) == 0 &&
           N == o.N && T == o.T && E == o.E && E_ACT == o.E_ACT && B == o.B && TET == o.TET &&
           R_RODS == o.R_RODS && num_metas == o.num_metas && num_col_pts == o.num_col_pts &&
           num_balloons == o.num_balloons && num_extra_forces == o.num_extra_forces &&
           num_colors == o.num_colors && num_edge_colors == o.num_edge_colors &&
           num_bend_colors == o.num_bend_colors && num_tet_colors == o.num_tet_colors &&
           num_hinges == o.num_hinges && num_islands == o.num_islands &&
           cons_mode == o.cons_mode && cons_c_num == o.cons_c_num && cons_cap == o.cons_cap &&
           cons_idx_cap == o.cons_idx_cap && eff_iters == o.eff_iters &&
           col_passes == o.col_passes && post_col_passes == o.post_col_passes &&
           pt_build_stride == o.pt_build_stride && ee_build_stride == o.ee_build_stride &&
           avbd_edge_sweeps == o.avbd_edge_sweeps &&
           avbd_soft_bend_sweeps == o.avbd_soft_bend_sweeps &&
           avbd_tet_sweeps == o.avbd_tet_sweeps && avbd_bal_sweeps == o.avbd_bal_sweeps &&
           avbd_cons_sweeps == o.avbd_cons_sweeps && t_table_size == o.t_table_size &&
           e_table_size == o.e_table_size && std::fabs(inv_t_cell - o.inv_t_cell) < 1e-6f &&
           std::fabs(inv_e_cell - o.inv_e_cell) < 1e-6f &&
           std::fabs(tri_compact_pad - o.tri_compact_pad) < 1e-6f &&
           std::fabs(pt_sweep_pad - o.pt_sweep_pad) < 1e-6f &&
           std::fabs(edge_pad - o.edge_pad) < 1e-6f &&
           std::fabs(ee_extra_pad - o.ee_extra_pad) < 1e-6f && dl_strain == o.dl_strain &&
           has_moving_collider == o.has_moving_collider &&
           any_bouncy_collider == o.any_bouncy_collider &&
           pure_single_tet_body == o.pure_single_tet_body && use_tri_grid == o.use_tri_grid &&
           use_edge_grid == o.use_edge_grid && use_chebyshev == o.use_chebyshev &&
           use_jacobi_bend == o.use_jacobi_bend && use_soft_bend_avbd == o.use_soft_bend_avbd &&
           half_rate_soft_bend == o.half_rate_soft_bend &&
           half_rate_xpbd_pressure == o.half_rate_xpbd_pressure &&
           use_hard_kinematic_pins == o.use_hard_kinematic_pins &&
           fuse_avbd_vcolors == o.fuse_avbd_vcolors && fuse_tet_colors == o.fuse_tet_colors &&
           pure_fused_tet_chunk == o.pure_fused_tet_chunk && p_pos_im == o.p_pos_im &&
           p_pos == o.p_pos && p_prev_r == o.p_prev_r && p_plast_pos == o.p_plast_pos &&
           p_rest_pos == o.p_rest_pos && p_x_tilde == o.p_x_tilde && p_vel == o.p_vel &&
           p_prev_vel == o.p_prev_vel && p_vlast_vel == o.p_vlast_vel &&
           p_fallback == o.p_fallback && p_im == o.p_im && p_radius == o.p_radius &&
           p_damping == o.p_damping && p_fric_s == o.p_fric_s && p_fric_d == o.p_fric_d &&
           p_body_id == o.p_body_id && p_island_id == o.p_island_id &&
           p_col_group == o.p_col_group && p_self_col == o.p_self_col &&
           p_is_grain == o.p_is_grain && p_inside_mask == o.p_inside_mask &&
           p_in_contact == o.p_in_contact && p_stress == o.p_stress && p_strain == o.p_strain &&
           p_tris == o.p_tris && p_hinges == o.p_hinges && p_rods == o.p_rods &&
           p_edges == o.p_edges && p_L_edge == o.p_L_edge && p_bends == o.p_bends &&
           p_L_bend == o.p_L_bend && p_tets == o.p_tets && p_tet_quats == o.p_tet_quats &&
           p_L_tet == o.p_L_tet && p_cons == o.p_cons && p_L_cons == o.p_L_cons &&
           p_cons_idx == o.p_cons_idx && p_cons_off == o.p_cons_off &&
           p_vcons_off == o.p_vcons_off && p_vcons_idx == o.p_vcons_idx &&
           p_vh_off == o.p_vh_off && p_vh_idx == o.p_vh_idx && p_ve_off == o.p_ve_off &&
           p_ve_idx == o.p_ve_idx && p_edge_coff == o.p_edge_coff &&
           p_bend_coff == o.p_bend_coff && p_tet_coff == o.p_tet_coff &&
           p_avbd_coff == o.p_avbd_coff && p_avbd_m_inv_h2 == o.p_avbd_m_inv_h2 &&
           p_hinge_prev_theta == o.p_hinge_prev_theta && p_cheb_prev == o.p_cheb_prev &&
           p_cheb_curr == o.p_cheb_curr && p_balloons == o.p_balloons &&
           p_is_balloon == o.p_is_balloon && p_pressure_grad == o.p_pressure_grad &&
           p_pressure_L == o.p_pressure_L && p_cverts == o.p_cverts &&
           p_col_metas == o.p_col_metas && p_bvh == o.p_bvh && p_col_pos_c == o.p_col_pos_c &&
           p_col_pos_p == o.p_col_pos_p && p_col_norm == o.p_col_norm && p_col_pts == o.p_col_pts &&
           p_sdf == o.p_sdf && p_extra_forces == o.p_extra_forces && p_active_ee == o.p_active_ee &&
           p_t_count == o.p_t_count && p_t_start == o.p_t_start && p_t_cursor == o.p_t_cursor &&
           p_t_entries == o.p_t_entries && p_t_aabb_lo == o.p_t_aabb_lo &&
           p_t_aabb_hi == o.p_t_aabb_hi && p_t_tri_verts == o.p_t_tri_verts &&
           p_t_cand_counts == o.p_t_cand_counts && p_t_ov == o.p_t_ov &&
           p_e_count == o.p_e_count && p_e_start == o.p_e_start && p_e_cursor == o.p_e_cursor &&
           p_e_entries == o.p_e_entries && p_e_aabb_lo == o.p_e_aabb_lo &&
           p_e_aabb_hi == o.p_e_aabb_hi && p_e_bounds == o.p_e_bounds && p_e_info == o.p_e_info &&
           p_e_ov == o.p_e_ov && p_ee_pairs == o.p_ee_pairs && p_t_cands == o.p_t_cands &&
           p_dx_accum == o.p_dx_accum && p_max_pen == o.p_max_pen && p_scan_l1 == o.p_scan_l1 &&
           p_scan_off_l1 == o.p_scan_off_l1 && p_scan_l2 == o.p_scan_l2 &&
           p_scan_off_l2 == o.p_scan_off_l2 && p_frame_params == o.p_frame_params &&
           p_stitch_partner == o.p_stitch_partner;
  }
};

static uint32_t next_pow2_u32(uint32_t v)
{
  if (v <= 1024u) {
    return 1024u;
  }
  v--;
  v |= v >> 1;
  v |= v >> 2;
  v |= v >> 4;
  v |= v >> 8;
  v |= v >> 16;
  return v + 1u;
}

struct DeformableCudaResidentState {
  /* Primary particle arrays (16-byte aligned float4 pos_im & prev_r for LDG.128/STG.128!). */
  CudaBuf<DeformableCudaVec3> pos;
  CudaBuf<float4> pos_im;
  CudaBuf<float4> prev_r;
  CudaBuf<DeformableCudaVec3> plast_pos;
  CudaBuf<DeformableCudaVec3> rest_pos;
  CudaBuf<DeformableCudaVec3> x_tilde;
  CudaBuf<float4> col_snap_pos_im;
  CudaBuf<DeformableCudaVec3> vel;
  CudaBuf<DeformableCudaVec3> prev_vel;
  CudaBuf<DeformableCudaVec3> vlast_vel;
  CudaBuf<uint8_t> fallback;
  CudaBuf<float> inv_mass;
  CudaBuf<float> radius;
  CudaBuf<float> rest_edge_len;
  CudaBuf<float> damping;
  CudaBuf<float> friction_static;
  CudaBuf<float> friction_dynamic;
  CudaBuf<float> cohesion;
  CudaBuf<float> grain_kr;
  CudaBuf<float> grain_wr;
  CudaBuf<float> grain_ka;
  CudaBuf<float> grain_shock_scale;
  CudaBuf<int32_t> body_id;
  CudaBuf<int32_t> island_id;
  CudaBuf<int32_t> collision_group;
  CudaBuf<uint8_t> self_collide_flag;
  CudaBuf<uint8_t> is_grain_flag;
  CudaBuf<uint32_t> collider_inside_mask;
  CudaBuf<uint8_t> in_contact;
  CudaBuf<float> stress;
  CudaBuf<float> strain;

  /* Split index lists. */
  CudaBuf<int32_t> grain_indices;

  /* Elastic elements & constraints. */
  CudaBuf<DeformableCudaClothTri> tris;
  CudaBuf<DeformableCudaHinge> hinges;
  CudaBuf<DeformableCudaTet> tets;
  CudaBuf<DeformableCudaRod> rods;
  CudaBuf<DeformableCudaConstraint> constraints;
  CudaBuf<DeformableCudaVec3> cons_targets_prev;
  CudaBuf<DeformableCudaVec3> cons_targets_curr;
  CudaBuf<DeformableCudaVec3> cons_targets_normal;

  /* Houdini 22 XPBD constraint buffers & Lagrange multipliers. */
  CudaBuf<DeformableCudaXpbdEdge> xpbd_edges;
  CudaBuf<float> L_edge;
  CudaBuf<DeformableCudaXpbdBend> xpbd_bends;
  CudaBuf<float> L_bend;
  CudaBuf<DeformableCudaXpbdTet> xpbd_tets;
  CudaBuf<float4> tet_quats;
  CudaBuf<float> L_tet;
  CudaBuf<int32_t> xpbd_cons_color_indices;
  CudaBuf<float> L_cons;
  CudaBuf<int32_t> d_num_constraints;
  CudaBuf<int32_t> d_num_xpbd_cons_colors;
  CudaBuf<int32_t> stitch_partner;
  CudaBuf<DeformableCudaBalloon> d_balloons;
  CudaBuf<uint8_t> is_balloon_flag;
  CudaBuf<DeformableCudaVec3> pressure_grad;
  CudaBuf<double> pressure_vol_d;
  CudaBuf<double> pressure_wsum_d;
  CudaBuf<double> pressure_dsum_d;
  CudaBuf<float> pressure_L;
  CudaBuf<float> pressure_dL;
  CudaBuf<double> sm_cm_d;
  CudaBuf<double> sm_apq_d;
  CudaBuf<float> sm_cm_rot;
  CudaBuf<float4> sm_quats;

  /* BVH & SDF collider buffers (with GPU-side Hot/Cold ColliderTri split!). */
  CudaBuf<DeformableCudaColliderMeta> collider_metas;
  CudaBuf<DeformableCudaColliderTri> collider_tris;
  CudaBuf<DevColTriPos> col_tri_pos_curr;
  CudaBuf<DevColTriPos> col_tri_pos_prev;
  CudaBuf<DevColTriNormals> col_tri_normals;
  CudaBuf<DeformableCudaColliderPt> collider_pts;
  CudaBuf<DeformableCudaBvhNode> bvh_nodes;
  CudaBuf<float> sdf_data;
  std::vector<uint64_t> cached_sdf_hashes;
  std::vector<DeformableCudaColliderMeta> cached_sdf_metas;

  /* CSR vertex adjacency. */
  CudaBuf<int32_t> vert_tri_offsets;
  CudaBuf<int32_t> vert_tri_indices;
  CudaBuf<int32_t> vert_hinge_offsets;
  CudaBuf<int32_t> vert_hinge_indices;
  CudaBuf<int32_t> vert_tet_offsets;
  CudaBuf<int32_t> vert_tet_indices;
  CudaBuf<int32_t> vert_rod_offsets;
  CudaBuf<int32_t> vert_rod_indices;
  CudaBuf<int32_t> vert_cons_offsets;
  CudaBuf<int32_t> vert_cons_indices;
  CudaBuf<int32_t> vert_xpbd_edge_offsets;
  CudaBuf<int32_t> vert_xpbd_edge_indices;
  CudaBuf<int32_t> color_verts;
  CudaBuf<float> d_substep_t;
  CudaBuf<DeformableCudaFrameParams> d_frame_params;

  /* Persistent AVBD Proximal AL duals, precomputed hinge angles, Chebyshev & fused color offsets. */
  CudaBuf<float> avbd_m_inv_h2;
  CudaBuf<float> avbd_edge_lambda;
  CudaBuf<float> avbd_edge_beta;
  CudaBuf<float> avbd_hinge_prev_theta;
  CudaBuf<DeformableCudaVec3> cheb_prev;
  CudaBuf<DeformableCudaVec3> cheb_curr;
  CudaBuf<int32_t> d_cheb_base_iter;
  CudaBuf<int32_t> d_xpbd_edge_color_offsets;
  CudaBuf<int32_t> d_xpbd_bend_color_offsets;
  CudaBuf<int32_t> d_xpbd_tet_color_offsets;
  CudaBuf<int32_t> d_xpbd_cons_color_offsets;
  CudaBuf<int32_t> d_avbd_color_offsets;
  int32_t max_xpbd_edge_batch = 0;
  int32_t max_xpbd_bend_batch = 0;
  int32_t max_xpbd_tet_batch = 0;
  int32_t max_xpbd_cons_batch = 0;
  int32_t max_avbd_vert_batch = 0;

  /* Counting-sort grain spatial grid + coalesced SoA ping-pong. */
  CudaBuf<int32_t> g_cell_count;
  CudaBuf<int32_t> g_cell_start;
  CudaBuf<int32_t> g_cell_cursor;
  CudaBuf<uint32_t> g_slot;
  CudaBuf<int32_t> sg_orig_idx;
  CudaBuf<DeformableCudaVec3> sg_pos_a;
  CudaBuf<DeformableCudaVec3> sg_pos_b;
  CudaBuf<DeformableCudaVec3> sg_prev_pos;
  CudaBuf<DeformableCudaVec3> sg_vel_a;
  CudaBuf<DeformableCudaVec3> sg_vel_b;
  CudaBuf<float> sg_im;
  CudaBuf<float> sg_rad;
  CudaBuf<float> sg_mu_s;
  CudaBuf<float> sg_mu_d;
  CudaBuf<float> sg_coh;
  CudaBuf<float> sg_kr;
  CudaBuf<float> sg_wr;
  CudaBuf<float> sg_ka;
  CudaBuf<float> sg_shock;
  CudaBuf<int32_t> sg_group;
  CudaBuf<uint32_t> sg_inside_mask;
  CudaBuf<uint8_t> sg_in_contact;
  CudaBuf<int32_t> sg_nbr_idx;
  CudaBuf<int32_t> sg_nbr_cnt;

  /* Pinned host staging buffers for 100% async PCIe H2D & D2H DMA on st->stream. */
  PinnedBuf<DeformableCudaVec3> h_pos;
  PinnedBuf<DeformableCudaVec3> h_vel;
  PinnedBuf<float> h_strain;
  PinnedBuf<float> h_stress;
  PinnedBuf<int32_t> h_contacts;
  PinnedBuf<DeformableCudaConstraint> h_cons;
  PinnedBuf<int32_t> h_cons_color_idx;
  PinnedBuf<int32_t> h_cons_color_off;
  PinnedBuf<int32_t> h_vcons_off;
  PinnedBuf<int32_t> h_vcons_idx;
  PinnedBuf<DeformableCudaFrameParams> h_frame_params;
  PinnedBuf<DeformableCudaColliderTri> h_col_tris;
  PinnedBuf<DeformableCudaColliderPt> h_col_pts;
  PinnedBuf<DeformableCudaBvhNode> h_bvh_nodes;
  PinnedBuf<DeformableCudaColliderMeta> h_col_metas;
  PinnedBuf<DeformableCudaVec3> h_cons_t_prev;
  PinnedBuf<DeformableCudaVec3> h_cons_t_curr;
  PinnedBuf<DeformableCudaVec3> h_cons_t_norm;
  PinnedBuf<DeformableCudaForce> h_extra_forces;
  PinnedBuf<uint8_t> h_bal_mask;
  PinnedBuf<int32_t> h_active_ee_edges;

  /* Counting-sort triangle spatial grid + compact AABBs + per-vertex candidate list. */
  CudaBuf<int32_t> t_cell_count;
  CudaBuf<int32_t> t_cell_start;
  CudaBuf<int32_t> t_cell_cursor;
  CudaBuf<int2> t_entries;
  CudaBuf<float4> t_aabb_lo;
  CudaBuf<float4> t_aabb_hi;
  CudaBuf<int4> t_tri_verts;
  CudaBuf<int32_t> t_cand_tris;
  CudaBuf<int32_t> t_cand_counts;
  CudaBuf<int32_t> t_cand_has_overflow;
  CudaBuf<int32_t> t_overflow_tris;
  CudaBuf<int32_t> t_overflow_count;
  CudaBuf<float4> dx_accum;
  CudaBuf<float> max_pen_accum;

  /* Counting-sort edge spatial grid + pre-compacted active EE edges & pair list + extra forces. */
  CudaBuf<int32_t> active_ee_edges;
  int32_t num_active_ee_edges = 0;
  CudaBuf<int32_t> e_cell_count;
  CudaBuf<int32_t> e_cell_start;
  CudaBuf<int32_t> e_cell_cursor;
  CudaBuf<int2> e_entries;
  CudaBuf<float4> e_aabb_lo;
  CudaBuf<float4> e_aabb_hi;
  CudaBuf<int4> e_cell_bounds;
  CudaBuf<int4> e_info;
  CudaBuf<int32_t> e_overflow_edges;
  CudaBuf<int32_t> e_overflow_count;
  CudaBuf<int2> ee_pairs;
  CudaBuf<int32_t> ee_pair_count;
  CudaBuf<DeformableCudaForce> extra_forces;

  /* Blelloch scan scratch buffers (supports up to 1,048,576 buckets). */
  CudaBuf<int32_t> scan_block_sums_l1;
  CudaBuf<int32_t> scan_block_offsets_l1;
  CudaBuf<int32_t> scan_block_sums_l2;
  CudaBuf<int32_t> scan_block_offsets_l2;

  /* Scalar device accumulators. */
  CudaBuf<int32_t> contact_counter;
  CudaBuf<float> balloon_vol_accum;
  CudaBuf<float> balloon_denom_accum;
  CudaBuf<float> balloon_lambda;

  /* Multi-physics GPU coupling buffers (allocated lazily only when coupled). */
  CudaBuf<float> wetness;
  CudaBuf<float> temperature;
  CudaBuf<float> char_amount;
  CudaBuf<DeformableCudaVec3> host_coupling_force;
  CudaBuf<DeformableCudaRbdWrenchAccum> rbd_wrenches;
  CudaBuf<unsigned long long> flip_tile_keys;
  CudaBuf<int32_t> flip_tile_ids;
  CudaBuf<unsigned long long> pyro_tile_keys;
  CudaBuf<int32_t> pyro_tile_ids;
  CudaBuf<coupling::CouplingMomentumDeposit> flip_deposits;
  CudaBuf<int32_t> flip_deposit_count;
  CudaBuf<coupling::CouplingMomentumDeposit> pyro_deposits;
  CudaBuf<int32_t> pyro_deposit_count;
  bool coupling_state_initialized = false;

  /* Dedicated non-blocking stream, timing events & CUDA Graph cache for XPBD/AVBD elastic loops. */
  cudaStream_t stream = nullptr;
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_kernel_end = nullptr;
  cudaEvent_t ev_end = nullptr;
  cudaGraphExec_t xpbd_graph_exec = nullptr;
  int32_t xpbd_graph_engine = -1;
  int32_t xpbd_graph_chunk_iters = 0;
  int32_t xpbd_graph_N = 0;
  int32_t xpbd_graph_E = 0;
  int32_t xpbd_graph_B = 0;
  int32_t xpbd_graph_TET = 0;
  int32_t xpbd_graph_C = 0;
  int32_t xpbd_graph_cons_mode = 0;
  int32_t xpbd_graph_vcolors = 0;
  int32_t xpbd_graph_balloons = 0;
  int32_t xpbd_graph_sm = 0;
  int32_t xpbd_graph_rbd_bodies = 0;
  int32_t xpbd_graph_tet_sweeps = 1;
  int32_t xpbd_graph_avbd_mult = 1;
  bool xpbd_graph_pure_tet = false;
  bool xpbd_graph_jacobi_bend = false;
  bool xpbd_graph_soft_silk = false;
  bool xpbd_graph_cheb = false;
  float xpbd_graph_h = 0.0f;
  const void *xpbd_graph_pos_ptr = nullptr;
  const void *xpbd_graph_im_ptr = nullptr;
  const void *xpbd_graph_edges_ptr = nullptr;
  const void *xpbd_graph_bends_ptr = nullptr;
  const void *xpbd_graph_tets_ptr = nullptr;
  const void *xpbd_graph_cons_ptr = nullptr;
  const void *xpbd_graph_L_cons_ptr = nullptr;
  const void *xpbd_graph_cons_idx_ptr = nullptr;
  const void *xpbd_graph_cons_off_ptr = nullptr;
  const void *xpbd_graph_vcons_idx_ptr = nullptr;
  const void *xpbd_graph_balloons_ptr = nullptr;
  const void *xpbd_graph_cverts_ptr = nullptr;
  const void *xpbd_graph_rbd_ptr = nullptr;
  cudaGraphExec_t grain_graph_exec = nullptr;
  int32_t grain_graph_G = 0;
  int32_t grain_graph_iters = 0;
  uint32_t grain_graph_mask = 0;
  int32_t grain_graph_ground_plane = 0;
  float grain_graph_h = 0.0f;
  float grain_graph_inv_cell = 0.0f;
  float grain_graph_max_rad = 0.0f;
  float grain_graph_ground_height = 0.0f;
  float grain_graph_ground_friction = 0.0f;
  float grain_graph_margin = 0.0f;
  float grain_graph_static_thresh = 0.0f;
  float grain_graph_dyn_scale = 0.0f;
  float grain_graph_shock_x = 0.0f;
  float grain_graph_shock_y = 0.0f;
  float grain_graph_shock_z = 1.0f;
  const void *grain_graph_pos_a = nullptr;
  const void *grain_graph_pos_b = nullptr;
  const void *grain_graph_nbr_idx = nullptr;
  const void *grain_graph_nbr_cnt = nullptr;
  const void *grain_graph_cstart = nullptr;
  const void *grain_graph_ccursor = nullptr;
  cudaGraphExec_t whole_frame_graph_exec = nullptr;
  WholeFrameGraphKey wf_key{};
  bool wf_key_valid = false;
  bool initialized = false;
  bool collider_sides_initialized = false;
  bool ever_had_constraints = false;
  bool has_dynamic_bilateral_cons = false;
  bool has_breakable_cons = false;
  bool had_live_topo_change = false;
  int32_t topo_stable_frames = 0;

  /* Hardware Cooperative Launch occupancy metadata (queried once on device). */
  bool coop_supported = false;
  int32_t coop_num_sms = 0;
  int32_t coop_max_bpsm_cheb = 0;
  int32_t coop_max_bpsm_nocheb = 0;

  DeformableCudaResidentState()
  {
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_kernel_end);
    cudaEventCreate(&ev_end);
    int dev = 0;
    int coop_attr = 0;
    int sms = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&coop_attr, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        coop_attr != 0 && sms > 0)
    {
      int bpsm_c = 0;
      int bpsm_nc = 0;
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &bpsm_c, kernel_xpbd_elastic_chunk_coop<true>, 128, 0) == cudaSuccess &&
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(
              &bpsm_nc, kernel_xpbd_elastic_chunk_coop<false>, 128, 0) == cudaSuccess &&
          bpsm_c > 0 && bpsm_nc > 0)
      {
        coop_supported = true;
        coop_num_sms = sms;
        coop_max_bpsm_cheb = bpsm_c;
        coop_max_bpsm_nocheb = bpsm_nc;
      }
    }
    /* Configure 100 KB SMEM carveout on sm_89 so SMEM-stack BVH kernels (16 KB/blk -> 6 blk/SM)
     * and SMEM-staged PT candidate builder (24 KB/blk -> 4 blk/SM) reach full occupancy! */
    cudaFuncSetAttribute(
        kernel_xpbd_build_pt_cands, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(
        kernel_project_colliders_and_ground, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(
        kernel_project_cloth_tris_vs_colliders, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(kernel_project_sorted_grains_colliders_ground,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         100);
    cudaFuncSetAttribute(
        kernel_apply_collider_bounce, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(
        kernel_build_collider_sdf, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(
        kernel_init_collider_sides, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    /* Maximize L1 cache (~120 KB/SM) for persistent cooperative elastic mega-kernels! */
    cudaFuncSetAttribute(kernel_xpbd_elastic_chunk_coop<true>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         0);
    cudaFuncSetAttribute(kernel_xpbd_elastic_chunk_coop<false>,
                         cudaFuncAttributePreferredSharedMemoryCarveout,
                         0);
  }

  void invalidate_whole_frame_graph()
  {
    if (whole_frame_graph_exec) {
      cudaGraphExecDestroy(whole_frame_graph_exec);
      whole_frame_graph_exec = nullptr;
    }
    wf_key_valid = false;
  }

  void invalidate_graph()
  {
    invalidate_whole_frame_graph();
    if (xpbd_graph_exec) {
      cudaGraphExecDestroy(xpbd_graph_exec);
      xpbd_graph_exec = nullptr;
    }
    xpbd_graph_chunk_iters = 0;
    if (grain_graph_exec) {
      cudaGraphExecDestroy(grain_graph_exec);
      grain_graph_exec = nullptr;
    }
    grain_graph_G = 0;
  }

  ~DeformableCudaResidentState()
  {
    invalidate_graph();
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

/** Exact exclusive prefix sum for power-of-two n <= 1,048,576. */
static void gpu_exclusive_scan(DeformableCudaResidentState *st,
                               const int32_t n,
                               const int32_t *d_in,
                               int32_t *d_out,
                               cudaStream_t stream)
{
  const int32_t num_blocks_l1 = (n + 1023) / 1024;
  if (num_blocks_l1 <= 1) {
    kernel_scan_block<<<1, 512, 0, stream>>>(n, d_in, d_out, nullptr);
    return;
  }
  st->scan_block_sums_l1.ensure(num_blocks_l1);
  st->scan_block_offsets_l1.ensure(num_blocks_l1);
  kernel_scan_block<<<num_blocks_l1, 512, 0, stream>>>(
      n, d_in, d_out, st->scan_block_sums_l1.ptr);

  const int32_t num_blocks_l2 = (num_blocks_l1 + 1023) / 1024;
  if (num_blocks_l2 <= 1) {
    kernel_scan_block<<<1, 512, 0, stream>>>(
        num_blocks_l1, st->scan_block_sums_l1.ptr, st->scan_block_offsets_l1.ptr, nullptr);
  }
  else {
    st->scan_block_sums_l2.ensure(num_blocks_l2);
    st->scan_block_offsets_l2.ensure(num_blocks_l2);
    kernel_scan_block<<<num_blocks_l2, 512, 0, stream>>>(num_blocks_l1,
                                                         st->scan_block_sums_l1.ptr,
                                                         st->scan_block_offsets_l1.ptr,
                                                         st->scan_block_sums_l2.ptr);
    /* Supports up to 1024 * 1024 = 1,048,576 buckets. */
    kernel_scan_block<<<1, 512, 0, stream>>>(
        num_blocks_l2, st->scan_block_sums_l2.ptr, st->scan_block_offsets_l2.ptr, nullptr);
    kernel_scan_add_block_offsets<<<num_blocks_l2, 512, 0, stream>>>(
        num_blocks_l1, st->scan_block_offsets_l1.ptr, st->scan_block_offsets_l2.ptr);
  }
  kernel_scan_add_block_offsets<<<num_blocks_l1, 512, 0, stream>>>(
      n, d_out, st->scan_block_offsets_l1.ptr);
}

bool deformable_cuda_runtime_available()
{
  int device_count = 0;
  const cudaError_t err = cudaGetDeviceCount(&device_count);
  return (err == cudaSuccess && device_count > 0);
}

std::shared_ptr<void> deformable_cuda_create_handle()
{
  return std::make_shared<DeformableCudaResidentState>();
}

DeformableCudaStepResult
deformable_cuda_step(std::shared_ptr<void> &handle, const bool topology_dirty,
                     const DeformableCudaParams &input_params,
                     DeformableCudaHostView &view) {
  DeformableCudaParams params = input_params;
  DeformableCudaStepResult res;
  if (!deformable_cuda_runtime_available()) {
    res.error = "CUDA runtime unavailable";
    return res;
  }
  if (view.num_verts <= 0) {
    res.success = true;
    return res;
  }
  if (!handle) {
    handle = deformable_cuda_create_handle();
  }
  auto *st = static_cast<DeformableCudaResidentState *>(handle.get());

  cudaStream_t stream = st->stream;
  cudaEventRecord(st->ev_start, stream);

  const int32_t N = view.num_verts;
  const int32_t G = view.num_grains;
  const int32_t T = view.num_tris;
  const int32_t block = 256;
  const int32_t col_block = BVH_COL_BLOCK; /* 128 threads/block for 0-LMEM SMEM BVH kernels. */
  const int32_t pt_block = 128;            /* 128 threads/block for PT narrowphase & EE build. */
  const int32_t grid_n = (N + block - 1) / block;
  const int32_t grid_n_col = (N + col_block - 1) / col_block;
  const int32_t grid_n_128 = (N + pt_block - 1) / pt_block;
  const int32_t grid_n_pt_build = (N + PT_BUILD_BLOCK - 1) / PT_BUILD_BLOCK;

  const bool need_upload = topology_dirty || !st->initialized;
  if (need_upload) {
    /* On live mid-sim topology changes (cloth tearing), enter 8-frame hysteresis so we avoid
     * double cudaGraphInstantiate per tear, AND use ensure_geometric so small vertex/edge splits
     * NEVER reallocate device pointers or trigger WDDM cudaFree stalls! */
    if (st->initialized) {
      st->topo_stable_frames = 0;
      st->had_live_topo_change = true;
    }
    else {
      st->topo_stable_frames = 1;
      st->had_live_topo_change = false;
    }
    const bool topo_needs_realloc =
        !st->initialized ||
        (size_t(N) > st->pos_im.capacity || st->pos_im.ptr == nullptr) ||
        (size_t(N) > st->prev_r.capacity || st->prev_r.ptr == nullptr) ||
        (size_t(N) > st->inv_mass.capacity || st->inv_mass.ptr == nullptr) ||
        (T > 0 && (size_t(T) > st->tris.capacity || st->tris.ptr == nullptr)) ||
        (view.num_xpbd_edges > 0 &&
         (size_t(view.num_xpbd_edges) > st->xpbd_edges.capacity ||
          size_t(view.num_xpbd_edges) * 2 > st->L_edge.capacity)) ||
        (view.num_xpbd_bends > 0 &&
         (size_t(view.num_xpbd_bends) > st->xpbd_bends.capacity ||
          size_t(view.num_xpbd_bends) > st->L_bend.capacity)) ||
        (view.num_hinges > 0 && size_t(view.num_hinges) > st->hinges.capacity) ||
        (view.num_rods > 0 && size_t(view.num_rods) > st->rods.capacity) ||
        (view.num_xpbd_tets > 0 && size_t(view.num_xpbd_tets) > st->xpbd_tets.capacity) ||
        (view.color_verts_count > 0 && size_t(view.color_verts_count) > st->color_verts.capacity) ||
        (size_t(N + 1) > st->vert_tri_offsets.capacity ||
         size_t(N + 1) > st->vert_rod_offsets.capacity ||
         size_t(N + 1) > st->vert_cons_offsets.capacity) ||
        (view.vert_xpbd_edge_indices_count > 0 &&
         size_t(view.vert_xpbd_edge_indices_count) > st->vert_xpbd_edge_indices.capacity) ||
        (view.vert_rod_indices_count > 0 &&
         size_t(view.vert_rod_indices_count) > st->vert_rod_indices.capacity) ||
        (view.vert_hinge_indices_count > 0 &&
         size_t(view.vert_hinge_indices_count) > st->vert_hinge_indices.capacity);
    if (topo_needs_realloc) {
      cudaStreamSynchronize(stream);
      st->invalidate_graph();
    }
    else if (st->whole_frame_graph_exec != nullptr) {
      cudaStreamSynchronize(stream);
      st->invalidate_whole_frame_graph();
    }
    bool ok = true;
    ok &= st->pos.upload_geometric(view.pos, N, stream);
    ok &= st->pos_im.ensure_geometric(N);
    ok &= st->prev_r.ensure_geometric(N);
    ok &= st->plast_pos.ensure_geometric(N);
    ok &= st->rest_pos.upload_geometric(view.rest_pos, N, stream);
    ok &= st->x_tilde.ensure_geometric(N);
    ok &= st->col_snap_pos_im.ensure_geometric(N);
    ok &= st->vel.upload_geometric(view.vel, N, stream);
    ok &= st->prev_vel.upload_geometric(view.vel, N, stream);
    ok &= st->vlast_vel.upload_geometric(view.vel, N, stream);
    ok &= st->fallback.ensure_geometric(N);
    cudaMemsetAsync(st->fallback.ptr, 1, size_t(N) * sizeof(uint8_t), stream);
    ok &= st->inv_mass.upload_geometric(view.inv_mass, N, stream);
    ok &= st->radius.upload_geometric(view.radius, N, stream);
    ok &= st->rest_edge_len.upload_geometric(view.rest_edge_len, N, stream);
    ok &= st->damping.upload_geometric(view.damping, N, stream);
    ok &= st->friction_static.upload_geometric(view.friction_static, N, stream);
    ok &= st->friction_dynamic.upload_geometric(view.friction_dynamic, N, stream);
    ok &= st->cohesion.upload_geometric(view.cohesion, N, stream);
    if (view.grain_kr) {
      ok &= st->grain_kr.upload_geometric(view.grain_kr, N, stream);
      ok &= st->grain_wr.upload_geometric(view.grain_wr, N, stream);
      ok &= st->grain_ka.upload_geometric(view.grain_ka, N, stream);
      ok &= st->grain_shock_scale.upload_geometric(view.grain_shock_scale, N, stream);
    }
    ok &= st->body_id.upload_geometric(view.body_id, N, stream);
    if (view.island_id) {
      ok &= st->island_id.upload_geometric(view.island_id, N, stream);
    }
    else {
      ok &= st->island_id.upload_geometric(view.body_id, N, stream);
    }
    ok &= st->collision_group.upload_geometric(view.collision_group, N, stream);
    ok &= st->self_collide_flag.upload_geometric(view.self_collide_flag, N, stream);
    ok &= st->is_grain_flag.upload_geometric(view.is_grain_flag, N, stream);
    if (view.init_collider_sides || !st->collider_sides_initialized) {
      ok &= st->collider_inside_mask.ensure_geometric(N);
    }
    else {
      ok &= st->collider_inside_mask.upload_geometric(view.collider_inside_mask, N, stream);
    }
    ok &= st->in_contact.ensure_geometric(size_t(N) + 4);
    ok &= st->stress.ensure_geometric(N);
    ok &= st->strain.ensure_geometric(N);

    if (ok) {
      /* Pack 16-byte aligned pos_im (x,y,z,inv_mass), prev_r (x,y,z,radius), and plast_pos! */
      kernel_pack_pos_im_prev_r<<<grid_n, block, 0, stream>>>(N,
                                                              st->pos.ptr,
                                                              st->inv_mass.ptr,
                                                              st->radius.ptr,
                                                              st->pos_im.ptr,
                                                              st->prev_r.ptr,
                                                              st->plast_pos.ptr);
    }

    if (G > 0) {
      ok &= st->grain_indices.upload(view.grain_indices, G, stream);
      ok &= st->g_slot.ensure(G);
      ok &= st->sg_orig_idx.ensure(G);
      ok &= st->sg_pos_a.ensure(G);
      ok &= st->sg_pos_b.ensure(G);
      ok &= st->sg_prev_pos.ensure(G);
      ok &= st->sg_vel_a.ensure(G);
      ok &= st->sg_vel_b.ensure(G);
      ok &= st->sg_im.ensure(G);
      ok &= st->sg_rad.ensure(G);
      ok &= st->sg_mu_s.ensure(G);
      ok &= st->sg_mu_d.ensure(G);
      ok &= st->sg_coh.ensure(G);
      ok &= st->sg_kr.ensure(G);
      ok &= st->sg_wr.ensure(G);
      ok &= st->sg_ka.ensure(G);
      ok &= st->sg_shock.ensure(G);
      ok &= st->sg_group.ensure(G);
      ok &= st->sg_inside_mask.ensure(G);
      ok &= st->sg_in_contact.ensure(G);
      ok &= st->sg_nbr_idx.ensure(size_t(G) * size_t(GRAIN_NBR_K));
      ok &= st->sg_nbr_cnt.ensure(G);
    }

    ok &= st->tris.upload_geometric(view.tris, T, stream);
    ok &= st->hinges.upload_geometric(view.hinges, view.num_hinges, stream);
    ok &= st->tets.upload_geometric(view.tets, view.num_tets, stream);
    ok &= st->rods.upload_geometric(view.rods, view.num_rods, stream);

    if (view.num_xpbd_edges > 0) {
      ok &= st->xpbd_edges.upload_geometric(view.xpbd_edges, view.num_xpbd_edges, stream);
      ok &= st->L_edge.ensure_geometric(size_t(view.num_xpbd_edges) * 2);
      ok &= st->avbd_edge_lambda.ensure_geometric(view.num_xpbd_edges);
      ok &= st->avbd_edge_beta.ensure_geometric(view.num_xpbd_edges);
      st->avbd_edge_lambda.zero(view.num_xpbd_edges, stream);
      st->avbd_edge_beta.zero(view.num_xpbd_edges, stream);
    }
    if (view.num_xpbd_edge_colors > 0 && view.xpbd_edge_color_offsets) {
      ok &= st->d_xpbd_edge_color_offsets.upload_geometric(
          view.xpbd_edge_color_offsets, view.num_xpbd_edge_colors + 1, stream, 129);
      int32_t max_b = 0;
      for (int32_t c = 0; c < view.num_xpbd_edge_colors; ++c) {
        max_b = std::max(max_b,
                         view.xpbd_edge_color_offsets[c + 1] - view.xpbd_edge_color_offsets[c]);
      }
      st->max_xpbd_edge_batch = max_b;
    }
    else {
      st->max_xpbd_edge_batch = 0;
    }
    if (view.num_xpbd_bends > 0) {
      ok &= st->xpbd_bends.upload_geometric(view.xpbd_bends, view.num_xpbd_bends, stream);
      ok &= st->L_bend.ensure_geometric(view.num_xpbd_bends);
    }
    if (view.num_xpbd_bend_colors > 0 && view.xpbd_bend_color_offsets) {
      ok &= st->d_xpbd_bend_color_offsets.upload_geometric(
          view.xpbd_bend_color_offsets, view.num_xpbd_bend_colors + 1, stream, 129);
      int32_t max_b = 0;
      for (int32_t c = 0; c < view.num_xpbd_bend_colors; ++c) {
        max_b = std::max(max_b,
                         view.xpbd_bend_color_offsets[c + 1] - view.xpbd_bend_color_offsets[c]);
      }
      st->max_xpbd_bend_batch = max_b;
    }
    else {
      st->max_xpbd_bend_batch = 0;
    }
    if (view.num_hinges > 0) {
      ok &= st->avbd_hinge_prev_theta.ensure_geometric(view.num_hinges);
    }
    if (view.num_xpbd_tets > 0) {
      ok &= st->xpbd_tets.upload_geometric(view.xpbd_tets, view.num_xpbd_tets, stream);
      ok &= st->L_tet.ensure_geometric(size_t(view.num_xpbd_tets) * 2);
      std::vector<float4> init_q(view.num_xpbd_tets, make_float4(0.0f, 0.0f, 0.0f, 1.0f));
      ok &= st->tet_quats.upload_geometric(init_q.data(), view.num_xpbd_tets, stream);
    }
    if (view.num_xpbd_tet_colors > 0 && view.xpbd_tet_color_offsets) {
      ok &= st->d_xpbd_tet_color_offsets.upload_geometric(
          view.xpbd_tet_color_offsets, view.num_xpbd_tet_colors + 1, stream, 129);
      int32_t max_b = 0;
      for (int32_t c = 0; c < view.num_xpbd_tet_colors; ++c) {
        max_b = std::max(max_b,
                         view.xpbd_tet_color_offsets[c + 1] - view.xpbd_tet_color_offsets[c]);
      }
      st->max_xpbd_tet_batch = max_b;
    }
    else {
      st->max_xpbd_tet_batch = 0;
    }
    ok &= st->d_num_constraints.ensure(1);
    ok &= st->d_num_xpbd_cons_colors.ensure(1);
    if (view.num_balloons > 0) {
      ok &= st->pressure_grad.ensure_geometric(N);
      st->pressure_grad.zero(N, stream);
      ok &= st->pressure_vol_d.ensure(1);
      ok &= st->pressure_wsum_d.ensure(1);
      ok &= st->pressure_dsum_d.ensure(1);
      ok &= st->pressure_L.ensure(view.num_balloons);
      ok &= st->pressure_dL.ensure(1);
    }
    if (view.num_shape_matches > 0) {
      ok &= st->sm_cm_d.ensure(4);
      ok &= st->sm_apq_d.ensure(9);
      ok &= st->sm_cm_rot.ensure(12);
      std::vector<float4> init_smq(view.num_shape_matches, make_float4(0.0f, 0.0f, 0.0f, 1.0f));
      ok &= st->sm_quats.upload(init_smq.data(), view.num_shape_matches, stream);
    }

    ok &= st->vert_tri_offsets.upload_geometric(view.vert_tri_offsets, N + 1, stream);
    ok &= st->vert_tri_indices.upload_geometric(
        view.vert_tri_indices, view.vert_tri_indices_count, stream);
    ok &= st->vert_hinge_offsets.upload_geometric(view.vert_hinge_offsets, N + 1, stream);
    ok &= st->vert_hinge_indices.upload_geometric(
        view.vert_hinge_indices, view.vert_hinge_indices_count, stream);
    ok &= st->vert_tet_offsets.upload_geometric(view.vert_tet_offsets, N + 1, stream);
    ok &= st->vert_tet_indices.upload_geometric(
        view.vert_tet_indices, view.vert_tet_indices_count, stream);
    ok &= st->vert_rod_offsets.upload_geometric(view.vert_rod_offsets, N + 1, stream);
    ok &= st->vert_rod_indices.upload_geometric(
        view.vert_rod_indices, view.vert_rod_indices_count, stream);
    ok &= st->vert_cons_offsets.ensure_geometric(N + 1);
    if (view.vert_xpbd_edge_offsets && view.vert_xpbd_edge_indices_count > 0) {
      ok &= st->vert_xpbd_edge_offsets.upload_geometric(
          view.vert_xpbd_edge_offsets, N + 1, stream);
      ok &= st->vert_xpbd_edge_indices.upload_geometric(
          view.vert_xpbd_edge_indices, view.vert_xpbd_edge_indices_count, stream);
    }
    ok &= st->color_verts.upload_geometric(view.color_verts, view.color_verts_count, stream);
    if (view.num_colors > 0 && view.color_offsets) {
      ok &= st->d_avbd_color_offsets.upload_geometric(
          view.color_offsets, view.num_colors + 1, stream, 129);
      int32_t max_b = 0;
      for (int32_t c = 0; c < view.num_colors; ++c) {
        max_b = std::max(max_b, view.color_offsets[c + 1] - view.color_offsets[c]);
      }
      st->max_avbd_vert_batch = max_b;
    }
    else {
      st->max_avbd_vert_batch = 0;
    }
    ok &= st->d_substep_t.ensure(1);
    ok &= st->d_frame_params.ensure(1);
    ok &= st->avbd_m_inv_h2.ensure_geometric(N);
    ok &= st->cheb_prev.ensure_geometric(N);
    ok &= st->cheb_curr.ensure_geometric(N);
    ok &= st->d_cheb_base_iter.ensure(1);

    ok &= st->dx_accum.ensure_geometric(N);
    ok &= st->max_pen_accum.ensure_geometric(N);
    st->dx_accum.zero(N, stream);
    st->max_pen_accum.zero(N, stream);
    st->in_contact.zero((size_t(N) + 3) & ~size_t(3), stream);

    ok &= st->contact_counter.ensure(1);
    ok &= st->balloon_vol_accum.ensure(1);
    ok &= st->balloon_denom_accum.ensure(1);
    ok &= st->balloon_lambda.ensure(1);

    if (!ok) {
      res.error = "CUDA buffer allocation/upload failed";
      return res;
    }
    st->initialized = true;
  }
  else {
    ++st->topo_stable_frames;
  }

  /* Pre-compact active Edge-Edge self-collision indices (skips broken/hair_bend/cross-diagonal
   * edges -> ~25% fewer EE broadphase threads & zero warp divergence!). */
  if (need_upload || view.xpbd_edges_dirty) {
    if (view.num_xpbd_edges > 0 && view.xpbd_edges != nullptr) {
      if (st->h_active_ee_edges.ensure_geometric(view.num_xpbd_edges)) {
        int32_t *dst_act = st->h_active_ee_edges.ptr;
        int32_t act_cnt = 0;
        const uint8_t *sc_flags = view.self_collide_flag;
        for (int32_t ei = 0; ei < view.num_xpbd_edges; ++ei) {
          const DeformableCudaXpbdEdge &e = view.xpbd_edges[ei];
          if ((e.flags & 21) == 0 &&
              (sc_flags == nullptr || (sc_flags[e.v0] != 0 && sc_flags[e.v1] != 0)))
          {
            dst_act[act_cnt++] = ei;
          }
        }
        st->num_active_ee_edges = act_cnt;
        if (act_cnt > 0) {
          st->active_ee_edges.upload_geometric(dst_act, act_cnt, stream);
        }
      }
    }
    else {
      st->num_active_ee_edges = 0;
    }
  }

  /* Fast state-only upload for Custom Effector / Custom Field position, velocity, and pin edits
   * without invalidating topology, CUDA Graphs, or solver caches. All copies async on stream! */
  if (!need_upload && view.state_dirty) {
    st->pos.upload_geometric(view.pos, N, stream);
    if (view.inv_mass) {
      st->inv_mass.upload_geometric(view.inv_mass, N, stream);
    }
    kernel_pack_pos_im_prev_r<<<grid_n, block, 0, stream>>>(N,
                                                            st->pos.ptr,
                                                            st->inv_mass.ptr,
                                                            st->radius.ptr,
                                                            st->pos_im.ptr,
                                                            st->prev_r.ptr,
                                                            st->plast_pos.ptr);
    if (view.vel) {
      st->vel.upload_geometric(view.vel, N, stream);
      cudaMemcpyAsync(st->prev_vel.ptr,
                      st->vel.ptr,
                      size_t(N) * sizeof(DeformableCudaVec3),
                      cudaMemcpyDeviceToDevice,
                      stream);
      cudaMemcpyAsync(st->vlast_vel.ptr,
                      st->vel.ptr,
                      size_t(N) * sizeof(DeformableCudaVec3),
                      cudaMemcpyDeviceToDevice,
                      stream);
    }
    cudaMemsetAsync(st->fallback.ptr, 1, size_t(N) * sizeof(uint8_t), stream);
  }
  /* Fast triangle-only and hinge-only uploads (all async on stream!). */
  if (!need_upload && view.tris_dirty && T > 0) {
    st->tris.upload_geometric(view.tris, T, stream);
  }
  if (!need_upload && view.hinges_dirty && view.num_hinges > 0) {
    st->hinges.upload_geometric(view.hinges, view.num_hinges, stream);
  }
  if (!need_upload && view.xpbd_edges_dirty && view.num_xpbd_edges > 0) {
    st->xpbd_edges.upload_geometric(view.xpbd_edges, view.num_xpbd_edges, stream);
  }
  if (!need_upload && view.xpbd_bends_dirty && view.num_xpbd_bends > 0) {
    st->xpbd_bends.upload_geometric(view.xpbd_bends, view.num_xpbd_bends, stream);
  }
  if (!need_upload && view.damping_dirty && view.damping) {
    st->damping.upload_geometric(view.damping, N, stream);
    if (view.friction_static) {
      st->friction_static.upload_geometric(view.friction_static, N, stream);
    }
    if (view.friction_dynamic) {
      st->friction_dynamic.upload_geometric(view.friction_dynamic, N, stream);
    }
    if (view.cohesion) {
      st->cohesion.upload_geometric(view.cohesion, N, stream);
    }
  }
  if (view.num_extra_forces > 0 && view.extra_forces) {
    stage_h2d_async(
        st->h_extra_forces, st->extra_forces, view.extra_forces, view.num_extra_forces, stream);
  }

  /* Constraints: generous geometric capacity (4096 cons / 8192 CSR indices) + pinned async H2D
   * so dynamic add/remove (e.g. S10 Zipper) keeps device pointers & grid dims invariant and
   * hits the cached whole-frame CUDA Graph cleanly on every zip/unzip frame! */
  if (need_upload || view.constraints_dirty) {
    if (need_upload) {
      if (!st->had_live_topo_change) {
        st->has_dynamic_bilateral_cons = false;
      }
      if (view.num_constraints == 0) {
        st->ever_had_constraints = false;
      }
    }
    bool cok = st->d_num_constraints.ensure(1);
    cok &= st->d_num_xpbd_cons_colors.ensure(1);
    if (view.num_constraints > 0) {
      st->ever_had_constraints = true;
      bool any_breakable = false;
      if (view.constraints != nullptr) {
        for (int32_t ci = 0; ci < view.num_constraints; ++ci) {
          const DeformableCudaConstraint &cc = view.constraints[ci];
          if (!(cc.flags & 1)) {
            if ((cc.flags & 2) != 0) {
              any_breakable = true;
            }
            if ((!need_upload || st->had_live_topo_change) && !st->has_dynamic_bilateral_cons &&
                cc.v1 >= 0)
            {
              st->has_dynamic_bilateral_cons = true;
            }
          }
        }
      }
      st->has_breakable_cons = any_breakable;
      constexpr size_t kConsMinCap = 4096;
      constexpr size_t kConsVidxMinCap = 8192;
      const bool cons_need_realloc =
          (size_t(view.num_constraints) > st->constraints.capacity ||
           st->constraints.ptr == nullptr) ||
          (size_t(view.num_constraints) > st->L_cons.capacity || st->L_cons.ptr == nullptr) ||
          (view.xpbd_cons_color_indices_count > 0 &&
           (size_t(view.xpbd_cons_color_indices_count) > st->xpbd_cons_color_indices.capacity ||
            st->xpbd_cons_color_indices.ptr == nullptr)) ||
          (view.num_xpbd_cons_colors > 0 &&
           (size_t(view.num_xpbd_cons_colors + 1) > st->d_xpbd_cons_color_offsets.capacity ||
            st->d_xpbd_cons_color_offsets.ptr == nullptr)) ||
          (view.vert_cons_indices_count > 0 &&
           (size_t(view.vert_cons_indices_count) > st->vert_cons_indices.capacity ||
            st->vert_cons_indices.ptr == nullptr));
      if (cons_need_realloc && !need_upload) {
        /* Sync before freeing old GPU buffers, but keep whole_frame_graph_exec alive so
         * cudaGraphExecUpdate updates pointers/gridDims in-place (~0.2ms vs +9ms instantiate!). */
        cudaStreamSynchronize(stream);
      }
      cok &= stage_h2d_async(st->h_cons,
                             st->constraints,
                             view.constraints,
                             view.num_constraints,
                             stream,
                             true,
                             kConsMinCap);
      cok &= st->L_cons.ensure_geometric(view.num_constraints, kConsMinCap);
      if (view.xpbd_cons_color_indices && view.xpbd_cons_color_indices_count > 0) {
        cok &= stage_h2d_async(st->h_cons_color_idx,
                               st->xpbd_cons_color_indices,
                               view.xpbd_cons_color_indices,
                               view.xpbd_cons_color_indices_count,
                               stream,
                               true,
                               kConsMinCap);
      }
      if (view.num_xpbd_cons_colors > 0 && view.xpbd_cons_color_offsets) {
        cok &= stage_h2d_async(st->h_cons_color_off,
                               st->d_xpbd_cons_color_offsets,
                               view.xpbd_cons_color_offsets,
                               view.num_xpbd_cons_colors + 1,
                               stream,
                               true,
                               129);
        int32_t max_b = 0;
        for (int32_t c = 0; c < view.num_xpbd_cons_colors; ++c) {
          max_b = std::max(max_b,
                           view.xpbd_cons_color_offsets[c + 1] - view.xpbd_cons_color_offsets[c]);
        }
        st->max_xpbd_cons_batch = max_b;
      }
      else {
        st->max_xpbd_cons_batch = 0;
      }
      if (view.vert_cons_offsets) {
        cok &= stage_h2d_async(st->h_vcons_off,
                               st->vert_cons_offsets,
                               view.vert_cons_offsets,
                               size_t(N + 1),
                               stream,
                               true,
                               256);
      }
      if (view.vert_cons_indices && view.vert_cons_indices_count > 0) {
        cok &= stage_h2d_async(st->h_vcons_idx,
                               st->vert_cons_indices,
                               view.vert_cons_indices,
                               view.vert_cons_indices_count,
                               stream,
                               true,
                               kConsVidxMinCap);
      }
      if (!cok) {
        res.error = "CUDA constraint buffer upload failed";
        return res;
      }
      kernel_set_dynamic_cons_counts<<<1, 1, 0, stream>>>(st->d_num_constraints.ptr,
                                                          view.num_constraints,
                                                          st->d_num_xpbd_cons_colors.ptr,
                                                          view.num_xpbd_cons_colors);
    }
    else {
      st->max_xpbd_cons_batch = 0;
      st->has_breakable_cons = false;
      if (st->vert_cons_offsets.ptr != nullptr) {
        st->vert_cons_offsets.zero(N + 1, stream);
      }
      kernel_set_dynamic_cons_counts<<<1, 1, 0, stream>>>(
          st->d_num_constraints.ptr, 0, st->d_num_xpbd_cons_colors.ptr, 0);
    }
  }
  else if (view.num_constraints > 0 && view.constraint_targets_dirty &&
           view.constraint_targets_prev && view.constraint_targets_curr)
  {
    /* Pinned async H2D on st->stream (zero default-stream cudaMemcpy stall!). */
    stage_h2d_async(st->h_cons_t_prev,
                    st->cons_targets_prev,
                    view.constraint_targets_prev,
                    view.num_constraints,
                    stream,
                    true,
                    512);
    stage_h2d_async(st->h_cons_t_curr,
                    st->cons_targets_curr,
                    view.constraint_targets_curr,
                    view.num_constraints,
                    stream,
                    true,
                    512);
    const DeformableCudaVec3 *d_norm = nullptr;
    if (view.constraint_targets_normal) {
      stage_h2d_async(st->h_cons_t_norm,
                      st->cons_targets_normal,
                      view.constraint_targets_normal,
                      view.num_constraints,
                      stream,
                      true,
                      512);
      d_norm = st->cons_targets_normal.ptr;
    }
    const int32_t grid_c = (view.num_constraints + block - 1) / block;
    kernel_update_constraint_targets<<<grid_c, block, 0, stream>>>(view.num_constraints,
                                                                   st->cons_targets_prev.ptr,
                                                                   st->cons_targets_curr.ptr,
                                                                   d_norm,
                                                                   st->constraints.ptr);
  }

  /* Upload balloon descriptors & per-vertex balloon contact-rolling mask asynchronously. */
  if (view.num_balloons > 0 && (need_upload || view.balloons_dirty)) {
    st->d_balloons.upload(view.balloons, view.num_balloons, stream);
    st->pressure_grad.ensure_geometric(N);
    st->pressure_grad.zero(N, stream);
    st->pressure_L.ensure(view.num_balloons);
    if (st->h_bal_mask.ensure_geometric(N)) {
      std::memset(st->h_bal_mask.ptr, 0, size_t(N));
      for (int32_t bi = 0; bi < view.num_balloons; ++bi) {
        const int32_t v0 = std::max(view.balloons[bi].vert_offset, 0);
        const int32_t v1 = std::min(v0 + view.balloons[bi].vert_count, N);
        for (int32_t vi = v0; vi < v1; ++vi) {
          st->h_bal_mask.ptr[size_t(vi)] = 1;
        }
      }
      st->is_balloon_flag.upload_geometric(st->h_bal_mask.ptr, N, stream);
    }
  }

  /* BVH & SDF Colliders: pinned async H2D + GPU-side Hot/Cold ColliderTri unpack + SDF cache! */
  const int32_t num_metas = view.num_collider_metas;
  const int32_t num_col_pts = view.num_collider_pts;
  if (num_metas > 0 && (need_upload || view.colliders_dirty)) {
    const bool col_realloc =
        (view.num_collider_tris > 0 &&
         (size_t(view.num_collider_tris) > st->collider_tris.capacity ||
          size_t(view.num_collider_tris) > st->col_tri_pos_curr.capacity)) ||
        (num_col_pts > 0 && size_t(num_col_pts) > st->collider_pts.capacity) ||
        (view.num_bvh_nodes > 0 && size_t(view.num_bvh_nodes) > st->bvh_nodes.capacity) ||
        (size_t(num_metas) > st->collider_metas.capacity);
    if (col_realloc && st->whole_frame_graph_exec != nullptr) {
      cudaStreamSynchronize(stream);
      st->invalidate_whole_frame_graph();
    }
    stage_h2d_async(st->h_col_tris,
                    st->collider_tris,
                    view.collider_tris,
                    view.num_collider_tris,
                    stream,
                    true,
                    1024);
    if (view.num_collider_tris > 0) {
      st->col_tri_pos_curr.ensure_geometric(view.num_collider_tris, 1024);
      st->col_tri_pos_prev.ensure_geometric(view.num_collider_tris, 1024);
      st->col_tri_normals.ensure_geometric(view.num_collider_tris, 1024);
      const int32_t grid_ct = (view.num_collider_tris + block - 1) / block;
      kernel_unpack_collider_tris<<<grid_ct, block, 0, stream>>>(view.num_collider_tris,
                                                                 st->collider_tris.ptr,
                                                                 st->col_tri_pos_curr.ptr,
                                                                 st->col_tri_pos_prev.ptr,
                                                                 st->col_tri_normals.ptr);
    }
    if (num_col_pts > 0 && view.collider_pts) {
      stage_h2d_async(
          st->h_col_pts, st->collider_pts, view.collider_pts, num_col_pts, stream, true, 256);
    }
    stage_h2d_async(
        st->h_bvh_nodes, st->bvh_nodes, view.bvh_nodes, view.num_bvh_nodes, stream, true, 1024);

    std::vector<DeformableCudaColliderMeta> metas(view.collider_metas,
                                                  view.collider_metas + num_metas);
    std::vector<uint64_t> cur_static_hashes;
    bool any_deforming_closed = false;
    for (const auto &m : metas) {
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
      for (auto &m : metas) {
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
      stage_h2d_async(
          st->h_col_metas, st->collider_metas, metas.data(), num_metas, stream, true, 32);
    }
    else {
      const size_t static_col_count = cur_static_hashes.size();
      const int32_t sdf_res = (static_col_count <= 2) ? 96 : 64;
      size_t total_sdf_floats = 0;
      st->cached_sdf_hashes.clear();
      st->cached_sdf_metas.clear();
      auto is_identity_rigid_xform = [](const DeformableCudaColliderMeta &cm) {
        return std::fabs(cm.sdf_inv_r[0] - 1.0f) < 1e-4f &&
               std::fabs(cm.sdf_inv_r[4] - 1.0f) < 1e-4f &&
               std::fabs(cm.sdf_inv_r[8] - 1.0f) < 1e-4f &&
               std::fabs(cm.sdf_inv_r[1]) < 1e-4f && std::fabs(cm.sdf_inv_r[2]) < 1e-4f &&
               std::fabs(cm.sdf_inv_r[3]) < 1e-4f && std::fabs(cm.sdf_inv_r[5]) < 1e-4f &&
               std::fabs(cm.sdf_inv_r[6]) < 1e-4f && std::fabs(cm.sdf_inv_r[7]) < 1e-4f &&
               std::fabs(cm.sdf_inv_t[0]) < 1e-4f && std::fabs(cm.sdf_inv_t[1]) < 1e-4f &&
               std::fabs(cm.sdf_inv_t[2]) < 1e-4f;
      };
      for (auto &m : metas) {
        const bool is_cached_kind = (m.is_static || m.sdf_has_rigid_xform) && m.tri_count > 0;
        const bool is_deform_kind = (!is_cached_kind && m.is_closed && m.tri_count >= 128);
        if (is_cached_kind || is_deform_kind) {
          const float ex = std::max(m.aabb_max.x - m.aabb_min.x, 1e-3f);
          const float ey = std::max(m.aabb_max.y - m.aabb_min.y, 1e-3f);
          const float ez = std::max(m.aabb_max.z - m.aabb_min.z, 1e-3f);
          const float pad = 0.08f * std::max({ex, ey, ez});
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
            /* Only cache rigid-xform SDFs when built in Frame-1 anchor space (identity xform);
             * rebuilding on Frame > 1 in world space must NOT poison Frame N+1's relative xform! */
            const bool can_cache_rigid = (m.is_static != 0) || is_identity_rigid_xform(m);
            if (m.sdf_has_rigid_xform) {
              m.sdf_has_rigid_xform = 0;
            }
            if (can_cache_rigid) {
              st->cached_sdf_hashes.push_back(m.geom_hash);
              st->cached_sdf_metas.push_back(m);
            }
          }
        }
        else {
          m.sdf_offset = -1;
          m.sdf_nx = m.sdf_ny = m.sdf_nz = 0;
        }
      }
      stage_h2d_async(
          st->h_col_metas, st->collider_metas, metas.data(), num_metas, stream, true, 32);
      if (total_sdf_floats > 0) {
        if (total_sdf_floats > st->sdf_data.capacity && st->whole_frame_graph_exec != nullptr) {
          cudaStreamSynchronize(stream);
          st->invalidate_whole_frame_graph();
        }
        if (st->sdf_data.ensure(total_sdf_floats)) {
          for (const auto &m : metas) {
            if (m.sdf_offset >= 0) {
              const int32_t total_vox = m.sdf_nx * m.sdf_ny * m.sdf_nz;
              const int32_t grid_vox = (total_vox + col_block - 1) / col_block;
              kernel_build_collider_sdf<<<grid_vox, col_block, 0, stream>>>(
                  m,
                  st->bvh_nodes.ptr,
                  st->col_tri_pos_curr.ptr,
                  st->col_tri_pos_prev.ptr,
                  st->col_tri_normals.ptr,
                  st->sdf_data.ptr);
            }
          }
        }
      }
    }
  }

  /* Initialize closed-collider inside/outside side bitmask strictly on simulation start/reset. */
  if (view.init_collider_sides || !st->collider_sides_initialized) {
    if (num_metas > 0) {
      kernel_init_collider_sides<<<grid_n_col, col_block, 0, stream>>>(
          N,
          num_metas,
          st->pos_im.ptr,
          st->collider_metas.ptr,
          st->bvh_nodes.ptr,
          st->col_tri_pos_curr.ptr,
          st->col_tri_pos_prev.ptr,
          st->col_tri_normals.ptr,
          st->collider_inside_mask.ptr);
      if (view.collider_inside_mask) {
        cudaStreamSynchronize(stream);
        st->collider_inside_mask.download(view.collider_inside_mask, N);
      }
    }
    else {
      st->collider_inside_mask.zero(N, stream);
      if (view.collider_inside_mask) {
        std::fill(view.collider_inside_mask, view.collider_inside_mask + N, 0u);
      }
    }
    st->collider_sides_initialized = true;
  }

  const int32_t E = view.num_xpbd_edges;
  const int32_t E_ACT = st->num_active_ee_edges;
  const int32_t TET = view.num_xpbd_tets;
  const int32_t num_islands = std::max(view.num_islands, 1);
  /* Pure single-island volumetric Tet softbodies (e.g. S06) cannot self-intersect via thin cloth
   * sheets and already receive vertex + 4-sample-per-tri collider projection, so skip surface
   * triangle/edge spatial hashing completely! */
  const bool pure_single_tet_body = (TET > 0 && E == 0 && num_islands <= 1);
  const bool enable_surface_self_col = (params.enable_self_collision != 0) && !pure_single_tet_body;

  /* Ensure dynamic hash tables right-sized for fast Blelloch scan + L2 residency (0 tri_ov!). */
  const uint32_t g_table_size = std::min(next_pow2_u32(uint32_t(std::max(G, 1)) * 4u), 1u << 20);
  const uint32_t g_table_mask = g_table_size - 1u;
  if (G > 0 && params.enable_self_collision) {
    st->g_cell_count.ensure(g_table_size);
    st->g_cell_start.ensure(g_table_size);
    st->g_cell_cursor.ensure(g_table_size);
  }

  const uint32_t t_table_size = std::clamp(
      next_pow2_u32(uint32_t(std::max(T, 1)) * 4u), 16384u, 1u << 19);
  const uint32_t t_table_mask = t_table_size - 1u;
  if (T > INT_MAX / 48) {
    res.error = "CUDA triangle grid index range exceeded";
    return res;
  }
  const int32_t t_max_entries = std::max(T * 48, 65536);
  const int32_t t_max_overflow = std::max(T, 1);
  /* Keep triangle grid active whenever num_col_pts > 0 (including S06 softbodies!) so sharp
   * collider corners/bars cannot impale softbody surface triangles! */
  const bool use_tri_grid = (T > 0 && (enable_surface_self_col || num_col_pts > 0));
  if (use_tri_grid) {
    st->t_cell_count.ensure_geometric(t_table_size, 1024);
    st->t_cell_start.ensure_geometric(t_table_size, 1024);
    st->t_cell_cursor.ensure_geometric(t_table_size, 1024);
    st->t_entries.ensure_geometric(t_max_entries, 65536);
    st->t_aabb_lo.ensure_geometric(T);
    st->t_aabb_hi.ensure_geometric(T);
    st->t_tri_verts.ensure_geometric(T);
    st->t_cand_tris.ensure_geometric(size_t(N) * size_t(SURFACE_CAND_K));
    st->t_cand_counts.ensure_geometric(N);
    st->t_cand_has_overflow.ensure(1);
    st->t_overflow_tris.ensure_geometric(t_max_overflow);
    st->t_overflow_count.ensure(1);
  }

  const int32_t substeps = std::max(params.substeps, 1);
  bool has_moving_collider = false;
  if (view.collider_metas != nullptr) {
    for (int32_t cm = 0; cm < num_metas; ++cm) {
      if (!view.collider_metas[cm].is_static) {
        has_moving_collider = true;
        break;
      }
    }
  }

  /* Never skip broadphase rebuilds on multi-layer stacks, moving colliders, dynamic constraints
   * (S10 Zipper), or high-substep fast motions (substeps >= 4) -> eliminates tunneling & inversions! */
  const bool has_cons_slot = (view.num_constraints > 0 || st->ever_had_constraints);
  if (has_cons_slot && (use_tri_grid || enable_surface_self_col)) {
    if (size_t(N) > st->stitch_partner.capacity && !need_upload) {
      cudaStreamSynchronize(stream);
    }
    st->stitch_partner.ensure_geometric(N);
  }
  const int32_t *d_stitch_partner =
      (has_cons_slot && st->stitch_partner.ptr != nullptr && st->constraints.ptr != nullptr) ?
          st->stitch_partner.ptr :
          nullptr;
  const DeformableCudaConstraint *d_stitch_cons =
      (d_stitch_partner != nullptr) ? st->constraints.ptr : nullptr;
  const int32_t *d_stitch_vcons_off =
      (d_stitch_partner != nullptr) ? st->vert_cons_offsets.ptr : nullptr;
  const int32_t *d_stitch_vcons_idx =
      (d_stitch_partner != nullptr) ? st->vert_cons_indices.ptr : nullptr;
  const int32_t pt_build_stride =
      (substeps == 2 && num_islands <= 1 && !has_moving_collider && !has_cons_slot) ? 2 : 1;
  const int32_t ee_build_stride =
      (substeps == 2 && num_islands <= 1 && !has_moving_collider && !has_cons_slot) ? 2 : 1;
  const float grain_cell_size = std::max(view.grain_cell_size, 0.006f);
  const float inv_g_cell = 1.0f / grain_cell_size;
  const float base_scale = std::max(view.tri_cell_size, 0.004f);
  const float pt_extra_pad =
      (pt_build_stride > 1) ? std::clamp(base_scale * 0.35f, 0.004f, 0.010f) : 0.0f;
  const float ee_extra_pad =
      (ee_build_stride > 1) ? std::clamp(base_scale * 0.25f, 0.003f, 0.008f) : 0.0f;
  const float pt_sweep_pad = std::clamp(base_scale * 0.25f, 0.003f, 0.008f) + pt_extra_pad;
  const float tri_compact_pad =
      std::max(view.max_surface_radius, 0.001f) + params.collision_margin + pt_sweep_pad;
  /* Keep pad <= ~0.44 * cell_size so 3D-tilted cloth triangles average ~10-14 cells (tri_ov == 0)! */
  const float tri_cell_size = std::max(base_scale * 1.50f, tri_compact_pad * 2.25f);
  const float inv_t_cell = 1.0f / tri_cell_size;
  const float edge_pad =
      std::min(0.003f, base_scale * 0.30f) + params.collision_margin + ee_extra_pad;
  const float edge_cell_size =
      std::max(base_scale * 1.25f, (view.max_surface_radius + edge_pad) * 2.15f);
  const float inv_e_cell = 1.0f / edge_cell_size;

  static const bool prof_detail = (std::getenv("VELLUM_PROF_DETAIL") != nullptr);
  float ms_build = 0.0f, ms_build_pt = 0.0f, ms_build_ee = 0.0f;
  float ms_elastic = 0.0f, ms_col_tri = 0.0f, ms_col_pts = 0.0f;
  float ms_col_pt = 0.0f, ms_col_ee = 0.0f, ms_col_rig = 0.0f;
  bool used_coop_elastic = false;
  cudaEvent_t ev_p0 = nullptr, ev_p1 = nullptr;
  if (prof_detail) {
    cudaEventCreate(&ev_p0);
    cudaEventCreate(&ev_p1);
  }
  auto prof_begin = [&]() {
    if (prof_detail) {
      cudaEventRecord(ev_p0, stream);
    }
  };
  auto prof_end = [&](float &accum) {
    if (prof_detail) {
      cudaEventRecord(ev_p1, stream);
      cudaEventSynchronize(ev_p1);
      float dt_ms = 0.0f;
      cudaEventElapsedTime(&dt_ms, ev_p0, ev_p1);
      accum += dt_ms;
    }
  };

  const int32_t iters = std::max(params.iterations, 1);
  const float h = params.delta_time / float(substeps);
  const float inv_h = 1.0f / std::max(h, 1e-6f);
  const float inv_substeps = 1.0f / float(substeps);

  const int32_t grid_g = (G > 0) ? ((G + block - 1) / block) : 0;
  const int32_t grid_g_col = (G > 0) ? ((G + col_block - 1) / col_block) : 0;
  const int32_t grid_t = (T > 0) ? ((T + block - 1) / block) : 0;
  const int32_t grid_t_col = (T > 0) ? ((T + col_block - 1) / col_block) : 0;
  const int32_t R_RODS = view.num_rods;
  const int32_t grid_r = (R_RODS > 0) ? ((R_RODS + block - 1) / block) : 0;
  const float *sdf_ptr = (st->sdf_data.ptr && num_metas > 0) ? st->sdf_data.ptr : nullptr;

  const uint8_t g_plane = uint8_t(params.ground_plane ? 1 : 0);
  const float g_height = params.ground_height;

  /* Prepare multi-physics GPU coupling state (zero-overhead when view.coupling == nullptr). */
  DeformableCudaCouplingView *coupling = view.coupling;
  const int32_t num_rbd_bodies = (coupling && coupling->want_rbd_wrenches &&
                                  coupling->num_rbd_bodies > 0) ?
                                     coupling->num_rbd_bodies :
                                     0;
  DeformableCudaRbdWrenchAccum *d_rbd_wrenches = nullptr;
  bool has_gpu_flip = false;
  uint32_t flip_table_mask = 0u;
  int32_t max_flip_deposits = 0;
  bool has_gpu_pyro = false;
  uint32_t pyro_table_mask = 0u;
  int32_t max_pyro_deposits = 0;
  bool has_host_coupling_force = false;

  if (coupling != nullptr) {
    if (need_upload || !st->coupling_state_initialized) {
      if (coupling->wetness != nullptr) {
        st->wetness.upload(coupling->wetness, N, stream);
      }
      else {
        st->wetness.ensure(N);
        st->wetness.zero(N, stream);
      }
      if (coupling->temperature != nullptr) {
        st->temperature.upload(coupling->temperature, N, stream);
      }
      else {
        st->temperature.ensure(N);
        st->temperature.zero(N, stream);
      }
      if (coupling->char_amount != nullptr) {
        st->char_amount.upload(coupling->char_amount, N, stream);
      }
      else {
        st->char_amount.ensure(N);
        st->char_amount.zero(N, stream);
      }
      st->coupling_state_initialized = true;
    }

    if (num_rbd_bodies > 0 && st->rbd_wrenches.ensure(num_rbd_bodies)) {
      st->rbd_wrenches.zero(num_rbd_bodies, stream);
      d_rbd_wrenches = st->rbd_wrenches.ptr;
    }

    if (coupling->host_coupling_force != nullptr &&
        st->host_coupling_force.upload(coupling->host_coupling_force, N, stream))
    {
      has_host_coupling_force = true;
    }

    if (coupling->flip_field != nullptr && coupling->flip_field->valid &&
        coupling->flip_field->on_device && coupling->flip_field->num_tiles > 0 &&
        coupling->flip_field->tile_coords != nullptr)
    {
      const uint32_t cap = std::min(
          next_pow2_u32(uint32_t(coupling->flip_field->num_tiles) * 2u + 4u), 1u << 22);
      if (st->flip_tile_keys.ensure(cap) && st->flip_tile_ids.ensure(cap)) {
        flip_table_mask = cap - 1u;
        cudaMemsetAsync(st->flip_tile_keys.ptr, 0xFF, size_t(cap) * sizeof(unsigned long long), stream);
        const int32_t grid_ft = (coupling->flip_field->num_tiles + block - 1) / block;
        kernel_build_sparse_tile_hash<<<grid_ft, block, 0, stream>>>(
            coupling->flip_field->num_tiles,
            coupling->flip_field->tile_coords,
            flip_table_mask,
            st->flip_tile_keys.ptr,
            st->flip_tile_ids.ptr);
        has_gpu_flip = true;
        if (coupling->want_flip_deposits) {
          max_flip_deposits = std::min(N * std::max(substeps, 1), 65536);
          if (st->flip_deposits.ensure(max_flip_deposits) && st->flip_deposit_count.ensure(1)) {
            st->flip_deposit_count.zero(1, stream);
          }
          else {
            max_flip_deposits = 0;
          }
        }
      }
    }

    if (coupling->pyro_field != nullptr && coupling->pyro_field->valid &&
        coupling->pyro_field->on_device && coupling->pyro_field->num_tiles > 0 &&
        coupling->pyro_field->tile_coords != nullptr)
    {
      const uint32_t cap = std::min(
          next_pow2_u32(uint32_t(coupling->pyro_field->num_tiles) * 2u + 4u), 1u << 22);
      if (st->pyro_tile_keys.ensure(cap) && st->pyro_tile_ids.ensure(cap)) {
        pyro_table_mask = cap - 1u;
        cudaMemsetAsync(st->pyro_tile_keys.ptr, 0xFF, size_t(cap) * sizeof(unsigned long long), stream);
        const int32_t grid_pt = (coupling->pyro_field->num_tiles + block - 1) / block;
        kernel_build_sparse_tile_hash<<<grid_pt, block, 0, stream>>>(
            coupling->pyro_field->num_tiles,
            coupling->pyro_field->tile_coords,
            pyro_table_mask,
            st->pyro_tile_keys.ptr,
            st->pyro_tile_ids.ptr);
        has_gpu_pyro = true;
        if (coupling->want_pyro_deposits) {
          max_pyro_deposits = std::min(N * std::max(substeps, 1), 65536);
          if (st->pyro_deposits.ensure(max_pyro_deposits) && st->pyro_deposit_count.ensure(1)) {
            st->pyro_deposit_count.zero(1, stream);
          }
          else {
            max_pyro_deposits = 0;
          }
        }
      }
    }
  }

  /* Right-sized EE hash table over pre-compacted active_ee_edges (4x smaller scan & L2-hot!). */
  const uint32_t e_table_size = std::clamp(
      next_pow2_u32(uint32_t(std::max(E_ACT, 1)) * 4u), 16384u, 1u << 19);
  const uint32_t e_table_mask = e_table_size - 1u;
  const int32_t e_max_entries = std::max(E_ACT * 16, 32768);
  const int32_t max_ee_pairs = std::max(E_ACT * 24, 524288);
  const bool use_edge_grid =
      (E_ACT > 0 && enable_surface_self_col && (view.num_balloons == 0 || num_islands > 1));
  const uint8_t ee_allow_endpoints = (T == 0) ? 1 : 0;
  const int32_t grid_e = (E > 0) ? ((E + block - 1) / block) : 0;
  const int32_t grid_e_act = (E_ACT > 0) ? ((E_ACT + block - 1) / block) : 0;
  const int32_t grid_e_act_128 = (E_ACT > 0) ? ((E_ACT + pt_block - 1) / pt_block) : 0;
  const int32_t grid_ee_pairs = std::min(std::max(grid_e_act * 2, 16), 1024);
  const int32_t e_max_overflow = std::max(E_ACT, 1);
  if (use_edge_grid) {
    st->e_cell_count.ensure_geometric(e_table_size, 1024);
    st->e_cell_start.ensure_geometric(e_table_size, 1024);
    st->e_cell_cursor.ensure_geometric(e_table_size, 1024);
    st->e_entries.ensure_geometric(e_max_entries, 32768);
    st->e_aabb_lo.ensure_geometric(E_ACT);
    st->e_aabb_hi.ensure_geometric(E_ACT);
    st->e_cell_bounds.ensure_geometric(E_ACT);
    st->e_info.ensure_geometric(E_ACT);
    st->e_overflow_edges.ensure_geometric(e_max_overflow, 256);
    st->e_overflow_count.ensure(1);
    st->ee_pairs.ensure_geometric(max_ee_pairs, 524288);
    st->ee_pair_count.ensure(1);
  }

  /* Pre-ensure Blelloch scan scratch buffers BEFORE any CUDA Graph capture (no cudaMalloc inside capture!). */
  {
    const int32_t max_scan_n = int32_t(
        std::max({uint32_t(1024),
                  use_tri_grid ? t_table_size : 0u,
                  use_edge_grid ? e_table_size : 0u,
                  (G > 0 && params.enable_self_collision) ? g_table_size : 0u}));
    const int32_t max_scan_l1 = (max_scan_n + 1023) / 1024;
    if (max_scan_l1 > 1) {
      st->scan_block_sums_l1.ensure_geometric(max_scan_l1, 1024);
      st->scan_block_offsets_l1.ensure_geometric(max_scan_l1, 1024);
      const int32_t max_scan_l2 = (max_scan_l1 + 1023) / 1024;
      if (max_scan_l2 > 1) {
        st->scan_block_sums_l2.ensure_geometric(max_scan_l2, 64);
        st->scan_block_offsets_l2.ensure_geometric(max_scan_l2, 64);
      }
    }
  }

  const float g_len = std::sqrt(params.gravity.x * params.gravity.x +
                                params.gravity.y * params.gravity.y +
                                params.gravity.z * params.gravity.z);
  const float3 shock_axis = (g_len > 1e-5f) ?
                                make_float3(-params.gravity.x / g_len,
                                            -params.gravity.y / g_len,
                                            -params.gravity.z / g_len) :
                                make_float3(0.0f, 0.0f, 1.0f);

  float *L_edge_stretch = (E > 0 && st->L_edge.ptr != nullptr) ? st->L_edge.ptr : nullptr;
  float *L_edge_compress = (E > 0 && st->L_edge.ptr != nullptr) ? (st->L_edge.ptr + E) : nullptr;

  auto build_compact_contacts = [&](const bool do_pt = true, const bool do_ee = true) {
    if (do_pt && use_tri_grid) {
      prof_begin();
      st->t_cell_count.zero(t_table_size, stream);
      kernel_tri_hash_count<<<grid_t, block, 0, stream>>>(
          T,
          inv_t_cell,
          t_table_mask,
          tri_compact_pad,
          st->tris.ptr,
          st->pos_im.ptr,
          st->self_collide_flag.ptr,
          st->t_aabb_lo.ptr,
          st->t_aabb_hi.ptr,
          st->t_tri_verts.ptr,
          st->t_cell_count.ptr,
          uint8_t(enable_surface_self_col ? 1 : 0));
      gpu_exclusive_scan(
          st, int32_t(t_table_size), st->t_cell_count.ptr, st->t_cell_start.ptr, stream);
      cudaMemcpyAsync(st->t_cell_cursor.ptr,
                      st->t_cell_start.ptr,
                      t_table_size * sizeof(int32_t),
                      cudaMemcpyDeviceToDevice,
                      stream);
      st->t_overflow_count.zero(1, stream);
      kernel_tri_hash_scatter<<<grid_t, block, 0, stream>>>(T,
                                                            inv_t_cell,
                                                            t_table_mask,
                                                            tri_compact_pad,
                                                            t_max_entries,
                                                            t_max_overflow,
                                                            st->t_aabb_lo.ptr,
                                                            st->t_aabb_hi.ptr,
                                                            st->t_cell_cursor.ptr,
                                                            st->t_entries.ptr,
                                                            st->t_overflow_tris.ptr,
                                                            st->t_overflow_count.ptr);
      if (enable_surface_self_col) {
        kernel_xpbd_build_pt_cands<<<grid_n_pt_build, PT_BUILD_BLOCK, 0, stream>>>(N,
                                                                        inv_t_cell,
                                                                        t_table_mask,
                                                                        params.collision_margin,
                                                                        pt_sweep_pad,
                                                                        st->t_cell_start.ptr,
                                                                        st->t_cell_cursor.ptr,
                                                                        st->t_entries.ptr,
                                                                        t_max_entries,
                                                                        st->t_overflow_tris.ptr,
                                                                        st->t_overflow_count.ptr,
                                                                        t_max_overflow,
                                                                        st->t_aabb_lo.ptr,
                                                                        st->t_aabb_hi.ptr,
                                                                        st->t_tri_verts.ptr,
                                                                        st->pos_im.ptr,
                                                                        st->prev_r.ptr,
                                                                        st->rest_pos.ptr,
                                                                        st->body_id.ptr,
                                                                        st->island_id.ptr,
                                                                        st->collision_group.ptr,
                                                                        st->self_collide_flag.ptr,
                                                                        st->is_grain_flag.ptr,
                                                                        st->t_cand_tris.ptr,
                                                                        st->t_cand_counts.ptr,
                                                                        d_stitch_partner,
                                                                        d_stitch_cons,
                                                                        d_stitch_vcons_off,
                                                                        d_stitch_vcons_idx);
      }
      prof_end(ms_build_pt);
    }
    if (do_ee && use_edge_grid) {
      prof_begin();
      st->e_cell_count.zero(e_table_size, stream);
      st->e_overflow_count.zero(1, stream);
      kernel_xpbd_edge_hash_count<<<grid_e_act, block, 0, stream>>>(E_ACT,
                                                                    inv_e_cell,
                                                                    e_table_mask,
                                                                    edge_pad,
                                                                    st->active_ee_edges.ptr,
                                                                    st->xpbd_edges.ptr,
                                                                    st->pos_im.ptr,
                                                                    st->prev_r.ptr,
                                                                    st->e_aabb_lo.ptr,
                                                                    st->e_aabb_hi.ptr,
                                                                    st->e_cell_bounds.ptr,
                                                                    st->e_info.ptr,
                                                                    st->e_cell_count.ptr,
                                                                    st->e_overflow_edges.ptr,
                                                                    st->e_overflow_count.ptr,
                                                                    e_max_overflow);
      gpu_exclusive_scan(
          st, int32_t(e_table_size), st->e_cell_count.ptr, st->e_cell_start.ptr, stream);
      cudaMemcpyAsync(st->e_cell_cursor.ptr,
                      st->e_cell_start.ptr,
                      e_table_size * sizeof(int32_t),
                      cudaMemcpyDeviceToDevice,
                      stream);
      kernel_xpbd_edge_hash_scatter<<<grid_e_act, block, 0, stream>>>(E_ACT,
                                                                      e_table_mask,
                                                                      e_max_entries,
                                                                      st->e_cell_bounds.ptr,
                                                                      st->e_cell_cursor.ptr,
                                                                      st->e_entries.ptr);
      st->ee_pair_count.zero(1, stream);
      kernel_xpbd_build_ee_pairs<<<grid_e_act_128, pt_block, 0, stream>>>(
          E_ACT,
          inv_e_cell,
          e_table_mask,
          params.collision_margin,
          0.0015f + ee_extra_pad,
          st->e_cell_start.ptr,
          st->e_cell_cursor.ptr,
          st->e_entries.ptr,
          e_max_entries,
          st->e_aabb_lo.ptr,
          st->e_aabb_hi.ptr,
          st->e_cell_bounds.ptr,
          st->e_info.ptr,
          st->pos_im.ptr,
          st->rest_pos.ptr,
          st->body_id.ptr,
          st->island_id.ptr,
          st->collision_group.ptr,
          st->ee_pairs.ptr,
          st->ee_pair_count.ptr,
          max_ee_pairs,
          st->e_overflow_edges.ptr,
          st->e_overflow_count.ptr,
          e_max_overflow,
          d_stitch_partner,
          d_stitch_cons,
          d_stitch_vcons_off,
          d_stitch_vcons_idx);
      prof_end(ms_build_ee);
    }
    ms_build = ms_build_pt + ms_build_ee;
  };

  /* Effective per-substep inverse mass for BOTH XPBD & AVBD is packed in pos_im.w: integrate
   * restores pos_im.w = inv_mass[i] each substep, and kernel_avbd_snap_hard_pins locks hard pins
   * to pos_im.w = 0.0f so animated pins track to 0.0000m drift in both solvers! */
  const bool use_hard_kinematic_pins =
      has_cons_slot && !(num_rbd_bodies > 0 && d_rbd_wrenches != nullptr);

  auto run_compact_contact_pass = [&](const float substep_t,
                                      const int32_t micro_iters,
                                      const bool do_rigid_tris,
                                      const bool do_col_pts,
                                      const bool record_contacts = false,
                                      const bool do_self_col = true) {
    for (int32_t mi = 0; mi < micro_iters; ++mi) {
      int32_t *cnt_ptr = (record_contacts && mi == micro_iters - 1) ? st->contact_counter.ptr :
                                                                      nullptr;
      /* 1a. Cloth-Triangle Interior & Edge-Midpoint vs Closed Collider SDF+BVH (0B LMEM, 128t!). */
      bool ran_rigid_tri_or_pts = false;
      if (do_rigid_tris && mi == 0 && T > 0 && num_metas > 0) {
        prof_begin();
        kernel_project_cloth_tris_vs_colliders<<<grid_t_col, col_block, 0, stream>>>(
            T,
            substep_t,
            params,
            num_metas,
            st->collider_metas.ptr,
            st->bvh_nodes.ptr,
            st->col_tri_pos_curr.ptr,
            st->col_tri_pos_prev.ptr,
            st->col_tri_normals.ptr,
            sdf_ptr,
            st->tris.ptr,
            st->pos_im.ptr,
            st->prev_r.ptr,
            st->dx_accum.ptr,
            st->max_pen_accum.ptr,
            st->in_contact.ptr,
            cnt_ptr,
            st->collider_inside_mask.ptr);
        ran_rigid_tri_or_pts = true;
        prof_end(ms_col_tri);
      }

      /* 1b. Collider-Point vs Cloth-Triangle push-out: <<<num_col_pts, 64>>> saturating all 20 SMs! */
      if (do_col_pts && mi == 0 && use_tri_grid && num_col_pts > 0 &&
          st->collider_pts.ptr != nullptr)
      {
        prof_begin();
        kernel_collider_pts_vs_cloth_tris<<<num_col_pts, 64, 0, stream>>>(
            num_col_pts,
            substep_t,
            inv_substeps,
            inv_t_cell,
            t_table_mask,
            params.collision_margin,
            params.dynamic_scale,
            st->collider_pts.ptr,
            st->t_cell_start.ptr,
            st->t_cell_cursor.ptr,
            st->t_entries.ptr,
            t_max_entries,
            st->t_aabb_lo.ptr,
            st->t_aabb_hi.ptr,
            st->t_tri_verts.ptr,
            st->tris.ptr,
            st->pos_im.ptr,
            st->prev_r.ptr,
            st->dx_accum.ptr,
            st->max_pen_accum.ptr,
            cnt_ptr,
            st->in_contact.ptr,
            params,
            tri_compact_pad,
            st->t_overflow_tris.ptr,
            st->t_overflow_count.ptr,
            t_max_overflow);
        ran_rigid_tri_or_pts = true;
        prof_end(ms_col_pts);
      }
      if (ran_rigid_tri_or_pts) {
        kernel_xpbd_apply_contact_dx<<<grid_n, block, 0, stream>>>(
            N, st->pos_im.ptr, st->dx_accum.ptr, st->max_pen_accum.ptr, nullptr);
      }

      /* 2. Compact Point-Triangle self-collision (<=64 regs, 66.7% occ, LDG.128 pos_im/prev_r!). */
      if (do_self_col && use_tri_grid && enable_surface_self_col) {
        prof_begin();
        kernel_xpbd_pt_self_collision_cands<<<grid_n_128, pt_block, 0, stream>>>(
            N,
            params.collision_margin,
            params.layer_shock,
            shock_axis,
            g_plane,
            g_height,
            st->t_cand_tris.ptr,
            st->t_cand_counts.ptr,
            st->t_tri_verts.ptr,
            st->t_aabb_hi.ptr,
            st->tris.ptr,
            st->pos_im.ptr,
            st->prev_r.ptr,
            st->rest_pos.ptr,
            st->friction_static.ptr,
            st->friction_dynamic.ptr,
            st->island_id.ptr,
            st->dx_accum.ptr,
            st->max_pen_accum.ptr,
            cnt_ptr,
            st->in_contact.ptr,
            d_stitch_partner,
            d_stitch_cons,
            d_stitch_vcons_off,
            d_stitch_vcons_idx);
        kernel_xpbd_apply_contact_dx<<<grid_n, block, 0, stream>>>(
            N, st->pos_im.ptr, st->dx_accum.ptr, st->max_pen_accum.ptr, nullptr);
        prof_end(ms_col_pt);
      }

      /* 3. Compact Edge-Edge active pair narrow-phase (with Graph-safe zero-work early-exit!). */
      if (do_self_col && use_edge_grid) {
        prof_begin();
        kernel_xpbd_ee_self_collision_pairs<<<grid_ee_pairs, block, 0, stream>>>(
            st->ee_pairs.ptr,
            st->ee_pair_count.ptr,
            max_ee_pairs,
            params.collision_margin,
            params.layer_shock,
            shock_axis,
            g_plane,
            g_height,
            ee_allow_endpoints,
            st->xpbd_edges.ptr,
            st->pos_im.ptr,
            st->prev_r.ptr,
            st->rest_pos.ptr,
            st->island_id.ptr,
            st->friction_static.ptr,
            st->friction_dynamic.ptr,
            st->dx_accum.ptr,
            st->max_pen_accum.ptr,
            cnt_ptr,
            st->in_contact.ptr,
            d_stitch_partner,
            d_stitch_cons,
            d_stitch_vcons_off,
            d_stitch_vcons_idx);
        kernel_xpbd_apply_contact_dx<<<grid_n, block, 0, stream>>>(
            N, st->pos_im.ptr, st->dx_accum.ptr, st->max_pen_accum.ptr, st->ee_pair_count.ptr);
        prof_end(ms_col_ee);
      }
    }
  };

  /* Upload 16-byte dynamic FrameParams via pinned async H2D so whole-frame CUDA Graph NEVER
   * invalidates as sim_time and substep_counter_start advance frame-to-frame! */
  st->d_frame_params.ensure(1);
  if (st->h_frame_params.ensure(1)) {
    st->h_frame_params.ptr[0] = DeformableCudaFrameParams{
        params.sim_time, params.substep_counter_start, 0, 0};
    cudaMemcpyAsync(st->d_frame_params.ptr,
                    st->h_frame_params.ptr,
                    sizeof(DeformableCudaFrameParams),
                    cudaMemcpyHostToDevice,
                    stream);
  }
  const bool dl_strain = (T > 0 && view.need_strain_stress);

  /* ============================================================================
   * UNIFIED GPU SOLVER PIPELINE:
   *   engine_mode == 0 : Houdini 22-faithful GPU CUDA Graph XPBD Vellum Solver
   *   engine_mode == 1 : Canonical GPU CUDA Graph AVBD (Chen 2024 VBD + Giles 2025 AVBD
   *                      Proximal AL + Monotone-Safeguarded Chebyshev Acceleration)
   * ============================================================================ */
  {
    const bool is_avbd = (params.engine_mode != 0);
    const int32_t B = view.num_xpbd_bends;
    const int32_t C_NUM = view.num_constraints;
    const int32_t smooth_iters = std::max(params.smoothing_iterations, 0);
    const int32_t raw_col_passes = std::max(params.collision_passes, 1);
    const int32_t avbd_mult = !is_avbd ? 1 : ((iters <= 25) ? 3 : ((iters <= 40) ? 2 : 1));
    /* Promote AVBD macro iterations by avbd_mult (e.g. 20 -> 60) with 1 sweep/iter so Chebyshev
     * achieves full O(60^2) polynomial acceleration (9x faster than 20x3) and matches XPBD! */
    const int32_t eff_iters = (is_avbd && avbd_mult > 1) ? (iters * avbd_mult) : iters;
    const bool is_sub1_selfcol_cloth =
        (substeps == 1 && T > 0 && E > 0 && view.num_balloons == 0 && enable_surface_self_col);
    const int32_t col_passes =
        (substeps >= 4 && raw_col_passes > 4) ?
            4 :
            ((substeps >= 2 && substeps < 4 && raw_col_passes >= 4) ?
                 (num_islands >= 2 ? 4 : 3) :
                 (is_sub1_selfcol_cloth ? std::min(eff_iters, std::max(raw_col_passes, 12)) :
                                          raw_col_passes));
    const int32_t post_col_passes =
        (substeps >= 2 && params.post_collision_passes > 2) ?
            2 :
            (is_sub1_selfcol_cloth ? std::max(params.post_collision_passes, 6) :
                                     std::max(params.post_collision_passes, 0));
    const bool has_avbd_verts = (is_avbd && view.color_verts_count > 0 && view.num_colors > 0);
    const bool has_xpbd_elastic = (has_avbd_verts || E > 0 || B > 0 || TET > 0 ||
                                   view.num_balloons > 0 || view.num_shape_matches > 0 ||
                                   has_cons_slot);
    const bool has_colliders_or_ground = (num_metas > 0) || (params.ground_plane != 0);
    bool any_bouncy_collider = false;
    for (int32_t cm = 0; cm < num_metas; ++cm) {
      if (view.collider_metas[cm].bounce > 0.0f) {
        any_bouncy_collider = true;
        break;
      }
    }
    /* Always use exact isotropic painted-field XPBD dihedral bend when xpbd_bends exist
     * (removes discontinuous stiffness cliff at bend_stiffness == 0.01!). */
    const bool use_soft_bend_avbd = (B > 0);
    const bool use_jacobi_bend =
        (B > 0 && (!is_avbd || use_soft_bend_avbd) && view.num_xpbd_bend_colors > 64);
    const int32_t grid_b_all_128 = (B > 0) ? ((B + 127) / 128) : 0;

    const bool fuse_avbd_vcolors = (has_avbd_verts && view.num_colors > 1 &&
                                    view.num_colors <= 128 && st->max_avbd_vert_batch <= 256 &&
                                    st->d_avbd_color_offsets.ptr != nullptr);
    const bool fuse_tet_colors = (TET > 0 && view.num_xpbd_tet_colors > 1 &&
                                  view.num_xpbd_tet_colors <= 128 &&
                                  st->max_xpbd_tet_batch <= 128 &&
                                  st->d_xpbd_tet_color_offsets.ptr != nullptr);
    const int32_t tet_cta_threads = (st->max_xpbd_tet_batch <= 128) ? 128 : 256;
    const bool need_rbd_cons_wrenches = (num_rbd_bodies > 0 && d_rbd_wrenches != nullptr);
    const bool xpbd_handles_cons = (!is_avbd || !has_avbd_verts || need_rbd_cons_wrenches ||
                                    st->has_dynamic_bilateral_cons || (R_RODS > 0 && T == 0));
    const bool can_fuse_cons = (st->constraints.ptr != nullptr && st->L_cons.ptr != nullptr &&
                                st->xpbd_cons_color_indices.ptr != nullptr &&
                                st->d_xpbd_cons_color_offsets.ptr != nullptr &&
                                st->d_num_xpbd_cons_colors.ptr != nullptr &&
                                st->d_num_constraints.ptr != nullptr &&
                                view.num_xpbd_cons_colors <= 128 &&
                                st->max_xpbd_cons_batch <= 8192);
    const int32_t cons_mode =
        (!has_cons_slot) ? 0 : (!xpbd_handles_cons ? 3 : (can_fuse_cons ? 1 : 2));
    /* Geometric constraint capacities for dynamic-count CUDA Graph stability (e.g. S10 Zipper!). */
    const int32_t cons_cap =
        (has_cons_slot && st->constraints.ptr != nullptr && st->L_cons.ptr != nullptr) ?
            int32_t(std::min(st->constraints.capacity, st->L_cons.capacity)) :
            0;
    const int32_t cons_idx_cap =
        (has_cons_slot && st->xpbd_cons_color_indices.ptr != nullptr &&
         st->constraints.ptr != nullptr) ?
            int32_t(std::min(st->xpbd_cons_color_indices.capacity, st->constraints.capacity)) :
            0;

    const bool no_global_vol_mode = !(TET > 0 && E == 0) && (view.num_balloons == 0) &&
                                    (view.num_shape_matches == 0);
    /* High-substep dynamic-stitching cloth (e.g. S10 Zipper: substeps >= 4 with bilateral cons)
     * already runs 240+ GS iters/frame; disabling Chebyshev avoids extrapolating sudden 1.4m stitch
     * snaps into tucked self-intersections while keeping S01-S09 100% untouched! */
    const bool high_substep_cons = (substeps >= 4 && has_cons_slot);
    /* Enable Chebyshev ONLY on 2D cloth surfaces (T > 0 && E >= 256) in BOTH XPBD & AVBD!
     * 1D hair strands (T == 0, S08) converge smoothly with alternating symmetric GS without
     * high-frequency crimping. */
    const bool use_chebyshev = (G == 0) && (T > 0) && no_global_vol_mode && (E >= 256) &&
                               !high_substep_cons && !st->has_dynamic_bilateral_cons;
    const int32_t avbd_edge_sweeps = 1;
    /* Conservative spectral radius & omega_cap for true Strang-split Symmetric Gauss-Seidel
     * Chebyshev (real non-negative eigenvalues, zero directional drift, S03 clears floor >0.30m
     * while S01/S02/S10 stay rock-solid!). */
    const float cheb_rho = (E >= 15000) ? 0.992f : ((E >= 4000) ? 0.988f : 0.982f);
    const float cheb_omega_cap = (E >= 15000) ? 0.76f : ((E >= 4000) ? 0.72f : 0.65f);
    const bool half_rate_soft_bend = false;
    const int32_t avbd_soft_bend_sweeps = 1;
    /* Double L1-hot single-CTA symmetric TetARAP sweeps on pure volumetric softbodies (S06) so
     * global 3D volume preservation recovers to V/V0 >= 0.980 in <1ms extra! */
    const int32_t avbd_tet_sweeps = pure_single_tet_body ? 2 : 1;
    /* Add 2.5mm floor clearance ONLY for AutoTet coarse cages (pure_single_tet_body) so embedded
     * smooth surface vertices with slight negative barycentrics never dip below z = 0! */
    DeformableCudaParams col_ground_params = params;
    if (pure_single_tet_body && params.ground_plane) {
      col_ground_params.ground_height += 0.0025f;
    }
    const bool half_rate_xpbd_pressure = false;
    const int32_t avbd_bal_sweeps = 1;
    const int32_t avbd_cons_sweeps = 1;
    const int32_t grain_iters =
        (is_avbd && G > 0 && !has_xpbd_elastic) ? std::max(iters * 4, 80) : iters;
    const bool couple_hinges_active =
        (is_avbd && has_avbd_verts && !use_soft_bend_avbd && view.num_hinges > 0);
    const bool couple_cons_active = (cons_mode == 3);
    const bool pure_fused_tet_chunk =
        (fuse_tet_colors && E == 0 && B == 0 && cons_mode == 0 && view.num_balloons == 0 &&
         view.num_shape_matches == 0 && !use_chebyshev && !couple_hinges_active &&
         !couple_cons_active);

    /* Persistent Cooperative Multi-Iteration Cloth/Surface Elastic Chunk Mega-Kernel eligibility:
     * 100% bit-identical math & Gauss-Seidel color order, zero approximations! */
    const bool can_coop_elastic_chunk =
        st->coop_supported && (G == 0) && (TET == 0) && (view.num_balloons == 0) &&
        (view.num_shape_matches == 0) && !couple_hinges_active && !couple_cons_active &&
        !use_jacobi_bend && !half_rate_soft_bend && (avbd_edge_sweeps == 1) &&
        (avbd_soft_bend_sweeps == 1) && (avbd_cons_sweeps == 1) &&
        (E == 0 || (view.num_xpbd_edge_colors > 0 && view.num_xpbd_edge_colors <= 128 &&
                    st->d_xpbd_edge_color_offsets.ptr != nullptr)) &&
        (B == 0 || (view.num_xpbd_bend_colors > 0 && view.num_xpbd_bend_colors <= 128 &&
                    st->d_xpbd_bend_color_offsets.ptr != nullptr)) &&
        (cons_mode == 0 ||
         (cons_mode == 1 && st->d_xpbd_cons_color_offsets.ptr != nullptr &&
          st->d_num_xpbd_cons_colors.ptr != nullptr && st->d_num_constraints.ptr != nullptr) ||
         (cons_mode == 2 && view.num_xpbd_cons_colors <= 128 &&
          st->d_xpbd_cons_color_offsets.ptr != nullptr));

    auto emit_coop_elastic_chunk = [&](const int32_t chunk_iters_n, const int32_t it_done_base) {
      if (chunk_iters_n <= 0) {
        return;
      }
      XpbdCoopChunkParams cp{};
      cp.N = N;
      cp.chunk_iters = chunk_iters_n;
      cp.it_done_base = it_done_base;
      cp.eff_iters = eff_iters;
      cp.num_edge_colors = (E > 0) ? view.num_xpbd_edge_colors : 0;
      cp.num_bend_colors = (B > 0) ? view.num_xpbd_bend_colors : 0;
      cp.fixed_num_cons_colors = (cons_mode == 2 && C_NUM > 0) ? view.num_xpbd_cons_colors : 0;
      cp.num_rbd_bodies = num_rbd_bodies;
      cp.h = h;
      cp.inv_substeps = inv_substeps;
      cp.cheb_rho = cheb_rho;
      cp.cheb_omega_cap = cheb_omega_cap;
      cp.edge_color_offsets = (E > 0) ? st->d_xpbd_edge_color_offsets.ptr : nullptr;
      cp.bend_color_offsets = (B > 0) ? st->d_xpbd_bend_color_offsets.ptr : nullptr;
      cp.cons_color_offsets = (cons_mode == 1 || (cons_mode == 2 && C_NUM > 0)) ?
                                  st->d_xpbd_cons_color_offsets.ptr :
                                  nullptr;
      cp.d_num_cons_colors = (cons_mode == 1) ? st->d_num_xpbd_cons_colors.ptr : nullptr;
      cp.d_num_constraints = (cons_mode == 1 || cons_mode == 2) ? st->d_num_constraints.ptr :
                                                                  nullptr;
      cp.d_substep_t = st->d_substep_t.ptr;
      cp.edges = (E > 0) ? st->xpbd_edges.ptr : nullptr;
      cp.L_edge_stretch = L_edge_stretch;
      cp.L_edge_compress = L_edge_compress;
      cp.bends = (B > 0) ? st->xpbd_bends.ptr : nullptr;
      cp.L_bend = (B > 0) ? st->L_bend.ptr : nullptr;
      cp.cons_indices = (cons_mode == 1 || cons_mode == 2) ? st->xpbd_cons_color_indices.ptr :
                                                             nullptr;
      cp.constraints = (cons_mode == 1 || cons_mode == 2) ? st->constraints.ptr : nullptr;
      cp.L_cons = (cons_mode == 1 || cons_mode == 2) ? st->L_cons.ptr : nullptr;
      cp.pos_im = st->pos_im.ptr;
      cp.prev_r = st->prev_r.ptr;
      cp.inv_mass = st->inv_mass.ptr;
      cp.rbd_wrenches = d_rbd_wrenches;
      cp.d_cheb_base_iter = st->d_cheb_base_iter.ptr;
      cp.is_grain_flag = st->is_grain_flag.ptr;
      cp.in_contact = st->in_contact.ptr;
      cp.cheb_prev = st->cheb_prev.ptr;
      cp.cheb_curr = st->cheb_curr.ptr;

      /* Exact SM-balanced cooperative grid (128t/block = 0 register spill, exact multiple of
       * coop_num_sms -> 20 blocks for 2.7K, 40 blocks for 10K, ZERO 2:1 SM imbalance!). */
      const int32_t max_work = std::max(
          {st->max_xpbd_edge_batch,
           st->max_xpbd_bend_batch,
           (cons_mode == 1 || cons_mode == 2) ? st->max_xpbd_cons_batch : 0});
      const int32_t max_bpsm = use_chebyshev ? st->coop_max_bpsm_cheb : st->coop_max_bpsm_nocheb;
      const int32_t sms = st->coop_num_sms;
      const int32_t raw_blks = std::max(sms, (max_work + 127) / 128);
      const int32_t bpsm_req = std::clamp((raw_blks + sms - 1) / sms, 1, max_bpsm);
      const int32_t grid_blocks = bpsm_req * sms;
      void *kargs[] = {&cp};
      if (use_chebyshev) {
        cudaLaunchCooperativeKernel(
            (void *)kernel_xpbd_elastic_chunk_coop<true>,
            dim3(grid_blocks),
            dim3(128),
            kargs,
            0,
            stream);
      }
      else {
        cudaLaunchCooperativeKernel(
            (void *)kernel_xpbd_elastic_chunk_coop<false>,
            dim3(grid_blocks),
            dim3(128),
            kargs,
            0,
            stream);
      }
      used_coop_elastic = true;
    };

    auto emit_edge_sweep = [&](const bool reverse_colors = false) {
      if (E <= 0) {
        return;
      }
      const int32_t nc = view.num_xpbd_edge_colors;
      if (!reverse_colors) {
        int32_t c = 0;
        while (c < nc) {
          const int32_t c_start = view.xpbd_edge_color_offsets[c];
          const int32_t c_count = view.xpbd_edge_color_offsets[c + 1] - c_start;
          if (c_count <= 0) {
            ++c;
            continue;
          }
          if (c_count <= 256 && st->d_xpbd_edge_color_offsets.ptr != nullptr) {
            int32_t run_end = c + 1;
            int32_t run_max = c_count;
            while (run_end < nc && (run_end - c) < 128) {
              const int32_t nxt = view.xpbd_edge_color_offsets[run_end + 1] -
                                  view.xpbd_edge_color_offsets[run_end];
              if (nxt > 256) {
                break;
              }
              run_max = std::max(run_max, nxt);
              ++run_end;
            }
            if (run_end - c >= 2) {
              const int32_t cta_t = (run_max <= 128) ? 128 : 256;
              kernel_xpbd_distance_fused_colors<<<1, cta_t, 0, stream>>>(
                  run_end - c,
                  st->d_xpbd_edge_color_offsets.ptr + c,
                  h,
                  st->xpbd_edges.ptr,
                  L_edge_stretch,
                  L_edge_compress,
                  st->pos_im.ptr,
                  st->prev_r.ptr,
                  uint8_t(0));
              c = run_end;
              continue;
            }
          }
          /* SM wave quantization tuning: saturate all 20 SMs with >=2-4 blocks/SM! */
          const int32_t c_block = (c_count <= 2048) ? 64 : ((c_count <= 8192) ? 128 : block);
          const int32_t g_c = (c_count + c_block - 1) / c_block;
          kernel_xpbd_distance_color<false><<<g_c, c_block, 0, stream>>>(c_start,
                                                                         c_count,
                                                                         h,
                                                                         st->xpbd_edges.ptr,
                                                                         L_edge_stretch,
                                                                         L_edge_compress,
                                                                         st->pos_im.ptr,
                                                                         st->prev_r.ptr,
                                                                         nullptr);
          ++c;
        }
      }
      else {
        int32_t c = nc - 1;
        while (c >= 0) {
          const int32_t c_start = view.xpbd_edge_color_offsets[c];
          const int32_t c_count = view.xpbd_edge_color_offsets[c + 1] - c_start;
          if (c_count <= 0) {
            --c;
            continue;
          }
          if (c_count <= 256 && st->d_xpbd_edge_color_offsets.ptr != nullptr) {
            int32_t run_beg = c;
            int32_t run_max = c_count;
            while (run_beg > 0 && (c - run_beg + 1) < 128) {
              const int32_t prv = view.xpbd_edge_color_offsets[run_beg] -
                                  view.xpbd_edge_color_offsets[run_beg - 1];
              if (prv > 256) {
                break;
              }
              run_max = std::max(run_max, prv);
              --run_beg;
            }
            if (c - run_beg + 1 >= 2) {
              const int32_t cta_t = (run_max <= 128) ? 128 : 256;
              kernel_xpbd_distance_fused_colors<<<1, cta_t, 0, stream>>>(
                  c - run_beg + 1,
                  st->d_xpbd_edge_color_offsets.ptr + run_beg,
                  h,
                  st->xpbd_edges.ptr,
                  L_edge_stretch,
                  L_edge_compress,
                  st->pos_im.ptr,
                  st->prev_r.ptr,
                  uint8_t(1));
              c = run_beg - 1;
              continue;
            }
          }
          const int32_t c_block = (c_count <= 2048) ? 64 : ((c_count <= 8192) ? 128 : block);
          const int32_t g_c = (c_count + c_block - 1) / c_block;
          kernel_xpbd_distance_color<false><<<g_c, c_block, 0, stream>>>(c_start,
                                                                         c_count,
                                                                         h,
                                                                         st->xpbd_edges.ptr,
                                                                         L_edge_stretch,
                                                                         L_edge_compress,
                                                                         st->pos_im.ptr,
                                                                         st->prev_r.ptr,
                                                                         nullptr);
          --c;
        }
      }
    };

    auto emit_bend_pass = [&](const bool reverse_colors = false) {
      if (B <= 0) {
        return;
      }
      if (use_jacobi_bend) {
        kernel_xpbd_bend_jacobi<<<grid_b_all_128, 128, 0, stream>>>(B,
                                                                    h,
                                                                    st->xpbd_bends.ptr,
                                                                    st->L_bend.ptr,
                                                                    st->pos_im.ptr,
                                                                    st->prev_r.ptr,
                                                                    st->dx_accum.ptr);
        kernel_xpbd_apply_bend_jacobi<<<grid_n, block, 0, stream>>>(
            N, st->pos_im.ptr, st->dx_accum.ptr);
      }
      else {
        const int32_t nc = view.num_xpbd_bend_colors;
        if (!reverse_colors) {
          int32_t c = 0;
          while (c < nc) {
            const int32_t c_start = view.xpbd_bend_color_offsets[c];
            const int32_t c_count = view.xpbd_bend_color_offsets[c + 1] - c_start;
            if (c_count <= 0) {
              ++c;
              continue;
            }
            if (c_count <= 256 && st->d_xpbd_bend_color_offsets.ptr != nullptr) {
              int32_t run_end = c + 1;
              int32_t run_max = c_count;
              while (run_end < nc && (run_end - c) < 128) {
                const int32_t nxt = view.xpbd_bend_color_offsets[run_end + 1] -
                                    view.xpbd_bend_color_offsets[run_end];
                if (nxt > 256) {
                  break;
                }
                run_max = std::max(run_max, nxt);
                ++run_end;
              }
              if (run_end - c >= 2) {
                const int32_t cta_t = (run_max <= 128) ? 128 : 256;
                kernel_xpbd_bend_fused_colors<<<1, cta_t, 0, stream>>>(
                    run_end - c,
                    st->d_xpbd_bend_color_offsets.ptr + c,
                    h,
                    st->xpbd_bends.ptr,
                    st->L_bend.ptr,
                    st->pos_im.ptr,
                    st->prev_r.ptr,
                    uint8_t(0));
                c = run_end;
                continue;
              }
            }
            /* Cap bend c_block at 128 to match __launch_bounds__(128, 8) and saturate all 20 SMs! */
            const int32_t c_block_bend = (c_count <= 2048) ? 64 : 128;
            const int32_t g_c = (c_count + c_block_bend - 1) / c_block_bend;
            kernel_xpbd_bend_color<<<g_c, c_block_bend, 0, stream>>>(c_start,
                                                                     c_count,
                                                                     h,
                                                                     st->xpbd_bends.ptr,
                                                                     st->L_bend.ptr,
                                                                     st->pos_im.ptr,
                                                                     st->prev_r.ptr);
            ++c;
          }
        }
        else {
          int32_t c = nc - 1;
          while (c >= 0) {
            const int32_t c_start = view.xpbd_bend_color_offsets[c];
            const int32_t c_count = view.xpbd_bend_color_offsets[c + 1] - c_start;
            if (c_count <= 0) {
              --c;
              continue;
            }
            if (c_count <= 256 && st->d_xpbd_bend_color_offsets.ptr != nullptr) {
              int32_t run_beg = c;
              int32_t run_max = c_count;
              while (run_beg > 0 && (c - run_beg + 1) < 128) {
                const int32_t prv = view.xpbd_bend_color_offsets[run_beg] -
                                    view.xpbd_bend_color_offsets[run_beg - 1];
                if (prv > 256) {
                  break;
                }
                run_max = std::max(run_max, prv);
                --run_beg;
              }
              if (c - run_beg + 1 >= 2) {
                const int32_t cta_t = (run_max <= 128) ? 128 : 256;
                kernel_xpbd_bend_fused_colors<<<1, cta_t, 0, stream>>>(
                    c - run_beg + 1,
                    st->d_xpbd_bend_color_offsets.ptr + run_beg,
                    h,
                    st->xpbd_bends.ptr,
                    st->L_bend.ptr,
                    st->pos_im.ptr,
                    st->prev_r.ptr,
                    uint8_t(1));
                c = run_beg - 1;
                continue;
              }
            }
            const int32_t c_block_bend = (c_count <= 2048) ? 64 : 128;
            const int32_t g_c = (c_count + c_block_bend - 1) / c_block_bend;
            kernel_xpbd_bend_color<<<g_c, c_block_bend, 0, stream>>>(c_start,
                                                                     c_count,
                                                                     h,
                                                                     st->xpbd_bends.ptr,
                                                                     st->L_bend.ptr,
                                                                     st->pos_im.ptr,
                                                                     st->prev_r.ptr);
            --c;
          }
        }
      }
    };

    auto launch_avbd_vertex_block = [&](const bool couple_hinges, const bool couple_cons) {
      auto dispatch_spec = [&](auto tag_h, auto tag_c) {
        constexpr bool HH = decltype(tag_h)::value;
        constexpr bool HC = decltype(tag_c)::value;
        if (fuse_avbd_vcolors) {
          kernel_avbd_vertex_block_fused_colors<HH, HC><<<1, 256, 0, stream>>>(
              view.num_colors,
              st->d_avbd_color_offsets.ptr,
              h,
              st->d_substep_t.ptr,
              params,
              st->color_verts.ptr,
              st->pos_im.ptr,
              st->prev_r.ptr,
              st->x_tilde.ptr,
              st->avbd_m_inv_h2.ptr,
              (E > 0) ? st->xpbd_edges.ptr : nullptr,
              (E > 0) ? L_edge_stretch : nullptr,
              nullptr,
              (E > 0) ? st->vert_xpbd_edge_offsets.ptr : nullptr,
              (E > 0) ? st->vert_xpbd_edge_indices.ptr : nullptr,
              HH ? st->hinges.ptr : nullptr,
              HH ? st->avbd_hinge_prev_theta.ptr : nullptr,
              HH ? st->vert_hinge_offsets.ptr : nullptr,
              HH ? st->vert_hinge_indices.ptr : nullptr,
              HC ? st->constraints.ptr : nullptr,
              HC ? st->vert_cons_offsets.ptr : nullptr,
              HC ? st->vert_cons_indices.ptr : nullptr,
              use_chebyshev ? st->cheb_prev.ptr : nullptr,
              use_chebyshev ? st->cheb_curr.ptr : nullptr);
        }
        else {
          for (int32_t c = 0; c < view.num_colors; ++c) {
            const int32_t b_start = view.color_offsets[c];
            const int32_t b_count = view.color_offsets[c + 1] - b_start;
            if (b_count > 0) {
              const int32_t grid_b = (b_count + block - 1) / block;
              kernel_avbd_vertex_block_step<HH, HC><<<grid_b, block, 0, stream>>>(
                  b_start,
                  b_count,
                  h,
                  st->d_substep_t.ptr,
                  params,
                  st->color_verts.ptr,
                  st->pos_im.ptr,
                  st->prev_r.ptr,
                  st->x_tilde.ptr,
                  st->avbd_m_inv_h2.ptr,
                  (E > 0) ? st->xpbd_edges.ptr : nullptr,
                  (E > 0) ? L_edge_stretch : nullptr,
                  nullptr,
                  (E > 0) ? st->vert_xpbd_edge_offsets.ptr : nullptr,
                  (E > 0) ? st->vert_xpbd_edge_indices.ptr : nullptr,
                  HH ? st->hinges.ptr : nullptr,
                  HH ? st->avbd_hinge_prev_theta.ptr : nullptr,
                  HH ? st->vert_hinge_offsets.ptr : nullptr,
                  HH ? st->vert_hinge_indices.ptr : nullptr,
                  HC ? st->constraints.ptr : nullptr,
                  HC ? st->vert_cons_offsets.ptr : nullptr,
                  HC ? st->vert_cons_indices.ptr : nullptr,
                  use_chebyshev ? st->cheb_prev.ptr : nullptr,
                  use_chebyshev ? st->cheb_curr.ptr : nullptr);
            }
          }
        }
      };
      if (couple_hinges && couple_cons) {
        dispatch_spec(std::true_type{}, std::true_type{});
      }
      else if (couple_hinges) {
        dispatch_spec(std::true_type{}, std::false_type{});
      }
      else if (couple_cons) {
        dispatch_spec(std::false_type{}, std::true_type{});
      }
    };

    /* Emit 1 elastic iteration (captured inside CUDA Graph!). */
    auto emit_one_elastic_iter = [&](const int32_t local_k, const bool is_polish = false) {
      /* On pressurized balloons, solve volume pressure BEFORE edge stretch & bend so every
       * iteration finishes with inextensible surface edges & smooth curvature (zero pole blowout!). */
      if (view.num_balloons > 0 && st->d_balloons.ptr != nullptr &&
          (!half_rate_xpbd_pressure || ((local_k & 1) == 0)))
      {
        for (int32_t bs_it = 0; bs_it < avbd_bal_sweeps; ++bs_it) {
          kernel_xpbd_pressure_fused_balloons<<<view.num_balloons, 512, 0, stream>>>(
              view.num_balloons,
              st->d_balloons.ptr,
              h,
              st->tris.ptr,
              st->pos_im.ptr,
              st->prev_r.ptr,
              st->pressure_grad.ptr,
              st->pressure_L.ptr);
        }
      }

      /* True Strang-split Symmetric Gauss-Seidel (Forward edges -> Bend -> Backward edges) INSIDE
       * every Chebyshev step guarantees a symmetric positive-semidefinite iteration matrix with
       * real eigenvalues and ZERO directional drift! Non-Chebyshev runs (1D hair S08, balloons S07)
       * use alternating forward/backward sweeps to eliminate even/odd parity bias. */
      const bool rev_sweep = ((local_k & 1) != 0);
      if (use_chebyshev) {
        if (E > 0) {
          emit_edge_sweep(false);
        }
        if (is_avbd) {
          if (use_soft_bend_avbd && B > 0 && (!half_rate_soft_bend || ((local_k & 1) == 0))) {
            for (int32_t bs = 0; bs < avbd_soft_bend_sweeps; ++bs) {
              emit_bend_pass(rev_sweep);
            }
          }
          const bool couple_hinges = (!use_soft_bend_avbd && view.num_hinges > 0);
          const bool couple_cons = (cons_mode == 3);
          if (has_avbd_verts && (couple_hinges || couple_cons)) {
            launch_avbd_vertex_block(couple_hinges, couple_cons);
          }
        }
        else if (!half_rate_soft_bend || ((local_k & 1) == 0)) {
          emit_bend_pass(rev_sweep);
        }
        if (E > 0) {
          emit_edge_sweep(true);
        }
      }
      else if (is_avbd) {
        if (E > 0) {
          for (int32_t es = 0; es < avbd_edge_sweeps; ++es) {
            emit_edge_sweep(rev_sweep);
          }
        }
        if (use_soft_bend_avbd && B > 0 && (!half_rate_soft_bend || ((local_k & 1) == 0))) {
          for (int32_t bs = 0; bs < avbd_soft_bend_sweeps; ++bs) {
            emit_bend_pass(rev_sweep);
          }
        }
        const bool couple_hinges = (!use_soft_bend_avbd && view.num_hinges > 0);
        const bool couple_cons = (cons_mode == 3);
        if (has_avbd_verts && (couple_hinges || couple_cons)) {
          launch_avbd_vertex_block(couple_hinges, couple_cons);
        }
      }
      else {
        emit_edge_sweep(rev_sweep);
        if (!half_rate_soft_bend || ((local_k & 1) == 0)) {
          emit_bend_pass(rev_sweep);
        }
      }

      if (TET > 0) {
        if (fuse_tet_colors) {
          kernel_xpbd_tet_arap_fused_colors<<<1, tet_cta_threads, 0, stream>>>(
              view.num_xpbd_tet_colors,
              st->d_xpbd_tet_color_offsets.ptr,
              avbd_tet_sweeps,
              h,
              st->xpbd_tets.ptr,
              st->tet_quats.ptr,
              st->L_tet.ptr,
              st->pos_im.ptr,
              st->prev_r.ptr);
        }
        else {
          const int32_t nc = view.num_xpbd_tet_colors;
          for (int32_t ts = 0; ts < avbd_tet_sweeps; ++ts) {
            int32_t c = 0;
            while (c < nc) {
              const int32_t c_start = view.xpbd_tet_color_offsets[c];
              const int32_t c_count = view.xpbd_tet_color_offsets[c + 1] - c_start;
              if (c_count <= 0) {
                ++c;
                continue;
              }
              if (c_count <= 128 && st->d_xpbd_tet_color_offsets.ptr != nullptr) {
                int32_t run_end = c + 1;
                while (run_end < nc && (run_end - c) < 128) {
                  const int32_t nxt = view.xpbd_tet_color_offsets[run_end + 1] -
                                      view.xpbd_tet_color_offsets[run_end];
                  if (nxt > 128) {
                    break;
                  }
                  ++run_end;
                }
                if (run_end - c >= 2) {
                  kernel_xpbd_tet_arap_fused_colors<<<1, 128, 0, stream>>>(
                      run_end - c,
                      st->d_xpbd_tet_color_offsets.ptr + c,
                      1,
                      h,
                      st->xpbd_tets.ptr,
                      st->tet_quats.ptr,
                      st->L_tet.ptr,
                      st->pos_im.ptr,
                      st->prev_r.ptr);
                  c = run_end;
                  continue;
                }
              }
              const int32_t c_block = (c_count <= 2048) ? 64 : block;
              const int32_t g_c = (c_count + c_block - 1) / c_block;
              kernel_xpbd_tet_arap_color<false><<<g_c, c_block, 0, stream>>>(c_start,
                                                                             c_count,
                                                                             h,
                                                                             st->xpbd_tets.ptr,
                                                                             st->tet_quats.ptr,
                                                                             st->L_tet.ptr,
                                                                             st->pos_im.ptr,
                                                                             st->prev_r.ptr,
                                                                             nullptr);
              ++c;
            }
          }
        }
      }

      for (int32_t smi = 0; smi < view.num_shape_matches; ++smi) {
        const DeformableCudaShapeMatch &sm = view.shape_matches[smi];
        if (sm.vert_count <= 2 || sm.stiffness <= 1e-6f) {
          continue;
        }
        const float alpha = 1.0f - powf(fmaxf(1.0f - sm.stiffness * 0.65f, 0.01f),
                                        1.0f / float(std::max(iters, 1)));
        st->sm_cm_d.zero(4, stream);
        st->sm_apq_d.zero(9, stream);
        const int32_t grid_sm = (sm.vert_count + block - 1) / block;
        kernel_xpbd_shape_match_cm<<<grid_sm, block, 0, stream>>>(
            sm.vert_offset, sm.vert_count, st->pos_im.ptr, st->sm_cm_d.ptr);
        kernel_xpbd_shape_match_apq<<<grid_sm, block, 0, stream>>>(sm.vert_offset,
                                                                   sm.vert_count,
                                                                   sm.rest_cm_x,
                                                                   sm.rest_cm_y,
                                                                   sm.rest_cm_z,
                                                                   st->pos_im.ptr,
                                                                   st->rest_pos.ptr,
                                                                   st->sm_cm_d.ptr,
                                                                   st->sm_apq_d.ptr);
        kernel_xpbd_shape_match_solve_rot<<<1, 1, 0, stream>>>(
            st->sm_cm_d.ptr, st->sm_apq_d.ptr, st->sm_quats.ptr + smi, st->sm_cm_rot.ptr);
        kernel_xpbd_shape_match_apply<<<grid_sm, block, 0, stream>>>(sm.vert_offset,
                                                                     sm.vert_count,
                                                                     alpha,
                                                                     sm.rest_cm_x,
                                                                     sm.rest_cm_y,
                                                                     sm.rest_cm_z,
                                                                     st->sm_cm_rot.ptr,
                                                                     st->rest_pos.ptr,
                                                                     st->pos_im.ptr);
      }

      if (cons_mode == 1) {
        for (int32_t cs = 0; cs < avbd_cons_sweeps; ++cs) {
          kernel_xpbd_bilateral_fused_colors<<<1, 512, 0, stream>>>(
              0,
              st->d_xpbd_cons_color_offsets.ptr,
              h,
              st->d_substep_t.ptr,
              st->xpbd_cons_color_indices.ptr,
              st->constraints.ptr,
              st->L_cons.ptr,
              st->pos_im.ptr,
              st->prev_r.ptr,
              st->inv_mass.ptr,
              num_rbd_bodies,
              d_rbd_wrenches,
              st->d_num_xpbd_cons_colors.ptr,
              st->d_num_constraints.ptr,
              inv_substeps);
        }
      }
      else if (cons_mode == 2 && C_NUM > 0) {
        for (int32_t cs = 0; cs < avbd_cons_sweeps; ++cs) {
          for (int32_t c = 0; c < view.num_xpbd_cons_colors; ++c) {
            const int32_t c_start = view.xpbd_cons_color_offsets[c];
            const int32_t c_count = view.xpbd_cons_color_offsets[c + 1] - c_start;
            if (c_count > 0) {
              const int32_t g_c = (c_count + block - 1) / block;
              kernel_xpbd_bilateral_color<false><<<g_c, block, 0, stream>>>(
                  c_start,
                  c_count,
                  h,
                  st->d_substep_t.ptr,
                  st->xpbd_cons_color_indices.ptr,
                  st->constraints.ptr,
                  st->L_cons.ptr,
                  st->pos_im.ptr,
                  st->prev_r.ptr,
                  st->inv_mass.ptr,
                  nullptr,
                  num_rbd_bodies,
                  d_rbd_wrenches,
                  st->d_num_constraints.ptr,
                  inv_substeps);
            }
          }
        }
      }

      /* Run Chebyshev AFTER ALL elastic & bilateral constraints for BOTH XPBD and AVBD so
       * cheb_curr sees the true full-iteration update; skip extrapolation on final polish iters
       * and on any vertex currently in rigid/ground/self-collision contact! */
      if (use_chebyshev) {
        kernel_chebyshev_step<<<grid_n, block, 0, stream>>>(N,
                                                            local_k,
                                                            cheb_rho,
                                                            st->d_cheb_base_iter.ptr,
                                                            st->is_grain_flag.ptr,
                                                            st->in_contact.ptr,
                                                            st->pos_im.ptr,
                                                            st->cheb_prev.ptr,
                                                            st->cheb_curr.ptr,
                                                            cheb_omega_cap,
                                                            uint8_t(is_polish ? 1 : 0));
      }
    };

    const bool can_batch_chunks = (G == 0);
    const int32_t desired_chunk =
        (!has_xpbd_elastic) ? 0 :
        (can_batch_chunks && col_passes > 0 && eff_iters >= col_passes) ? (eff_iters / col_passes) :
        (can_batch_chunks && col_passes == 0) ? eff_iters : 1;

    /* Tearing hysteresis (#8): keep compact 4-iter chunk graph for 8 stable frames after a live
     * tear so tearing NEVER triggers double cudaGraphInstantiate! */
    const bool in_tear_hysteresis = (st->had_live_topo_change && st->topo_stable_frames < 8);
    const bool can_whole_frame_graph =
        (!prof_detail && coupling == nullptr && G == 0 && view.num_shape_matches == 0 &&
         !in_tear_hysteresis);

    /* Emit the ENTIRE frame body (contact_counter zero, all substeps, strain, pos_im unpack).
     * When capture_flat == true, emits all elastic iterations directly for whole-frame capture
     * into ONE cudaGraphExec_t (1 WDDM submission per frame instead of 95-160!). */
    auto emit_frame_body = [&](const bool capture_flat) {
      st->contact_counter.zero(1, stream);

      for (int32_t sub = 0; sub < substeps; ++sub) {
        const float substep_t = float(sub + 1) / float(substeps);
        const float sub_sim_time = params.sim_time + float(sub) * h;
        const int32_t sub_counter = params.substep_counter_start + sub;

        /* 1. Integration + External & Effector Forces + Quadratic Air Resistance. */
        if (is_avbd) {
          const uint8_t use_tet_rest_proj = 0;
          kernel_avbd_integrate<<<grid_n, block, 0, stream>>>(
              N,
              h,
              sub_sim_time,
              sub_counter,
              substep_t,
              use_tet_rest_proj,
              params,
              st->body_id.ptr,
              view.num_extra_forces,
              (view.num_extra_forces > 0) ? st->extra_forces.ptr : nullptr,
              st->pos_im.ptr,
              st->prev_r.ptr,
              st->plast_pos.ptr,
              st->x_tilde.ptr,
              st->avbd_m_inv_h2.ptr,
              st->vel.ptr,
              st->prev_vel.ptr,
              st->vlast_vel.ptr,
              st->inv_mass.ptr,
              st->damping.ptr,
              st->fallback.ptr,
              st->in_contact.ptr,
              st->d_substep_t.ptr,
              st->d_frame_params.ptr,
              sub);
          if (has_cons_slot && cons_cap > 0 && !need_rbd_cons_wrenches) {
            const int32_t c_launch = (cons_mode == 2) ? C_NUM : cons_cap;
            if (c_launch > 0) {
              const int32_t grid_c = (c_launch + block - 1) / block;
              kernel_avbd_snap_hard_pins<<<grid_c, block, 0, stream>>>(
                  c_launch,
                  substep_t,
                  use_hard_kinematic_pins ? uint8_t(1) : uint8_t(0),
                  st->constraints.ptr,
                  st->inv_mass.ptr,
                  st->pos_im.ptr,
                  st->x_tilde.ptr,
                  st->d_num_constraints.ptr);
            }
          }
        }
        else {
          kernel_xpbd_integrate<<<grid_n, block, 0, stream>>>(
              N,
              h,
              sub_sim_time,
              sub_counter,
              params,
              st->body_id.ptr,
              view.num_extra_forces,
              (view.num_extra_forces > 0) ? st->extra_forces.ptr : nullptr,
              st->pos_im.ptr,
              st->prev_r.ptr,
              st->plast_pos.ptr,
              st->vel.ptr,
              st->prev_vel.ptr,
              st->vlast_vel.ptr,
              st->inv_mass.ptr,
              st->damping.ptr,
              st->fallback.ptr,
              st->in_contact.ptr,
              substep_t,
              st->d_substep_t.ptr,
              st->d_frame_params.ptr,
              sub);
          /* Snap hard animated pins in XPBD too (matches AVBD 0.0000m pin tracking on S03!). */
          if (has_cons_slot && cons_cap > 0 && !need_rbd_cons_wrenches) {
            const int32_t c_launch = (cons_mode == 2) ? C_NUM : cons_cap;
            if (c_launch > 0) {
              const int32_t grid_c = (c_launch + block - 1) / block;
              kernel_avbd_snap_hard_pins<<<grid_c, block, 0, stream>>>(
                  c_launch,
                  substep_t,
                  use_hard_kinematic_pins ? uint8_t(1) : uint8_t(0),
                  st->constraints.ptr,
                  st->inv_mass.ptr,
                  st->pos_im.ptr,
                  nullptr,
                  st->d_num_constraints.ptr);
            }
          }
        }

        const uint8_t bdf2_flag = uint8_t(params.second_order_integration ? 1 : 0);
        if ((T > 0 || R_RODS > 0) && (params.air_drag > 0.0f || params.air_lift > 0.0f)) {
          if (T > 0) {
            kernel_xpbd_aero_wind<<<grid_t, block, 0, stream>>>(
                T, h, params, st->tris.ptr, st->pos_im.ptr, st->vel.ptr, st->dx_accum.ptr);
          }
          if (R_RODS > 0 && params.air_drag > 0.0f) {
            kernel_xpbd_aero_wind_rods<<<grid_r, block, 0, stream>>>(R_RODS,
                                                                     h,
                                                                     params,
                                                                     st->rods.ptr,
                                                                     st->pos_im.ptr,
                                                                     st->vel.ptr,
                                                                     st->radius.ptr,
                                                                     st->dx_accum.ptr);
          }
          kernel_xpbd_apply_raw_dx<<<grid_n, block, 0, stream>>>(
              N,
              st->pos_im.ptr,
              st->dx_accum.ptr,
              is_avbd ? st->x_tilde.ptr : nullptr,
              st->fallback.ptr,
              bdf2_flag,
              st->d_frame_params.ptr,
              sub,
              sub_counter);
        }

        const bool has_pre_shift = is_avbd && has_xpbd_elastic &&
                                   (has_host_coupling_force || has_gpu_flip || has_gpu_pyro);
        if (has_pre_shift) {
          cudaMemcpyAsync(st->col_snap_pos_im.ptr,
                          st->pos_im.ptr,
                          size_t(N) * sizeof(float4),
                          cudaMemcpyDeviceToDevice,
                          stream);
        }

        if (has_host_coupling_force) {
          kernel_vellum_apply_host_coupling_force<<<grid_n, block, 0, stream>>>(
              N,
              h,
              st->host_coupling_force.ptr,
              st->pos_im.ptr,
              st->vel.ptr,
              st->fallback.ptr,
              bdf2_flag,
              st->d_frame_params.ptr,
              sub,
              sub_counter);
        }
        if (has_gpu_flip) {
          const uint8_t is_thin_cloth = (T > 0 && TET == 0 && view.num_balloons == 0) ? 1 : 0;
          kernel_vellum_flip_porous_gpu<<<grid_n, block, 0, stream>>>(
              N,
              h,
              *coupling->flip_field,
              st->flip_tile_keys.ptr,
              st->flip_tile_ids.ptr,
              flip_table_mask,
              coupling->porous_drag,
              coupling->buoyancy_scale,
              coupling->wetness_rate,
              fmaxf(params.cloth_density, 1.0f),
              is_thin_cloth,
              st->is_grain_flag.ptr,
              st->pos_im.ptr,
              st->vel.ptr,
              st->radius.ptr,
              st->rest_edge_len.ptr,
              st->wetness.ptr,
              (max_flip_deposits > 0) ? st->flip_deposits.ptr : nullptr,
              (max_flip_deposits > 0) ? st->flip_deposit_count.ptr : nullptr,
              max_flip_deposits,
              st->fallback.ptr,
              bdf2_flag,
              st->d_frame_params.ptr,
              sub,
              sub_counter);
        }
        if (has_gpu_pyro) {
          if (T > 0 && (coupling->aero_drag > 0.0f || coupling->aero_lift > 0.0f)) {
            kernel_vellum_pyro_aero_tris_gpu<<<grid_t, block, 0, stream>>>(
                T,
                h,
                *coupling->pyro_field,
                st->pyro_tile_keys.ptr,
                st->pyro_tile_ids.ptr,
                pyro_table_mask,
                coupling->aero_drag,
                coupling->aero_lift,
                st->tris.ptr,
                st->pos_im.ptr,
                st->vel.ptr,
                st->dx_accum.ptr);
            kernel_xpbd_apply_raw_dx<<<grid_n, block, 0, stream>>>(
                N,
                st->pos_im.ptr,
                st->dx_accum.ptr,
                nullptr,
                st->fallback.ptr,
                bdf2_flag,
                st->d_frame_params.ptr,
                sub,
                sub_counter);
          }
          kernel_vellum_pyro_thermal_gpu<<<grid_n, block, 0, stream>>>(
              N,
              h,
              *coupling->pyro_field,
              st->pyro_tile_keys.ptr,
              st->pyro_tile_ids.ptr,
              pyro_table_mask,
              coupling->aero_drag,
              coupling->burn_rate,
              coupling->ignition_temp,
              st->pos_im.ptr,
              st->vel.ptr,
              st->radius.ptr,
              st->temperature.ptr,
              st->char_amount.ptr,
              (max_pyro_deposits > 0) ? st->pyro_deposits.ptr : nullptr,
              (max_pyro_deposits > 0) ? st->pyro_deposit_count.ptr : nullptr,
              max_pyro_deposits,
              st->fallback.ptr,
              bdf2_flag,
              st->d_frame_params.ptr,
              sub,
              sub_counter);
          if (E > 0 && coupling->burn_rate > 0.0f) {
            kernel_vellum_burn_edges_gpu<<<grid_e, block, 0, stream>>>(
                E, h, coupling->burn_rate, st->char_amount.ptr, st->xpbd_edges.ptr);
          }
        }
        if (has_pre_shift) {
          kernel_avbd_shift_x_tilde_delta<<<grid_n, block, 0, stream>>>(
              N, st->pos_im.ptr, st->col_snap_pos_im.ptr, st->x_tilde.ptr);
        }

        /* Run pre-elastic collider & ground projection (including S06 softbodies AND ground plane!)
         * so pass-0 self-collision has valid support bit 1 and bars cannot pre-penetrate softbodies! */
        if (has_colliders_or_ground && has_xpbd_elastic) {
          prof_begin();
          kernel_project_colliders_and_ground<<<grid_n_col, col_block, 0, stream>>>(
              N,
              substep_t,
              col_ground_params,
              num_metas,
              st->collider_metas.ptr,
              st->bvh_nodes.ptr,
              st->col_tri_pos_curr.ptr,
              st->col_tri_pos_prev.ptr,
              st->col_tri_normals.ptr,
              sdf_ptr,
              st->pos_im.ptr,
              st->prev_r.ptr,
              st->friction_static.ptr,
              st->friction_dynamic.ptr,
              st->collider_inside_mask.ptr,
              st->in_contact.ptr,
              nullptr,
              inv_h,
              num_rbd_bodies,
              d_rbd_wrenches);
          prof_end(ms_col_rig);
        }

        /* 2. Clear XPBD/VBD_XPBD substep Lagrange multipliers & decay AVBD hard-constraint duals! */
        if (E > 0) {
          st->L_edge.zero(size_t(E) * 2, stream);
        }
        if (is_avbd && has_avbd_verts && !use_soft_bend_avbd && view.num_hinges > 0) {
          const int32_t grid_h = (view.num_hinges + block - 1) / block;
          kernel_avbd_precompute_hinge_prev<<<grid_h, block, 0, stream>>>(
              view.num_hinges, st->hinges.ptr, st->prev_r.ptr, st->avbd_hinge_prev_theta.ptr);
        }
        if (B > 0) {
          st->L_bend.zero(B, stream);
        }
        if (TET > 0) {
          st->L_tet.zero(size_t(TET) * 2, stream);
          const int32_t grid_tet = (TET + block - 1) / block;
          kernel_xpbd_init_tet_rotations<<<grid_tet, block, 0, stream>>>(
              TET, st->xpbd_tets.ptr, st->pos_im.ptr, st->tet_quats.ptr);
        }
        if (has_cons_slot && cons_cap > 0) {
          const int32_t c_launch = (cons_mode == 2) ? C_NUM : cons_cap;
          if (c_launch > 0) {
            if (cons_mode == 3) {
              const int32_t grid_c = (c_launch + block - 1) / block;
              kernel_avbd_dual_decay<<<grid_c, block, 0, stream>>>(
                  c_launch, h, params, st->inv_mass.ptr, st->constraints.ptr, st->d_num_constraints.ptr);
            }
            st->L_cons.zero(c_launch, stream);
          }
        }
        if (view.num_balloons > 0) {
          st->pressure_L.zero(view.num_balloons, stream);
        }

        /* 3. Refresh active stitch-partner exclusion table + Build Priority-Sorted Compact PT + EE Lists. */
        if (d_stitch_partner != nullptr && (use_tri_grid || use_edge_grid)) {
          kernel_xpbd_fill_i32<<<grid_n, block, 0, stream>>>(N, st->stitch_partner.ptr, -1);
          const int32_t c_launch_sp = (cons_mode == 2) ? C_NUM : cons_cap;
          if (c_launch_sp > 0) {
            const int32_t grid_sp = (c_launch_sp + block - 1) / block;
            kernel_xpbd_build_stitch_partner<<<grid_sp, block, 0, stream>>>(
                c_launch_sp,
                N,
                params.collision_margin,
                st->constraints.ptr,
                st->d_num_constraints.ptr,
                st->prev_r.ptr,
                st->stitch_partner.ptr);
          }
        }
        if (use_tri_grid || use_edge_grid) {
          const bool do_pt_build = use_tri_grid && ((sub % pt_build_stride) == 0);
          const bool do_ee_build = use_edge_grid && ((sub % ee_build_stride) == 0);
          if (do_pt_build || do_ee_build) {
            build_compact_contacts(do_pt_build, do_ee_build);
          }
        }
        if ((substeps == 1 || has_moving_collider) && num_metas > 0 && has_xpbd_elastic &&
            (T > 0 || use_tri_grid))
        {
          run_compact_contact_pass(substep_t, 1, true, true, false, false);
        }
        if (use_chebyshev) {
          kernel_chebyshev_init<<<grid_n, block, 0, stream>>>(
              N, st->pos_im.ptr, st->cheb_prev.ptr, st->cheb_curr.ptr, st->d_cheb_base_iter.ptr);
        }
        int32_t col_pass_idx = 0;

        bool grain_sorted = false;
        DeformableCudaVec3 *cur_sg_pos = st->sg_pos_a.ptr;
        DeformableCudaVec3 *nxt_sg_pos = st->sg_pos_b.ptr;
        auto build_sorted_grains_and_nbrs = [&]() {
          st->g_cell_count.zero(g_table_size, stream);
          kernel_grain_count<<<grid_g, block, 0, stream>>>(G,
                                                           inv_g_cell,
                                                           g_table_mask,
                                                           st->grain_indices.ptr,
                                                           st->pos_im.ptr,
                                                           st->g_slot.ptr,
                                                           st->g_cell_count.ptr);
          gpu_exclusive_scan(
              st, int32_t(g_table_size), st->g_cell_count.ptr, st->g_cell_start.ptr, stream);
          cudaMemcpyAsync(st->g_cell_cursor.ptr,
                          st->g_cell_start.ptr,
                          g_table_size * sizeof(int32_t),
                          cudaMemcpyDeviceToDevice,
                          stream);
          kernel_grain_scatter<<<grid_g, block, 0, stream>>>(G,
                                                             st->grain_indices.ptr,
                                                             st->g_slot.ptr,
                                                             st->g_cell_cursor.ptr,
                                                             st->pos_im.ptr,
                                                             st->prev_r.ptr,
                                                             st->vel.ptr,
                                                             st->inv_mass.ptr,
                                                             st->radius.ptr,
                                                             st->friction_static.ptr,
                                                             st->friction_dynamic.ptr,
                                                             st->cohesion.ptr,
                                                             st->collision_group.ptr,
                                                             st->collider_inside_mask.ptr,
                                                             st->sg_orig_idx.ptr,
                                                             st->sg_pos_a.ptr,
                                                             st->sg_prev_pos.ptr,
                                                             st->sg_vel_a.ptr,
                                                             st->sg_im.ptr,
                                                             st->sg_rad.ptr,
                                                             st->sg_mu_s.ptr,
                                                             st->sg_mu_d.ptr,
                                                             st->sg_coh.ptr,
                                                             st->sg_group.ptr,
                                                             st->sg_inside_mask.ptr,
                                                             st->sg_in_contact.ptr);
          kernel_xpbd_grain_scatter_extra<<<grid_g, block, 0, stream>>>(G,
                                                                        st->sg_orig_idx.ptr,
                                                                        st->grain_kr.ptr,
                                                                        st->grain_wr.ptr,
                                                                        st->grain_ka.ptr,
                                                                        st->grain_shock_scale.ptr,
                                                                        st->sg_kr.ptr,
                                                                        st->sg_wr.ptr,
                                                                        st->sg_ka.ptr,
                                                                        st->sg_shock.ptr);
          kernel_xpbd_grain_build_nbrs<<<grid_g, block, 0, stream>>>(G,
                                                                     inv_g_cell,
                                                                     g_table_mask,
                                                                     view.max_grain_radius,
                                                                     st->g_cell_start.ptr,
                                                                     st->g_cell_cursor.ptr,
                                                                     st->sg_pos_a.ptr,
                                                                     st->sg_im.ptr,
                                                                     st->sg_rad.ptr,
                                                                     st->sg_coh.ptr,
                                                                     st->sg_group.ptr,
                                                                     st->sg_nbr_idx.ptr,
                                                                     st->sg_nbr_cnt.ptr);
          cur_sg_pos = st->sg_pos_a.ptr;
          nxt_sg_pos = st->sg_pos_b.ptr;
        };
        if (G > 0 && params.enable_self_collision) {
          build_sorted_grains_and_nbrs();
          grain_sorted = true;
        }

        /* Rebuild PT/EE/tri broadphase mid-substep on substeps==1 cloth scenes (every 3 collision
         * passes: col_pass_idx == 1, 4, 7, 10 so fast 42-90mm/frame skirt folds never tunnel across
         * stale grids), high-substep dynamic-stitch cloth (S10 Zipper), and S06 softbodies! */
        const bool is_sub1_cloth =
            (substeps == 1 && T > 0 && E > 0 && view.num_balloons == 0);
        const bool need_mid_substep_rebuild =
            (((substeps == 1 || high_substep_cons) && T > 0 && E > 0 && view.num_balloons == 0) ||
             (pure_single_tet_body && num_col_pts > 0));
        auto run_interleaved_collision = [&](const bool is_last_sub, const int32_t chunk_done) {
          if (use_tri_grid || use_edge_grid) {
            const bool do_mid_rebuild =
                need_mid_substep_rebuild && col_passes >= 2 &&
                (is_sub1_selfcol_cloth ? (col_pass_idx > 0 && ((col_pass_idx % 3) == 1)) :
                                         (col_pass_idx == (col_passes / 2)));
            if (do_mid_rebuild) {
              build_compact_contacts();
            }
            const bool do_rig_tris = (col_pass_idx == col_passes - 1) || pure_single_tet_body ||
                                     (substeps == 1 && col_pass_idx == (col_passes / 2));
            const int32_t mi_cnt = (substeps == 1 && col_pass_idx >= col_passes - 2) ? 2 : 1;
            run_compact_contact_pass(substep_t,
                                     mi_cnt,
                                     do_rig_tris,
                                     do_rig_tris,
                                     is_last_sub && post_col_passes == 0 &&
                                         (col_pass_idx == col_passes - 1),
                                     true);
          }
          else if (num_metas > 0 && T > 0 && (col_pass_idx == col_passes - 1 || pure_single_tet_body))
          {
            run_compact_contact_pass(substep_t, 1, true, false, false, false);
          }
          if (has_colliders_or_ground && (has_xpbd_elastic || !grain_sorted)) {
            prof_begin();
            kernel_project_colliders_and_ground<<<grid_n_col, col_block, 0, stream>>>(
                N,
                substep_t,
                col_ground_params,
                num_metas,
                st->collider_metas.ptr,
                st->bvh_nodes.ptr,
                st->col_tri_pos_curr.ptr,
                st->col_tri_pos_prev.ptr,
                st->col_tri_normals.ptr,
                sdf_ptr,
                st->pos_im.ptr,
                st->prev_r.ptr,
                st->friction_static.ptr,
                st->friction_dynamic.ptr,
                st->collider_inside_mask.ptr,
                st->in_contact.ptr,
                nullptr,
                inv_h,
                num_rbd_bodies,
                d_rbd_wrenches);
            prof_end(ms_col_rig);
          }
          if (use_chebyshev) {
            kernel_chebyshev_collision_sync<<<grid_n, block, 0, stream>>>(
                N,
                chunk_done,
                st->pos_im.ptr,
                st->cheb_prev.ptr,
                st->cheb_curr.ptr,
                st->d_cheb_base_iter.ptr);
          }
          ++col_pass_idx;
        };

        auto run_avbd_dual_ascent = [&]() {
          if (cons_mode != 3) {
            return;
          }
          if (has_cons_slot && cons_cap > 0) {
            const int32_t c_launch = cons_cap;
            if (c_launch > 0) {
              const int32_t grid_c = (c_launch + block - 1) / block;
              kernel_avbd_dual_update<<<grid_c, block, 0, stream>>>(c_launch,
                                                                    h,
                                                                    substep_t,
                                                                    params,
                                                                    st->pos_im.ptr,
                                                                    st->inv_mass.ptr,
                                                                    st->constraints.ptr,
                                                                    st->d_num_constraints.ptr);
            }
          }
        };

        const bool is_last_substep = (sub == substeps - 1);

        /* 4. Main Constraint Loop. */
        if (can_coop_elastic_chunk && can_batch_chunks && has_xpbd_elastic && desired_chunk > 0) {
          /* Persistent Cooperative Multi-Iteration Chunk Launch (both inside Whole-Frame Graph
           * AND in direct/VELLUM_PROF_DETAIL execution!). */
          int32_t it_done = 0;
          const int32_t num_chunks = (col_passes > 0) ? col_passes : 1;
          for (int32_t ci = 0; ci < num_chunks; ++ci) {
            const int32_t chunk_target = std::min(desired_chunk, eff_iters - it_done);
            prof_begin();
            emit_coop_elastic_chunk(chunk_target, it_done);
            it_done += chunk_target;
            run_avbd_dual_ascent();
            prof_end(ms_elastic);
            if (col_passes > 0) {
              run_interleaved_collision(is_last_substep, chunk_target);
            }
          }
          if (it_done < eff_iters) {
            prof_begin();
            emit_coop_elastic_chunk(eff_iters - it_done, it_done);
            it_done = eff_iters;
            run_avbd_dual_ascent();
            prof_end(ms_elastic);
          }
        }
        else if (capture_flat && can_batch_chunks && has_xpbd_elastic && desired_chunk > 0) {
          /* Flat emission for whole-frame CUDA Graph capture! */
          int32_t it_done = 0;
          const int32_t num_chunks = (col_passes > 0) ? col_passes : 1;
          for (int32_t ci = 0; ci < num_chunks; ++ci) {
            const int32_t chunk_target = std::min(desired_chunk, eff_iters - it_done);
            if (pure_fused_tet_chunk && chunk_target > 0) {
              kernel_xpbd_tet_arap_fused_colors<<<1, tet_cta_threads, 0, stream>>>(
                  view.num_xpbd_tet_colors,
                  st->d_xpbd_tet_color_offsets.ptr,
                  chunk_target * avbd_tet_sweeps,
                  h,
                  st->xpbd_tets.ptr,
                  st->tet_quats.ptr,
                  st->L_tet.ptr,
                  st->pos_im.ptr,
                  st->prev_r.ptr);
              it_done += chunk_target;
            }
            else {
              for (int32_t lk = 0; lk < chunk_target; ++lk) {
                const bool is_pol = (it_done >= eff_iters - 4);
                emit_one_elastic_iter(lk, is_pol);
                ++it_done;
              }
            }
            run_avbd_dual_ascent();
            if (col_passes > 0) {
              run_interleaved_collision(is_last_substep, chunk_target);
            }
          }
          if (it_done < eff_iters) {
            int32_t rem_k = 0;
            while (it_done < eff_iters) {
              const bool is_pol = (it_done >= eff_iters - 4);
              emit_one_elastic_iter(rem_k++, is_pol);
              ++it_done;
            }
            run_avbd_dual_ascent();
          }
        }
        else if (!capture_flat && can_batch_chunks && st->xpbd_graph_exec != nullptr &&
                 st->xpbd_graph_chunk_iters > 1)
        {
          const int32_t g_unit = st->xpbd_graph_chunk_iters;
          int32_t it_done = 0;
          const int32_t num_chunks = (col_passes > 0) ? col_passes : 1;
          for (int32_t ci = 0; ci < num_chunks; ++ci) {
            const int32_t chunk_target = std::min(desired_chunk, eff_iters - it_done);
            int32_t chunk_ran = 0;
            int32_t cheb_pending = 0;
            prof_begin();
            while (chunk_ran + g_unit <= chunk_target) {
              if (cheb_pending > 0 && use_chebyshev) {
                kernel_chebyshev_advance_base<<<1, 1, 0, stream>>>(
                    st->d_cheb_base_iter.ptr, cheb_pending);
                cheb_pending = 0;
              }
              cudaGraphLaunch(st->xpbd_graph_exec, stream);
              it_done += g_unit;
              chunk_ran += g_unit;
              cheb_pending += g_unit;
            }
            if (chunk_ran < chunk_target) {
              if (cheb_pending > 0 && use_chebyshev) {
                kernel_chebyshev_advance_base<<<1, 1, 0, stream>>>(
                    st->d_cheb_base_iter.ptr, cheb_pending);
                cheb_pending = 0;
              }
              int32_t rem_local = 0;
              while (chunk_ran < chunk_target) {
                emit_one_elastic_iter(rem_local++);
                ++it_done;
                ++chunk_ran;
                ++cheb_pending;
              }
            }
            run_avbd_dual_ascent();
            prof_end(ms_elastic);
            if (col_passes > 0) {
              run_interleaved_collision(is_last_substep, cheb_pending);
            }
          }
          if (it_done < eff_iters) {
            int32_t rem_k = 0;
            prof_begin();
            while (it_done < eff_iters) {
              emit_one_elastic_iter(rem_k++);
              ++it_done;
            }
            run_avbd_dual_ascent();
            prof_end(ms_elastic);
          }
        }
        else if (grain_sorted && !has_xpbd_elastic && num_metas == 0 && grain_iters >= 4) {
          /* Split pure-grain iterations into 2 chunks with a fresh mid-substep spatial sort &
           * neighbor-list rebuild so fast-impact grains never miss new neighbors or pop! */
          const int32_t chunk_iters = std::max((grain_iters / 4) * 2, 2);
          const bool g_match = (st->grain_graph_exec != nullptr) && (st->grain_graph_G == G) &&
                               (st->grain_graph_iters == chunk_iters) &&
                               (st->grain_graph_mask == g_table_mask) &&
                               (st->grain_graph_ground_plane == g_plane) &&
                               (std::fabs(st->grain_graph_h - h) < 1e-7f) &&
                               (std::fabs(st->grain_graph_inv_cell - inv_g_cell) < 1e-6f) &&
                               (std::fabs(st->grain_graph_max_rad - view.max_grain_radius) < 1e-6f) &&
                               (std::fabs(st->grain_graph_ground_height - g_height) < 1e-6f) &&
                               (std::fabs(st->grain_graph_ground_friction - params.ground_friction) <
                                1e-6f) &&
                               (std::fabs(st->grain_graph_margin - params.collision_margin) <
                                1e-6f) &&
                               (std::fabs(st->grain_graph_static_thresh - params.static_threshold) <
                                1e-6f) &&
                               (std::fabs(st->grain_graph_dyn_scale - params.dynamic_scale) <
                                1e-6f) &&
                               (std::fabs(st->grain_graph_shock_x - shock_axis.x) < 1e-5f) &&
                               (std::fabs(st->grain_graph_shock_y - shock_axis.y) < 1e-5f) &&
                               (std::fabs(st->grain_graph_shock_z - shock_axis.z) < 1e-5f) &&
                               (st->grain_graph_pos_a == st->sg_pos_a.ptr) &&
                               (st->grain_graph_pos_b == st->sg_pos_b.ptr) &&
                               (st->grain_graph_nbr_idx == st->sg_nbr_idx.ptr) &&
                               (st->grain_graph_nbr_cnt == st->sg_nbr_cnt.ptr) &&
                               (st->grain_graph_cstart == st->g_cell_start.ptr) &&
                               (st->grain_graph_ccursor == st->g_cell_cursor.ptr);
          const int32_t g_block = (G <= 8192) ? 128 : block;
          const int32_t grid_g_opt = (G + g_block - 1) / g_block;
          if (!g_match) {
            if (st->grain_graph_exec) {
              cudaGraphExecDestroy(st->grain_graph_exec);
              st->grain_graph_exec = nullptr;
            }
            cudaGraph_t raw_gg = nullptr;
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
              DeformableCudaVec3 *ga = st->sg_pos_a.ptr;
              DeformableCudaVec3 *gb = st->sg_pos_b.ptr;
              for (int32_t it = 0; it < chunk_iters; ++it) {
                kernel_xpbd_grain_sand<<<grid_g_opt, g_block, 0, stream>>>(
                    G,
                    h,
                    grain_iters,
                    inv_g_cell,
                    g_table_mask,
                    params.collision_margin,
                    shock_axis,
                    params.static_threshold,
                    params.dynamic_scale,
                    g_plane,
                    g_height,
                    params.ground_friction,
                    st->g_cell_start.ptr,
                    st->g_cell_cursor.ptr,
                    ga,
                    st->sg_prev_pos.ptr,
                    st->sg_im.ptr,
                    st->sg_rad.ptr,
                    st->sg_mu_s.ptr,
                    st->sg_mu_d.ptr,
                    st->sg_coh.ptr,
                    st->sg_kr.ptr,
                    st->sg_wr.ptr,
                    st->sg_ka.ptr,
                    st->sg_shock.ptr,
                    st->sg_group.ptr,
                    gb,
                    st->sg_in_contact.ptr,
                    nullptr,
                    view.max_grain_radius,
                    st->sg_nbr_idx.ptr,
                    st->sg_nbr_cnt.ptr);
                std::swap(ga, gb);
              }
              if (cudaStreamEndCapture(stream, &raw_gg) == cudaSuccess && raw_gg != nullptr) {
                if (cudaGraphInstantiate(&st->grain_graph_exec, raw_gg, nullptr, nullptr, 0) ==
                    cudaSuccess)
                {
                  st->grain_graph_G = G;
                  st->grain_graph_iters = chunk_iters;
                  st->grain_graph_mask = g_table_mask;
                  st->grain_graph_ground_plane = g_plane;
                  st->grain_graph_h = h;
                  st->grain_graph_inv_cell = inv_g_cell;
                  st->grain_graph_max_rad = view.max_grain_radius;
                  st->grain_graph_ground_height = g_height;
                  st->grain_graph_ground_friction = params.ground_friction;
                  st->grain_graph_margin = params.collision_margin;
                  st->grain_graph_static_thresh = params.static_threshold;
                  st->grain_graph_dyn_scale = params.dynamic_scale;
                  st->grain_graph_shock_x = shock_axis.x;
                  st->grain_graph_shock_y = shock_axis.y;
                  st->grain_graph_shock_z = shock_axis.z;
                  st->grain_graph_pos_a = st->sg_pos_a.ptr;
                  st->grain_graph_pos_b = st->sg_pos_b.ptr;
                  st->grain_graph_nbr_idx = st->sg_nbr_idx.ptr;
                  st->grain_graph_nbr_cnt = st->sg_nbr_cnt.ptr;
                  st->grain_graph_cstart = st->g_cell_start.ptr;
                  st->grain_graph_ccursor = st->g_cell_cursor.ptr;
                }
                else {
                  (void)cudaGetLastError();
                }
                cudaGraphDestroy(raw_gg);
              }
              else {
                (void)cudaGetLastError();
              }
            }
            else {
              (void)cudaGetLastError();
            }
          }
          if (st->grain_graph_exec != nullptr) {
            /* Chunk 1 */
            cudaGraphLaunch(st->grain_graph_exec, stream);
            /* Mid-substep spatial sort + fresh neighbor list rebuild! */
            kernel_grain_scatter_back<<<grid_g, block, 0, stream>>>(G,
                                                                    st->sg_orig_idx.ptr,
                                                                    st->sg_pos_a.ptr,
                                                                    st->sg_in_contact.ptr,
                                                                    st->pos_im.ptr,
                                                                    st->in_contact.ptr);
            build_sorted_grains_and_nbrs();
            /* Chunk 2 */
            cudaGraphLaunch(st->grain_graph_exec, stream);
            cur_sg_pos = st->sg_pos_a.ptr;
            nxt_sg_pos = st->sg_pos_b.ptr;
            const int32_t rem_iters = std::max(grain_iters - chunk_iters * 2, 0);
            for (int32_t ri = 0; ri < rem_iters; ++ri) {
              const bool rec_last = (is_last_substep && ri == rem_iters - 1);
              kernel_xpbd_grain_sand<<<grid_g_opt, g_block, 0, stream>>>(
                  G,
                  h,
                  grain_iters,
                  inv_g_cell,
                  g_table_mask,
                  params.collision_margin,
                  shock_axis,
                  params.static_threshold,
                  params.dynamic_scale,
                  g_plane,
                  g_height,
                  params.ground_friction,
                  st->g_cell_start.ptr,
                  st->g_cell_cursor.ptr,
                  cur_sg_pos,
                  st->sg_prev_pos.ptr,
                  st->sg_im.ptr,
                  st->sg_rad.ptr,
                  st->sg_mu_s.ptr,
                  st->sg_mu_d.ptr,
                  st->sg_coh.ptr,
                  st->sg_kr.ptr,
                  st->sg_wr.ptr,
                  st->sg_ka.ptr,
                  st->sg_shock.ptr,
                  st->sg_group.ptr,
                  nxt_sg_pos,
                  st->sg_in_contact.ptr,
                  rec_last ? st->contact_counter.ptr : nullptr,
                  view.max_grain_radius,
                  st->sg_nbr_idx.ptr,
                  st->sg_nbr_cnt.ptr);
              std::swap(cur_sg_pos, nxt_sg_pos);
            }
          }
          else {
            const int32_t mid_it = grain_iters / 2;
            for (int32_t it = 0; it < grain_iters; ++it) {
              if (it == mid_it && mid_it > 0) {
                kernel_grain_scatter_back<<<grid_g, block, 0, stream>>>(G,
                                                                        st->sg_orig_idx.ptr,
                                                                        cur_sg_pos,
                                                                        st->sg_in_contact.ptr,
                                                                        st->pos_im.ptr,
                                                                        st->in_contact.ptr);
                build_sorted_grains_and_nbrs();
              }
              kernel_xpbd_grain_sand<<<grid_g_opt, g_block, 0, stream>>>(
                  G,
                  h,
                  grain_iters,
                  inv_g_cell,
                  g_table_mask,
                  params.collision_margin,
                  shock_axis,
                  params.static_threshold,
                  params.dynamic_scale,
                  g_plane,
                  g_height,
                  params.ground_friction,
                  st->g_cell_start.ptr,
                  st->g_cell_cursor.ptr,
                  cur_sg_pos,
                  st->sg_prev_pos.ptr,
                  st->sg_im.ptr,
                  st->sg_rad.ptr,
                  st->sg_mu_s.ptr,
                  st->sg_mu_d.ptr,
                  st->sg_coh.ptr,
                  st->sg_kr.ptr,
                  st->sg_wr.ptr,
                  st->sg_ka.ptr,
                  st->sg_shock.ptr,
                  st->sg_group.ptr,
                  nxt_sg_pos,
                  st->sg_in_contact.ptr,
                  (is_last_substep && it == grain_iters - 1) ? st->contact_counter.ptr : nullptr,
                  view.max_grain_radius,
                  st->sg_nbr_idx.ptr,
                  st->sg_nbr_cnt.ptr);
              std::swap(cur_sg_pos, nxt_sg_pos);
            }
          }
        }
        else {
          const int32_t loop_iters = (G > 0 && !has_xpbd_elastic) ? grain_iters : eff_iters;
          const int32_t mid_grain_it = (grain_sorted && loop_iters >= 16) ? (loop_iters / 2) : -1;
          DeformableCudaParams p_no_ground = params;
          p_no_ground.ground_plane = 0;
          int32_t it_in_chunk = 0;
          for (int32_t it = 0; it < loop_iters; ++it) {
            if (it == mid_grain_it) {
              kernel_grain_scatter_back<<<grid_g, block, 0, stream>>>(G,
                                                                      st->sg_orig_idx.ptr,
                                                                      cur_sg_pos,
                                                                      st->sg_in_contact.ptr,
                                                                      st->pos_im.ptr,
                                                                      st->in_contact.ptr);
              build_sorted_grains_and_nbrs();
            }
            if (has_xpbd_elastic) {
              if (!capture_flat && st->xpbd_graph_exec != nullptr &&
                  st->xpbd_graph_chunk_iters == 1 && !use_chebyshev)
              {
                cudaGraphLaunch(st->xpbd_graph_exec, stream);
              }
              else {
                emit_one_elastic_iter(it_in_chunk, (it >= loop_iters - 4));
              }
              ++it_in_chunk;
            }

            if (grain_sorted) {
              const bool rec_g = (is_last_substep && it == loop_iters - 1);
              kernel_xpbd_grain_sand<<<grid_g, block, 0, stream>>>(G,
                                                                   h,
                                                                   loop_iters,
                                                                   inv_g_cell,
                                                                   g_table_mask,
                                                                   params.collision_margin,
                                                                   shock_axis,
                                                                   params.static_threshold,
                                                                   params.dynamic_scale,
                                                                   g_plane,
                                                                   g_height,
                                                                   params.ground_friction,
                                                                   st->g_cell_start.ptr,
                                                                   st->g_cell_cursor.ptr,
                                                                   cur_sg_pos,
                                                                   st->sg_prev_pos.ptr,
                                                                   st->sg_im.ptr,
                                                                   st->sg_rad.ptr,
                                                                   st->sg_mu_s.ptr,
                                                                   st->sg_mu_d.ptr,
                                                                   st->sg_coh.ptr,
                                                                   st->sg_kr.ptr,
                                                                   st->sg_wr.ptr,
                                                                   st->sg_ka.ptr,
                                                                   st->sg_shock.ptr,
                                                                   st->sg_group.ptr,
                                                                   nxt_sg_pos,
                                                                   st->sg_in_contact.ptr,
                                                                   rec_g ? st->contact_counter.ptr :
                                                                           nullptr,
                                                                   view.max_grain_radius,
                                                                   st->sg_nbr_idx.ptr,
                                                                   st->sg_nbr_cnt.ptr);
              std::swap(cur_sg_pos, nxt_sg_pos);
              if (num_metas > 0) {
                kernel_project_sorted_grains_colliders_ground<<<grid_g_col, col_block, 0, stream>>>(
                    G,
                    substep_t,
                    p_no_ground,
                    num_metas,
                    st->collider_metas.ptr,
                    st->bvh_nodes.ptr,
                    st->col_tri_pos_curr.ptr,
                    st->col_tri_pos_prev.ptr,
                    st->col_tri_normals.ptr,
                    sdf_ptr,
                    cur_sg_pos,
                    st->sg_prev_pos.ptr,
                    st->sg_im.ptr,
                    st->sg_rad.ptr,
                    st->sg_mu_s.ptr,
                    st->sg_mu_d.ptr,
                    st->sg_inside_mask.ptr,
                    st->sg_in_contact.ptr,
                    rec_g ? st->contact_counter.ptr : nullptr,
                    inv_h,
                    num_rbd_bodies,
                    d_rbd_wrenches);
              }
            }

            const bool run_col =
                (col_passes > 0) &&
                ((((it + 1) * col_passes) / loop_iters) > ((it * col_passes) / loop_iters));
            if (run_col) {
              run_avbd_dual_ascent();
              run_interleaved_collision(is_last_substep, it_in_chunk);
              it_in_chunk = 0;
            }
          }
        }

        if (grain_sorted) {
          kernel_grain_scatter_back<<<grid_g, block, 0, stream>>>(G,
                                                                  st->sg_orig_idx.ptr,
                                                                  cur_sg_pos,
                                                                  st->sg_in_contact.ptr,
                                                                  st->pos_im.ptr,
                                                                  st->in_contact.ptr);
          if (use_tri_grid) {
            build_compact_contacts();
            for (int32_t gcp = 0; gcp < 3; ++gcp) {
              kernel_xpbd_pt_self_collision<<<grid_n, block, 0, stream>>>(
                  N,
                  inv_t_cell,
                  t_table_mask,
                  params.collision_margin,
                  params.layer_shock,
                  shock_axis,
                  g_plane,
                  g_height,
                  1,
                  st->t_cell_start.ptr,
                  st->t_cell_cursor.ptr,
                  st->t_entries.ptr,
                  t_max_entries,
                  st->t_overflow_tris.ptr,
                  st->t_overflow_count.ptr,
                  t_max_overflow,
                  st->tris.ptr,
                  st->pos_im.ptr,
                  st->prev_r.ptr,
                  st->rest_pos.ptr,
                  st->friction_static.ptr,
                  st->friction_dynamic.ptr,
                  st->body_id.ptr,
                  st->island_id.ptr,
                  st->collision_group.ptr,
                  st->self_collide_flag.ptr,
                  st->is_grain_flag.ptr,
                  st->dx_accum.ptr,
                  st->max_pen_accum.ptr,
                  nullptr,
                  st->in_contact.ptr);
              kernel_xpbd_apply_contact_dx<<<grid_n, block, 0, stream>>>(
                  N, st->pos_im.ptr, st->dx_accum.ptr, st->max_pen_accum.ptr, nullptr);
            }
          }
        }

        /* 5. Houdini Jacobi Smoothing Loop + Post-Collision Zero-Clipping Polish! */
        const int32_t base_smooth_iters =
            pure_single_tet_body ? std::min(smooth_iters, 4) : smooth_iters;
        int32_t eff_post_col =
            (substeps >= 2 && !is_last_substep) ? std::min(post_col_passes, 1) : post_col_passes;
        /* Always guarantee at least 1 final collider/ground/self-collision pass when smoothing runs so
         * Jacobi smoothing NEVER pushes vertices below ground, inside colliders, or through folds! */
        if ((has_colliders_or_ground || use_tri_grid || use_edge_grid) && eff_post_col == 0 &&
            base_smooth_iters > 0)
        {
          eff_post_col = 1;
        }
        /* On substeps==1 self-colliding cloth, split post-collision into interleaved passes during
         * Jacobi smoothing (every <=2 smooth iters) PLUS 3 pure zero-smoothing PT+EE+collider
         * polish passes after the last Jacobi smooth pass! */
        const int32_t pure_polish_iters =
            (is_sub1_selfcol_cloth && (use_tri_grid || use_edge_grid)) ?
                std::min(eff_post_col, std::max(3, eff_post_col - (base_smooth_iters + 1) / 2)) :
                0;
        const int32_t smooth_post_col = std::max(eff_post_col - pure_polish_iters, 0);
        const int32_t eff_smooth_iters =
            (pure_polish_iters > 0) ?
                base_smooth_iters :
                ((substeps >= 2) ?
                     (!is_last_substep ?
                          std::max(eff_post_col, (base_smooth_iters + substeps - 1) / substeps) :
                          std::max(eff_post_col, base_smooth_iters)) :
                     std::max(eff_post_col, base_smooth_iters));
        const int32_t total_s5_iters = eff_smooth_iters + pure_polish_iters;
        if (has_xpbd_elastic && total_s5_iters > 0) {
          int32_t post_col_ran = 0;
          for (int32_t si = 0; si < total_s5_iters; ++si) {
            const bool is_pure_polish = (si >= eff_smooth_iters);
            const bool run_avbd_tet_polish = (is_avbd && TET > 0 && E == 0);
            if (!is_pure_polish) {
              if (E > 0 && !run_avbd_tet_polish) {
                kernel_xpbd_distance_color<true><<<grid_e, block, 0, stream>>>(0,
                                                                               E,
                                                                               h,
                                                                               st->xpbd_edges.ptr,
                                                                               L_edge_stretch,
                                                                               L_edge_compress,
                                                                               st->pos_im.ptr,
                                                                               st->prev_r.ptr,
                                                                               st->dx_accum.ptr);
              }
              if (TET > 0) {
                const int32_t grid_tet = (TET + block - 1) / block;
                kernel_xpbd_tet_arap_color<true><<<grid_tet, block, 0, stream>>>(
                    0,
                    TET,
                    h,
                    st->xpbd_tets.ptr,
                    st->tet_quats.ptr,
                    st->L_tet.ptr,
                    st->pos_im.ptr,
                    st->prev_r.ptr,
                    st->dx_accum.ptr);
              }
              /* Include bilateral constraints for ALL cons_modes (including AVBD cons_mode == 3)
               * so smoothing NEVER pulls constrained AVBD vertices off their targets! */
              if (has_cons_slot && cons_idx_cap > 0 && !run_avbd_tet_polish &&
                  st->xpbd_cons_color_indices.ptr != nullptr)
              {
                const int32_t c_idx_launch =
                    (cons_mode == 2) ? view.xpbd_cons_color_indices_count : cons_idx_cap;
                if (c_idx_launch > 0) {
                  const int32_t grid_c = (c_idx_launch + block - 1) / block;
                  kernel_xpbd_bilateral_color<true><<<grid_c, block, 0, stream>>>(
                      0,
                      c_idx_launch,
                      h,
                      st->d_substep_t.ptr,
                      st->xpbd_cons_color_indices.ptr,
                      st->constraints.ptr,
                      st->L_cons.ptr,
                      st->pos_im.ptr,
                      st->prev_r.ptr,
                      st->inv_mass.ptr,
                      st->dx_accum.ptr,
                      0,
                      nullptr,
                      st->d_num_constraints.ptr,
                      inv_substeps);
                }
              }
              kernel_xpbd_apply_jacobi_dP<<<grid_n, block, 0, stream>>>(
                  N, st->pos_im.ptr, st->dx_accum.ptr);
              /* Restore exact tet volume after Jacobi averaging on pure softbodies before final
               * collider/ground projection so Jacobi valence averaging never erodes V/V0! */
              if (pure_single_tet_body && fuse_tet_colors && si == eff_smooth_iters - 1) {
                kernel_xpbd_tet_arap_fused_colors<<<1, tet_cta_threads, 0, stream>>>(
                    view.num_xpbd_tet_colors,
                    st->d_xpbd_tet_color_offsets.ptr,
                    2,
                    h,
                    st->xpbd_tets.ptr,
                    st->tet_quats.ptr,
                    st->L_tet.ptr,
                    st->pos_im.ptr,
                    st->prev_r.ptr);
              }
              /* Preserve exact balloon volume during Section 5 distance smoothing! */
              if (view.num_balloons > 0 && st->d_balloons.ptr != nullptr) {
                kernel_xpbd_pressure_fused_balloons<<<view.num_balloons, 512, 0, stream>>>(
                    view.num_balloons,
                    st->d_balloons.ptr,
                    h,
                    st->tris.ptr,
                    st->pos_im.ptr,
                    st->prev_r.ptr,
                    st->pressure_grad.ptr,
                    st->pressure_L.ptr);
              }
            }

            const bool run_post_col =
                is_pure_polish ||
                ((smooth_post_col > 0 && eff_smooth_iters > 0) &&
                 ((((si + 1) * smooth_post_col) / eff_smooth_iters) >
                  ((si * smooth_post_col) / eff_smooth_iters)));
            if (run_post_col) {
              const bool is_final_pass = (si == total_s5_iters - 1);
              const bool is_first_pure_polish = (pure_polish_iters > 0 && si == eff_smooth_iters);
              const bool is_penultimate_polish =
                  (pure_polish_iters >= 2 && si == total_s5_iters - 2);
              const bool do_tri_col =
                  ((is_final_pass || is_penultimate_polish) && T > 0 && num_metas > 0 &&
                   (is_last_substep || pure_single_tet_body || (substeps == 2 && num_islands == 1)));
              if (use_tri_grid || use_edge_grid) {
                /* Refresh compact broadphase on the first post-collision pass, first pure-polish
                 * pass (after all Jacobi smoothing ends), and final polish pass on substeps==1! */
                if (is_sub1_cloth &&
                    (is_final_pass || is_first_pure_polish || post_col_ran == 0))
                {
                  build_compact_contacts();
                }
                const bool post_will_run_tri_col = (do_tri_col && has_colliders_or_ground);
                const int32_t post_mi =
                    (is_final_pass && is_last_substep && view.num_balloons == 0) ? 2 : 1;
                run_compact_contact_pass(substep_t,
                                         post_mi,
                                         is_final_pass && (is_last_substep || has_moving_collider) &&
                                             !post_will_run_tri_col,
                                         is_final_pass && (is_last_substep || has_moving_collider ||
                                                           pure_single_tet_body),
                                         is_last_substep && is_final_pass,
                                         true);
                if (grain_sorted && use_tri_grid) {
                  kernel_xpbd_pt_self_collision<<<grid_n, block, 0, stream>>>(
                      N,
                      inv_t_cell,
                      t_table_mask,
                      params.collision_margin,
                      params.layer_shock,
                      shock_axis,
                      g_plane,
                      g_height,
                      1,
                      st->t_cell_start.ptr,
                      st->t_cell_cursor.ptr,
                      st->t_entries.ptr,
                      t_max_entries,
                      st->t_overflow_tris.ptr,
                      st->t_overflow_count.ptr,
                      t_max_overflow,
                      st->tris.ptr,
                      st->pos_im.ptr,
                      st->prev_r.ptr,
                      st->rest_pos.ptr,
                      st->friction_static.ptr,
                      st->friction_dynamic.ptr,
                      st->body_id.ptr,
                      st->island_id.ptr,
                      st->collision_group.ptr,
                      st->self_collide_flag.ptr,
                      st->is_grain_flag.ptr,
                      st->dx_accum.ptr,
                      st->max_pen_accum.ptr,
                      nullptr,
                      st->in_contact.ptr);
                  kernel_xpbd_apply_contact_dx<<<grid_n, block, 0, stream>>>(
                      N, st->pos_im.ptr, st->dx_accum.ptr, st->max_pen_accum.ptr, nullptr);
                }
                /* NOTE: Do NOT run distance_color with stale pre-collision L_edge after final
                 * self-collision push-out — that pulled compliant layers back into intersection! */
              }
              /* Final bilateral stitch/pin polish after Jacobi valence averaging & post-collision
               * (runs BEFORE final rigid/ground projection so colliders & ground stay exact!). */
              if (is_final_pass && has_cons_slot && cons_mode == 1) {
                for (int32_t bp = 0; bp < 2; ++bp) {
                  kernel_xpbd_bilateral_fused_colors<<<1, 512, 0, stream>>>(
                      0,
                      st->d_xpbd_cons_color_offsets.ptr,
                      h,
                      st->d_substep_t.ptr,
                      st->xpbd_cons_color_indices.ptr,
                      st->constraints.ptr,
                      st->L_cons.ptr,
                      st->pos_im.ptr,
                      st->prev_r.ptr,
                      st->inv_mass.ptr,
                      0,
                      nullptr,
                      st->d_num_xpbd_cons_colors.ptr,
                      st->d_num_constraints.ptr,
                      inv_substeps);
                }
              }
              ++post_col_ran;
              if (has_colliders_or_ground) {
                kernel_project_colliders_and_ground<<<grid_n_col, col_block, 0, stream>>>(
                    N,
                    substep_t,
                    col_ground_params,
                    num_metas,
                    st->collider_metas.ptr,
                    st->bvh_nodes.ptr,
                    st->col_tri_pos_curr.ptr,
                    st->col_tri_pos_prev.ptr,
                    st->col_tri_normals.ptr,
                    sdf_ptr,
                    st->pos_im.ptr,
                    st->prev_r.ptr,
                    st->friction_static.ptr,
                    st->friction_dynamic.ptr,
                    st->collider_inside_mask.ptr,
                    st->in_contact.ptr,
                    (is_last_substep && is_final_pass) ? st->contact_counter.ptr : nullptr,
                    inv_h,
                    num_rbd_bodies,
                    d_rbd_wrenches);
                if (do_tri_col) {
                  kernel_project_cloth_tris_vs_colliders<<<grid_t_col, col_block, 0, stream>>>(
                      T,
                      substep_t,
                      params,
                      num_metas,
                      st->collider_metas.ptr,
                      st->bvh_nodes.ptr,
                      st->col_tri_pos_curr.ptr,
                      st->col_tri_pos_prev.ptr,
                      st->col_tri_normals.ptr,
                      sdf_ptr,
                      st->tris.ptr,
                      st->pos_im.ptr,
                      st->prev_r.ptr,
                      st->dx_accum.ptr,
                      st->max_pen_accum.ptr,
                      st->in_contact.ptr,
                      nullptr,
                      st->collider_inside_mask.ptr);
                  kernel_xpbd_apply_contact_dx<<<grid_n, block, 0, stream>>>(
                      N, st->pos_im.ptr, st->dx_accum.ptr, st->max_pen_accum.ptr, nullptr);
                  kernel_project_colliders_and_ground<<<grid_n_col, col_block, 0, stream>>>(
                      N,
                      substep_t,
                      col_ground_params,
                      num_metas,
                      st->collider_metas.ptr,
                      st->bvh_nodes.ptr,
                      st->col_tri_pos_curr.ptr,
                      st->col_tri_pos_prev.ptr,
                      st->col_tri_normals.ptr,
                      sdf_ptr,
                      st->pos_im.ptr,
                      st->prev_r.ptr,
                      st->friction_static.ptr,
                      st->friction_dynamic.ptr,
                      st->collider_inside_mask.ptr,
                      st->in_contact.ptr,
                      nullptr,
                      inv_h,
                      num_rbd_bodies,
                      d_rbd_wrenches);
                }
              }
            }
          }
        }
        else if (has_colliders_or_ground) {
          kernel_project_colliders_and_ground<<<grid_n_col, col_block, 0, stream>>>(
              N,
              substep_t,
              col_ground_params,
              num_metas,
              st->collider_metas.ptr,
              st->bvh_nodes.ptr,
              st->col_tri_pos_curr.ptr,
              st->col_tri_pos_prev.ptr,
              st->col_tri_normals.ptr,
              sdf_ptr,
              st->pos_im.ptr,
              st->prev_r.ptr,
              st->friction_static.ptr,
              st->friction_dynamic.ptr,
              st->collider_inside_mask.ptr,
              st->in_contact.ptr,
              is_last_substep ? st->contact_counter.ptr : nullptr,
              inv_h,
              num_rbd_bodies,
              d_rbd_wrenches);
        }

        /* 6. Velocity Update: Matched 2nd-order BDF2 for BOTH XPBD and AVBD. */
        kernel_xpbd_calc_v<<<grid_n, block, 0, stream>>>(
            N,
            h,
            sub_counter,
            params,
            st->pos_im.ptr,
            st->prev_r.ptr,
            st->plast_pos.ptr,
            st->vel.ptr,
            st->prev_vel.ptr,
            st->inv_mass.ptr,
            st->in_contact.ptr,
            st->is_grain_flag.ptr,
            st->fallback.ptr,
            (view.num_balloons > 0) ? st->is_balloon_flag.ptr : nullptr,
            st->d_frame_params.ptr,
            sub);
        if (view.num_balloons > 0 && st->d_balloons.ptr != nullptr) {
          kernel_xpbd_balloon_rolling_resistance<<<view.num_balloons, 256, 0, stream>>>(
              view.num_balloons,
              st->d_balloons.ptr,
              h,
              g_plane,
              g_height,
              st->pos_im.ptr,
              st->inv_mass.ptr,
              st->in_contact.ptr,
              st->vel.ptr,
              st->prev_r.ptr);
        }
        if (any_bouncy_collider) {
          kernel_apply_collider_bounce<<<grid_n_col, col_block, 0, stream>>>(
              N,
              substep_t,
              inv_h,
              params,
              num_metas,
              st->collider_metas.ptr,
              st->bvh_nodes.ptr,
              st->col_tri_pos_curr.ptr,
              st->col_tri_pos_prev.ptr,
              st->col_tri_normals.ptr,
              st->pos_im.ptr,
              st->prev_vel.ptr,
              st->vel.ptr,
              st->radius.ptr,
              st->collider_inside_mask.ptr,
              st->in_contact.ptr);
        }
      }

      /* 8. Compute diagnostic strain & stress attributes ONLY when plasticity/tearing needs them! */
      if (dl_strain) {
        st->strain.zero(N, stream);
        st->stress.zero(N, stream);
        kernel_compute_strain<<<grid_t, block, 0, stream>>>(
            T, st->tris.ptr, st->pos_im.ptr, st->strain.ptr, st->stress.ptr);
      }

      /* Unpack float4 pos_im -> compact 12-byte st->pos on GPU before PCIe D2H DMA! */
      kernel_unpack_pos_im<<<grid_n, block, 0, stream>>>(N, st->pos_im.ptr, st->pos.ptr);
    };

    /* Execute via Whole-Frame CUDA Graph (1 launch/frame!) or fallback chunk-graphed loop! */
    bool launched_whole_frame = false;
    if (can_whole_frame_graph) {
      WholeFrameGraphKey cur_wf_key{};
      cur_wf_key.static_params = params;
      cur_wf_key.static_params.sim_time = 0.0f;
      cur_wf_key.static_params.substep_counter_start = 0;
      cur_wf_key.N = N;
      cur_wf_key.T = T;
      cur_wf_key.E = E;
      cur_wf_key.E_ACT = E_ACT;
      cur_wf_key.B = B;
      cur_wf_key.TET = TET;
      cur_wf_key.R_RODS = R_RODS;
      cur_wf_key.num_metas = num_metas;
      cur_wf_key.num_col_pts = num_col_pts;
      cur_wf_key.num_balloons = view.num_balloons;
      cur_wf_key.num_extra_forces = view.num_extra_forces;
      cur_wf_key.num_colors = view.num_colors;
      cur_wf_key.num_edge_colors = view.num_xpbd_edge_colors;
      cur_wf_key.num_bend_colors = view.num_xpbd_bend_colors;
      cur_wf_key.num_tet_colors = view.num_xpbd_tet_colors;
      cur_wf_key.num_hinges = view.num_hinges;
      cur_wf_key.num_islands = num_islands;
      cur_wf_key.cons_mode = cons_mode;
      cur_wf_key.cons_c_num = (cons_mode == 2) ? C_NUM : 0;
      cur_wf_key.cons_cap = cons_cap;
      cur_wf_key.cons_idx_cap = cons_idx_cap;
      cur_wf_key.eff_iters = eff_iters;
      cur_wf_key.col_passes = col_passes;
      cur_wf_key.post_col_passes = post_col_passes;
      cur_wf_key.pt_build_stride = pt_build_stride;
      cur_wf_key.ee_build_stride = ee_build_stride;
      cur_wf_key.avbd_edge_sweeps = avbd_edge_sweeps;
      cur_wf_key.avbd_soft_bend_sweeps = avbd_soft_bend_sweeps;
      cur_wf_key.avbd_tet_sweeps = avbd_tet_sweeps;
      cur_wf_key.avbd_bal_sweeps = avbd_bal_sweeps;
      cur_wf_key.avbd_cons_sweeps = avbd_cons_sweeps;
      cur_wf_key.t_table_size = t_table_size;
      cur_wf_key.e_table_size = e_table_size;
      cur_wf_key.inv_t_cell = inv_t_cell;
      cur_wf_key.inv_e_cell = inv_e_cell;
      cur_wf_key.tri_compact_pad = tri_compact_pad;
      cur_wf_key.pt_sweep_pad = pt_sweep_pad;
      cur_wf_key.edge_pad = edge_pad;
      cur_wf_key.ee_extra_pad = ee_extra_pad;
      cur_wf_key.dl_strain = dl_strain;
      cur_wf_key.has_moving_collider = has_moving_collider;
      cur_wf_key.any_bouncy_collider = any_bouncy_collider;
      cur_wf_key.pure_single_tet_body = pure_single_tet_body;
      cur_wf_key.use_tri_grid = use_tri_grid;
      cur_wf_key.use_edge_grid = use_edge_grid;
      cur_wf_key.use_chebyshev = use_chebyshev;
      cur_wf_key.use_jacobi_bend = use_jacobi_bend;
      cur_wf_key.use_soft_bend_avbd = use_soft_bend_avbd;
      cur_wf_key.half_rate_soft_bend = half_rate_soft_bend;
      cur_wf_key.half_rate_xpbd_pressure = half_rate_xpbd_pressure;
      cur_wf_key.use_hard_kinematic_pins = use_hard_kinematic_pins;
      cur_wf_key.fuse_avbd_vcolors = fuse_avbd_vcolors;
      cur_wf_key.fuse_tet_colors = fuse_tet_colors;
      cur_wf_key.pure_fused_tet_chunk = pure_fused_tet_chunk;
      cur_wf_key.p_pos_im = st->pos_im.ptr;
      cur_wf_key.p_pos = st->pos.ptr;
      cur_wf_key.p_prev_r = st->prev_r.ptr;
      cur_wf_key.p_plast_pos = st->plast_pos.ptr;
      cur_wf_key.p_rest_pos = st->rest_pos.ptr;
      cur_wf_key.p_x_tilde = st->x_tilde.ptr;
      cur_wf_key.p_vel = st->vel.ptr;
      cur_wf_key.p_prev_vel = st->prev_vel.ptr;
      cur_wf_key.p_vlast_vel = st->vlast_vel.ptr;
      cur_wf_key.p_fallback = st->fallback.ptr;
      cur_wf_key.p_im = st->inv_mass.ptr;
      cur_wf_key.p_radius = st->radius.ptr;
      cur_wf_key.p_damping = st->damping.ptr;
      cur_wf_key.p_fric_s = st->friction_static.ptr;
      cur_wf_key.p_fric_d = st->friction_dynamic.ptr;
      cur_wf_key.p_body_id = st->body_id.ptr;
      cur_wf_key.p_island_id = st->island_id.ptr;
      cur_wf_key.p_col_group = st->collision_group.ptr;
      cur_wf_key.p_self_col = st->self_collide_flag.ptr;
      cur_wf_key.p_is_grain = st->is_grain_flag.ptr;
      cur_wf_key.p_inside_mask = st->collider_inside_mask.ptr;
      cur_wf_key.p_in_contact = st->in_contact.ptr;
      cur_wf_key.p_stress = st->stress.ptr;
      cur_wf_key.p_strain = st->strain.ptr;
      cur_wf_key.p_tris = st->tris.ptr;
      cur_wf_key.p_hinges = st->hinges.ptr;
      cur_wf_key.p_rods = st->rods.ptr;
      cur_wf_key.p_edges = st->xpbd_edges.ptr;
      cur_wf_key.p_L_edge = st->L_edge.ptr;
      cur_wf_key.p_bends = st->xpbd_bends.ptr;
      cur_wf_key.p_L_bend = st->L_bend.ptr;
      cur_wf_key.p_tets = st->xpbd_tets.ptr;
      cur_wf_key.p_tet_quats = st->tet_quats.ptr;
      cur_wf_key.p_L_tet = st->L_tet.ptr;
      cur_wf_key.p_cons = st->constraints.ptr;
      cur_wf_key.p_L_cons = st->L_cons.ptr;
      cur_wf_key.p_cons_idx = st->xpbd_cons_color_indices.ptr;
      cur_wf_key.p_cons_off = st->d_xpbd_cons_color_offsets.ptr;
      cur_wf_key.p_vcons_off = st->vert_cons_offsets.ptr;
      cur_wf_key.p_vcons_idx = st->vert_cons_indices.ptr;
      cur_wf_key.p_vh_off = st->vert_hinge_offsets.ptr;
      cur_wf_key.p_vh_idx = st->vert_hinge_indices.ptr;
      cur_wf_key.p_ve_off = st->vert_xpbd_edge_offsets.ptr;
      cur_wf_key.p_ve_idx = st->vert_xpbd_edge_indices.ptr;
      cur_wf_key.p_edge_coff = st->d_xpbd_edge_color_offsets.ptr;
      cur_wf_key.p_bend_coff = st->d_xpbd_bend_color_offsets.ptr;
      cur_wf_key.p_tet_coff = st->d_xpbd_tet_color_offsets.ptr;
      cur_wf_key.p_avbd_coff = st->d_avbd_color_offsets.ptr;
      cur_wf_key.p_avbd_m_inv_h2 = st->avbd_m_inv_h2.ptr;
      cur_wf_key.p_hinge_prev_theta = st->avbd_hinge_prev_theta.ptr;
      cur_wf_key.p_cheb_prev = st->cheb_prev.ptr;
      cur_wf_key.p_cheb_curr = st->cheb_curr.ptr;
      cur_wf_key.p_balloons = st->d_balloons.ptr;
      cur_wf_key.p_is_balloon = st->is_balloon_flag.ptr;
      cur_wf_key.p_pressure_grad = st->pressure_grad.ptr;
      cur_wf_key.p_pressure_L = st->pressure_L.ptr;
      cur_wf_key.p_cverts = st->color_verts.ptr;
      cur_wf_key.p_col_metas = st->collider_metas.ptr;
      cur_wf_key.p_bvh = st->bvh_nodes.ptr;
      cur_wf_key.p_col_pos_c = st->col_tri_pos_curr.ptr;
      cur_wf_key.p_col_pos_p = st->col_tri_pos_prev.ptr;
      cur_wf_key.p_col_norm = st->col_tri_normals.ptr;
      cur_wf_key.p_col_pts = st->collider_pts.ptr;
      cur_wf_key.p_sdf = sdf_ptr;
      cur_wf_key.p_extra_forces = st->extra_forces.ptr;
      cur_wf_key.p_active_ee = st->active_ee_edges.ptr;
      cur_wf_key.p_t_count = st->t_cell_count.ptr;
      cur_wf_key.p_t_start = st->t_cell_start.ptr;
      cur_wf_key.p_t_cursor = st->t_cell_cursor.ptr;
      cur_wf_key.p_t_entries = st->t_entries.ptr;
      cur_wf_key.p_t_aabb_lo = st->t_aabb_lo.ptr;
      cur_wf_key.p_t_aabb_hi = st->t_aabb_hi.ptr;
      cur_wf_key.p_t_tri_verts = st->t_tri_verts.ptr;
      cur_wf_key.p_t_cand_counts = st->t_cand_counts.ptr;
      cur_wf_key.p_t_ov = st->t_overflow_tris.ptr;
      cur_wf_key.p_e_count = st->e_cell_count.ptr;
      cur_wf_key.p_e_start = st->e_cell_start.ptr;
      cur_wf_key.p_e_cursor = st->e_cell_cursor.ptr;
      cur_wf_key.p_e_entries = st->e_entries.ptr;
      cur_wf_key.p_e_aabb_lo = st->e_aabb_lo.ptr;
      cur_wf_key.p_e_aabb_hi = st->e_aabb_hi.ptr;
      cur_wf_key.p_e_bounds = st->e_cell_bounds.ptr;
      cur_wf_key.p_e_info = st->e_info.ptr;
      cur_wf_key.p_e_ov = st->e_overflow_edges.ptr;
      cur_wf_key.p_ee_pairs = st->ee_pairs.ptr;
      cur_wf_key.p_t_cands = st->t_cand_tris.ptr;
      cur_wf_key.p_dx_accum = st->dx_accum.ptr;
      cur_wf_key.p_max_pen = st->max_pen_accum.ptr;
      cur_wf_key.p_scan_l1 = st->scan_block_sums_l1.ptr;
      cur_wf_key.p_scan_off_l1 = st->scan_block_offsets_l1.ptr;
      cur_wf_key.p_scan_l2 = st->scan_block_sums_l2.ptr;
      cur_wf_key.p_scan_off_l2 = st->scan_block_offsets_l2.ptr;
      cur_wf_key.p_frame_params = st->d_frame_params.ptr;
      cur_wf_key.p_stitch_partner = d_stitch_partner;

      const bool wf_match = (st->whole_frame_graph_exec != nullptr && st->wf_key_valid &&
                             st->wf_key == cur_wf_key && !(view.constraints_dirty && cons_mode == 2));
      if (!wf_match) {
        cudaGraph_t raw_wf = nullptr;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
          emit_frame_body(true);
          if (cudaStreamEndCapture(stream, &raw_wf) == cudaSuccess && raw_wf != nullptr) {
            bool wf_ready = false;
            if (st->whole_frame_graph_exec != nullptr) {
#if CUDART_VERSION >= 12000
              cudaGraphExecUpdateResultInfo upd_info{};
              const cudaError_t upd_err = cudaGraphExecUpdate(
                  st->whole_frame_graph_exec, raw_wf, &upd_info);
              if (upd_err == cudaSuccess && upd_info.result == cudaGraphExecUpdateSuccess) {
                wf_ready = true;
              }
              else if (upd_err != cudaSuccess) {
                /* Clear sticky cudaErrorGraphExecUpdateFailure before fallback instantiate! */
                (void)cudaGetLastError();
              }
#endif
              if (!wf_ready) {
                cudaGraphExecDestroy(st->whole_frame_graph_exec);
                st->whole_frame_graph_exec = nullptr;
              }
            }
            if (!wf_ready) {
              if (cudaGraphInstantiate(&st->whole_frame_graph_exec, raw_wf, nullptr, nullptr, 0) ==
                  cudaSuccess)
              {
                wf_ready = true;
              }
              else {
                (void)cudaGetLastError();
              }
            }
            if (wf_ready) {
              st->wf_key = cur_wf_key;
              st->wf_key_valid = true;
            }
            cudaGraphDestroy(raw_wf);
          }
          else {
            (void)cudaGetLastError();
          }
        }
        else {
          (void)cudaGetLastError();
        }
      }
      if (st->whole_frame_graph_exec != nullptr && st->wf_key_valid) {
        cudaGraphLaunch(st->whole_frame_graph_exec, stream);
        launched_whole_frame = true;
      }
    }

    if (!launched_whole_frame) {
      /* Fallback path (VELLUM_PROF_DETAIL=1, grains, coupling, or active tearing hysteresis):
       * uses compact chunk CUDA Graph with cudaGraphExecUpdate to avoid double instantiation! */
      const int32_t graph_unit_iters =
          (desired_chunk > 5 && in_tear_hysteresis && !pure_fused_tet_chunk) ?
              ((desired_chunk % 4 == 0) ? 4 : 3) :
              desired_chunk;

      if (view.balloons_dirty || (view.constraints_dirty && cons_mode == 2)) {
        st->invalidate_graph();
      }
      if (graph_unit_iters > 0 && !can_coop_elastic_chunk) {
        const bool graph_match =
            !need_upload && (st->xpbd_graph_exec != nullptr) &&
            (st->xpbd_graph_engine == params.engine_mode) &&
            (st->xpbd_graph_chunk_iters == graph_unit_iters) && (st->xpbd_graph_N == N) &&
            (st->xpbd_graph_E == E) && (st->xpbd_graph_B == B) && (st->xpbd_graph_TET == TET) &&
            (st->xpbd_graph_cons_mode == cons_mode) &&
            (cons_mode != 2 || st->xpbd_graph_C == C_NUM) &&
            (st->xpbd_graph_vcolors == view.num_colors) &&
            (st->xpbd_graph_balloons == view.num_balloons) &&
            (st->xpbd_graph_sm == view.num_shape_matches) &&
            (st->xpbd_graph_rbd_bodies == num_rbd_bodies) &&
            (st->xpbd_graph_pure_tet == pure_fused_tet_chunk) &&
            (st->xpbd_graph_tet_sweeps == avbd_tet_sweeps) &&
            (st->xpbd_graph_avbd_mult == avbd_mult) &&
            (st->xpbd_graph_jacobi_bend == use_jacobi_bend) &&
            (st->xpbd_graph_soft_silk == use_soft_bend_avbd) &&
            (st->xpbd_graph_cheb == use_chebyshev) && (std::fabs(st->xpbd_graph_h - h) < 1e-7f) &&
            (st->xpbd_graph_pos_ptr == st->pos_im.ptr) &&
            (st->xpbd_graph_im_ptr == st->inv_mass.ptr) &&
            (st->xpbd_graph_edges_ptr == st->xpbd_edges.ptr) &&
            (st->xpbd_graph_bends_ptr == st->xpbd_bends.ptr) &&
            (st->xpbd_graph_tets_ptr == st->xpbd_tets.ptr) &&
            (st->xpbd_graph_cons_ptr == st->constraints.ptr) &&
            (st->xpbd_graph_L_cons_ptr == st->L_cons.ptr) &&
            (st->xpbd_graph_cons_idx_ptr == st->xpbd_cons_color_indices.ptr) &&
            (st->xpbd_graph_cons_off_ptr == st->d_xpbd_cons_color_offsets.ptr) &&
            (st->xpbd_graph_vcons_idx_ptr == st->vert_cons_indices.ptr) &&
            (st->xpbd_graph_balloons_ptr == st->d_balloons.ptr) &&
            (st->xpbd_graph_cverts_ptr == st->color_verts.ptr) &&
            (st->xpbd_graph_rbd_ptr == d_rbd_wrenches);
        if (!graph_match) {
          cudaGraph_t raw_graph = nullptr;
          if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            if (pure_fused_tet_chunk) {
              kernel_xpbd_tet_arap_fused_colors<<<1, tet_cta_threads, 0, stream>>>(
                  view.num_xpbd_tet_colors,
                  st->d_xpbd_tet_color_offsets.ptr,
                  graph_unit_iters * avbd_tet_sweeps,
                  h,
                  st->xpbd_tets.ptr,
                  st->tet_quats.ptr,
                  st->L_tet.ptr,
                  st->pos_im.ptr,
                  st->prev_r.ptr);
            }
            else {
              for (int32_t k = 0; k < graph_unit_iters; ++k) {
                emit_one_elastic_iter(k);
              }
            }
            if (cudaStreamEndCapture(stream, &raw_graph) == cudaSuccess && raw_graph != nullptr) {
              bool g_ready = false;
              if (st->xpbd_graph_exec != nullptr) {
#if CUDART_VERSION >= 12000
                cudaGraphExecUpdateResultInfo upd_info{};
                const cudaError_t upd_err = cudaGraphExecUpdate(
                    st->xpbd_graph_exec, raw_graph, &upd_info);
                if (upd_err == cudaSuccess && upd_info.result == cudaGraphExecUpdateSuccess) {
                  g_ready = true;
                }
                else if (upd_err != cudaSuccess) {
                  /* Clear sticky cudaErrorGraphExecUpdateFailure before fallback instantiate! */
                  (void)cudaGetLastError();
                }
#endif
                if (!g_ready) {
                  cudaGraphExecDestroy(st->xpbd_graph_exec);
                  st->xpbd_graph_exec = nullptr;
                }
              }
              if (!g_ready) {
                if (cudaGraphInstantiate(
                        &st->xpbd_graph_exec, raw_graph, nullptr, nullptr, 0) == cudaSuccess)
                {
                  g_ready = true;
                }
                else {
                  (void)cudaGetLastError();
                }
              }
              if (g_ready) {
                st->xpbd_graph_engine = params.engine_mode;
                st->xpbd_graph_chunk_iters = graph_unit_iters;
                st->xpbd_graph_N = N;
                st->xpbd_graph_E = E;
                st->xpbd_graph_B = B;
                st->xpbd_graph_TET = TET;
                st->xpbd_graph_C = C_NUM;
                st->xpbd_graph_cons_mode = cons_mode;
                st->xpbd_graph_vcolors = view.num_colors;
                st->xpbd_graph_balloons = view.num_balloons;
                st->xpbd_graph_sm = view.num_shape_matches;
                st->xpbd_graph_rbd_bodies = num_rbd_bodies;
                st->xpbd_graph_pure_tet = pure_fused_tet_chunk;
                st->xpbd_graph_tet_sweeps = avbd_tet_sweeps;
                st->xpbd_graph_avbd_mult = avbd_mult;
                st->xpbd_graph_jacobi_bend = use_jacobi_bend;
                st->xpbd_graph_soft_silk = use_soft_bend_avbd;
                st->xpbd_graph_cheb = use_chebyshev;
                st->xpbd_graph_h = h;
                st->xpbd_graph_pos_ptr = st->pos_im.ptr;
                st->xpbd_graph_im_ptr = st->inv_mass.ptr;
                st->xpbd_graph_edges_ptr = st->xpbd_edges.ptr;
                st->xpbd_graph_bends_ptr = st->xpbd_bends.ptr;
                st->xpbd_graph_tets_ptr = st->xpbd_tets.ptr;
                st->xpbd_graph_cons_ptr = st->constraints.ptr;
                st->xpbd_graph_L_cons_ptr = st->L_cons.ptr;
                st->xpbd_graph_cons_idx_ptr = st->xpbd_cons_color_indices.ptr;
                st->xpbd_graph_cons_off_ptr = st->d_xpbd_cons_color_offsets.ptr;
                st->xpbd_graph_vcons_idx_ptr = st->vert_cons_indices.ptr;
                st->xpbd_graph_balloons_ptr = st->d_balloons.ptr;
                st->xpbd_graph_cverts_ptr = st->color_verts.ptr;
                st->xpbd_graph_rbd_ptr = d_rbd_wrenches;
              }
              cudaGraphDestroy(raw_graph);
            }
            else {
              (void)cudaGetLastError();
            }
          }
          else {
            (void)cudaGetLastError();
          }
        }
      }
      emit_frame_body(false);
    }
  }
  cudaEventRecord(st->ev_kernel_end, stream);

  /* Download updated simulation state via 100% pinned async DMA buffers on st->stream.
   * Always download breakable constraints even when !dl_strain so broken stitches/pins never
   * resurrect on non-tearing meshes! */
  const bool need_dl_cons =
      (view.num_constraints > 0 && view.constraints != nullptr && (dl_strain || st->has_breakable_cons));
  const bool use_pinned = st->h_pos.ensure_geometric(N) && st->h_vel.ensure_geometric(N) &&
                          st->h_contacts.ensure(1) &&
                          (!dl_strain ||
                           (st->h_strain.ensure_geometric(N) && st->h_stress.ensure_geometric(N))) &&
                          (!need_dl_cons ||
                           st->h_cons.ensure_geometric(view.num_constraints, 512));
  int32_t total_contacts = 0;
  if (use_pinned) {
    cudaMemcpyAsync(st->h_pos.ptr,
                    st->pos.ptr,
                    N * sizeof(DeformableCudaVec3),
                    cudaMemcpyDeviceToHost,
                    stream);
    cudaMemcpyAsync(st->h_vel.ptr,
                    st->vel.ptr,
                    N * sizeof(DeformableCudaVec3),
                    cudaMemcpyDeviceToHost,
                    stream);
    if (dl_strain) {
      cudaMemcpyAsync(
          st->h_strain.ptr, st->strain.ptr, N * sizeof(float), cudaMemcpyDeviceToHost, stream);
      cudaMemcpyAsync(
          st->h_stress.ptr, st->stress.ptr, N * sizeof(float), cudaMemcpyDeviceToHost, stream);
    }
    if (need_dl_cons) {
      cudaMemcpyAsync(st->h_cons.ptr,
                      st->constraints.ptr,
                      size_t(view.num_constraints) * sizeof(DeformableCudaConstraint),
                      cudaMemcpyDeviceToHost,
                      stream);
    }
    cudaMemcpyAsync(
        st->h_contacts.ptr, st->contact_counter.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaEventRecord(st->ev_end, stream);
    cudaEventSynchronize(st->ev_end);
    total_contacts = st->h_contacts.ptr[0];
    std::memcpy(view.pos, st->h_pos.ptr, N * sizeof(DeformableCudaVec3));
    std::memcpy(view.vel, st->h_vel.ptr, N * sizeof(DeformableCudaVec3));
    if (dl_strain) {
      std::memcpy(view.strain, st->h_strain.ptr, N * sizeof(float));
      std::memcpy(view.stress, st->h_stress.ptr, N * sizeof(float));
    }
    if (need_dl_cons) {
      std::memcpy(const_cast<DeformableCudaConstraint *>(view.constraints),
                  st->h_cons.ptr,
                  size_t(view.num_constraints) * sizeof(DeformableCudaConstraint));
    }
  }
  else {
    cudaStreamSynchronize(stream);
    st->pos.download(view.pos, N);
    st->vel.download(view.vel, N);
    if (dl_strain) {
      st->strain.download(view.strain, N);
      st->stress.download(view.stress, N);
    }
    if (need_dl_cons) {
      st->constraints.download(const_cast<DeformableCudaConstraint *>(view.constraints),
                               view.num_constraints);
    }
    cudaMemcpy(&total_contacts, st->contact_counter.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaEventRecord(st->ev_end, stream);
    cudaEventSynchronize(st->ev_end);
  }

  /* Download compact GPU multi-physics coupling outputs (wrenches + fluid/pyro deposits). */
  if (coupling != nullptr) {
    const float inv_macro_dt = 1.0f / std::max(params.delta_time, 1.0e-5f);
    if (d_rbd_wrenches != nullptr && coupling->out_rbd_wrenches != nullptr) {
      std::vector<DeformableCudaRbdWrenchAccum> h_w(static_cast<size_t>(num_rbd_bodies));
      st->rbd_wrenches.download(h_w.data(), static_cast<size_t>(num_rbd_bodies));
      for (int32_t b = 0; b < num_rbd_bodies; ++b) {
        const auto &a = h_w[static_cast<size_t>(b)];
        if (a.contacts > 0 && std::isfinite(a.fx) && std::isfinite(a.fy) && std::isfinite(a.fz) &&
            std::isfinite(a.tx) && std::isfinite(a.ty) && std::isfinite(a.tz))
        {
          coupling::CouplingBodyWrench w{};
          w.collider_id = b;
          w.contact_count = a.contacts;
          if (coupling->rbd_body_coms != nullptr) {
            w.com = coupling->rbd_body_coms[b];
          }
          w.force = coupling::CouplingVec3{
              a.fx * inv_macro_dt, a.fy * inv_macro_dt, a.fz * inv_macro_dt};
          w.torque = coupling::CouplingVec3{
              a.tx * inv_macro_dt, a.ty * inv_macro_dt, a.tz * inv_macro_dt};
          coupling->out_rbd_wrenches->push_back(w);
        }
      }
    }
    if (has_gpu_flip && max_flip_deposits > 0 && coupling->out_flip_deposits != nullptr) {
      int32_t dep_cnt = 0;
      st->flip_deposit_count.download(&dep_cnt, 1);
      dep_cnt = std::min(dep_cnt, max_flip_deposits);
      if (dep_cnt > 0) {
        const size_t old_sz = coupling->out_flip_deposits->size();
        coupling->out_flip_deposits->resize(old_sz + size_t(dep_cnt));
        st->flip_deposits.download(coupling->out_flip_deposits->data() + old_sz, size_t(dep_cnt));
      }
    }
    if (has_gpu_pyro && max_pyro_deposits > 0 && coupling->out_pyro_deposits != nullptr) {
      int32_t dep_cnt = 0;
      st->pyro_deposit_count.download(&dep_cnt, 1);
      dep_cnt = std::min(dep_cnt, max_pyro_deposits);
      if (dep_cnt > 0) {
        const size_t old_sz = coupling->out_pyro_deposits->size();
        coupling->out_pyro_deposits->resize(old_sz + size_t(dep_cnt));
        st->pyro_deposits.download(coupling->out_pyro_deposits->data() + old_sz, size_t(dep_cnt));
      }
    }
    if (has_gpu_flip && coupling->wetness != nullptr) {
      st->wetness.download(coupling->wetness, N);
    }
    if (has_gpu_pyro && coupling->temperature != nullptr && coupling->char_amount != nullptr) {
      st->temperature.download(coupling->temperature, N);
      st->char_amount.download(coupling->char_amount, N);
    }
  }
  if (prof_detail) {
    int32_t ee_cnt = 0, ov_cnt = 0, e_ov_cnt = 0;
    if (use_edge_grid && st->ee_pair_count.ptr) {
      cudaMemcpy(&ee_cnt, st->ee_pair_count.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost);
    }
    if (use_tri_grid && st->t_overflow_count.ptr) {
      cudaMemcpy(&ov_cnt, st->t_overflow_count.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost);
    }
    if (use_edge_grid && st->e_overflow_count.ptr) {
      cudaMemcpy(&e_ov_cnt, st->e_overflow_count.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost);
    }
    fprintf(stderr,
            "[VELLUM_DETAIL] eng=%d N=%d T=%d E=%d Eact=%d col_pts=%d cell=%.4f ee_pairs=%d "
            "tri_ov=%d e_ov=%d ec=%d bc=%d cc=%d coop=%d | "
            "build=%.2fms(pt=%.2f,ee=%.2f) elas=%.2fms rig_v=%.2fms rig_tri=%.2fms col_pts=%.2fms "
            "pt=%.2fms ee=%.2fms\n",
            params.engine_mode,
            N,
            T,
            E,
            E_ACT,
            num_col_pts,
            tri_cell_size,
            ee_cnt,
            ov_cnt,
            e_ov_cnt,
            view.num_xpbd_edge_colors,
            view.num_xpbd_bend_colors,
            view.num_xpbd_cons_colors,
            used_coop_elastic ? 1 : 0,
            ms_build,
            ms_build_pt,
            ms_build_ee,
            ms_elastic,
            ms_col_rig,
            ms_col_tri,
            ms_col_pts,
            ms_col_pt,
            ms_col_ee);
    cudaEventDestroy(ev_p0);
    cudaEventDestroy(ev_p1);
  }
  float gpu_ms = 0.0f, kernel_ms = 0.0f, d2h_ms = 0.0f;
  cudaEventElapsedTime(&gpu_ms, st->ev_start, st->ev_end);
  cudaEventElapsedTime(&kernel_ms, st->ev_start, st->ev_kernel_end);
  cudaEventElapsedTime(&d2h_ms, st->ev_kernel_end, st->ev_end);

  const cudaError_t last_err = cudaGetLastError();
  if (last_err != cudaSuccess) {
    res.error = cudaGetErrorString(last_err);
    res.success = false;
    return res;
  }

  res.success = true;
  res.active_contacts = total_contacts;
  res.gpu_ms = gpu_ms;
  res.kernel_ms = kernel_ms;
  res.d2h_ms = d2h_ms;
  return res;
}

}  // namespace blender::geometry::cuda
