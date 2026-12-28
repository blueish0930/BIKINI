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

  bool upload(const T *src, const size_t count)
  {
    if (count == 0 || !src) {
      return true;
    }
    if (!ensure(count)) {
      return false;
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
  /* Primary particle arrays. */
  CudaBuf<DeformableCudaVec3> pos;
  CudaBuf<DeformableCudaVec3> prev_pos;
  CudaBuf<DeformableCudaVec3> plast_pos;
  CudaBuf<DeformableCudaVec3> rest_pos;
  CudaBuf<DeformableCudaVec3> x_tilde;
  CudaBuf<DeformableCudaVec3> col_snap_pos;
  CudaBuf<DeformableCudaVec3> vel;
  CudaBuf<DeformableCudaVec3> prev_vel;
  CudaBuf<DeformableCudaVec3> vlast_vel;
  CudaBuf<uint8_t> fallback;
  CudaBuf<float> inv_mass;
  CudaBuf<float> solve_inv_mass;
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

  /* BVH & SDF collider buffers. */
  CudaBuf<DeformableCudaColliderMeta> collider_metas;
  CudaBuf<DeformableCudaColliderTri> collider_tris;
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

  /* Pinned host staging buffers for fast async PCIe D2H readback. */
  PinnedBuf<DeformableCudaVec3> h_pos;
  PinnedBuf<DeformableCudaVec3> h_vel;
  PinnedBuf<float> h_strain;
  PinnedBuf<float> h_stress;

  /* Counting-sort triangle spatial grid + compact AABBs + per-vertex candidate list. */
  CudaBuf<int32_t> t_cell_count;
  CudaBuf<int32_t> t_cell_start;
  CudaBuf<int32_t> t_cell_cursor;
  CudaBuf<int32_t> t_entries;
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

  /* Counting-sort edge spatial grid + compact active EE pair list + extra forces. */
  CudaBuf<int32_t> e_cell_count;
  CudaBuf<int32_t> e_cell_start;
  CudaBuf<int32_t> e_cell_cursor;
  CudaBuf<int32_t> e_entries;
  CudaBuf<float4> e_aabb_lo;
  CudaBuf<float4> e_aabb_hi;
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
  int32_t xpbd_graph_vcolors = 0;
  int32_t xpbd_graph_balloons = 0;
  int32_t xpbd_graph_sm = 0;
  int32_t xpbd_graph_rbd_bodies = 0;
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
  const void *xpbd_graph_cverts_ptr = nullptr;
  const void *xpbd_graph_rbd_ptr = nullptr;
  cudaGraphExec_t grain_graph_exec = nullptr;
  int32_t grain_graph_G = 0;
  int32_t grain_graph_iters = 0;
  uint32_t grain_graph_mask = 0;
  int32_t grain_graph_ground_plane = 0;
  float grain_graph_h = 0.0f;
  float grain_graph_inv_cell = 0.0f;
  float grain_graph_ground_height = 0.0f;
  float grain_graph_ground_friction = 0.0f;
  float grain_graph_margin = 0.0f;
  float grain_graph_static_thresh = 0.0f;
  float grain_graph_dyn_scale = 0.0f;
  const void *grain_graph_pos_a = nullptr;
  const void *grain_graph_pos_b = nullptr;
  bool initialized = false;
  bool collider_sides_initialized = false;

  DeformableCudaResidentState()
  {
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_kernel_end);
    cudaEventCreate(&ev_end);
  }

  void invalidate_graph()
  {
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

DeformableCudaStepResult deformable_cuda_step(std::shared_ptr<void> &handle,
                                              const bool topology_dirty,
                                              const DeformableCudaParams &params,
                                              DeformableCudaHostView &view)
{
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
  const int32_t grid_n = (N + block - 1) / block;

  const bool need_upload = topology_dirty || !st->initialized;
  if (need_upload) {
    /* Synchronize non-blocking stream and release cached CUDA Graph BEFORE reallocating any GPU
     * buffers (prevents WDDM CUDA Graph / cudaFree deadlocks during live cloth tearing!). */
    cudaStreamSynchronize(stream);
    st->invalidate_graph();
    bool ok = true;
    ok &= st->pos.upload(view.pos, N);
    /* Sync history buffers to current pos/vel and force 1-substep BDF1 fallback so live
     * topology changes (cloth tearing) NEVER extrapolate BDF2 against stale Frame-1 history! */
    ok &= st->prev_pos.upload(view.pos, N);
    ok &= st->plast_pos.upload(view.pos, N);
    ok &= st->rest_pos.upload(view.rest_pos, N);
    ok &= st->x_tilde.ensure(N);
    ok &= st->col_snap_pos.ensure(N);
    ok &= st->vel.upload(view.vel, N);
    ok &= st->prev_vel.upload(view.vel, N);
    ok &= st->vlast_vel.upload(view.vel, N);
    ok &= st->fallback.ensure(N);
    cudaMemsetAsync(st->fallback.ptr, 1, size_t(N) * sizeof(uint8_t), stream);
    ok &= st->inv_mass.upload(view.inv_mass, N);
    ok &= st->solve_inv_mass.ensure(N);
    ok &= st->radius.upload(view.radius, N);
    ok &= st->rest_edge_len.upload(view.rest_edge_len, N);
    ok &= st->damping.upload(view.damping, N);
    ok &= st->friction_static.upload(view.friction_static, N);
    ok &= st->friction_dynamic.upload(view.friction_dynamic, N);
    ok &= st->cohesion.upload(view.cohesion, N);
    if (view.grain_kr) {
      ok &= st->grain_kr.upload(view.grain_kr, N);
      ok &= st->grain_wr.upload(view.grain_wr, N);
      ok &= st->grain_ka.upload(view.grain_ka, N);
      ok &= st->grain_shock_scale.upload(view.grain_shock_scale, N);
    }
    ok &= st->body_id.upload(view.body_id, N);
    if (view.island_id) {
      ok &= st->island_id.upload(view.island_id, N);
    }
    else {
      ok &= st->island_id.upload(view.body_id, N);
    }
    ok &= st->collision_group.upload(view.collision_group, N);
    ok &= st->self_collide_flag.upload(view.self_collide_flag, N);
    ok &= st->is_grain_flag.upload(view.is_grain_flag, N);
    if (view.init_collider_sides || !st->collider_sides_initialized) {
      ok &= st->collider_inside_mask.ensure(N);
    }
    else {
      ok &= st->collider_inside_mask.upload(view.collider_inside_mask, N);
    }
    ok &= st->in_contact.ensure(N);
    ok &= st->stress.ensure(N);
    ok &= st->strain.ensure(N);

    if (G > 0) {
      ok &= st->grain_indices.upload(view.grain_indices, G);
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
    }

    ok &= st->tris.upload(view.tris, T);
    ok &= st->hinges.upload(view.hinges, view.num_hinges);
    ok &= st->tets.upload(view.tets, view.num_tets);
    ok &= st->rods.upload(view.rods, view.num_rods);

    if (view.num_xpbd_edges > 0) {
      ok &= st->xpbd_edges.upload(view.xpbd_edges, view.num_xpbd_edges);
      ok &= st->L_edge.ensure(size_t(view.num_xpbd_edges) * 2);
      ok &= st->avbd_edge_lambda.ensure(view.num_xpbd_edges);
      ok &= st->avbd_edge_beta.ensure(view.num_xpbd_edges);
      st->avbd_edge_lambda.zero(view.num_xpbd_edges, stream);
      st->avbd_edge_beta.zero(view.num_xpbd_edges, stream);
    }
    if (view.num_xpbd_edge_colors > 0 && view.xpbd_edge_color_offsets) {
      ok &= st->d_xpbd_edge_color_offsets.upload(view.xpbd_edge_color_offsets,
                                                 view.num_xpbd_edge_colors + 1);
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
      ok &= st->xpbd_bends.upload(view.xpbd_bends, view.num_xpbd_bends);
      ok &= st->L_bend.ensure(view.num_xpbd_bends);
    }
    if (view.num_xpbd_bend_colors > 0 && view.xpbd_bend_color_offsets) {
      ok &= st->d_xpbd_bend_color_offsets.upload(view.xpbd_bend_color_offsets,
                                                 view.num_xpbd_bend_colors + 1);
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
      ok &= st->avbd_hinge_prev_theta.ensure(view.num_hinges);
    }
    if (view.num_xpbd_tets > 0) {
      ok &= st->xpbd_tets.upload(view.xpbd_tets, view.num_xpbd_tets);
      ok &= st->L_tet.ensure(size_t(view.num_xpbd_tets) * 2);
      std::vector<float4> init_q(view.num_xpbd_tets, make_float4(0.0f, 0.0f, 0.0f, 1.0f));
      ok &= st->tet_quats.upload(init_q.data(), view.num_xpbd_tets);
    }
    if (view.num_xpbd_tet_colors > 0 && view.xpbd_tet_color_offsets) {
      ok &= st->d_xpbd_tet_color_offsets.upload(view.xpbd_tet_color_offsets,
                                                view.num_xpbd_tet_colors + 1);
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
    if (view.xpbd_cons_color_indices_count > 0) {
      ok &= st->xpbd_cons_color_indices.upload(view.xpbd_cons_color_indices,
                                               view.xpbd_cons_color_indices_count);
    }
    if (view.num_xpbd_cons_colors > 0 && view.xpbd_cons_color_offsets) {
      ok &= st->d_xpbd_cons_color_offsets.upload(view.xpbd_cons_color_offsets,
                                                 view.num_xpbd_cons_colors + 1);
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
    if (view.num_constraints > 0) {
      ok &= st->L_cons.ensure(view.num_constraints);
    }
    if (view.num_balloons > 0) {
      ok &= st->pressure_grad.ensure(N);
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
      ok &= st->sm_quats.upload(init_smq.data(), view.num_shape_matches);
    }

    ok &= st->vert_tri_offsets.upload(view.vert_tri_offsets, N + 1);
    ok &= st->vert_tri_indices.upload(view.vert_tri_indices, view.vert_tri_indices_count);
    ok &= st->vert_hinge_offsets.upload(view.vert_hinge_offsets, N + 1);
    ok &= st->vert_hinge_indices.upload(view.vert_hinge_indices, view.vert_hinge_indices_count);
    ok &= st->vert_tet_offsets.upload(view.vert_tet_offsets, N + 1);
    ok &= st->vert_tet_indices.upload(view.vert_tet_indices, view.vert_tet_indices_count);
    ok &= st->vert_rod_offsets.upload(view.vert_rod_offsets, N + 1);
    ok &= st->vert_rod_indices.upload(view.vert_rod_indices, view.vert_rod_indices_count);
    ok &= st->vert_cons_offsets.upload(view.vert_cons_offsets, N + 1);
    ok &= st->vert_cons_indices.upload(view.vert_cons_indices, view.vert_cons_indices_count);
    if (view.vert_xpbd_edge_offsets && view.vert_xpbd_edge_indices_count > 0) {
      ok &= st->vert_xpbd_edge_offsets.upload(view.vert_xpbd_edge_offsets, N + 1);
      ok &= st->vert_xpbd_edge_indices.upload(view.vert_xpbd_edge_indices,
                                              view.vert_xpbd_edge_indices_count);
    }
    ok &= st->color_verts.upload(view.color_verts, view.color_verts_count);
    if (view.num_colors > 0 && view.color_offsets) {
      ok &= st->d_avbd_color_offsets.upload(view.color_offsets, view.num_colors + 1);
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
    ok &= st->avbd_m_inv_h2.ensure(N);
    ok &= st->cheb_prev.ensure(N);
    ok &= st->cheb_curr.ensure(N);
    ok &= st->d_cheb_base_iter.ensure(1);

    ok &= st->dx_accum.ensure(N);
    ok &= st->max_pen_accum.ensure(N);
    st->dx_accum.zero(N, stream);
    st->max_pen_accum.zero(N, stream);
    st->in_contact.zero(N, stream);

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

  /* Fast triangle-only and hinge-only uploads for plasticity rest-metric/angle updates. */
  if (!need_upload && view.tris_dirty && T > 0) {
    st->tris.upload(view.tris, T);
  }
  if (!need_upload && view.hinges_dirty && view.num_hinges > 0) {
    st->hinges.upload(view.hinges, view.num_hinges);
  }
  if (!need_upload && view.xpbd_edges_dirty && view.num_xpbd_edges > 0) {
    st->xpbd_edges.upload(view.xpbd_edges, view.num_xpbd_edges);
  }
  if (!need_upload && view.xpbd_bends_dirty && view.num_xpbd_bends > 0) {
    st->xpbd_bends.upload(view.xpbd_bends, view.num_xpbd_bends);
  }
  if (!need_upload && view.damping_dirty && view.damping) {
    st->damping.upload(view.damping, N);
    if (view.friction_static) {
      st->friction_static.upload(view.friction_static, N);
    }
    if (view.friction_dynamic) {
      st->friction_dynamic.upload(view.friction_dynamic, N);
    }
    if (view.cohesion) {
      st->cohesion.upload(view.cohesion, N);
    }
  }
  if (view.num_extra_forces > 0 && view.extra_forces) {
    st->extra_forces.upload(view.extra_forces, view.num_extra_forces);
  }

  /* Constraints: full upload when topology OR dynamic constraints change (also resize L_cons,
   * color indices, and CSR adjacency so mid-sim dynamic constraint addition NEVER fails GPU!). */
  if (view.num_constraints > 0) {
    if (need_upload || view.constraints_dirty) {
      bool cok = st->constraints.upload(view.constraints, view.num_constraints);
      cok &= st->L_cons.ensure(view.num_constraints);
      if (view.xpbd_cons_color_indices && view.xpbd_cons_color_indices_count > 0) {
        cok &= st->xpbd_cons_color_indices.upload(view.xpbd_cons_color_indices,
                                                  view.xpbd_cons_color_indices_count);
      }
      if (view.num_xpbd_cons_colors > 0 && view.xpbd_cons_color_offsets) {
        cok &= st->d_xpbd_cons_color_offsets.upload(view.xpbd_cons_color_offsets,
                                                    view.num_xpbd_cons_colors + 1);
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
        cok &= st->vert_cons_offsets.upload(view.vert_cons_offsets, N + 1);
      }
      if (view.vert_cons_indices && view.vert_cons_indices_count > 0) {
        cok &= st->vert_cons_indices.upload(view.vert_cons_indices, view.vert_cons_indices_count);
      }
      if (!cok) {
        res.error = "CUDA constraint buffer upload failed";
        return res;
      }
    }
    else if (view.constraint_targets_dirty && view.constraint_targets_prev &&
             view.constraint_targets_curr)
    {
      st->cons_targets_prev.upload(view.constraint_targets_prev, view.num_constraints);
      st->cons_targets_curr.upload(view.constraint_targets_curr, view.num_constraints);
      const DeformableCudaVec3 *d_norm = nullptr;
      if (view.constraint_targets_normal) {
        st->cons_targets_normal.upload(view.constraint_targets_normal, view.num_constraints);
        d_norm = st->cons_targets_normal.ptr;
      }
      const int32_t grid_c = (view.num_constraints + block - 1) / block;
      kernel_update_constraint_targets<<<grid_c, block, 0, stream>>>(view.num_constraints,
                                                          st->cons_targets_prev.ptr,
                                                          st->cons_targets_curr.ptr,
                                                          d_norm,
                                                          st->constraints.ptr);
    }
  }

  /* BVH & SDF Colliders: upload BVH/pts when colliders change, and CACHE static 3D SDFs by
   * per-collider geom_hash so moving animated colliders NEVER trigger a 15ms static SDF rebuild! */
  const int32_t num_metas = view.num_collider_metas;
  const int32_t num_col_pts = view.num_collider_pts;
  if (num_metas > 0 && (need_upload || view.colliders_dirty)) {
    std::vector<DeformableCudaColliderMeta> metas(view.collider_metas,
                                                  view.collider_metas + num_metas);
    st->collider_tris.upload(view.collider_tris, view.num_collider_tris);
    if (num_col_pts > 0 && view.collider_pts) {
      st->collider_pts.upload(view.collider_pts, num_col_pts);
    }
    st->bvh_nodes.upload(view.bvh_nodes, view.num_bvh_nodes);

    /* Check if the set of static + rigid-animated collider rest hashes matches our GPU SDF cache! */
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
          /* Preserve per-frame rigid inverse transform & motion pad set by host! */
        }
        else {
          m.sdf_offset = -1;
          m.sdf_nx = m.sdf_ny = m.sdf_nz = 0;
        }
      }
      st->collider_metas.upload(metas.data(), num_metas);
    }
    else {
      const size_t static_col_count = cur_static_hashes.size();
      const int32_t sdf_res = (static_col_count <= 2) ? 96 : 64;
      size_t total_sdf_floats = 0;
      st->cached_sdf_hashes = cur_static_hashes;
      st->cached_sdf_metas.clear();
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
            /* If built on a frame where rigid xform was already active (e.g. cache miss),
             * build SDF in current world space and reset rigid xform for this frame. */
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
      st->collider_metas.upload(metas.data(), num_metas);
      if (total_sdf_floats > 0) {
        if (st->sdf_data.ensure(total_sdf_floats)) {
          for (const auto &m : metas) {
            if (m.sdf_offset >= 0) {
              const int32_t total_vox = m.sdf_nx * m.sdf_ny * m.sdf_nz;
              const int32_t grid_vox = (total_vox + block - 1) / block;
              kernel_build_collider_sdf<<<grid_vox, block, 0, stream>>>(
                  m, st->bvh_nodes.ptr, st->collider_tris.ptr, st->sdf_data.ptr);
            }
          }
        }
      }
    }
  }

  /* Initialize closed-collider inside/outside side bitmask strictly on simulation start/reset. */
  if (view.init_collider_sides || !st->collider_sides_initialized) {
    if (num_metas > 0) {
      kernel_init_collider_sides<<<grid_n, block, 0, stream>>>(N,
                                                    num_metas,
                                                    st->pos.ptr,
                                                    st->collider_metas.ptr,
                                                    st->bvh_nodes.ptr,
                                                    st->collider_tris.ptr,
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

  /* Ensure dynamic hash tables sized cleanly for low load factor (< 0.25). */
  const uint32_t g_table_size = std::min(next_pow2_u32(uint32_t(std::max(G, 1)) * 4u), 1u << 20);
  const uint32_t g_table_mask = g_table_size - 1u;
  if (G > 0 && params.enable_self_collision) {
    st->g_cell_count.ensure(g_table_size);
    st->g_cell_start.ensure(g_table_size);
    st->g_cell_cursor.ensure(g_table_size);
  }

  const uint32_t t_table_size = std::min(next_pow2_u32(uint32_t(std::max(T, 1)) * 2u), 1u << 20);
  const uint32_t t_table_mask = t_table_size - 1u;
  const int32_t t_max_entries = std::max(T * 28, 65536);
  const int32_t t_max_overflow = 4096;
  const bool use_tri_grid = (T > 0 && (params.enable_self_collision || num_col_pts > 0));
  if (use_tri_grid) {
    st->t_cell_count.ensure(t_table_size);
    st->t_cell_start.ensure(t_table_size);
    st->t_cell_cursor.ensure(t_table_size);
    st->t_entries.ensure(t_max_entries);
    st->t_aabb_lo.ensure(T);
    st->t_aabb_hi.ensure(T);
    st->t_tri_verts.ensure(T);
    st->t_cand_tris.ensure(size_t(N) * size_t(SURFACE_CAND_K));
    st->t_cand_counts.ensure(N);
    st->t_cand_has_overflow.ensure(1);
    st->t_overflow_tris.ensure(t_max_overflow);
    st->t_overflow_count.ensure(1);
  }

  const int32_t substeps = std::max(params.substeps, 1);
  /* Lossless adaptive Verlet-skin broadphase stride: widens swept AABB pad proportionally so
   * multi-substep simulations cover build_stride substeps with ZERO missed collisions! */
  const int32_t build_stride = (substeps >= 10) ? 4 : ((substeps >= 4) ? 3 : ((substeps >= 2) ? 2 : 1));
  const float grain_cell_size = std::max(view.grain_cell_size, 0.006f);
  const float inv_g_cell = 1.0f / grain_cell_size;
  const float base_scale = std::max(view.tri_cell_size, 0.004f);
  const float extra_stride_pad = 0.004f * float(build_stride - 1);
  const float pt_sweep_pad = std::clamp(base_scale * 0.35f, 0.0025f, 0.005f) + extra_stride_pad;
  const float tri_compact_pad =
      std::max(view.max_surface_radius, 0.001f) + params.collision_margin + pt_sweep_pad;
  /* Adaptive mesh-scale cell size prevents 10x+ cell crowding on high-res cloth (200x200..500x500)! */
  const float tri_cell_size = std::max(base_scale, tri_compact_pad * 1.25f);
  const float inv_t_cell = 1.0f / tri_cell_size;
  const float edge_pad =
      std::min(0.003f, base_scale * 0.30f) + params.collision_margin + extra_stride_pad;
  const float edge_cell_size =
      std::max(base_scale * 0.90f, (view.max_surface_radius + edge_pad) * 1.5f);
  const float inv_e_cell = 1.0f / edge_cell_size;

  static const bool prof_detail = (std::getenv("VELLUM_PROF_DETAIL") != nullptr);
  float ms_build = 0.0f, ms_elastic = 0.0f, ms_col_tri = 0.0f, ms_col_pts = 0.0f;
  float ms_col_pt = 0.0f, ms_col_ee = 0.0f, ms_col_rig = 0.0f;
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
  const int32_t grid_t = (T > 0) ? ((T + block - 1) / block) : 0;
  const int32_t R_RODS = view.num_rods;
  const int32_t grid_r = (R_RODS > 0) ? ((R_RODS + block - 1) / block) : 0;
  const int32_t grid_col_pts = (num_col_pts > 0) ? ((num_col_pts + block - 1) / block) : 0;
  const float *sdf_ptr = (st->sdf_data.ptr && num_metas > 0) ? st->sdf_data.ptr : nullptr;

  const uint8_t g_plane = uint8_t(params.ground_plane ? 1 : 0);
  const float g_height = params.ground_height;

  st->contact_counter.zero(1, stream);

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
        st->wetness.upload(coupling->wetness, N);
      }
      else {
        st->wetness.ensure(N);
        st->wetness.zero(N, stream);
      }
      if (coupling->temperature != nullptr) {
        st->temperature.upload(coupling->temperature, N);
      }
      else {
        st->temperature.ensure(N);
        st->temperature.zero(N, stream);
      }
      if (coupling->char_amount != nullptr) {
        st->char_amount.upload(coupling->char_amount, N);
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

    if (coupling->host_coupling_force != nullptr && st->host_coupling_force.upload(coupling->host_coupling_force, N)) {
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

  const int32_t E = view.num_xpbd_edges;
  const uint32_t e_table_size = std::min(next_pow2_u32(uint32_t(std::max(E, 1)) * 2u), 1u << 20);
  const uint32_t e_table_mask = e_table_size - 1u;
  const int32_t e_max_entries = std::max(E * 16, 32768);
  const int32_t max_ee_pairs = std::max(E * 24, 524288);
  /* Enable edge-edge self-collision for BOTH Cloth (T > 0) AND Hair (T == 0, E > 0)! */
  const bool use_edge_grid = (E > 0 && params.enable_self_collision);
  const uint8_t ee_allow_endpoints = (T == 0) ? 1 : 0;
  const int32_t grid_e = (E > 0) ? ((E + block - 1) / block) : 0;
  const int32_t grid_ee_pairs = std::min(std::max(grid_e * 2, 16), 1024);
  if (use_edge_grid) {
    st->e_cell_count.ensure(e_table_size);
    st->e_cell_start.ensure(e_table_size);
    st->e_cell_cursor.ensure(e_table_size);
    st->e_entries.ensure(e_max_entries);
    st->e_aabb_lo.ensure(E);
    st->e_aabb_hi.ensure(E);
    st->ee_pairs.ensure(max_ee_pairs);
    st->ee_pair_count.ensure(1);
  }

  const float g_len = std::sqrt(params.gravity.x * params.gravity.x +
                                params.gravity.y * params.gravity.y +
                                params.gravity.z * params.gravity.z);
  const float3 shock_axis = (g_len > 1e-5f) ?
                                make_float3(-params.gravity.x / g_len,
                                            -params.gravity.y / g_len,
                                            -params.gravity.z / g_len) :
                                make_float3(0.0f, 0.0f, 1.0f);

  auto build_compact_contacts = [&]() {
    prof_begin();
    if (use_tri_grid) {
      st->t_cell_count.zero(t_table_size, stream);
      st->t_overflow_count.zero(1, stream);
      kernel_tri_hash_count<<<grid_t, block, 0, stream>>>(T,
                                                          inv_t_cell,
                                                          t_table_mask,
                                                          tri_compact_pad,
                                                          st->tris.ptr,
                                                          st->pos.ptr,
                                                          st->prev_pos.ptr,
                                                          st->self_collide_flag.ptr,
                                                          st->t_aabb_lo.ptr,
                                                          st->t_aabb_hi.ptr,
                                                          st->t_tri_verts.ptr,
                                                          st->t_cell_count.ptr,
                                                          st->t_overflow_count.ptr);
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
      if (params.enable_self_collision) {
        kernel_xpbd_build_pt_cands<<<grid_n, block, 0, stream>>>(N,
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
                                                                 st->tris.ptr,
                                                                 st->pos.ptr,
                                                                 st->prev_pos.ptr,
                                                                 st->rest_pos.ptr,
                                                                 st->radius.ptr,
                                                                 st->body_id.ptr,
                                                                 st->island_id.ptr,
                                                                 st->collision_group.ptr,
                                                                 st->self_collide_flag.ptr,
                                                                 st->is_grain_flag.ptr,
                                                                 st->t_cand_tris.ptr,
                                                                 st->t_cand_counts.ptr);
      }
    }
    if (use_edge_grid) {
      st->e_cell_count.zero(e_table_size, stream);
      kernel_xpbd_edge_hash_count<<<grid_e, block, 0, stream>>>(E,
                                                                inv_e_cell,
                                                                e_table_mask,
                                                                edge_pad,
                                                                st->xpbd_edges.ptr,
                                                                st->pos.ptr,
                                                                st->prev_pos.ptr,
                                                                st->radius.ptr,
                                                                st->self_collide_flag.ptr,
                                                                st->e_aabb_lo.ptr,
                                                                st->e_aabb_hi.ptr,
                                                                st->e_cell_count.ptr);
      gpu_exclusive_scan(
          st, int32_t(e_table_size), st->e_cell_count.ptr, st->e_cell_start.ptr, stream);
      cudaMemcpyAsync(st->e_cell_cursor.ptr,
                      st->e_cell_start.ptr,
                      e_table_size * sizeof(int32_t),
                      cudaMemcpyDeviceToDevice,
                      stream);
      kernel_xpbd_edge_hash_scatter<<<grid_e, block, 0, stream>>>(E,
                                                                  inv_e_cell,
                                                                  e_table_mask,
                                                                  e_max_entries,
                                                                  st->e_aabb_lo.ptr,
                                                                  st->e_aabb_hi.ptr,
                                                                  st->e_cell_cursor.ptr,
                                                                  st->e_entries.ptr);
      st->ee_pair_count.zero(1, stream);
      kernel_xpbd_build_ee_pairs<<<grid_e, block, 0, stream>>>(E,
                                                               inv_e_cell,
                                                               e_table_mask,
                                                               params.collision_margin,
                                                               0.0015f + extra_stride_pad,
                                                               st->e_cell_start.ptr,
                                                               st->e_cell_cursor.ptr,
                                                               st->e_entries.ptr,
                                                               e_max_entries,
                                                               st->e_aabb_lo.ptr,
                                                               st->e_aabb_hi.ptr,
                                                               st->xpbd_edges.ptr,
                                                               st->pos.ptr,
                                                               st->rest_pos.ptr,
                                                               st->radius.ptr,
                                                               st->body_id.ptr,
                                                               st->island_id.ptr,
                                                               st->collision_group.ptr,
                                                               st->ee_pairs.ptr,
                                                               st->ee_pair_count.ptr,
                                                               max_ee_pairs);
    }
    prof_end(ms_build);
  };

  /* Effective per-substep inverse mass for AVBD: active non-breakable high-stiffness Pin/Attach
   * targets lock kinematically (d_solve_im[v] = 0.0f) while st->inv_mass preserves material mass. */
  const bool use_hard_kinematic_pins = (params.engine_mode != 0) && (view.num_constraints > 0) &&
                                       !(num_rbd_bodies > 0 && d_rbd_wrenches != nullptr);
  if (use_hard_kinematic_pins) {
    st->solve_inv_mass.ensure(N);
    cudaMemcpyAsync(st->solve_inv_mass.ptr,
                    st->inv_mass.ptr,
                    size_t(N) * sizeof(float),
                    cudaMemcpyDeviceToDevice,
                    stream);
  }
  float *d_solve_im = use_hard_kinematic_pins ? st->solve_inv_mass.ptr : st->inv_mass.ptr;

  auto run_compact_contact_pass = [&](const float substep_t,
                                      const int32_t micro_iters,
                                      const bool do_rigid_tris,
                                      const bool record_contacts = false) {
    for (int32_t mi = 0; mi < micro_iters; ++mi) {
      int32_t *cnt_ptr = (record_contacts && mi == micro_iters - 1) ? st->contact_counter.ptr :
                                                                      nullptr;
      /* 1a. Cloth-Triangle Interior & Edge-Midpoint vs Closed Collider SDF+BVH (stops horn shafts!). */
      bool ran_rigid_tri_or_pts = false;
      if (do_rigid_tris && mi == 0 && T > 0 && num_metas > 0) {
        prof_begin();
        kernel_project_cloth_tris_vs_colliders<<<grid_t, block, 0, stream>>>(
            T,
            substep_t,
            params,
            num_metas,
            st->collider_metas.ptr,
            st->bvh_nodes.ptr,
            st->collider_tris.ptr,
            sdf_ptr,
            st->tris.ptr,
            st->pos.ptr,
            st->prev_pos.ptr,
            d_solve_im,
            st->radius.ptr,
            st->dx_accum.ptr,
            st->max_pen_accum.ptr,
            st->in_contact.ptr,
            cnt_ptr);
        ran_rigid_tri_or_pts = true;
        prof_end(ms_col_tri);
      }

      /* 1b. Collider-Point vs Cloth-Triangle push-out (stops razor-sharp horn tips piercing cloth!). */
      if (do_rigid_tris && mi == 0 && use_tri_grid && num_col_pts > 0 &&
          st->collider_pts.ptr != nullptr)
      {
        prof_begin();
        kernel_collider_pts_vs_cloth_tris<<<grid_col_pts, block, 0, stream>>>(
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
            st->tris.ptr,
            st->pos.ptr,
            st->prev_pos.ptr,
            d_solve_im,
            st->radius.ptr,
            st->dx_accum.ptr,
            st->max_pen_accum.ptr,
            cnt_ptr,
            st->in_contact.ptr);
        ran_rigid_tri_or_pts = true;
        prof_end(ms_col_pts);
      }
      if (ran_rigid_tri_or_pts) {
        kernel_xpbd_apply_contact_dx<<<grid_n, block, 0, stream>>>(
            N, d_solve_im, st->pos.ptr, st->dx_accum.ptr, st->max_pen_accum.ptr);
      }

      /* 2. Priority-sorted Compact Point-Triangle self-collision (penetration-weighted apply). */
      if (use_tri_grid && params.enable_self_collision) {
        prof_begin();
        kernel_xpbd_pt_self_collision_cands<<<grid_n, block, 0, stream>>>(N,
                                                                          params.collision_margin,
                                                                          params.layer_shock,
                                                                          shock_axis,
                                                                          g_plane,
                                                                          g_height,
                                                                          st->t_cand_tris.ptr,
                                                                          st->t_cand_counts.ptr,
                                                                          st->tris.ptr,
                                                                          st->pos.ptr,
                                                                          st->prev_pos.ptr,
                                                                          st->rest_pos.ptr,
                                                                          d_solve_im,
                                                                          st->radius.ptr,
                                                                          st->friction_static.ptr,
                                                                          st->friction_dynamic.ptr,
                                                                          st->island_id.ptr,
                                                                          st->self_collide_flag.ptr,
                                                                          st->dx_accum.ptr,
                                                                          st->max_pen_accum.ptr,
                                                                          cnt_ptr,
                                                                          st->in_contact.ptr);
        kernel_xpbd_apply_contact_dx<<<grid_n, block, 0, stream>>>(
            N, d_solve_im, st->pos.ptr, st->dx_accum.ptr, st->max_pen_accum.ptr);
        prof_end(ms_col_pt);
      }

      /* 3. Compact Edge-Edge active pair narrow-phase (Cloth creases & Hair strands!). */
      if (use_edge_grid) {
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
            st->pos.ptr,
            st->prev_pos.ptr,
            d_solve_im,
            st->radius.ptr,
            st->friction_static.ptr,
            st->friction_dynamic.ptr,
            st->dx_accum.ptr,
            st->max_pen_accum.ptr,
            cnt_ptr,
            st->in_contact.ptr);
        kernel_xpbd_apply_contact_dx<<<grid_n, block, 0, stream>>>(
            N, d_solve_im, st->pos.ptr, st->dx_accum.ptr, st->max_pen_accum.ptr);
        prof_end(ms_col_ee);
      }
    }
  };

  /* ============================================================================
   * UNIFIED GPU SOLVER PIPELINE:
   *   engine_mode == 0 : Houdini 22-faithful GPU CUDA Graph XPBD Vellum Solver
   *   engine_mode == 1 : Canonical GPU CUDA Graph AVBD (Chen 2024 VBD + Giles 2025 AVBD
   *                      Proximal AL + Monotone-Safeguarded Chebyshev Acceleration)
   * Both share identical material stiffnesses, collider-pt-vs-tri, priority-sorted swept
   * PT+EE self-collision, Layer Shock, 64-bit pressure, TETARAPNORMVOL, and pbd_sand!
   * ============================================================================ */
  {
    const bool is_avbd = (params.engine_mode != 0);
    const int32_t B = view.num_xpbd_bends;
    const int32_t TET = view.num_xpbd_tets;
    const int32_t C_NUM = view.num_constraints;
    const int32_t smooth_iters = std::max(params.smoothing_iterations, 0);
    const int32_t raw_col_passes = std::max(params.collision_passes, 1);
    /* Ensure each chunk runs at least 5 primal sweeps when iterations < 40 (e.g. 20-iter AVBD!)
     * so Chebyshev wave acceleration reaches full momentum without 10x redundant collision cost! */
    const int32_t col_passes = (is_avbd && iters < raw_col_passes * 4) ?
                                   std::min(raw_col_passes, std::max(2, iters / 5)) :
                                   ((!is_avbd && substeps >= 4 && raw_col_passes > 2) ?
                                        std::max(2, (raw_col_passes + 1) / 2) :
                                        raw_col_passes);
    const int32_t post_col_passes = std::max(params.post_collision_passes, 0);
    const bool has_avbd_verts = (is_avbd && view.color_verts_count > 0 && view.num_colors > 0);
    const bool has_xpbd_elastic = (has_avbd_verts || E > 0 || B > 0 || TET > 0 ||
                                   view.num_balloons > 0 || view.num_shape_matches > 0 ||
                                   C_NUM > 0);
    const bool has_colliders_or_ground = (num_metas > 0) || (params.ground_plane != 0);
    /* Soft-bend cloth (bend_stiffness <= 0.01): AVBD runs 4-5 1-ring vertex-block Newton colors
     * for coupled inertia + Proximal AL stretch + bilateral constraints, paired with colored GS
     * dihedral bend (saving 3.5x vertex colors!). Stiff shells (> 0.01) couple hinges in 3x3! */
    const bool use_soft_bend_avbd = (view.max_xpbd_bend_stiffness <= 0.01f);
    const bool use_jacobi_bend = (B > 0 && view.num_xpbd_bend_colors > 32 &&
                                  (!is_avbd || use_soft_bend_avbd));
    const int32_t grid_b_all = (B > 0) ? ((B + block - 1) / block) : 0;

    /* Single-CTA multi-color fusion activates ONLY when every color batch fits in <= 1 CTA
     * (256 threads for AVBD/Tet/Cons, 512 threads for Edge/Bend), so multi-CTA meshes (S1..S5)
     * scale across all GPU SMs while 45-color small meshes (S4 Tet) fuse into 1 L1-hot launch! */
    const bool fuse_avbd_vcolors = (has_avbd_verts && view.num_colors > 1 &&
                                    view.num_colors <= 128 && st->max_avbd_vert_batch <= 256 &&
                                    st->d_avbd_color_offsets.ptr != nullptr);
    const bool fuse_edge_colors = (E > 0 && view.num_xpbd_edge_colors > 1 &&
                                   view.num_xpbd_edge_colors <= 128 &&
                                   st->max_xpbd_edge_batch <= 512 &&
                                   st->d_xpbd_edge_color_offsets.ptr != nullptr);
    const bool fuse_bend_colors = (B > 0 && !use_jacobi_bend && view.num_xpbd_bend_colors > 1 &&
                                   view.num_xpbd_bend_colors <= 128 &&
                                   st->max_xpbd_bend_batch <= 512 &&
                                   st->d_xpbd_bend_color_offsets.ptr != nullptr);
    const bool fuse_tet_colors = (TET > 0 && view.num_xpbd_tet_colors > 1 &&
                                  view.num_xpbd_tet_colors <= 128 &&
                                  st->max_xpbd_tet_batch <= 256 &&
                                  st->d_xpbd_tet_color_offsets.ptr != nullptr);
    const bool fuse_cons_colors = (C_NUM > 0 && view.num_xpbd_cons_colors > 1 &&
                                   view.num_xpbd_cons_colors <= 128 &&
                                   st->max_xpbd_cons_batch <= 256 &&
                                   st->d_xpbd_cons_color_offsets.ptr != nullptr);

    /* Enable Monotone-Safeguarded Chebyshev Semi-Iterative wave acceleration for AVBD vertex solves
     * and high-resolution XPBD cloth/hair membranes; gate off for pure Tet softbodies, pressurized
     * Balloons, and ShapeMatch where global volume/polar modes should not be momentum-extrapolated. */
    const bool no_global_vol_mode = !(TET > 0 && E == 0) && (view.num_balloons == 0) &&
                                    (view.num_shape_matches == 0);
    const bool use_chebyshev = (G == 0) && no_global_vol_mode &&
                               ((is_avbd && has_avbd_verts) || (!is_avbd && E >= 8000));
    const float cheb_rho = is_avbd ? 0.94f : 0.94f;
    const int32_t avbd_edge_sweeps = !is_avbd ? 1 : ((iters <= 25) ? 3 : ((iters <= 40) ? 2 : 1));
    const int32_t avbd_tet_sweeps = (is_avbd && TET > 0 && E == 0 && iters <= 25) ? 2 : 1;
    const int32_t avbd_bal_sweeps = (is_avbd && view.num_balloons > 0 && iters <= 25) ? 2 : 1;
    const int32_t grain_iters = (is_avbd && G > 0 && !has_xpbd_elastic) ? std::max(iters, 40) :
                                                                          iters;
    const bool need_rbd_cons_wrenches = (num_rbd_bodies > 0 && d_rbd_wrenches != nullptr);

    auto emit_bend_pass = [&]() {
      if (B <= 0) {
        return;
      }
      if (use_jacobi_bend) {
        kernel_xpbd_bend_jacobi<<<grid_b_all, block, 0, stream>>>(B,
                                                                  h,
                                                                  st->xpbd_bends.ptr,
                                                                  st->L_bend.ptr,
                                                                  st->pos.ptr,
                                                                  st->prev_pos.ptr,
                                                                  d_solve_im,
                                                                  st->dx_accum.ptr);
        kernel_xpbd_apply_bend_jacobi<<<grid_n, block, 0, stream>>>(
            N, d_solve_im, st->pos.ptr, st->dx_accum.ptr);
      }
      else if (fuse_bend_colors) {
        kernel_xpbd_bend_fused_colors<<<1, 512, 0, stream>>>(view.num_xpbd_bend_colors,
                                                             st->d_xpbd_bend_color_offsets.ptr,
                                                             h,
                                                             st->xpbd_bends.ptr,
                                                             st->L_bend.ptr,
                                                             st->pos.ptr,
                                                             st->prev_pos.ptr,
                                                             d_solve_im);
      }
      else {
        for (int32_t c = 0; c < view.num_xpbd_bend_colors; ++c) {
          const int32_t c_start = view.xpbd_bend_color_offsets[c];
          const int32_t c_count = view.xpbd_bend_color_offsets[c + 1] - c_start;
          if (c_count > 0) {
            const int32_t g_c = (c_count + block - 1) / block;
            kernel_xpbd_bend_color<<<g_c, block, 0, stream>>>(c_start,
                                                              c_count,
                                                              h,
                                                              st->xpbd_bends.ptr,
                                                              st->L_bend.ptr,
                                                              st->pos.ptr,
                                                              st->prev_pos.ptr,
                                                              d_solve_im);
          }
        }
      }
    };

    /* Emit 1 elastic iteration (captured inside CUDA Graph!). */
    auto emit_one_elastic_iter = [&](const int32_t local_k) {
      if (is_avbd) {
        /* Step A: Fast condition-number-1 colored 2-vertex edge-block Gauss-Seidel propagation
         * (propagates inextensible tension shockwaves across 101x101..128x128 cloth in 20 iters!). */
        if (E > 0) {
          for (int32_t es = 0; es < avbd_edge_sweeps; ++es) {
            if (fuse_edge_colors) {
              kernel_xpbd_distance_fused_colors<<<1, 512, 0, stream>>>(
                  view.num_xpbd_edge_colors,
                  st->d_xpbd_edge_color_offsets.ptr,
                  h,
                  st->xpbd_edges.ptr,
                  st->L_edge.ptr,
                  st->pos.ptr,
                  st->prev_pos.ptr,
                  d_solve_im);
            }
            else {
              for (int32_t c = 0; c < view.num_xpbd_edge_colors; ++c) {
                const int32_t c_start = view.xpbd_edge_color_offsets[c];
                const int32_t c_count = view.xpbd_edge_color_offsets[c + 1] - c_start;
                if (c_count > 0) {
                  const int32_t g_c = (c_count + block - 1) / block;
                  kernel_xpbd_distance_color<false><<<g_c, block, 0, stream>>>(c_start,
                                                                               c_count,
                                                                               h,
                                                                               st->xpbd_edges.ptr,
                                                                               st->L_edge.ptr,
                                                                               st->pos.ptr,
                                                                               st->prev_pos.ptr,
                                                                               d_solve_im,
                                                                               nullptr);
                }
              }
            }
          }
        }
        if (use_soft_bend_avbd && B > 0) {
          emit_bend_pass();
        }
        /* Run Chebyshev wave extrapolation on interior cloth BEFORE coupled 3x3 AVBD target pins
         * & stiff hinges so animated Pin-to-Target rods (S03) NEVER get extrapolated past targets! */
        if (use_chebyshev) {
          kernel_chebyshev_step<<<grid_n, block, 0, stream>>>(N,
                                                              local_k,
                                                              cheb_rho,
                                                              st->d_cheb_base_iter.ptr,
                                                              d_solve_im,
                                                              st->is_grain_flag.ptr,
                                                              st->pos.ptr,
                                                              st->cheb_prev.ptr,
                                                              st->cheb_curr.ptr);
        }
        /* Step B: Coupled 3x3 VBD/AVBD Vertex-Block Newton for stiff 3D shell hinges & Giles 2025
         * Proximal AL hard constraints (enforced LAST each iter so target pins never drift/overshoot!). */
        const bool couple_hinges = (!use_soft_bend_avbd && view.num_hinges > 0);
        const bool couple_cons = (C_NUM > 0 && !need_rbd_cons_wrenches);
        if (has_avbd_verts && (couple_hinges || couple_cons)) {
          if (fuse_avbd_vcolors) {
            kernel_avbd_vertex_block_fused_colors<<<1, 256, 0, stream>>>(
                view.num_colors,
                st->d_avbd_color_offsets.ptr,
                h,
                st->d_substep_t.ptr,
                params,
                st->color_verts.ptr,
                st->pos.ptr,
                st->prev_pos.ptr,
                st->x_tilde.ptr,
                d_solve_im,
                st->avbd_m_inv_h2.ptr,
                (E > 0) ? st->xpbd_edges.ptr : nullptr,
                (E > 0) ? st->L_edge.ptr : nullptr,
                nullptr,
                (E > 0) ? st->vert_xpbd_edge_offsets.ptr : nullptr,
                (E > 0) ? st->vert_xpbd_edge_indices.ptr : nullptr,
                couple_hinges ? st->hinges.ptr : nullptr,
                couple_hinges ? st->avbd_hinge_prev_theta.ptr : nullptr,
                couple_hinges ? st->vert_hinge_offsets.ptr : nullptr,
                couple_hinges ? st->vert_hinge_indices.ptr : nullptr,
                couple_cons ? st->constraints.ptr : nullptr,
                couple_cons ? st->vert_cons_offsets.ptr : nullptr,
                couple_cons ? st->vert_cons_indices.ptr : nullptr,
                use_chebyshev ? st->cheb_prev.ptr : nullptr,
                use_chebyshev ? st->cheb_curr.ptr : nullptr);
          }
          else {
            for (int32_t c = 0; c < view.num_colors; ++c) {
              const int32_t b_start = view.color_offsets[c];
              const int32_t b_count = view.color_offsets[c + 1] - b_start;
              if (b_count > 0) {
                const int32_t grid_b = (b_count + block - 1) / block;
                kernel_avbd_vertex_block_step<<<grid_b, block, 0, stream>>>(
                    b_start,
                    b_count,
                    h,
                    st->d_substep_t.ptr,
                    params,
                    st->color_verts.ptr,
                    st->pos.ptr,
                    st->prev_pos.ptr,
                    st->x_tilde.ptr,
                    d_solve_im,
                    st->avbd_m_inv_h2.ptr,
                    (E > 0) ? st->xpbd_edges.ptr : nullptr,
                    (E > 0) ? st->L_edge.ptr : nullptr,
                    nullptr,
                    (E > 0) ? st->vert_xpbd_edge_offsets.ptr : nullptr,
                    (E > 0) ? st->vert_xpbd_edge_indices.ptr : nullptr,
                    couple_hinges ? st->hinges.ptr : nullptr,
                    couple_hinges ? st->avbd_hinge_prev_theta.ptr : nullptr,
                    couple_hinges ? st->vert_hinge_offsets.ptr : nullptr,
                    couple_hinges ? st->vert_hinge_indices.ptr : nullptr,
                    couple_cons ? st->constraints.ptr : nullptr,
                    couple_cons ? st->vert_cons_offsets.ptr : nullptr,
                    couple_cons ? st->vert_cons_indices.ptr : nullptr,
                    use_chebyshev ? st->cheb_prev.ptr : nullptr,
                    use_chebyshev ? st->cheb_curr.ptr : nullptr);
              }
            }
          }
        }
      }
      else {
        /* Pure Houdini 22 XPBD Gauss-Seidel distance + zero-atomic colored bend. */
        if (fuse_edge_colors) {
          kernel_xpbd_distance_fused_colors<<<1, 512, 0, stream>>>(
              view.num_xpbd_edge_colors,
              st->d_xpbd_edge_color_offsets.ptr,
              h,
              st->xpbd_edges.ptr,
              st->L_edge.ptr,
              st->pos.ptr,
              st->prev_pos.ptr,
              d_solve_im);
        }
        else {
          for (int32_t c = 0; c < view.num_xpbd_edge_colors; ++c) {
            const int32_t c_start = view.xpbd_edge_color_offsets[c];
            const int32_t c_count = view.xpbd_edge_color_offsets[c + 1] - c_start;
            if (c_count > 0) {
              const int32_t g_c = (c_count + block - 1) / block;
              kernel_xpbd_distance_color<false><<<g_c, block, 0, stream>>>(c_start,
                                                                           c_count,
                                                                           h,
                                                                           st->xpbd_edges.ptr,
                                                                           st->L_edge.ptr,
                                                                           st->pos.ptr,
                                                                           st->prev_pos.ptr,
                                                                           d_solve_im,
                                                                           nullptr);
            }
          }
        }
        emit_bend_pass();
      }

      /* Shared exact TETARAPNORMVOL softbody solve for BOTH XPBD & AVBD (fused single-CTA when <=512/color!). */
      for (int32_t ts = 0; ts < avbd_tet_sweeps; ++ts) {
        if (fuse_tet_colors) {
          kernel_xpbd_tet_arap_fused_colors<<<1, 256, 0, stream>>>(
              view.num_xpbd_tet_colors,
              st->d_xpbd_tet_color_offsets.ptr,
              h,
              st->xpbd_tets.ptr,
              st->tet_quats.ptr,
              st->L_tet.ptr,
              st->pos.ptr,
              st->prev_pos.ptr,
              d_solve_im);
        }
        else {
          for (int32_t c = 0; c < view.num_xpbd_tet_colors; ++c) {
            const int32_t c_start = view.xpbd_tet_color_offsets[c];
            const int32_t c_count = view.xpbd_tet_color_offsets[c + 1] - c_start;
            if (c_count > 0) {
              const int32_t g_c = (c_count + block - 1) / block;
              kernel_xpbd_tet_arap_color<false><<<g_c, block, 0, stream>>>(c_start,
                                                                           c_count,
                                                                           h,
                                                                           st->xpbd_tets.ptr,
                                                                           st->tet_quats.ptr,
                                                                           st->L_tet.ptr,
                                                                           st->pos.ptr,
                                                                           st->prev_pos.ptr,
                                                                           d_solve_im,
                                                                           nullptr);
            }
          }
        }
      }

      /* Shared exact 64-bit Balloon pressure projection for BOTH XPBD & AVBD! */
      for (int32_t bs_it = 0; bs_it < avbd_bal_sweeps; ++bs_it) {
        for (int32_t bi = 0; bi < view.num_balloons; ++bi) {
          const DeformableCudaBalloon &bal = view.balloons[bi];
          if (bal.tri_count <= 0 || bal.vert_count <= 0 || bal.rest_volume <= 1e-8f) {
            continue;
          }
          st->pressure_vol_d.zero(1, stream);
          st->pressure_wsum_d.zero(1, stream);
          st->pressure_dsum_d.zero(1, stream);
          const int32_t grid_bt = (bal.tri_count + block - 1) / block;
          const int32_t grid_bv = (bal.vert_count + block - 1) / block;
          kernel_xpbd_pressure_tri_grad<<<grid_bt, block, 0, stream>>>(bal.vert_offset,
                                                                       bal.tri_offset,
                                                                       bal.tri_count,
                                                                       st->tris.ptr,
                                                                       st->pos.ptr,
                                                                       st->pressure_grad.ptr,
                                                                       st->pressure_vol_d.ptr);
          kernel_xpbd_pressure_vert_sums<<<grid_bv, block, 0, stream>>>(bal.vert_offset,
                                                                        bal.vert_count,
                                                                        st->pos.ptr,
                                                                        st->prev_pos.ptr,
                                                                        d_solve_im,
                                                                        st->pressure_grad.ptr,
                                                                        st->pressure_wsum_d.ptr,
                                                                        st->pressure_dsum_d.ptr);
          kernel_xpbd_pressure_solve_dL<<<1, 1, 0, stream>>>(bal.rest_volume,
                                                             bal.overpressure,
                                                             bal.stiffness,
                                                             bal.damping_ratio,
                                                             h,
                                                             st->pressure_vol_d.ptr,
                                                             st->pressure_wsum_d.ptr,
                                                             st->pressure_dsum_d.ptr,
                                                             st->pressure_L.ptr + bi,
                                                             st->pressure_dL.ptr);
          kernel_xpbd_pressure_apply<<<grid_bv, block, 0, stream>>>(bal.vert_offset,
                                                                    bal.vert_count,
                                                                    st->pressure_dL.ptr,
                                                                    d_solve_im,
                                                                    st->pressure_grad.ptr,
                                                                    st->pos.ptr);
        }
      }

      /* True Polar-Decomposition Shape Match constraint (smooth elastic rubber/jelly at any res). */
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
            sm.vert_offset, sm.vert_count, st->pos.ptr, d_solve_im, st->sm_cm_d.ptr);
        kernel_xpbd_shape_match_apq<<<grid_sm, block, 0, stream>>>(sm.vert_offset,
                                                                   sm.vert_count,
                                                                   sm.rest_cm_x,
                                                                   sm.rest_cm_y,
                                                                   sm.rest_cm_z,
                                                                   st->pos.ptr,
                                                                   st->rest_pos.ptr,
                                                                   d_solve_im,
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
                                                                     d_solve_im,
                                                                     st->pos.ptr);
      }

      /* Bilateral / Pin / Attach / Stitch / Tether / Glue constraints:
       * In AVBD without RBD 2-way wrench feedback, bilateral constraints are solved coupled
       * inside kernel_avbd_vertex_block_step (no double-solve!). */
      if ((!is_avbd || !has_avbd_verts || need_rbd_cons_wrenches) && C_NUM > 0) {
        if (fuse_cons_colors) {
          kernel_xpbd_bilateral_fused_colors<<<1, 256, 0, stream>>>(
              view.num_xpbd_cons_colors,
              st->d_xpbd_cons_color_offsets.ptr,
              h,
              st->d_substep_t.ptr,
              st->xpbd_cons_color_indices.ptr,
              st->constraints.ptr,
              st->L_cons.ptr,
              st->pos.ptr,
              st->prev_pos.ptr,
              st->inv_mass.ptr,
              num_rbd_bodies,
              d_rbd_wrenches);
        }
        else {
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
                  st->pos.ptr,
                  st->prev_pos.ptr,
                  st->inv_mass.ptr,
                  nullptr,
                  num_rbd_bodies,
                  d_rbd_wrenches);
            }
          }
        }
      }

      if (use_chebyshev && !is_avbd) {
        kernel_chebyshev_step<<<grid_n, block, 0, stream>>>(N,
                                                            local_k,
                                                            cheb_rho,
                                                            st->d_cheb_base_iter.ptr,
                                                            d_solve_im,
                                                            st->is_grain_flag.ptr,
                                                            st->pos.ptr,
                                                            st->cheb_prev.ptr,
                                                            st->cheb_curr.ptr);
      }
    };

    /* Build/reuse CUDA Graph for BOTH XPBD and AVBD (even with bilateral constraints C_NUM > 0!). */
    const bool can_batch_chunks = (G == 0);
    const int32_t eff_iters = iters;
    const int32_t desired_chunk =
        (!has_xpbd_elastic) ? 0 :
        (can_batch_chunks && col_passes > 0 && eff_iters >= col_passes) ? (eff_iters / col_passes) :
        (can_batch_chunks && col_passes == 0) ? eff_iters : 1;

    if (need_upload || view.balloons_dirty || view.constraints_dirty) {
      st->invalidate_graph();
    }
    if (desired_chunk > 0) {
      const bool graph_match =
          (st->xpbd_graph_exec != nullptr) &&
          (st->xpbd_graph_engine == params.engine_mode) &&
          (st->xpbd_graph_chunk_iters == desired_chunk) &&
          (st->xpbd_graph_N == N) &&
          (st->xpbd_graph_E == E) && (st->xpbd_graph_B == B) &&
          (st->xpbd_graph_TET == TET) && (st->xpbd_graph_C == C_NUM) &&
          (st->xpbd_graph_vcolors == view.num_colors) &&
          (st->xpbd_graph_balloons == view.num_balloons) &&
          (st->xpbd_graph_sm == view.num_shape_matches) &&
          (st->xpbd_graph_rbd_bodies == num_rbd_bodies) &&
          (st->xpbd_graph_jacobi_bend == use_jacobi_bend) &&
          (st->xpbd_graph_soft_silk == use_soft_bend_avbd) &&
          (st->xpbd_graph_cheb == use_chebyshev) &&
          (std::fabs(st->xpbd_graph_h - h) < 1e-7f) &&
          (st->xpbd_graph_pos_ptr == st->pos.ptr) &&
          (st->xpbd_graph_im_ptr == d_solve_im) &&
          (st->xpbd_graph_edges_ptr == st->xpbd_edges.ptr) &&
          (st->xpbd_graph_bends_ptr == st->xpbd_bends.ptr) &&
          (st->xpbd_graph_tets_ptr == st->xpbd_tets.ptr) &&
          (st->xpbd_graph_cons_ptr == st->constraints.ptr) &&
          (st->xpbd_graph_cverts_ptr == st->color_verts.ptr) &&
          (st->xpbd_graph_rbd_ptr == d_rbd_wrenches);
      if (!graph_match) {
        st->invalidate_graph();
        cudaGraph_t raw_graph = nullptr;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
          for (int32_t k = 0; k < desired_chunk; ++k) {
            emit_one_elastic_iter(k);
          }
          if (cudaStreamEndCapture(stream, &raw_graph) == cudaSuccess && raw_graph != nullptr) {
            if (cudaGraphInstantiate(&st->xpbd_graph_exec, raw_graph, nullptr, nullptr, 0) ==
                cudaSuccess)
            {
              st->xpbd_graph_engine = params.engine_mode;
              st->xpbd_graph_chunk_iters = desired_chunk;
              st->xpbd_graph_N = N;
              st->xpbd_graph_E = E;
              st->xpbd_graph_B = B;
              st->xpbd_graph_TET = TET;
              st->xpbd_graph_C = C_NUM;
              st->xpbd_graph_vcolors = view.num_colors;
              st->xpbd_graph_balloons = view.num_balloons;
              st->xpbd_graph_sm = view.num_shape_matches;
              st->xpbd_graph_rbd_bodies = num_rbd_bodies;
              st->xpbd_graph_jacobi_bend = use_jacobi_bend;
              st->xpbd_graph_soft_silk = use_soft_bend_avbd;
              st->xpbd_graph_cheb = use_chebyshev;
              st->xpbd_graph_h = h;
              st->xpbd_graph_pos_ptr = st->pos.ptr;
              st->xpbd_graph_im_ptr = d_solve_im;
              st->xpbd_graph_edges_ptr = st->xpbd_edges.ptr;
              st->xpbd_graph_bends_ptr = st->xpbd_bends.ptr;
              st->xpbd_graph_tets_ptr = st->xpbd_tets.ptr;
              st->xpbd_graph_cons_ptr = st->constraints.ptr;
              st->xpbd_graph_cverts_ptr = st->color_verts.ptr;
              st->xpbd_graph_rbd_ptr = d_rbd_wrenches;
            }
            cudaGraphDestroy(raw_graph);
          }
        }
      }
    }

    for (int32_t sub = 0; sub < substeps; ++sub) {
      const float substep_t = float(sub + 1) / float(substeps);
      const float sub_sim_time = params.sim_time + float(sub) * h;
      const int32_t sub_counter = params.substep_counter_start + sub;

      /* 1. Integration + External & Effector Forces + Quadratic Air Resistance.
       *    (Also writes *d_substep_t on device, avoiding pageable stack cudaMemcpyAsync!) */
      if (is_avbd) {
        /* Always use full gravity (use_tet_rest_proj = 0 -> kappa = 1.0) because TETARAPNORMVOL
         * solves directly on pos (not x_tilde) with exact alpha_v = 0 volume conservation; zeroing
         * kappa during upward rebound half-cycles deleted gravity and caused perpetual hopping! */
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
            st->pos.ptr,
            st->prev_pos.ptr,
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
            st->d_substep_t.ptr);
        if (C_NUM > 0 && !need_rbd_cons_wrenches) {
          const int32_t grid_c = (C_NUM + block - 1) / block;
          kernel_avbd_snap_hard_pins<<<grid_c, block, 0, stream>>>(
              C_NUM,
              substep_t,
              st->constraints.ptr,
              st->inv_mass.ptr,
              use_hard_kinematic_pins ? st->solve_inv_mass.ptr : nullptr,
              st->pos.ptr,
              st->x_tilde.ptr);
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
            st->pos.ptr,
            st->prev_pos.ptr,
            st->plast_pos.ptr,
            st->vel.ptr,
            st->prev_vel.ptr,
            st->vlast_vel.ptr,
            st->inv_mass.ptr,
            st->damping.ptr,
            st->fallback.ptr,
            st->in_contact.ptr,
            substep_t,
            st->d_substep_t.ptr);
      }

      if ((T > 0 || R_RODS > 0) && (params.air_drag > 0.0f || params.air_lift > 0.0f)) {
        if (T > 0) {
          kernel_xpbd_aero_wind<<<grid_t, block, 0, stream>>>(
              T, h, params, st->tris.ptr, st->pos.ptr, st->vel.ptr, d_solve_im, st->dx_accum.ptr);
        }
        if (R_RODS > 0 && params.air_drag > 0.0f) {
          kernel_xpbd_aero_wind_rods<<<grid_r, block, 0, stream>>>(R_RODS,
                                                                   h,
                                                                   params,
                                                                   st->rods.ptr,
                                                                   st->pos.ptr,
                                                                   st->vel.ptr,
                                                                   d_solve_im,
                                                                   st->radius.ptr,
                                                                   st->dx_accum.ptr);
        }
        kernel_xpbd_apply_raw_dx<<<grid_n, block, 0, stream>>>(
            N, st->pos.ptr, st->dx_accum.ptr, is_avbd ? st->x_tilde.ptr : nullptr);
      }

      /* Snapshot pre-coupling pos so AVBD inertial anchor x_tilde shifts ONLY by external
       * FLIP/Pyro fluid/aero forces -- NEVER by rigid/self-collision contact projections! */
      const bool has_pre_shift = is_avbd && has_xpbd_elastic &&
                                 (has_host_coupling_force || has_gpu_flip || has_gpu_pyro);
      if (has_pre_shift) {
        cudaMemcpyAsync(st->col_snap_pos.ptr,
                        st->pos.ptr,
                        size_t(N) * sizeof(DeformableCudaVec3),
                        cudaMemcpyDeviceToDevice,
                        stream);
      }

      /* 1b. Multi-Physics Fluid & Pyro GPU Coupling (Zero CPU Round-Trip on Device Fields!). */
      if (has_host_coupling_force) {
        kernel_vellum_apply_host_coupling_force<<<grid_n, block, 0, stream>>>(
            N, h, st->host_coupling_force.ptr, d_solve_im, st->pos.ptr, st->vel.ptr);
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
            fmaxf(params.cloth_density, 100.0f),
            is_thin_cloth,
            st->is_grain_flag.ptr,
            st->pos.ptr,
            st->vel.ptr,
            d_solve_im,
            st->radius.ptr,
            st->rest_edge_len.ptr,
            st->wetness.ptr,
            (max_flip_deposits > 0) ? st->flip_deposits.ptr : nullptr,
            (max_flip_deposits > 0) ? st->flip_deposit_count.ptr : nullptr,
            max_flip_deposits);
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
              st->pos.ptr,
              st->vel.ptr,
              d_solve_im,
              st->dx_accum.ptr);
          kernel_xpbd_apply_raw_dx<<<grid_n, block, 0, stream>>>(
              N, st->pos.ptr, st->dx_accum.ptr);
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
            st->pos.ptr,
            st->vel.ptr,
            d_solve_im,
            st->radius.ptr,
            st->temperature.ptr,
            st->char_amount.ptr,
            (max_pyro_deposits > 0) ? st->pyro_deposits.ptr : nullptr,
            (max_pyro_deposits > 0) ? st->pyro_deposit_count.ptr : nullptr,
            max_pyro_deposits);
        if (E > 0 && coupling->burn_rate > 0.0f) {
          kernel_vellum_burn_edges_gpu<<<grid_e, block, 0, stream>>>(
              E, h, coupling->burn_rate, st->char_amount.ptr, st->xpbd_edges.ptr);
        }
      }
      if (has_pre_shift) {
        kernel_avbd_shift_x_tilde_delta<<<grid_n, block, 0, stream>>>(
            N, st->pos.ptr, st->col_snap_pos.ptr, st->x_tilde.ptr);
      }

      /* Pre-elastic rigid 3D mesh collider projection catches fast-falling thin cloth ON sharp
       * horn tips BEFORE the first elastic shrinkwrap chunk (skip ground_plane and volumetric tets
       * here so resting softbodies/cloth retain full gravitational normal force pen = g*h^2 for
       * authentic Coulomb static stiction & dynamic friction!). */
      if (num_metas > 0 && has_xpbd_elastic && TET == 0) {
        prof_begin();
        DeformableCudaParams p_pre_col = params;
        p_pre_col.ground_plane = 0;
        kernel_project_colliders_and_ground<<<grid_n, block, 0, stream>>>(
            N,
            substep_t,
            p_pre_col,
            num_metas,
            st->collider_metas.ptr,
            st->bvh_nodes.ptr,
            st->collider_tris.ptr,
            sdf_ptr,
            st->pos.ptr,
            st->prev_pos.ptr,
            d_solve_im,
            st->radius.ptr,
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
            view.num_hinges, st->hinges.ptr, st->prev_pos.ptr, st->avbd_hinge_prev_theta.ptr);
      }
      if (B > 0) {
        st->L_bend.zero(B, stream);
      }
      if (TET > 0) {
        st->L_tet.zero(size_t(TET) * 2, stream);
        const int32_t grid_tet = (TET + block - 1) / block;
        kernel_xpbd_init_tet_rotations<<<grid_tet, block, 0, stream>>>(
            TET, st->xpbd_tets.ptr, st->pos.ptr, st->tet_quats.ptr);
      }
      if (C_NUM > 0) {
        if (is_avbd && has_avbd_verts && !need_rbd_cons_wrenches) {
          const int32_t grid_c = (C_NUM + block - 1) / block;
          kernel_avbd_dual_decay<<<grid_c, block, 0, stream>>>(
              C_NUM, h, params, st->inv_mass.ptr, st->constraints.ptr);
        }
        st->L_cons.zero(C_NUM, stream);
      }
      if (view.num_balloons > 0) {
        st->pressure_L.zero(view.num_balloons, stream);
      }

      /* 3. Build Priority-Sorted Compact PT + EE Candidate Lists (lossless Verlet stride!). */
      if ((use_tri_grid || use_edge_grid) && ((sub % build_stride) == 0)) {
        build_compact_contacts();
      }
      if ((use_tri_grid || use_edge_grid) && num_metas > 0 && has_xpbd_elastic) {
        /* Immediate pre-elastic horn-tip & cloth-tri rigid push-out prevents falling cloth from
         * wrapping around sharp horn tips before the first elastic shrinkwrap chunk! */
        run_compact_contact_pass(substep_t, 1, true);
      }
      if (use_chebyshev) {
        kernel_chebyshev_init<<<grid_n, block, 0, stream>>>(
            N, st->pos.ptr, st->cheb_prev.ptr, st->cheb_curr.ptr, st->d_cheb_base_iter.ptr);
      }
      int32_t col_pass_idx = 0;

      /* Build coalesced counting-sort grain grid if grains exist. */
      bool grain_sorted = false;
      DeformableCudaVec3 *cur_sg_pos = st->sg_pos_a.ptr;
      DeformableCudaVec3 *nxt_sg_pos = st->sg_pos_b.ptr;
      if (G > 0 && params.enable_self_collision) {
        st->g_cell_count.zero(g_table_size, stream);
        kernel_grain_count<<<grid_g, block, 0, stream>>>(G,
                                                         inv_g_cell,
                                                         g_table_mask,
                                                         st->grain_indices.ptr,
                                                         st->pos.ptr,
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
                                                           st->pos.ptr,
                                                           st->prev_pos.ptr,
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
        grain_sorted = true;
      }

      auto run_interleaved_collision = [&](const bool is_last_sub, const int32_t chunk_done) {
        if (use_tri_grid || use_edge_grid) {
          /* Refresh broadphase PT+EE candidate lists mid-substep ONLY when substeps == 1 so large
           * single-frame 1/24s drops (S02 4-layer stack) never tunnel, with zero cost on substeps>=2! */
          if (substeps == 1 && col_passes >= 2 && col_pass_idx == (col_passes / 2)) {
            build_compact_contacts();
          }
          const bool do_rig_tris = (col_pass_idx == (col_passes / 2)) ||
                                   (col_pass_idx == col_passes - 1);
          const int32_t mi_cnt = (substeps == 1 && col_pass_idx >= col_passes - 2) ? 2 : 1;
          run_compact_contact_pass(substep_t,
                                   mi_cnt,
                                   do_rig_tris,
                                   is_last_sub && post_col_passes == 0 &&
                                       (col_pass_idx == col_passes - 1));
        }
        if (has_colliders_or_ground && (has_xpbd_elastic || !grain_sorted)) {
          prof_begin();
          kernel_project_colliders_and_ground<<<grid_n, block, 0, stream>>>(
              N,
              substep_t,
              params,
              num_metas,
              st->collider_metas.ptr,
              st->bvh_nodes.ptr,
              st->collider_tris.ptr,
              sdf_ptr,
              st->pos.ptr,
              st->prev_pos.ptr,
              d_solve_im,
              st->radius.ptr,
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
        /* Advance Chebyshev iteration counter across chunks while resetting momentum ONLY on
         * vertices actually displaced by collision (preserves wave speed across uncollided cloth!). */
        if (use_chebyshev) {
          kernel_chebyshev_collision_sync<<<grid_n, block, 0, stream>>>(
              N, chunk_done, st->pos.ptr, st->cheb_prev.ptr, st->cheb_curr.ptr, st->d_cheb_base_iter.ptr);
        }
        ++col_pass_idx;
      };

      auto run_avbd_dual_ascent = [&]() {
        if (!is_avbd || !has_avbd_verts) {
          return;
        }
        /* Canonical Giles et al. 2025 AVBD: Proximal AL dual ascent runs strictly on hard
         * bilateral/unilateral constraints (Pin, Attach, Stitch, Tether, Glue). */
        if (C_NUM > 0 && !need_rbd_cons_wrenches) {
          const int32_t grid_c = (C_NUM + block - 1) / block;
          kernel_avbd_dual_update<<<grid_c, block, 0, stream>>>(
              C_NUM, h, substep_t, params, st->pos.ptr, st->inv_mass.ptr, st->constraints.ptr);
        }
      };

      const bool is_last_substep = (sub == substeps - 1);

      /* 4. Main Constraint Loop (CUDA Graph-accelerated for XPBD, AVBD, AND pure Grains!). */
      if (can_batch_chunks && st->xpbd_graph_exec != nullptr && st->xpbd_graph_chunk_iters > 1) {
        const int32_t chunk = st->xpbd_graph_chunk_iters;
        int32_t it_done = 0;
        const int32_t num_chunks = (col_passes > 0) ? col_passes : 1;
        for (int32_t ci = 0; ci < num_chunks; ++ci) {
          int32_t chunk_ran = 0;
          prof_begin();
          if (it_done + chunk <= eff_iters) {
            cudaGraphLaunch(st->xpbd_graph_exec, stream);
            it_done += chunk;
            chunk_ran = chunk;
          }
          else {
            while (it_done < eff_iters) {
              emit_one_elastic_iter(chunk_ran);
              ++it_done;
              ++chunk_ran;
            }
          }
          run_avbd_dual_ascent();
          prof_end(ms_elastic);
          if (col_passes > 0) {
            run_interleaved_collision(is_last_substep, chunk_ran);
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
        /* Pure Grains + Ground Plane: 100% fused CUDA Graph (2-iter ping-pong unit) eliminates
         * 120 host launches and 60 separate ground-projection memory sweeps per substep! */
        const bool g_match = (st->grain_graph_exec != nullptr) && (st->grain_graph_G == G) &&
                             (st->grain_graph_iters == grain_iters) &&
                             (st->grain_graph_mask == g_table_mask) &&
                             (st->grain_graph_ground_plane == g_plane) &&
                             (std::fabs(st->grain_graph_h - h) < 1e-7f) &&
                             (std::fabs(st->grain_graph_inv_cell - inv_g_cell) < 1e-6f) &&
                             (std::fabs(st->grain_graph_ground_height - g_height) < 1e-6f) &&
                             (std::fabs(st->grain_graph_ground_friction - params.ground_friction) < 1e-6f) &&
                             (std::fabs(st->grain_graph_margin - params.collision_margin) < 1e-6f) &&
                             (std::fabs(st->grain_graph_static_thresh - params.static_threshold) < 1e-6f) &&
                             (std::fabs(st->grain_graph_dyn_scale - params.dynamic_scale) < 1e-6f) &&
                             (st->grain_graph_pos_a == st->sg_pos_a.ptr) &&
                             (st->grain_graph_pos_b == st->sg_pos_b.ptr);
        const int32_t pair_iters = (grain_iters / 2) * 2;
        if (!g_match) {
          if (st->grain_graph_exec) {
            cudaGraphExecDestroy(st->grain_graph_exec);
            st->grain_graph_exec = nullptr;
          }
          cudaGraph_t raw_gg = nullptr;
          if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            DeformableCudaVec3 *ga = st->sg_pos_a.ptr;
            DeformableCudaVec3 *gb = st->sg_pos_b.ptr;
            for (int32_t it = 0; it < pair_iters; ++it) {
              kernel_xpbd_grain_sand<<<grid_g, block, 0, stream>>>(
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
                  (it == pair_iters - 1) ? st->contact_counter.ptr : nullptr);
              std::swap(ga, gb);
            }
            if (cudaStreamEndCapture(stream, &raw_gg) == cudaSuccess && raw_gg != nullptr) {
              if (cudaGraphInstantiate(&st->grain_graph_exec, raw_gg, nullptr, nullptr, 0) ==
                  cudaSuccess)
              {
                st->grain_graph_G = G;
                st->grain_graph_iters = grain_iters;
                st->grain_graph_mask = g_table_mask;
                st->grain_graph_ground_plane = g_plane;
                st->grain_graph_h = h;
                st->grain_graph_inv_cell = inv_g_cell;
                st->grain_graph_ground_height = g_height;
                st->grain_graph_ground_friction = params.ground_friction;
                st->grain_graph_margin = params.collision_margin;
                st->grain_graph_static_thresh = params.static_threshold;
                st->grain_graph_dyn_scale = params.dynamic_scale;
                st->grain_graph_pos_a = st->sg_pos_a.ptr;
                st->grain_graph_pos_b = st->sg_pos_b.ptr;
              }
              cudaGraphDestroy(raw_gg);
            }
          }
        }
        if (st->grain_graph_exec != nullptr) {
          cudaGraphLaunch(st->grain_graph_exec, stream);
          /* Even number of swaps leaves final output in st->sg_pos_a.ptr! */
          cur_sg_pos = st->sg_pos_a.ptr;
          nxt_sg_pos = st->sg_pos_b.ptr;
          if (grain_iters > pair_iters) {
            kernel_xpbd_grain_sand<<<grid_g, block, 0, stream>>>(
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
                is_last_substep ? st->contact_counter.ptr : nullptr);
            std::swap(cur_sg_pos, nxt_sg_pos);
          }
        }
        else {
          for (int32_t it = 0; it < grain_iters; ++it) {
            kernel_xpbd_grain_sand<<<grid_g, block, 0, stream>>>(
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
                (is_last_substep && it == grain_iters - 1) ? st->contact_counter.ptr : nullptr);
            std::swap(cur_sg_pos, nxt_sg_pos);
          }
        }
      }
      else {
        const int32_t loop_iters = (G > 0 && !has_xpbd_elastic) ? grain_iters : eff_iters;
        DeformableCudaParams p_no_ground = params;
        p_no_ground.ground_plane = 0;
        int32_t it_in_chunk = 0;
        for (int32_t it = 0; it < loop_iters; ++it) {
          if (has_xpbd_elastic) {
            if (st->xpbd_graph_exec != nullptr && st->xpbd_graph_chunk_iters == 1 && !use_chebyshev)
            {
              cudaGraphLaunch(st->xpbd_graph_exec, stream);
            }
            else {
              emit_one_elastic_iter(it_in_chunk);
            }
            ++it_in_chunk;
          }

          /* Exact Houdini pbd_sand.cl Grains with Mass Shock Propagation + Fused Ground Plane! */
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
                                                                         nullptr);
            std::swap(cur_sg_pos, nxt_sg_pos);
            if (num_metas > 0) {
              kernel_project_sorted_grains_colliders_ground<<<grid_g, block, 0, stream>>>(
                  G,
                  substep_t,
                  p_no_ground,
                  num_metas,
                  st->collider_metas.ptr,
                  st->bvh_nodes.ptr,
                  st->collider_tris.ptr,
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

          /* Interleaved Collisions. */
          const bool run_col =
              (col_passes > 0) &&
              ((((it + 1) * col_passes) / loop_iters) > ((it * col_passes) / loop_iters));
          if (run_col) {
            run_avbd_dual_ascent();
            run_interleaved_collision(is_last_substep, 1);
            it_in_chunk = 0;
          }
        }
      }

      /* Scatter grains back to main arrays & run coupled grain-vs-cloth pass if both active. */
      if (grain_sorted) {
        kernel_grain_scatter_back<<<grid_g, block, 0, stream>>>(G,
                                                                st->sg_orig_idx.ptr,
                                                                cur_sg_pos,
                                                                st->sg_in_contact.ptr,
                                                                st->pos.ptr,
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
                st->pos.ptr,
                st->prev_pos.ptr,
                st->rest_pos.ptr,
                d_solve_im,
                st->radius.ptr,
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
                N, d_solve_im, st->pos.ptr, st->dx_accum.ptr, st->max_pen_accum.ptr);
          }
        }
      }

      /* 5. Houdini Jacobi Smoothing Loop + Post-Collision Zero-Clipping Polish!
       *    For AVBD vertex solves, skip redundant XPBD Jacobi distance/bilateral sweeps while
       *    running the full post_col_passes PT+EE multi-layer anti-penetration polish! */
      const int32_t eff_smooth_iters = (is_avbd && has_avbd_verts) ? post_col_passes :
                                                                     smooth_iters;
      const int32_t eff_post_col = post_col_passes;
      if (has_xpbd_elastic && eff_smooth_iters > 0) {
        for (int32_t si = 0; si < eff_smooth_iters; ++si) {
          const bool run_avbd_tet_polish = (is_avbd && TET > 0 && E == 0);
          if (!(is_avbd && has_avbd_verts) || run_avbd_tet_polish) {
            if (E > 0 && !run_avbd_tet_polish) {
              kernel_xpbd_distance_color<true><<<grid_e, block, 0, stream>>>(0,
                                                                             E,
                                                                             h,
                                                                             st->xpbd_edges.ptr,
                                                                             st->L_edge.ptr,
                                                                             st->pos.ptr,
                                                                             st->prev_pos.ptr,
                                                                             d_solve_im,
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
                  st->pos.ptr,
                  st->prev_pos.ptr,
                  d_solve_im,
                  st->dx_accum.ptr);
            }
            if (C_NUM > 0 && !run_avbd_tet_polish) {
              const int32_t grid_c = (C_NUM + block - 1) / block;
              kernel_xpbd_bilateral_color<true><<<grid_c, block, 0, stream>>>(
                  0,
                  C_NUM,
                  h,
                  st->d_substep_t.ptr,
                  st->xpbd_cons_color_indices.ptr,
                  st->constraints.ptr,
                  st->L_cons.ptr,
                  st->pos.ptr,
                  st->prev_pos.ptr,
                  d_solve_im,
                  st->dx_accum.ptr);
            }
            kernel_xpbd_apply_jacobi_dP<<<grid_n, block, 0, stream>>>(
                N, d_solve_im, st->pos.ptr, st->dx_accum.ptr);
          }

          const bool run_post_col =
              (eff_post_col > 0) &&
              ((((si + 1) * eff_post_col) / eff_smooth_iters) >
               ((si * eff_post_col) / eff_smooth_iters));
          if (run_post_col) {
            const bool is_final_pass = (si == eff_smooth_iters - 1);
            if (use_tri_grid || use_edge_grid) {
              run_compact_contact_pass(substep_t,
                                       is_final_pass ? 2 : 1,
                                       is_final_pass || (si == eff_smooth_iters - 2),
                                       is_last_substep && is_final_pass);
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
                    st->pos.ptr,
                    st->prev_pos.ptr,
                    st->rest_pos.ptr,
                    d_solve_im,
                    st->radius.ptr,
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
                    N, d_solve_im, st->pos.ptr, st->dx_accum.ptr, st->max_pen_accum.ptr);
              }
              /* Final stretch polish after the last post-collision pass so self-collision never
               * leaves single vertices over-stretched going into velocity update (calc_v)! */
              if (is_final_pass && E > 0) {
                kernel_xpbd_distance_color<true><<<grid_e, block, 0, stream>>>(
                    0,
                    E,
                    h,
                    st->xpbd_edges.ptr,
                    st->L_edge.ptr,
                    st->pos.ptr,
                    st->prev_pos.ptr,
                    d_solve_im,
                    st->dx_accum.ptr);
                kernel_xpbd_apply_jacobi_dP<<<grid_n, block, 0, stream>>>(
                    N, d_solve_im, st->pos.ptr, st->dx_accum.ptr);
              }
            }
            if (has_colliders_or_ground) {
              kernel_project_colliders_and_ground<<<grid_n, block, 0, stream>>>(
                  N,
                  substep_t,
                  params,
                  num_metas,
                  st->collider_metas.ptr,
                  st->bvh_nodes.ptr,
                  st->collider_tris.ptr,
                  sdf_ptr,
                  st->pos.ptr,
                  st->prev_pos.ptr,
                  d_solve_im,
                  st->radius.ptr,
                  st->friction_static.ptr,
                  st->friction_dynamic.ptr,
                  st->collider_inside_mask.ptr,
                  st->in_contact.ptr,
                  (is_last_substep && is_final_pass) ? st->contact_counter.ptr : nullptr,
                  inv_h,
                  num_rbd_bodies,
                  d_rbd_wrenches);
              /* Final post-vertex cloth-triangle interior push-out ensures ZERO horn piercing
               * remains at substep end! */
              if (is_final_pass && T > 0 && num_metas > 0) {
                kernel_project_cloth_tris_vs_colliders<<<grid_t, block, 0, stream>>>(
                    T,
                    substep_t,
                    params,
                    num_metas,
                    st->collider_metas.ptr,
                    st->bvh_nodes.ptr,
                    st->collider_tris.ptr,
                    sdf_ptr,
                    st->tris.ptr,
                    st->pos.ptr,
                    st->prev_pos.ptr,
                    d_solve_im,
                    st->radius.ptr,
                    st->dx_accum.ptr,
                    st->max_pen_accum.ptr,
                    st->in_contact.ptr,
                    nullptr);
                kernel_xpbd_apply_contact_dx<<<grid_n, block, 0, stream>>>(
                    N, d_solve_im, st->pos.ptr, st->dx_accum.ptr, st->max_pen_accum.ptr);
                kernel_project_colliders_and_ground<<<grid_n, block, 0, stream>>>(
                    N,
                    substep_t,
                    params,
                    num_metas,
                    st->collider_metas.ptr,
                    st->bvh_nodes.ptr,
                    st->collider_tris.ptr,
                    sdf_ptr,
                    st->pos.ptr,
                    st->prev_pos.ptr,
                    d_solve_im,
                    st->radius.ptr,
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
        kernel_project_colliders_and_ground<<<grid_n, block, 0, stream>>>(
            N,
            substep_t,
            params,
            num_metas,
            st->collider_metas.ptr,
            st->bvh_nodes.ptr,
            st->collider_tris.ptr,
            sdf_ptr,
            st->pos.ptr,
            st->prev_pos.ptr,
            d_solve_im,
            st->radius.ptr,
            st->friction_static.ptr,
            st->friction_dynamic.ptr,
            st->collider_inside_mask.ptr,
            st->in_contact.ptr,
            is_last_substep ? st->contact_counter.ptr : nullptr,
            inv_h,
            num_rbd_bodies,
            d_rbd_wrenches);
      }

      /* 6. Velocity Update: BDF2 for XPBD (matching BDF2 integrate), BDF1 for AVBD (matching
       *    1st-order Symplectic Euler kernel_avbd_integrate -- prevents 2x BDF1/BDF2 oscillation gain!). */
      DeformableCudaParams p_calc_v = params;
      if (is_avbd) {
        p_calc_v.second_order_integration = 0;
      }
      kernel_xpbd_calc_v<<<grid_n, block, 0, stream>>>(N,
                                                       h,
                                                       sub_counter,
                                                       p_calc_v,
                                                       st->pos.ptr,
                                                       st->prev_pos.ptr,
                                                       st->plast_pos.ptr,
                                                       st->vel.ptr,
                                                       st->prev_vel.ptr,
                                                       st->inv_mass.ptr,
                                                       st->in_contact.ptr,
                                                       st->is_grain_flag.ptr,
                                                       st->fallback.ptr);
    }
  }

  /* 8. Compute diagnostic strain & stress attributes ONLY when plasticity/tearing needs them! */
  const bool dl_strain = (T > 0 && view.need_strain_stress);
  if (dl_strain) {
    st->strain.zero(N, stream);
    st->stress.zero(N, stream);
    kernel_compute_strain<<<grid_t, block, 0, stream>>>(
        T, st->tris.ptr, st->pos.ptr, st->strain.ptr, st->stress.ptr);
  }
  cudaEventRecord(st->ev_kernel_end, stream);

  /* Download updated simulation state via pinned DMA buffers on st->stream. */
  const bool use_pinned = st->h_pos.ensure(N) && st->h_vel.ensure(N) &&
                          (!dl_strain || (st->h_strain.ensure(N) && st->h_stress.ensure(N)));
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
      if (view.num_constraints > 0 && view.constraints != nullptr) {
        cudaMemcpyAsync(const_cast<DeformableCudaConstraint *>(view.constraints),
                        st->constraints.ptr,
                        size_t(view.num_constraints) * sizeof(DeformableCudaConstraint),
                        cudaMemcpyDeviceToHost,
                        stream);
      }
    }
    cudaMemcpyAsync(
        &total_contacts, st->contact_counter.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaEventRecord(st->ev_end, stream);
    cudaEventSynchronize(st->ev_end);
    std::memcpy(view.pos, st->h_pos.ptr, N * sizeof(DeformableCudaVec3));
    std::memcpy(view.vel, st->h_vel.ptr, N * sizeof(DeformableCudaVec3));
    if (dl_strain) {
      std::memcpy(view.strain, st->h_strain.ptr, N * sizeof(float));
      std::memcpy(view.stress, st->h_stress.ptr, N * sizeof(float));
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
    int32_t ee_cnt = 0, ov_cnt = 0;
    if (use_edge_grid && st->ee_pair_count.ptr) {
      cudaMemcpy(&ee_cnt, st->ee_pair_count.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost);
    }
    if (use_tri_grid && st->t_overflow_count.ptr) {
      cudaMemcpy(&ov_cnt, st->t_overflow_count.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost);
    }
    fprintf(stderr,
            "[VELLUM_DETAIL] eng=%d N=%d T=%d E=%d col_pts=%d cell=%.4f ee_pairs=%d tri_ov=%d | "
            "build=%.2fms elas=%.2fms rig_v=%.2fms rig_tri=%.2fms col_pts=%.2fms pt=%.2fms ee=%.2fms\n",
            params.engine_mode,
            N,
            T,
            E,
            num_col_pts,
            tri_cell_size,
            ee_cnt,
            ov_cnt,
            ms_build,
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
