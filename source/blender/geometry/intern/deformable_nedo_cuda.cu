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
    const size_t alloc_count = std::max(new_count, new_count + (new_count >> 2));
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

struct DeformableNedoCudaResidentState {
  NedoGpuWeights weights;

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
  NedoCudaBuf<uint8_t> self_collide_flag;
  NedoCudaBuf<uint8_t> is_grain_flag;
  NedoCudaBuf<int32_t> grain_indices;

  /* Solver working buffers. */
  NedoCudaBuf<uint8_t> pinned;
  NedoCudaBuf<DeformableCudaVec3> pin_target_prev;
  NedoCudaBuf<DeformableCudaVec3> pin_target_curr;
  NedoCudaBuf<DeformableCudaVec3> pin_target_sub;
  NedoCudaBuf<DeformableCudaVec3> x_prev;
  NedoCudaBuf<DeformableCudaVec3> x_inert;
  NedoCudaBuf<DeformableCudaVec3> x_cand;
  NedoCudaBuf<DeformableCudaVec3> x_prop;
  NedoCudaBuf<DeformableCudaVec3> ref_pos;
  NedoCudaBuf<DeformableCudaVec3> grad_bl;
  NedoCudaBuf<DeformableCudaVec3> raw_grad_nedo;
  NedoCudaBuf<DeformableCudaVec3> direction;
  NedoCudaBuf<DeformableCudaVec3> dat_disp;
  NedoCudaBuf<float> dat_frac;

  /* Persistent NeDO history (in NeDO Y-up frame). */
  NedoCudaBuf<DeformableCudaVec3> last_grad;
  NedoCudaBuf<DeformableCudaVec3> last_update;
  NedoCudaBuf<float> log_scale; /* [3] */

  /* GNN intermediate activations & reductions. */
  NedoCudaBuf<__half> H0;         /* [N * 96] */
  NedoCudaBuf<__half> V;          /* [N * 96] */
  NedoCudaBuf<double> pool_accum; /* [96] */
  NedoCudaBuf<NedoRmsStats> rms_stats;

  /* Mesh CSR graph & surface edges. */
  NedoCudaBuf<int32_t> row_ptr;
  NedoCudaBuf<int32_t> neighbors;
  NedoCudaBuf<float> inv_degree;
  NedoCudaBuf<int32_t> edge_v0;
  NedoCudaBuf<int32_t> edge_v1;

  /* Elastic elements & constraints. */
  NedoCudaBuf<DeformableCudaClothTri> tris;
  NedoCudaBuf<DeformableCudaHinge> hinges;
  NedoCudaBuf<DeformableCudaTet> tets;
  NedoCudaBuf<DeformableCudaBalloon> balloons;
  NedoCudaBuf<double> balloon_vol;
  NedoCudaBuf<DeformableCudaRod> rods;
  NedoCudaBuf<DeformableCudaConstraint> constraints;

  /* Colliders. */
  NedoCudaBuf<DeformableCudaColliderMeta> collider_metas;
  NedoCudaBuf<DeformableCudaColliderTri> collider_tris;
  NedoCudaBuf<DeformableCudaBvhNode> bvh_nodes;

  /* Spatial hash & VT/EE candidate pairs (64^3 1-cell-per-primitive lossless hash). */
  NedoCudaBuf<int32_t> cell_head;
  NedoCudaBuf<int32_t> entry_next;
  NedoCudaBuf<float> prim_max_ext; /* [2]: tri_ext, edge_ext */
  NedoCudaBuf<int2> vt_pairs;
  NedoCudaBuf<int32_t> vt_count;
  NedoCudaBuf<int2> ee_pairs;
  NedoCudaBuf<int32_t> ee_count;
  NedoCudaBuf<int32_t> contact_counter;
  NedoCudaBuf<int32_t> needs_refresh;
  int32_t *h_refresh = nullptr;

  int32_t num_verts = 0;
  int32_t num_edges = 0;
  bool initialized = false;
  bool snapshot_valid = false;
  bool use_wmma = false;
  float snapshot_qr = 0.0f;
  cudaStream_t stream = nullptr;
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_kernel_end = nullptr;
  cudaEvent_t ev_end = nullptr;

  DeformableNedoCudaResidentState()
  {
    int dev = 0;
    int cc_major = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess)
    {
      use_wmma = (cc_major >= 7);
    }
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_kernel_end);
    cudaEventCreate(&ev_end);
    cudaMallocHost(&h_refresh, sizeof(int32_t));
    if (h_refresh) {
      *h_refresh = 0;
    }
  }

  ~DeformableNedoCudaResidentState()
  {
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

static void launch_nedo_broadphase(DeformableNedoCudaResidentState *st,
                                   const int32_t n,
                                   const int32_t num_tris,
                                   const float query_radius,
                                   const DeformableCudaVec3 *d_ref_pos)
{
  cudaMemsetAsync(st->vt_count.ptr, 0, sizeof(int32_t), st->stream);
  cudaMemsetAsync(st->ee_count.ptr, 0, sizeof(int32_t), st->stream);
  cudaMemsetAsync(st->prim_max_ext.ptr, 0, 2 * sizeof(float), st->stream);

  if (num_tris > 0) {
    cudaMemsetAsync(st->cell_head.ptr, 0xFF, kHashSize * sizeof(int32_t), st->stream);
    const int b_tri = (num_tris + 255) / 256;
    kernel_nedo_max_tri_extent<<<b_tri, 256, 0, st->stream>>>(
        num_tris, st->tris.ptr, d_ref_pos, st->prim_max_ext.ptr);
    kernel_nedo_hash_insert_tris<<<b_tri, 256, 0, st->stream>>>(num_tris,
                                                                st->tris.ptr,
                                                                d_ref_pos,
                                                                query_radius,
                                                                st->prim_max_ext.ptr,
                                                                st->cell_head.ptr,
                                                                st->entry_next.ptr);
    const int b_v = (n + 255) / 256;
    kernel_nedo_query_vt_pairs<<<b_v, 256, 0, st->stream>>>(n,
                                                            d_ref_pos,
                                                            st->self_collide_flag.ptr,
                                                            st->tris.ptr,
                                                            st->row_ptr.ptr,
                                                            st->neighbors.ptr,
                                                            query_radius,
                                                            st->prim_max_ext.ptr,
                                                            st->cell_head.ptr,
                                                            st->entry_next.ptr,
                                                            st->vt_pairs.ptr,
                                                            st->vt_count.ptr);
  }

  if (st->num_edges > 0) {
    cudaMemsetAsync(st->cell_head.ptr, 0xFF, kHashSize * sizeof(int32_t), st->stream);
    const int b_e = (st->num_edges + 255) / 256;
    kernel_nedo_max_edge_extent<<<b_e, 256, 0, st->stream>>>(st->num_edges,
                                                             st->edge_v0.ptr,
                                                             st->edge_v1.ptr,
                                                             d_ref_pos,
                                                             st->prim_max_ext.ptr + 1);
    kernel_nedo_hash_insert_edges<<<b_e, 256, 0, st->stream>>>(st->num_edges,
                                                               st->edge_v0.ptr,
                                                               st->edge_v1.ptr,
                                                               d_ref_pos,
                                                               query_radius,
                                                               st->prim_max_ext.ptr + 1,
                                                               st->cell_head.ptr,
                                                               st->entry_next.ptr);
    kernel_nedo_query_ee_pairs<<<b_e, 256, 0, st->stream>>>(st->num_edges,
                                                            st->edge_v0.ptr,
                                                            st->edge_v1.ptr,
                                                            d_ref_pos,
                                                            st->self_collide_flag.ptr,
                                                            st->row_ptr.ptr,
                                                            st->neighbors.ptr,
                                                            query_radius,
                                                            st->prim_max_ext.ptr + 1,
                                                            st->cell_head.ptr,
                                                            st->entry_next.ptr,
                                                            st->ee_pairs.ptr,
                                                            st->ee_count.ptr);
  }
}

static bool nedo_read_needs_refresh(DeformableNedoCudaResidentState *st)
{
  if (!st->h_refresh) {
    int32_t flag = 0;
    cudaMemcpyAsync(&flag, st->needs_refresh.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, st->stream);
    cudaStreamSynchronize(st->stream);
    return flag != 0;
  }
  cudaMemcpyAsync(
      st->h_refresh, st->needs_refresh.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, st->stream);
  cudaStreamSynchronize(st->stream);
  return (*st->h_refresh) != 0;
}

static void launch_nedo_gnn_pass(DeformableNedoCudaResidentState *st,
                                 const int32_t n,
                                 const DeformableCudaVec3 *d_grad_in,
                                 const int32_t swizzle_z_up,
                                 const float max_log_scale,
                                 const int32_t clamp_max_log_scale)
{
  const int b_v256 = (n + 255) / 256;
  const int verts_per_block = st->use_wmma ? 64 : 16; /* 4 warps * (16 WMMA or 4 fallback) */
  const int b_warp = (n + verts_per_block - 1) / verts_per_block;

  kernel_nedo_rms_init<<<1, 128, 0, st->stream>>>(st->rms_stats.ptr, st->pool_accum.ptr);
  kernel_nedo_rms_pass1<<<b_v256, 256, 0, st->stream>>>(
      n, d_grad_in, st->pinned.ptr, swizzle_z_up, st->raw_grad_nedo.ptr, st->rms_stats.ptr);
  kernel_nedo_rms_pass2<<<b_v256, 256, 0, st->stream>>>(
      n, st->raw_grad_nedo.ptr, st->rms_stats.ptr);

  kernel_nedo_encode_96<<<b_warp, 128, 0, st->stream>>>(n,
                                                          st->raw_grad_nedo.ptr,
                                                          st->last_grad.ptr,
                                                          st->last_update.ptr,
                                                          st->pinned.ptr,
                                                          st->log_scale.ptr,
                                                          st->rms_stats.ptr,
                                                          st->weights.enc0_w_T.ptr,
                                                          st->weights.enc0_b.ptr,
                                                          st->weights.enc2_w_T.ptr,
                                                          st->weights.enc2_b.ptr,
                                                          st->weights.norm1_w.ptr,
                                                          st->weights.norm1_b.ptr,
                                                          st->weights.layer_norm_eps,
                                                          st->H0.ptr,
                                                          st->V.ptr);

  kernel_nedo_graph_mlp_dir_96<<<b_warp, 128, 0, st->stream>>>(n,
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
  if (need_upload) {
    /* Distinguish live tearing vertex splits (n >= old_n mid-simulation) from fresh resets:
     * NEVER reset learned `log_scale` or existing vertices' GNN history on tearing splits! */
    const bool preserve_history = (st->initialized && n >= st->num_verts &&
                                   params.sim_time > params.delta_time * 0.5f);
    const size_t old_n = preserve_history ? size_t(st->num_verts) : 0;

    bool ok = true;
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
    if (view.self_collide_flag) {
      ok &= st->self_collide_flag.upload(view.self_collide_flag, size_t(n), st->stream);
    }
    if (view.is_grain_flag) {
      ok &= st->is_grain_flag.upload(view.is_grain_flag, size_t(n), st->stream);
    }
    if (view.num_grains > 0 && view.grain_indices) {
      ok &= st->grain_indices.upload(view.grain_indices, size_t(view.num_grains), st->stream);
    }

    ok &= st->pinned.ensure(size_t(n));
    ok &= st->pin_target_prev.ensure(size_t(n));
    ok &= st->pin_target_curr.ensure(size_t(n));
    ok &= st->pin_target_sub.ensure(size_t(n));
    ok &= st->x_prev.ensure(size_t(n));
    ok &= st->x_inert.ensure(size_t(n));
    ok &= st->x_cand.ensure(size_t(n));
    ok &= st->x_prop.ensure(size_t(n));
    ok &= st->ref_pos.ensure(size_t(n));
    ok &= st->grad_bl.ensure(size_t(n));
    ok &= st->raw_grad_nedo.ensure(size_t(n));
    ok &= st->direction.ensure(size_t(n));
    ok &= st->dat_disp.ensure(size_t(n));
    ok &= st->dat_frac.ensure(size_t(n));

    if (preserve_history) {
      ok &= st->last_grad.resize_preserve(size_t(n), old_n, st->stream);
      ok &= st->last_update.resize_preserve(size_t(n), old_n, st->stream);
      ok &= st->log_scale.ensure(3);
    }
    else {
      ok &= st->last_grad.ensure(size_t(n));
      ok &= st->last_update.ensure(size_t(n));
      ok &= st->log_scale.ensure(3);
    }
    ok &= st->H0.ensure(size_t(n) * 96);
    ok &= st->V.ensure(size_t(n) * 96);
    ok &= st->pool_accum.ensure(96);
    ok &= st->rms_stats.ensure(1);

    ok &= st->row_ptr.upload(graph.row_ptr, size_t(n) + 1, st->stream);
    const int32_t nnz = (graph.row_ptr != nullptr) ? graph.row_ptr[n] : 0;
    ok &= st->neighbors.upload(graph.neighbors, size_t(nnz), st->stream);
    ok &= st->inv_degree.upload(graph.inv_degree, size_t(n), st->stream);
    st->num_edges = graph.num_edges;
    if (graph.num_edges > 0) {
      ok &= st->edge_v0.upload(graph.edge_v0, size_t(graph.num_edges), st->stream);
      ok &= st->edge_v1.upload(graph.edge_v1, size_t(graph.num_edges), st->stream);
    }

    if (view.num_tris > 0) {
      ok &= st->tris.upload(view.tris, size_t(view.num_tris), st->stream);
    }
    if (view.num_hinges > 0) {
      ok &= st->hinges.upload(view.hinges, size_t(view.num_hinges), st->stream);
    }
    if (view.num_tets > 0) {
      ok &= st->tets.upload(view.tets, size_t(view.num_tets), st->stream);
    }
    if (view.num_balloons > 0 && view.balloons) {
      ok &= st->balloons.upload(view.balloons, size_t(view.num_balloons), st->stream);
      ok &= st->balloon_vol.ensure(size_t(view.num_balloons));
    }
    if (view.num_rods > 0 && view.rods) {
      ok &= st->rods.upload(view.rods, size_t(view.num_rods), st->stream);
    }
    if (view.num_constraints > 0) {
      ok &= st->constraints.upload(view.constraints, size_t(view.num_constraints), st->stream);
    }

    ok &= st->cell_head.ensure(kHashSize);
    const size_t max_prims = std::max<size_t>(
        size_t(std::max({view.num_tris, st->num_edges, view.num_grains})), 1);
    ok &= st->entry_next.ensure(max_prims);
    ok &= st->prim_max_ext.ensure(2);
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

    /* Reset NeDO history ONLY on fresh init / frame 1 / shrink (preserve on live tear splits!). */
    if (!preserve_history) {
      cudaMemsetAsync(st->last_grad.ptr, 0, size_t(n) * sizeof(DeformableCudaVec3), st->stream);
      cudaMemsetAsync(st->last_update.ptr, 0, size_t(n) * sizeof(DeformableCudaVec3), st->stream);
      const float init_ls = std::log(std::max(weights.initial_scale, 1e-8f));
      const float h_ls[3] = {init_ls, init_ls, init_ls};
      st->log_scale.upload(h_ls, 3, st->stream);
    }

    st->num_verts = n;
    st->initialized = true;
    st->snapshot_valid = false;
  }
  else {
    if (view.tris_dirty && view.num_tris > 0) {
      st->tris.upload(view.tris, size_t(view.num_tris), st->stream);
      st->snapshot_valid = false;
    }
    if (view.hinges_dirty && view.num_hinges > 0) {
      st->hinges.upload(view.hinges, size_t(view.num_hinges), st->stream);
    }
    if (view.balloons_dirty && view.num_balloons > 0 && view.balloons) {
      st->balloons.upload(view.balloons, size_t(view.num_balloons), st->stream);
      st->balloon_vol.ensure(size_t(view.num_balloons));
    }
    if ((view.constraints_dirty || view.constraint_targets_dirty) && view.num_constraints > 0) {
      st->constraints.upload(view.constraints, size_t(view.num_constraints), st->stream);
    }
    if (view.damping_dirty && view.damping) {
      st->damping.upload(view.damping, size_t(n), st->stream);
    }
  }

  /* 3. Upload BVH colliders when dirty. */
  if (view.colliders_dirty || need_upload) {
    if (view.num_collider_metas > 0) {
      st->collider_metas.upload(
          view.collider_metas, size_t(view.num_collider_metas), st->stream);
    }
    if (view.num_collider_tris > 0) {
      st->collider_tris.upload(view.collider_tris, size_t(view.num_collider_tris), st->stream);
    }
    if (view.num_bvh_nodes > 0) {
      st->bvh_nodes.upload(view.bvh_nodes, size_t(view.num_bvh_nodes), st->stream);
    }
  }

  /* 4. Refresh pin masks & targets. */
  const int b_v = (n + 255) / 256;
  kernel_nedo_build_pins<<<b_v, 256, 0, st->stream>>>(
      n, st->inv_mass.ptr, st->pos.ptr, st->pinned.ptr, st->pin_target_prev.ptr,
      st->pin_target_curr.ptr);
  if (view.num_constraints > 0) {
    const int b_c = (view.num_constraints + 255) / 256;
    kernel_nedo_apply_pin_constraints<<<b_c, 256, 0, st->stream>>>(
        view.num_constraints,
        n,
        st->constraints.ptr,
        st->pinned.ptr,
        st->pin_target_prev.ptr,
        st->pin_target_curr.ptr);
  }

  /* 5. Substep & NeDO Neural Optimization Loop. */
  bool has_animated_collider = false;
  for (int32_t ci = 0; ci < view.num_collider_metas; ++ci) {
    if (view.collider_metas[ci].is_static == 0) {
      has_animated_collider = true;
      break;
    }
  }
  const float target_dt = 1.0f / 96.0f;
  const int32_t min_substeps = std::max(
      1, std::min(4, int32_t(std::ceil(params.delta_time / target_dt))));
  const int32_t substeps = std::max(params.substeps, min_substeps);
  const float h = params.delta_time / float(substeps);
  const float inv_h = 1.0f / std::max(h, 1e-7f);
  const float inv_h2 = inv_h * inv_h;
  const int32_t iters = std::clamp(params.nedo_iterations, 1, 64);
  const bool use_dat = (params.nedo_enable_dat != 0);
  const bool use_self_col = (params.enable_self_collision != 0 && view.num_tris > 0);
  const bool use_grains = (params.enable_self_collision != 0 && view.num_grains > 0 &&
                           view.grain_indices != nullptr);
  const float eff_qr = std::clamp(params.nedo_query_radius, 0.015f, 0.025f);
  const float dat_gamma = std::clamp(params.nedo_dat_gamma, 0.1f, 0.99f);
  const float grain_step_cap = (use_grains && view.max_grain_radius > 0.0f) ?
                                   std::max(0.50f * view.max_grain_radius, 0.005f) :
                                   1e9f;
  const float trust_radius = std::min(0.5f * dat_gamma * eff_qr, grain_step_cap);
  const float max_log_scale = std::log(trust_radius);
  const float inv_grain_cell = 1.0f / std::max(view.grain_cell_size, 0.01f);
  const float friction_eps = 0.01f * h;
  /* Compute mass-invariant balloon scaling so ultra-light thin-membrane balloons (e.g., 2.6g
   * Blender Density=0.18 * 0.005m thickness) have the exact same P*A/(m*g) & membrane compliance
   * ratio as XPBD/AVBD instead of turning into rigid shells! */
  float bal_mass_scale = 0.0f;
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
    bal_mass_scale = float(std::clamp(avg_bal_mass / 0.50, 1e-5, 100.0));
  }
  const float mass_scale_cloth = (bal_mass_scale > 0.0f) ? bal_mass_scale : 1.0f;
  const float k_body = std::clamp(params.contact_stiffness * 0.04f, 1000.0f, 2500.0f) *
                       mass_scale_cloth;
  const float k_cloth = std::clamp(params.contact_stiffness * 0.015f, 300.0f, 800.0f) *
                        mass_scale_cloth;
  /* Scale Vellum's clamped mu (~2222) / lam (~5185) into NeDO's trained 10-20 / 20-40 N/m range,
   * and mildly condition ultra-dense (>6k) meshes so 8-iter neural solves stay strictly non-oscillatory. */
  const float res_cond = (n > 6000) ? std::sqrt(6000.0f / float(n)) : 1.0f;
  /* Balloons use a soft rubber membrane scale so they visibly indent & wrap around obstacles. */
  const float cloth_stiff_scale = (view.num_balloons > 0) ? 0.0022f : (0.010f * res_cond);
  const int32_t absorb_col_catapult = (has_animated_collider || use_grains) ? 1 : 0;
  /* Match XPBD/AVBD & official NeDO (`damping_rate = 0`): never inject hidden artificial velocity
   * damping that slows free-fall gravity relative to other solvers! */
  const float min_base_damping = 0.0f;

  cudaMemsetAsync(st->contact_counter.ptr, 0, sizeof(int32_t), st->stream);

  const int b_tri = (view.num_tris > 0) ? ((view.num_tris + 255) / 256) : 0;
  const int b_hg = (view.num_hinges > 0) ? ((view.num_hinges + 255) / 256) : 0;
  const int b_tet = (view.num_tets > 0) ? ((view.num_tets + 255) / 256) : 0;
  const int b_rod = (view.num_rods > 0) ? ((view.num_rods + 255) / 256) : 0;
  const int b_con = (view.num_constraints > 0) ? ((view.num_constraints + 255) / 256) : 0;
  const int b_gr = (view.num_grains > 0) ? ((view.num_grains + 255) / 256) : 0;
  /* Grid-stride pair kernels process ALL pairs up to kMaxVtPairs/kMaxEePairs cleanly. */
  const int pair_grid = 512;

  const bool prof_enabled = (std::getenv("VELLUM_PROFILE") != nullptr);
  enum ProfCat { PROF_BP = 0, PROF_FEM = 1, PROF_GNN = 2, PROF_COL = 3, PROF_DAT = 4, PROF_NUM = 5 };
  struct ProfSpan {
    ProfCat cat;
    cudaEvent_t a;
    cudaEvent_t b;
  };
  std::vector<ProfSpan> prof_spans;
  if (prof_enabled) {
    prof_spans.reserve(size_t(substeps) * size_t(iters) * 5 + 16);
  }
  auto prof_begin = [&](cudaEvent_t &ev_a) {
    if (prof_enabled) {
      cudaEventCreate(&ev_a);
      cudaEventRecord(ev_a, st->stream);
    }
  };
  auto prof_end = [&](const ProfCat cat, cudaEvent_t ev_a) {
    if (prof_enabled) {
      cudaEvent_t ev_b = nullptr;
      cudaEventCreate(&ev_b);
      cudaEventRecord(ev_b, st->stream);
      prof_spans.push_back({cat, ev_a, ev_b});
    }
  };

  for (int32_t s = 0; s < substeps; ++s) {
    const float t_sub = float(s + 1) / float(substeps);
    const float inv_substeps = 1.0f / float(substeps);

    /* 5a. Adaptive predictor (writes target into x_prop so x_prev stays clean for DAT). */
    kernel_nedo_predict<<<b_v, 256, 0, st->stream>>>(n,
                                                     st->pos.ptr,
                                                     st->vel.ptr,
                                                     st->prev_vel.ptr,
                                                     view.damping ? st->damping.ptr : nullptr,
                                                     st->pinned.ptr,
                                                     st->pin_target_prev.ptr,
                                                     st->pin_target_curr.ptr,
                                                     h,
                                                     t_sub,
                                                     params.global_damping,
                                                     min_base_damping,
                                                     params.air_resistance,
                                                     params.wind_velocity,
                                                     params.gravity,
                                                     st->x_prev.ptr,
                                                     st->x_inert.ptr,
                                                     st->x_prop.ptr,
                                                     st->pin_target_sub.ptr);

    /* Keep predicted target outside collider surface (do NOT alter x_prev before DAT!). */
    if (view.num_collider_metas > 0 || params.ground_plane != 0) {
      kernel_nedo_project_colliders<<<b_v, 256, 0, st->stream>>>(
          n,
          st->pinned.ptr,
          view.is_grain_flag ? st->is_grain_flag.ptr : nullptr,
          st->inv_mass.ptr,
          view.radius ? st->radius.ptr : nullptr,
          view.friction_static ? st->friction_static.ptr : nullptr,
          view.friction_dynamic ? st->friction_dynamic.ptr : nullptr,
          st->x_inert.ptr,
          st->x_prev.ptr,
          st->x_prop.ptr,
          view.num_collider_metas,
          st->collider_metas.ptr,
          st->bvh_nodes.ptr,
          st->collider_tris.ptr,
          t_sub,
          inv_substeps,
          params.gravity,
          h * h,
          k_body,
          params.collision_margin,
          params.ground_plane,
          params.ground_height,
          params.ground_friction,
          params.static_threshold,
          params.dynamic_scale,
          0,
          0);
    }

    /* Official NeDO prepare() with `reuse_contacts = True`: reuse certified collision snapshot
     * across substeps (refreshing automatically whenever any vertex reaches `trust_radius`),
     * start `x_cand = x_prev`, and DAT-project `x_cand -> x_prop` (target) in up to 8 passes! */
    if (use_dat && use_self_col) {
      cudaEvent_t ev_bp = nullptr;
      prof_begin(ev_bp);
      cudaMemcpyAsync(st->x_cand.ptr,
                      st->x_prev.ptr,
                      size_t(n) * sizeof(DeformableCudaVec3),
                      cudaMemcpyDeviceToDevice,
                      st->stream);
      if (!st->snapshot_valid || std::fabs(st->snapshot_qr - eff_qr) > 1e-6f) {
        cudaMemcpyAsync(st->ref_pos.ptr,
                        st->x_prev.ptr,
                        size_t(n) * sizeof(DeformableCudaVec3),
                        cudaMemcpyDeviceToDevice,
                        st->stream);
        launch_nedo_broadphase(st, n, view.num_tris, eff_qr, st->ref_pos.ptr);
        st->snapshot_valid = true;
        st->snapshot_qr = eff_qr;
      }

      for (int32_t dp = 0; dp < 3; ++dp) {
        kernel_nedo_dat_init<<<b_v, 256, 0, st->stream>>>(n,
                                                          st->x_cand.ptr,
                                                          st->x_prop.ptr,
                                                          st->dat_disp.ptr,
                                                          st->dat_frac.ptr,
                                                          st->needs_refresh.ptr);
        kernel_nedo_dat_vt<<<pair_grid, 256, 0, st->stream>>>(st->vt_count.ptr,
                                                              st->vt_pairs.ptr,
                                                              st->tris.ptr,
                                                              st->x_cand.ptr,
                                                              st->dat_disp.ptr,
                                                              dat_gamma,
                                                              st->dat_frac.ptr);
        if (st->num_edges > 0) {
          kernel_nedo_dat_ee<<<pair_grid, 256, 0, st->stream>>>(st->ee_count.ptr,
                                                                st->ee_pairs.ptr,
                                                                st->edge_v0.ptr,
                                                                st->edge_v1.ptr,
                                                                st->x_cand.ptr,
                                                                st->dat_disp.ptr,
                                                                dat_gamma,
                                                                st->dat_frac.ptr);
        }
        kernel_nedo_dat_apply_only<<<b_v, 256, 0, st->stream>>>(n,
                                                                st->pinned.ptr,
                                                                st->ref_pos.ptr,
                                                                st->x_prop.ptr,
                                                                st->dat_disp.ptr,
                                                                st->dat_frac.ptr,
                                                                trust_radius,
                                                                st->x_cand.ptr,
                                                                st->needs_refresh.ptr);
      }
      prof_end(PROF_BP, ev_bp);
    }
    else {
      st->snapshot_valid = false;
      cudaMemcpyAsync(st->x_cand.ptr,
                      st->x_prop.ptr,
                      size_t(n) * sizeof(DeformableCudaVec3),
                      cudaMemcpyDeviceToDevice,
                      st->stream);
      if (use_self_col || use_dat) {
        cudaMemcpyAsync(st->ref_pos.ptr,
                        st->x_cand.ptr,
                        size_t(n) * sizeof(DeformableCudaVec3),
                        cudaMemcpyDeviceToDevice,
                        st->stream);
        if (use_self_col) {
          launch_nedo_broadphase(st, n, view.num_tris, eff_qr, st->ref_pos.ptr);
        }
        else {
          cudaMemsetAsync(st->vt_count.ptr, 0, sizeof(int32_t), st->stream);
          cudaMemsetAsync(st->ee_count.ptr, 0, sizeof(int32_t), st->stream);
        }
      }
    }

    /* 5b. NeDO Neural Optimization Iterations. */
    for (int32_t it = 0; it < iters; ++it) {
      const int32_t count_c = (s == substeps - 1 && it == iters - 1) ? 1 : 0;

      cudaEvent_t ev_fem = nullptr;
      prof_begin(ev_fem);
      /* Vertex inertia + gravity + wind/turbulence + ground + BVH collider contact/friction gradients. */
      kernel_nedo_grad_vertex<<<b_v, 256, 0, st->stream>>>(
          n,
          st->x_cand.ptr,
          st->x_inert.ptr,
          st->x_prev.ptr,
          st->inv_mass.ptr,
          view.radius ? st->radius.ptr : nullptr,
          view.friction_static ? st->friction_static.ptr : nullptr,
          st->pinned.ptr,
          view.is_grain_flag ? st->is_grain_flag.ptr : nullptr,
          inv_h2,
          inv_h,
          params.sim_time + float(s) * h,
          t_sub,
          inv_substeps,
          friction_eps,
          k_body,
          params.collision_margin,
          params.ground_plane,
          params.ground_height,
          params.ground_friction,
          params.static_threshold,
          params.dynamic_scale,
          params.gravity,
          params.wind_velocity,
          params.air_drag,
          params.air_resistance,
          params.turbulence_strength,
          params.turbulence_scale,
          params.turbulence_speed,
          params.custom_force,
          view.num_collider_metas,
          st->collider_metas.ptr,
          st->bvh_nodes.ptr,
          st->collider_tris.ptr,
          count_c,
          st->contact_counter.ptr,
          st->grad_bl.ptr);

      /* Cloth 2D Neo-Hookean stretching gradient. */
      if (b_tri > 0) {
        kernel_nedo_grad_cloth_stretch<<<b_tri, 256, 0, st->stream>>>(view.num_tris,
                                                                      st->tris.ptr,
                                                                      st->x_cand.ptr,
                                                                      cloth_stiff_scale,
                                                                      mass_scale_cloth,
                                                                      st->grad_bl.ptr);
      }

      /* Dihedral bending gradient. */
      if (b_hg > 0) {
        kernel_nedo_grad_hinge_bend<<<b_hg, 256, 0, st->stream>>>(
            view.num_hinges, st->hinges.ptr, st->x_cand.ptr, bal_mass_scale, st->grad_bl.ptr);
      }

      /* Tetrahedral Stable Neo-Hookean elasticity gradient. */
      if (b_tet > 0) {
        kernel_nedo_grad_tet_snh<<<b_tet, 256, 0, st->stream>>>(
            view.num_tets, st->tets.ptr, st->x_cand.ptr, st->grad_bl.ptr);
      }

      /* Balloon closed-cavity volume overpressure gradient. */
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

      /* Hair / strand rod stretch + 3-point midpoint bend + cylinder aero wind drag gradient. */
      if (b_rod > 0) {
        kernel_nedo_grad_rods<<<b_rod, 256, 0, st->stream>>>(
            view.num_rods,
            n,
            st->rods.ptr,
            st->x_cand.ptr,
            st->x_prev.ptr,
            view.radius ? st->radius.ptr : nullptr,
            inv_h,
            params.wind_velocity,
            params.air_drag,
            params.air_resistance,
            st->grad_bl.ptr);
      }

      /* Bilateral constraints gradient. */
      if (b_con > 0) {
        kernel_nedo_grad_constraints<<<b_con, 256, 0, st->stream>>>(
            view.num_constraints, n, st->constraints.ptr, st->x_cand.ptr, t_sub, st->grad_bl.ptr);
      }

      /* Granular sphere-sphere contact, Coulomb friction, & cohesion gradient (64^3 hash). */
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
            st->inv_mass.ptr,
            view.radius ? st->radius.ptr : nullptr,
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

      /* Self-collision VT & EE cubic contact + friction gradients (every 2nd iter + final iter). */
      const bool run_self_iter = ((it & 1) == 0) || (it + 1 == iters);
      if (use_self_col && run_self_iter) {
        kernel_nedo_grad_self_vt<<<pair_grid, 256, 0, st->stream>>>(
            st->vt_count.ptr,
            st->vt_pairs.ptr,
            st->tris.ptr,
            st->x_cand.ptr,
            st->x_prev.ptr,
            view.radius ? st->radius.ptr : nullptr,
            view.friction_static ? st->friction_static.ptr : nullptr,
            k_cloth,
            params.collision_margin,
            friction_eps,
            count_c,
            st->contact_counter.ptr,
            st->grad_bl.ptr);
        if (st->num_edges > 0) {
          kernel_nedo_grad_self_ee<<<pair_grid, 256, 0, st->stream>>>(
              st->ee_count.ptr,
              st->ee_pairs.ptr,
              st->edge_v0.ptr,
              st->edge_v1.ptr,
              st->x_cand.ptr,
              st->x_prev.ptr,
              view.radius ? st->radius.ptr : nullptr,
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

      /* GNN forward pass (with Blender Z-up -> NeDO Y-up swizzle). */
      cudaEvent_t ev_gnn = nullptr;
      prof_begin(ev_gnn);
      launch_nedo_gnn_pass(st, n, st->grad_bl.ptr, 1, max_log_scale, use_dat ? 1 : 0);

      /* Propose new positions in Blender Z-up (with NeDO Y-up -> Blender Z-up swizzle). */
      kernel_nedo_propose_positions<<<b_v, 256, 0, st->stream>>>(n,
                                                                 st->x_cand.ptr,
                                                                 st->direction.ptr,
                                                                 st->log_scale.ptr,
                                                                 st->pinned.ptr,
                                                                 st->pin_target_sub.ptr,
                                                                 st->x_prop.ptr);
      prof_end(PROF_GNN, ev_gnn);

      /* Keep proposed positions outside rigid collider surface BEFORE DAT (do NOT alter x_prev!). */
      cudaEvent_t ev_col = nullptr;
      prof_begin(ev_col);
      if (view.num_collider_metas > 0 || params.ground_plane != 0) {
        kernel_nedo_project_colliders<<<b_v, 256, 0, st->stream>>>(
            n,
            st->pinned.ptr,
            view.is_grain_flag ? st->is_grain_flag.ptr : nullptr,
            st->inv_mass.ptr,
            view.radius ? st->radius.ptr : nullptr,
            view.friction_static ? st->friction_static.ptr : nullptr,
            view.friction_dynamic ? st->friction_dynamic.ptr : nullptr,
            st->x_inert.ptr,
            st->x_prev.ptr,
            st->x_prop.ptr,
            view.num_collider_metas,
            st->collider_metas.ptr,
            st->bvh_nodes.ptr,
            st->collider_tris.ptr,
            t_sub,
            inv_substeps,
            params.gravity,
            h * h,
            k_body,
            params.collision_margin,
            params.ground_plane,
            params.ground_height,
            params.ground_friction,
            params.static_threshold,
            params.dynamic_scale,
            0,
            0);
      }
      prof_end(PROF_COL, ev_col);

      /* Optional DAT (Divide and Truncate) separating-plane truncation (grid-stride). */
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
          if (st->num_edges > 0) {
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

      /* Accept update (+ trust-region ball clamp + exact post-projection NeDO history update). */
      kernel_nedo_accept_update<<<b_v, 256, 0, st->stream>>>(n,
                                                             st->pinned.ptr,
                                                             st->raw_grad_nedo.ptr,
                                                             st->ref_pos.ptr,
                                                             st->x_prop.ptr,
                                                             st->dat_disp.ptr,
                                                             st->dat_frac.ptr,
                                                             use_dat ? 1 : 0,
                                                             trust_radius,
                                                             st->x_cand.ptr,
                                                             st->last_grad.ptr,
                                                             st->last_update.ptr,
                                                             st->needs_refresh.ptr);
      prof_end(PROF_DAT, ev_dat);

      /* Async broadphase refresh at most once per substep (zero mid-loop GPU-CPU sync). */
    }
    if (use_dat && use_self_col && s + 1 < substeps) {
      st->snapshot_valid = false;
    }

    /* Post-GNN granular stacking polish (12 Jacobi passes build crisp conical sand mounds). */
    if (use_grains && b_gr > 0) {
      for (int gp = 0; gp < 12; ++gp) {
        cudaMemsetAsync(st->cell_head.ptr, 0xFF, kHashSize * sizeof(int32_t), st->stream);
        kernel_nedo_hash_insert_grains<<<b_gr, 256, 0, st->stream>>>(view.num_grains,
                                                                     st->grain_indices.ptr,
                                                                     st->x_cand.ptr,
                                                                     inv_grain_cell,
                                                                     st->cell_head.ptr,
                                                                     st->entry_next.ptr);
        cudaMemcpyAsync(st->x_prop.ptr,
                        st->x_cand.ptr,
                        size_t(n) * sizeof(DeformableCudaVec3),
                        cudaMemcpyDeviceToDevice,
                        st->stream);
        kernel_nedo_polish_grains<<<b_gr, 256, 0, st->stream>>>(
            view.num_grains,
            st->grain_indices.ptr,
            st->x_cand.ptr,
            st->x_prev.ptr,
            st->inv_mass.ptr,
            view.radius ? st->radius.ptr : nullptr,
            view.friction_static ? st->friction_static.ptr : nullptr,
            view.friction_dynamic ? st->friction_dynamic.ptr : nullptr,
            inv_grain_cell,
            params.collision_margin,
            params.ground_plane,
            params.ground_height,
            params.ground_friction,
            params.static_threshold,
            params.dynamic_scale,
            st->cell_head.ptr,
            st->entry_next.ptr,
            (gp == 11) ? 1 : 0,
            st->x_prop.ptr);
        cudaMemcpyAsync(st->x_cand.ptr,
                        st->x_prop.ptr,
                        size_t(n) * sizeof(DeformableCudaVec3),
                        cudaMemcpyDeviceToDevice,
                        st->stream);
      }
    }

    /* Final post-iteration rigid collider & ground safety clamp + exact XPBD Coulomb static
     * (stiction) & dynamic friction projection (stops softbody/cloth ice-skating cleanly!). */
    if (view.num_collider_metas > 0 || params.ground_plane != 0) {
      kernel_nedo_project_colliders<<<b_v, 256, 0, st->stream>>>(
          n,
          st->pinned.ptr,
          view.is_grain_flag ? st->is_grain_flag.ptr : nullptr,
          st->inv_mass.ptr,
          view.radius ? st->radius.ptr : nullptr,
          view.friction_static ? st->friction_static.ptr : nullptr,
          view.friction_dynamic ? st->friction_dynamic.ptr : nullptr,
          st->x_inert.ptr,
          st->x_prev.ptr,
          st->x_cand.ptr,
          view.num_collider_metas,
          st->collider_metas.ptr,
          st->bvh_nodes.ptr,
          st->collider_tris.ptr,
          t_sub,
          inv_substeps,
          params.gravity,
          h * h,
          k_body,
          params.collision_margin,
          params.ground_plane,
          params.ground_height,
          params.ground_friction,
          params.static_threshold,
          params.dynamic_scale,
          absorb_col_catapult,
          1);
    }

    /* 5c. Finish substep: update velocity and positions. */
    kernel_nedo_finish_substep<<<b_v, 256, 0, st->stream>>>(n,
                                                            st->x_cand.ptr,
                                                            st->x_prev.ptr,
                                                            inv_h,
                                                            params.max_velocity,
                                                            st->pos.ptr,
                                                            st->prev_pos.ptr,
                                                            st->vel.ptr,
                                                            st->prev_vel.ptr);
  }

  cudaEventRecord(st->ev_kernel_end, st->stream);

  /* 6. Download updated positions/velocities & active contact count. */
  int32_t h_contacts = 0;
  st->pos.download(view.pos, size_t(n), st->stream);
  st->vel.download(view.vel, size_t(n), st->stream);
  if (view.prev_pos) {
    st->prev_pos.download(view.prev_pos, size_t(n), st->stream);
  }
  if (view.prev_vel) {
    st->prev_vel.download(view.prev_vel, size_t(n), st->stream);
  }
  st->contact_counter.download(&h_contacts, 1, st->stream);

  cudaEventRecord(st->ev_end, st->stream);
  const cudaError_t cerr = cudaStreamSynchronize(st->stream);
  if (cerr != cudaSuccess) {
    res.error = std::string("CUDA NeDO execution error: ") + cudaGetErrorString(cerr);
    return res;
  }

  float kern_ms = 0.0f, total_ms = 0.0f;
  cudaEventElapsedTime(&kern_ms, st->ev_start, st->ev_kernel_end);
  cudaEventElapsedTime(&total_ms, st->ev_start, st->ev_end);

  if (prof_enabled) {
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
                 "[NEDO_PROF] n=%d sub=%d it=%d | bp=%.2fms fem=%.2fms gnn=%.2fms col=%.2fms "
                 "dat=%.2fms other=%.2fms | kern=%.2fms d2h=%.2fms total=%.2fms\n",
                 n,
                 substeps,
                 iters,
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
  ok &= st.x_prop.ensure(size_t(n));
  ok &= st.H0.ensure(size_t(n) * 96);
  ok &= st.V.ensure(size_t(n) * 96);
  ok &= st.pool_accum.ensure(96);
  ok &= st.rms_stats.ensure(1);
  if (!ok) {
    r_error = "CUDA allocation/upload failed in raw GNN verification";
    return false;
  }

  launch_nedo_gnn_pass(&st, n, st.grad_bl.ptr, 0, max_log_scale, clamp_max_log_scale ? 1 : 0);

  const int b_v = (n + 255) / 256;
  kernel_nedo_emit_raw_update<<<b_v, 256, 0, st.stream>>>(
      n, st.direction.ptr, st.log_scale.ptr, st.x_prop.ptr);

  NedoRmsStats h_stats{};
  st.x_prop.download(r_update, size_t(n), st.stream);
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
