/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup geo
 *
 * Pure C++17 NeDO (Neural Deformable Optimizer) binary weight loader, symmetric CSR mesh graph
 * builder, exact CPU GNN forward pass, and multi-threaded CPU NeDO physics fallback.
 *
 * Kept 100% pure C++17 (no BLI/BKE headers) so it can be shared between Blender (`bf_geometry`)
 * and standalone verification harnesses.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "deformable_cuda.hh"

namespace blender::geometry::nedo {

struct NedoWeightsHeader {
  char magic[8]; /* "NEDOWGT\0" */
  uint32_t version;
  uint32_t width;
  uint32_t depth;
  uint32_t in_dim;
  uint32_t out_dim;
  uint32_t mlp_mult;
  uint32_t num_tensors;
  float initial_scale;
  float layer_norm_eps;
  uint32_t total_floats;
};
static_assert(sizeof(NedoWeightsHeader) == 48, "NedoWeightsHeader must be 48 bytes");

/** Byte/float offsets into `NedoWeights::raw_floats` for every tensor (depth >= 1). */
struct NedoBlockOffsets {
  size_t norm1_w = 0;
  size_t norm1_b = 0;
  size_t proj_w = 0;
  size_t proj_b = 0;
  size_t norm2_w = 0;
  size_t norm2_b = 0;
  size_t mlp0_w = 0;
  size_t mlp0_b = 0;
  size_t mlp2_w = 0;
  size_t mlp2_b = 0;
};

struct NedoTensorLayout {
  size_t enc0_w = 0;
  size_t enc0_b = 0;
  size_t enc2_w = 0;
  size_t enc2_b = 0;
  std::vector<NedoBlockOffsets> blocks;
  size_t out_norm_w = 0;
  size_t out_norm_b = 0;
  size_t dir0_w = 0;
  size_t dir0_b = 0;
  size_t dir2_w = 0;
  size_t dir2_b = 0;
  size_t scl0_w = 0;
  size_t scl0_b = 0;
  size_t scl2_w = 0;
  size_t scl2_b = 0;
  size_t total_floats = 0;
};

struct NedoWeights {
  NedoWeightsHeader header{};
  NedoTensorLayout layout;
  std::vector<float> raw_floats;
  uint64_t version_id = 0;
  std::string source_path;

  cuda::DeformableNedoWeightsView as_view() const
  {
    cuda::DeformableNedoWeightsView v;
    v.width = header.width;
    v.depth = header.depth;
    v.in_dim = header.in_dim;
    v.out_dim = header.out_dim;
    v.mlp_mult = header.mlp_mult;
    v.initial_scale = header.initial_scale;
    v.layer_norm_eps = header.layer_norm_eps;
    v.version_id = version_id;
    v.raw_floats = raw_floats.empty() ? nullptr : raw_floats.data();
    v.total_floats = raw_floats.size();
    return v;
  }
};

/** Symmetric CSR graph (undirected mesh edges + self-loops) and unique undirected surface edges. */
struct NedoMeshGraph {
  int32_t num_verts = 0;
  std::vector<int32_t> row_ptr;
  std::vector<int32_t> neighbors;
  std::vector<float> inv_degree;
  std::vector<int32_t> edge_v0;
  std::vector<int32_t> edge_v1;

  cuda::DeformableNedoGraphView as_view() const
  {
    cuda::DeformableNedoGraphView v;
    v.num_verts = num_verts;
    v.row_ptr = row_ptr.empty() ? nullptr : row_ptr.data();
    v.neighbors = neighbors.empty() ? nullptr : neighbors.data();
    v.inv_degree = inv_degree.empty() ? nullptr : inv_degree.data();
    v.num_edges = int32_t(edge_v0.size());
    v.edge_v0 = edge_v0.empty() ? nullptr : edge_v0.data();
    v.edge_v1 = edge_v1.empty() ? nullptr : edge_v1.data();
    return v;
  }
};

/** Compute deterministic tensor float offsets from a weights header. */
NedoTensorLayout compute_nedo_tensor_layout(const NedoWeightsHeader &hdr);

/** Resolve user-provided or default bundled path to `nedo_weights.bin`. */
std::string resolve_default_nedo_weights_path(const std::string &user_path);

/** Load and validate `nedo_weights.bin` from disk into `r_weights`. */
bool load_nedo_weights_from_file(const std::string &path,
                                 NedoWeights &r_weights,
                                 std::string &r_error);

/** Thread-safe cached loader returning a shared immutable `NedoWeights` instance. */
std::shared_ptr<const NedoWeights> get_cached_nedo_weights(const std::string &user_path,
                                                           std::string &r_resolved_path,
                                                           std::string &r_error);

/** Build symmetric CSR mesh graph (u->v, v->u, and self-loop i->i) from raw undirected edges. */
void build_nedo_mesh_graph_from_edges(int32_t num_verts,
                                      const std::vector<std::pair<int32_t, int32_t>> &edges,
                                      NedoMeshGraph &r_graph);

/** Build symmetric CSR mesh graph + unique surface edges from `DeformableCudaHostView`. */
void build_nedo_mesh_graph_from_view(const cuda::DeformableCudaHostView &view,
                                     NedoMeshGraph &r_graph);

/**
 * Exact CPU NeDO GNN forward pass in raw NeDO Y-up space (matches PyTorch checkpoint to < 1e-5).
 * Writes `r_update[N]`, `r_next_log_scale[3]`, and optional `*r_grad_rms`.
 */
void nedo_gnn_forward_cpu(const NedoWeights &weights,
                          const NedoMeshGraph &graph,
                          const cuda::DeformableCudaVec3 *grad,
                          const cuda::DeformableCudaVec3 *last_grad,
                          const cuda::DeformableCudaVec3 *last_update,
                          const uint8_t *pinned,
                          const float log_scale_in[3],
                          float max_log_scale,
                          bool clamp_max_log_scale,
                          cuda::DeformableCudaVec3 *r_update,
                          float r_next_log_scale[3],
                          float *r_grad_rms = nullptr);

/**
 * Pure C++17 CPU fallback executing one full NeDO frame (substeps, analytical energy gradients,
 * Z-up <-> Y-up swizzle, GNN forward pass, optional DAT truncation, and velocity finish).
 */
cuda::DeformableCudaStepResult deformable_nedo_cpu_step(std::shared_ptr<void> &cpu_handle,
                                                        bool topology_dirty,
                                                        const cuda::DeformableCudaParams &params,
                                                        const NedoWeights &weights,
                                                        const NedoMeshGraph &graph,
                                                        cuda::DeformableCudaHostView &view);

/**
 * High-level unified NeDO step entry point (manages cached weights, symmetric CSR graph, and
 * CUDA/CPU resident state inside `nedo_handle`).
 */
cuda::DeformableCudaStepResult deformable_nedo_dispatch_step(
    std::shared_ptr<void> &nedo_handle,
    bool topology_dirty,
    bool allow_cuda,
    const std::string &weights_path,
    const cuda::DeformableCudaParams &params,
    cuda::DeformableCudaHostView &view,
    bool &r_used_cuda);

}  // namespace blender::geometry::nedo
