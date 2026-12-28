/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/**
 * Shared Geometry & GPU Cache for BIKINI GPU Texture Editor (GTE).
 *
 * Provides:
 *  1. Unified ImageCameraData (perspective / orthographic / [-1, 1] image space).
 *  2. GN evaluation LRU cache keyed by
 *     (nested_tree_uid, tree_content_hash, group_input_hash, scene_deps_hash).
 *  3. Persistent GPU Mesh cache (indexed corner VBO + triangle IBO + on-demand attribute VBOs)
 *     keyed by geometry content hash, freed deterministically before GPU_exit.
 *  4. Persistent Geo SDF primitive + GPU VBO cache keyed by geometry content hash.
 */

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "BLI_map.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "BKE_geometry_set.hh"

#include "GPU_index_buffer.hh"
#include "GPU_storage_buffer.hh"
#include "GPU_vertex_buffer.hh"

namespace blender {
struct Collection;
struct Depsgraph;
struct Mesh;
struct Object;
struct Scene;
struct bNode;
struct bNodeTree;
}  // namespace blender

namespace blender::nodes::image_geometry_cache {

/* -------------------------------------------------------------------- */
/** \name Unified Camera Data
 * \{ */

struct ImageCameraData {
  /** World space -> Camera / View space. */
  float4x4 view_matrix = float4x4::identity();
  /** Camera / View space -> Clip space ([-1, 1] NDC). */
  float4x4 proj_matrix = float4x4::identity();
  /** Combined World -> Clip matrix (proj_matrix * view_matrix). */
  float4x4 view_proj_matrix = float4x4::identity();
  /** Inverse of view_proj_matrix (Clip -> World). */
  float4x4 inv_view_proj_matrix = float4x4::identity();

  float near_clip = 0.1f;
  float far_clip = 100.0f;
  int2 resolution = int2(1024, 1024);

  bool is_ortho = true;
  bool is_image_space = true;

  float3 camera_pos = float3(0.0f, 0.0f, 1.0f);
  float3 camera_forward = float3(0.0f, 0.0f, -1.0f);

  uint64_t hash() const;
};

/**
 * Default GTE [-1, 1] orthographic image-space camera (Houdini COP-style):
 * World X,Y in [-1, 1] maps directly to NDC [-1, 1], looking down -Z.
 */
ImageCameraData image_camera_ortho_image_space(int2 resolution,
                                               float near_clip = -1000.0f,
                                               float far_clip = 1000.0f);

/**
 * Unit-square [0, 1] orthographic camera:
 * World X,Y in [0, 1] maps to NDC [-1, 1], looking down -Z.
 */
ImageCameraData image_camera_ortho_unit_square(int2 resolution,
                                               float near_clip = -1000.0f,
                                               float far_clip = 1000.0f);

/**
 * Build ImageCameraData from a Blender Camera Object (supports both Perspective and Orthographic
 * cameras, lens, ortho_scale, sensor fit, shift, clip_start/clip_end).
 * Falls back to image_camera_ortho_image_space if camera_ob is null or not OB_CAMERA.
 */
ImageCameraData image_camera_from_object(const Object *camera_ob,
                                         int2 resolution,
                                         const Depsgraph *depsgraph = nullptr);

/**
 * Build an orthographic camera framing world-space bounds along a view direction.
 * \param fit_mode: 0 = Fit Uniform (preserve aspect), 1 = Fill/Stretch, 2 = Fit X, 3 = Fit Y.
 */
ImageCameraData image_camera_ortho_bounds(const float3 &bounds_min,
                                          const float3 &bounds_max,
                                          const float3 &view_dir,
                                          const float3 &up_dir,
                                          int2 resolution,
                                          float padding = 1.05f,
                                          int fit_mode = 0);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Content Hashing
 * \{ */

/** Fast deterministic content hash for a nested GeometryNodeTree (nodes, values, links, iface). */
uint64_t compute_node_tree_content_hash(const bNodeTree &tree);

/** Hash of host node input socket defaults + optional evaluated scalar values. */
uint64_t compute_host_node_inputs_hash(const bNode &host_node);

/**
 * Hash of scene dependencies (current frame, referenced Objects/Collections transforms and
 * evaluated geometry versions).
 */
uint64_t compute_scene_deps_hash(const Scene *scene,
                                 const Depsgraph *depsgraph,
                                 const bNodeTree *geo_tree = nullptr,
                                 const Object *explicit_object = nullptr,
                                 const Collection *explicit_collection = nullptr);

/** Content hash for a Mesh (topology, positions, corners, triangles). */
uint64_t compute_mesh_hash(const Mesh &mesh);

/** Content hash for a GeometrySet (mesh, curves, pointcloud, instances). */
uint64_t compute_geometry_hash(const bke::GeometrySet &geometry);

/** \} */

/* -------------------------------------------------------------------- */
/** \name GN Evaluation LRU Cache
 * \{ */

struct GeometryEvalCacheKey {
  uint nested_tree_uid = 0;
  uint64_t tree_content_hash = 0;
  uint64_t group_input_hash = 0;
  uint64_t scene_deps_hash = 0;
  bool as_points = false;

  bool operator==(const GeometryEvalCacheKey &other) const = default;
  uint64_t hash() const;
};

/** Look up cached GeometrySet; promotes entry in LRU order on hit. */
std::optional<bke::GeometrySet> lookup_eval_geometry(const GeometryEvalCacheKey &key);

/** Store evaluated GeometrySet in LRU cache (takes ownership of direct data, strips GPU batches). */
void store_eval_geometry(const GeometryEvalCacheKey &key, bke::GeometrySet geometry);

/** Remove all cached entries for a specific nested GeometryNodeTree UID. */
void invalidate_tree_eval_cache(uint nested_tree_uid);

/** Cache statistics (primarily for tests & diagnostics). */
struct GeometryCacheStats {
  uint64_t eval_hits = 0;
  uint64_t eval_misses = 0;
  uint64_t gpu_mesh_hits = 0;
  uint64_t gpu_mesh_misses = 0;
  uint64_t geo_sdf_hits = 0;
  uint64_t geo_sdf_misses = 0;
};

GeometryCacheStats get_cache_stats();
void reset_cache_stats();

/** \} */

/* -------------------------------------------------------------------- */
/** \name Persistent GPU Mesh Cache
 * \{ */

/**
 * Corner-indexed GPU mesh buffers cached persistently by mesh content hash.
 * Vertex buffers have length `corners_num`; `ibo` indexes into corners using `mesh.corner_tris()`.
 * Supports Point, Face, and Corner domain attributes cleanly (including UV seams & split normals).
 */
struct GPUMeshCacheEntry {
  uint64_t mesh_hash = 0;
  int corners_num = 0;
  int tris_num = 0;
  float3 bounds_min = float3(0.0f);
  float3 bounds_max = float3(0.0f);

  /** Base VBO: `pos` (float3) + `nor` (float3) per corner. */
  gpu::VertBuf *base_vbo = nullptr;
  /** Indexed triangle buffer (3 * tris_num corner indices). */
  gpu::IndexBuf *ibo = nullptr;

  /** On-demand per-attribute float4 VBOs keyed by attribute name (corner-aligned). */
  Map<std::string, gpu::VertBuf *> attr_vbos;
  /** On-demand UV float2 VBOs keyed by UV attribute name (corner-aligned). */
  Map<std::string, gpu::VertBuf *> uv_vbos;
  /** On-demand per-attribute float4 SSBOs keyed by attribute name (corner-aligned). */
  Map<std::string, gpu::StorageBuf *> attr_ssbos;
  /** On-demand UV float2 SSBOs keyed by UV attribute name (corner-aligned). */
  Map<std::string, gpu::StorageBuf *> uv_ssbos;

  GPUMeshCacheEntry() = default;
  ~GPUMeshCacheEntry();

  GPUMeshCacheEntry(const GPUMeshCacheEntry &) = delete;
  GPUMeshCacheEntry &operator=(const GPUMeshCacheEntry &) = delete;

  /** Explicitly discard GPU buffers while a GPU context is active. */
  void release_gpu_resources();

  /**
   * Ensure a corner-aligned float4 VBO exists for the named attribute on `mesh`
   * (reads Point, Face, or Corner domain and widens to float4).
   */
  gpu::VertBuf *ensure_attribute_vbo(const Mesh &mesh,
                                     StringRef attr_name,
                                     const char *vbo_attr_name = "attr_val");

  /** Ensure a corner-aligned float4 SSBO exists for the named attribute on `mesh`. */
  gpu::StorageBuf *ensure_attribute_ssbo(const Mesh &mesh, StringRef attr_name);

  /**
   * Ensure a corner-aligned float2 VBO exists for the named UV attribute on `mesh`.
   */
  gpu::VertBuf *ensure_uv_vbo(const Mesh &mesh, StringRef uv_name);

  /** Ensure a corner-aligned float2 SSBO exists for the named UV attribute on `mesh`. */
  gpu::StorageBuf *ensure_uv_ssbo(const Mesh &mesh, StringRef uv_name);
};

/**
 * Lookup or upload indexed GPU mesh buffers for `mesh` (requires active GPU context).
 * Returns nullptr if mesh has no triangles or no GPU context is active.
 */
std::shared_ptr<GPUMeshCacheEntry> get_or_create_gpu_mesh(const Mesh &mesh,
                                                          uint64_t *r_mesh_hash = nullptr);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Persistent Geo SDF Primitive + VBO Cache
 * \{ */

struct GeoSDFCacheEntry {
  uint64_t geometry_hash = 0;

  /* 2D XY mode cached primitives + VBO (built lazily on first 2D XY use). */
  bool has_2d_prims = false;
  Vector<float2> fill_tris; /* UV [0, 1] triplets */
  Vector<float2> segs;      /* UV [0, 1] pairs */
  Vector<float2> points;    /* UV [0, 1] points */

  /** Persistent NDC [-1, 1] VBO for `fill_tris` (resolution-independent). */
  gpu::VertBuf *fill_ndc_vbo = nullptr;

  /* 3D Position mode cached flat BVH2 + primitives + SSBOs (built lazily on first 3D use). */
  bool has_3d_bvh = false;
  /** Packed triangle BVH2 nodes: 2 float4s per node (bmin + left/first, bmax + count). */
  Vector<float4> tri_bvh_nodes;
  /** Triangle vertices in leaf order: 3 float4s per triangle (v0, v1, v2). */
  Vector<float4> tri_verts;
  int tri_count = 0;

  /** Packed sphere BVH2 nodes: 2 float4s per node
   *  (bmin + packed(count[31:27], has_fallback[26], idx/first[25:0]), bmax + max_attr_r). */
  Vector<float4> pt_bvh_nodes;
  /** Sphere primitives in leaf order: float4(cx, cy, cz, attr_radius or -1.0f for fallback). */
  Vector<float4> pt_spheres;
  int pt_count = 0;

  gpu::StorageBuf *tri_bvh_ssbo = nullptr;
  gpu::StorageBuf *tri_vert_ssbo = nullptr;
  gpu::StorageBuf *pt_bvh_ssbo = nullptr;
  gpu::StorageBuf *pt_sphere_ssbo = nullptr;

  GeoSDFCacheEntry() = default;
  ~GeoSDFCacheEntry();

  GeoSDFCacheEntry(const GeoSDFCacheEntry &) = delete;
  GeoSDFCacheEntry &operator=(const GeoSDFCacheEntry &) = delete;

  void release_gpu_resources();
  gpu::VertBuf *ensure_fill_ndc_vbo();
  bool ensure_3d_ssbos();
};

std::shared_ptr<GeoSDFCacheEntry> lookup_geo_sdf_cache(uint64_t geometry_hash);
void store_geo_sdf_cache(std::shared_ptr<GeoSDFCacheEntry> entry);

/** \} */

/* -------------------------------------------------------------------- */
/** \name Lifecycle Cleanup
 * \{ */

/**
 * Release all cached GeometrySets and GPU buffers.
 * MUST be called before GPU_exit (from image_process_clear_session_caches) and on file load/undo.
 */
void clear_all_caches();

/* -------------------------------------------------------------------- */
/** \name Rasterize Setup Attachment (carried on GeometrySet across GTE)
 * \{ */

enum class RasterizeSpace : int {
  World = 0,
  UV = 1,
  Camera = 2,
};

enum class RasterizeFitMode : int {
  Manual = 0,
  FitUniform = 1,
  Stretch = 2,
};

enum class RasterizeFaceCull : int {
  None = 0,
  Back = 1,
  Front = 2,
};

enum class RasterizeDepthMode : int {
  Closest = 0,
  Farthest = 1,
};

enum class RasterizeBlendMode : int {
  Replace = 0,
  Additive = 1,
};

struct RasterizeSetupData {
  RasterizeSpace space = RasterizeSpace::World;
  RasterizeFitMode fit_mode = RasterizeFitMode::Manual;
  float3 ray_origin = float3(0.0f, 0.0f, 0.0f);
  float3 ray_direction = float3(0.0f, 0.0f, -1.0f);
  float size = 2.0f;
  std::string uv_map;
  bool flatten_uv_z = true;
  const Object *camera = nullptr;
  RasterizeFaceCull face_cull = RasterizeFaceCull::None;
  RasterizeDepthMode depth_mode = RasterizeDepthMode::Closest;
  RasterizeBlendMode blend_mode = RasterizeBlendMode::Replace;
};

void store_rasterize_setup(const std::shared_ptr<const bke::GeometrySet> &geo,
                           const RasterizeSetupData &setup);
std::optional<RasterizeSetupData> lookup_rasterize_setup(const bke::GeometrySet *geo);

/* -------------------------------------------------------------------- */
/** \name Runtime Bundle Attribute Signature Cache (per tree/node)
 * \{ */

struct BundleAttrSigItem {
  std::string name;
  int socket_type = 0; /* eNodeSocketDatatype */

  bool operator==(const BundleAttrSigItem &other) const = default;
};

/**
 * Store the latest runtime-evaluated Bundle attribute signature for a GTE node
 * (Rasterize Geometry, Rasterize Curves, Point Stamp). Returns true if the signature changed.
 */
bool store_node_bundle_signature(uint32_t tree_uid,
                                 int32_t node_id,
                                 Span<BundleAttrSigItem> items);

/** Lookup the latest runtime Bundle attribute signature for a GTE node (if evaluated). */
std::optional<Vector<BundleAttrSigItem>> lookup_node_bundle_signature(uint32_t tree_uid,
                                                                      int32_t node_id);

/** \} */

/** \} */

/** \} */

}  // namespace blender::nodes::image_geometry_cache
