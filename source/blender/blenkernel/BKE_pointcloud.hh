/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * \ingroup bke
 * \brief General operations for point clouds.
 */

#include <cstdint>
#include <memory>
#include <vector>

#include "MEM_guardedalloc.h" /* For `MEM_CXX_CLASS_ALLOC_FUNCS`. */

#include "BLI_bounds_types.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_shared_cache.hh"
#include "BLI_string_ref.hh"

#include "BKE_bvh.hh"

#include "DNA_pointcloud_types.h"

namespace blender {

struct Depsgraph;
struct Main;
struct Object;
struct PointCloud;
struct Scene;
namespace bke::bake {
struct BakeMaterialsList;
}

namespace bke {

struct PointCloudGpuDisplayDesc {
  int particle_count = 0;
  float particle_radius = 0.015f;
  float dx = 0.03f;
  float bounds_min[3] = {0.0f, 0.0f, 0.0f};
  float bounds_max[3] = {0.0f, 0.0f, 0.0f};
  uint64_t snapshot_version = 0;
  bool has_velocity = false;
  float viscosity = 0.0f;
};

struct PointCloudGpuMaterialized {
  std::vector<float3> positions;
  std::vector<float3> velocities;
  std::vector<float> radii;
  float default_radius = 0.015f;
};

struct PointCloudGpuViewportCamera {
  int w = 0;
  int h = 0;
  float view_mat[16] = {};     /* view.viewmat() * ob_to_world (column-major) */
  float proj_mat[16] = {};     /* view.winmat() (column-major) */
  float inv_proj_mat[16] = {}; /* view.wininv() (column-major) */
  float sun_dir_view[3] = {0.5f, 0.7f, 0.5f};
  float sun_color[3] = {1.0f, 0.98f, 0.94f};
  float ambient_color[3] = {0.25f, 0.32f, 0.42f};
  float base_color[3] = {0.14f, 0.52f, 0.88f};
  float roughness = 0.08f;
  float transmission = 0.85f;
  float ior = 1.333f;
  float particle_radius = 0.015f;
  float viscosity = 0.0f;
  bool has_material_override = false;
  bool alpha_is_transmittance = false;
  bool reversed_z = false;
  bool smooth_surface = true;
};

struct PointCloudGpuInteropOps {
  void *(*vk_map_color)(uint64_t handle,
                        uint64_t bytes,
                        const unsigned char *uuid,
                        int w,
                        int h,
                        int bits,
                        uint64_t timeline_handle) = nullptr;
  void (*vk_unmap_color)(void *mapped) = nullptr;
  void *(*vk_map_depth)(uint64_t handle,
                        uint64_t bytes,
                        const unsigned char *uuid,
                        int w,
                        int h) = nullptr;
  void (*vk_unmap_depth)(void *mapped) = nullptr;
  void *(*gl_map_image)(uint32_t gl_tex_id, int bits, int is_depth) = nullptr;
  void (*gl_unmap_image)(void *mapped) = nullptr;
};

class PointCloudGpuDisplaySource {
 public:
  virtual ~PointCloudGpuDisplaySource() = default;
  virtual bool get_desc(PointCloudGpuDisplayDesc &r_desc) const = 0;
  virtual bool materialize_particles(PointCloudGpuMaterialized &r_out) const = 0;
  virtual bool materialize_into_pointcloud(PointCloud & /*r_pc*/) const
  {
    return false;
  }
  virtual PointCloudGpuInteropOps get_interop_ops() const
  {
    return PointCloudGpuInteropOps{};
  }
  virtual bool draw_viewport_vk(const PointCloudGpuViewportCamera & /*cam*/,
                                void * /*cuda_color*/,
                                uint64_t /*wait_value*/,
                                void * /*cuda_depth*/) const
  {
    return false;
  }
  virtual bool draw_viewport_gl(const PointCloudGpuViewportCamera & /*cam*/,
                                void * /*gl_color*/,
                                void * /*gl_depth*/) const
  {
    return false;
  }
  virtual bool draw_viewport_cpu(const PointCloudGpuViewportCamera & /*cam*/,
                                 float * /*out_rgba*/) const
  {
    return false;
  }
};

struct PointCloudRuntime {
  /**
   * A cache of bounds shared between data-blocks with unchanged positions and radii.
   * When data changes affect the bounds, the cache is "un-shared" with other geometries.
   * See #SharedCache comments.
   */
  mutable SharedCache<Bounds<float3>> bounds_cache;
  mutable SharedCache<Bounds<float3>> bounds_with_radius_cache;

  /** Stores weak references to material data blocks. */
  std::unique_ptr<bake::BakeMaterialsList> bake_materials;

  SharedCache<bke::bvh::Tree> bvh_cache;

  /** Optional GPU-resident particle display source (zero-copy CUDA FLIP viewport). */
  std::shared_ptr<const PointCloudGpuDisplaySource> gpu_display_source;

  MEM_CXX_CLASS_ALLOC_FUNCS("PointCloudRuntime");
};

PointCloud *pointcloud_new_no_attributes(PointCloudType type, int totpoint);

/**
 * Move all points by the same offset. Cached bounds are moved too, instead of being recomputed.
 */
void pointcloud_translate(PointCloud &pointcloud, const float3 &translation);

/** Wrap an existing GPU-resident PointCloud display source with a lazy object-space transform
 * or constant display radius override (zero D2H readback). */
std::shared_ptr<const PointCloudGpuDisplaySource> pointcloud_gpu_source_with_transform(
    std::shared_ptr<const PointCloudGpuDisplaySource> inner, const float4x4 &transform);
std::shared_ptr<const PointCloudGpuDisplaySource> pointcloud_gpu_source_with_radius(
    std::shared_ptr<const PointCloudGpuDisplaySource> inner, float radius);

}  // namespace bke

PointCloud *BKE_pointcloud_add(Main *bmain, const char *name);
PointCloud *BKE_pointcloud_new_nomain(PointCloudType type, int totpoint);
void BKE_pointcloud_nomain_to_pointcloud(PointCloud *pointcloud_src, PointCloud *pointcloud_dst);

bool BKE_pointcloud_attribute_required(const PointCloud *pointcloud, StringRef name);

void BKE_pointcloud_material_remap(PointCloud *pointcloud,
                                   const unsigned int *remap,
                                   int remap_num);

/**
 * Copy data from #src to #dst, except the geometry and attributes. Typically used to
 * copy high-level parameters when a geometry-altering operation creates a new point cloud
 * data-block.
 */
void pointcloud_copy_parameters(const PointCloud &src, PointCloud &dst);

void pointcloud_resize(PointCloud &pointcloud, int size);

/* Dependency Graph */

PointCloud *BKE_pointcloud_copy_for_eval(const PointCloud *pointcloud_src);

void BKE_pointcloud_data_update(Depsgraph *depsgraph, Scene *scene, Object *object);

/* Draw Cache */

enum {
  BKE_POINTCLOUD_BATCH_DIRTY_ALL = 0,
};

void BKE_pointcloud_batch_cache_dirty_tag(PointCloud *pointcloud, int mode);
void BKE_pointcloud_batch_cache_free(PointCloud *pointcloud);

extern void (*BKE_pointcloud_batch_cache_dirty_tag_cb)(PointCloud *pointcloud, int mode);
extern void (*BKE_pointcloud_batch_cache_free_cb)(PointCloud *pointcloud);
extern void (*BKE_gsplat_batch_cache_dirty_tag_cb)(PointCloud *pointcloud, int mode);
extern void (*BKE_gsplat_batch_cache_free_cb)(PointCloud *pointcloud);

namespace bke {
struct AttributeAccessorFunctions;
const AttributeAccessorFunctions &pointcloud_attribute_accessor_functions();
}  // namespace bke
}  // namespace blender
