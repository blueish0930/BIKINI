/* SPDX-License-Identifier: GPL-2.0-or-later */
#pragma once
#include <cstdint>
namespace brickfx {
/* Standalone optional export, so a host can still load the prior API table. */
struct LeafStats {
  unsigned long long count;
  int lo[3], hi[3];
};
using QueryLeafStats = int (*)(const void *, LeafStats *);
enum Kind { BURST, EMIT, BURN, BUOY, TURB, DIST, FADE, ADVECT };
struct Command {
  int kind;
  float p[32];
};
struct StepStats {
  int substeps = 0, cycles = 0, active = 0;
  float residual = 0, speed = 0, density = 0, temperature = 0;
  uint64_t bytes = 0;
};
struct Step {
  int resolution, frame, ground, walls, substeps, cycles, advect, project, correct;
  float dt, vort, drag, fade, cool;
  // GN supplies physical lengths in solver order. Image nodes use unit domains.
  float extent[3] = {1, 1, 1};
  float time = 0, cfl = 0, fuel_loss = 0, flame_loss = 0;
  int max_substeps = 1;
  StepStats *stats = nullptr;
  int advect_reflect = 0, tile_padding = 1;
};
struct Camera {
  int w, h, slice, legacy;
  float pos[3], forward[3], right[3], up[3], sun[3], light[3], ambient[3], smoke[3];
  float fov, shadow, density, fire, temp, scatter, radius, ao, steps, z;
  /* Optional Pyro Bake Volume custom shading (active when use_custom_shading != 0). */
  int use_custom_shading, fire_source, fire_color_mode;
  float density_min, density_max, fire_min, fire_max, fire_sharpness;
  float scatter_color[3];
  float fire_ramp[32 * 3];
};
struct Ingest {
  int resolution, count, convert_z_up;
  int bounds[6];
  float origin[3], dx;
  float scale_to_gte;
  float gcent[3];
  float dens_scale, temp_scale, flame_scale;
  float ob_to_world[16];
  float world_to_ob[16];
  const int32_t *coords;
  const float *density, *temperature, *flame, *vx, *vy, *vz;
};
struct Camera3D {
  int w, h, alpha_is_transmittance, legacy;
  float ndc_to_domain[16];
  float sun[3], light[3], ambient[3], smoke[3];
  float shadow, density, fire, temp, scatter, radius, ao, steps;
  /* Optional Pyro Bake Volume custom shading (active when use_custom_shading != 0). */
  int use_custom_shading, fire_source, fire_color_mode;
  float density_min, density_max, fire_min, fire_max, fire_sharpness;
  float scatter_color[3];
  float fire_ramp[32 * 3];
};
struct ExternalPoint {
  float pos[4];
  float src[4];
  float vel[4];  // normalized velocity, prescribed divergence (1/s)
  float flame, padding[3];
};
struct ColliderTri {
  float v0[3], v1[3], v2[3];
  float vel0[3], vel1[3], vel2[3];
  float bmin[3], bmax[3];
};
struct ColliderBvhNode {
  float bmin[3], bmax[3];
  int left;   /* >= 0: left child index; < 0: -(first_tri + 1) */
  int right;  /* if leaf (left < 0): tri_count; else right child index */
};
struct ColliderMesh {
  const ColliderBvhNode *nodes;
  int node_count;
  const ColliderTri *tris;
  int tri_count;
  float bmin[3], bmax[3];
  float avg_vel[3];
  float solid_offset;
  float friction;
  int animated;
};
struct Api {
  int version;
  void *(*solve)(const void *, const Step *, const Command *, int);
  int (*draw)(const void *, const Camera *, float *, float *, float *, void *, uint64_t);
  void *(*map_image)(uint64_t, uint64_t, const unsigned char *, int, int, int, uint64_t);
  void (*unmap_image)(void *);
  void (*release)(void *);
  void *(*ingest)(const Ingest *);
  void *(*solve_ex)(const void *, const Step *, const Command *, int, const ExternalPoint *, int);
  void *(*map_depth)(uint64_t, uint64_t, const unsigned char *, int, int);
  void (*unmap_depth)(void *);
  int (*draw_3d)(const void *, const Camera3D *, void *, uint64_t, void *, float *);
  int (*get_info)(const void *, int *, int *, float *);
  int (*readback_bricks)(const void *, int *, int *, int32_t *, uint16_t *, uint16_t *);
  int (*snapshot_display)(const void *,
                          int *,
                          int *,
                          int *,
                          float *,
                          int32_t *,
                          uint32_t *,
                          uint64_t *);
  void *(*restore_display)(int,
                           int,
                           int,
                           float,
                           const int32_t *,
                           const uint32_t *,
                           const uint64_t *);
  void *(*solve_full)(const void *,
                      const Step *,
                      const Command *,
                      int,
                      const ExternalPoint *,
                      int,
                      const ColliderMesh *,
                      int);
  void *(*map_gl_image)(uint32_t, int, int);
  void (*unmap_gl_image)(void *);
  int (*draw_3d_gl)(const void *, const Camera3D *, void *, void *);
  int (*sample_points)(const void *handle,
                       int channel,
                       int interpolation,
                       const float *domain_min,
                       const float *domain_max,
                       const float *positions_xyz,
                       int count,
                       float *out_values);
  int (*scatter_points)(const void *handle,
                        int channel,
                        int mode,
                        float density_or_threshold,
                        const float *spacing_xyz,
                        int seed,
                        const float *domain_min,
                        const float *domain_max,
                        int max_points,
                        float *out_positions_xyz,
                        int *out_count);
};
using Load = const Api *(*)(int);
constexpr int version = 0x2212000B;
} // namespace brickfx
