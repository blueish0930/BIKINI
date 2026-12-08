/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <climits>
#include <cstdint>
#include <memory>

#include "BLI_implicit_sharing.hh"
#include "BLI_math_color.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_set.hh"
#include "BLI_vector.hh"

#include "DNA_color_types.h"
#include "DNA_scene_types.h"

#include "NOD_geometry_nodes_bundle.hh"

#include "COM_context.hh"
#include "COM_domain.hh"
#include "COM_result.hh"

#include "GPU_context.hh"
#include "GPU_texture.hh"

namespace blender::nodes::pyro3d {

class PyroField3D : public ImplicitSharingMixin {
 public:
  int3 res = int3(0);
  gpu::TextureFormat gpu_fmt = gpu::TextureFormat::SFLOAT_16;
  int channels = 1;
  gpu::Texture *gpu_tex = nullptr;
  mutable Vector<float> cpu_data;

  PyroField3D() = default;
  ~PyroField3D() override = default;

  static ImplicitSharingPtr<PyroField3D> create_gpu(int3 res,
                                                    gpu::TextureFormat fmt,
                                                    bool clear_zero);
  static ImplicitSharingPtr<PyroField3D> create_cpu(int3 res, int channels, bool clear_zero);

  bool has_gpu() const
  {
    return gpu_tex != nullptr;
  }

  bool has_cpu() const
  {
    return !cpu_data.is_empty();
  }

  gpu::Texture *ensure_gpu() const;
  Span<float> ensure_cpu() const;

 private:
  void delete_self() override;
};

using PyroField3DPtr = ImplicitSharingPtr<const PyroField3D>;

class PyroVolumeData : public nodes::BundleItemInternalValueMixin {
 public:
  int3 res = int3(96, 96, 96);
  bool ground_collision = true;
  float ground_height = 0.05f;
  int boundary_mode = 0;

  PyroField3DPtr density;
  PyroField3DPtr temperature;
  PyroField3DPtr fuel;
  PyroField3DPtr flame;
  PyroField3DPtr velocity;
  PyroField3DPtr divergence;

  PyroVolumeData() = default;
  explicit PyroVolumeData(const int3 r) : res(r) {}

  StringRefNull type_name() const override
  {
    return "Pyro Volume 3D";
  }

 private:
  void delete_self() override
  {
    density.reset();
    temperature.reset();
    fuel.reset();
    flame.reset();
    velocity.reset();
    divergence.reset();
    delete this;
  }
};

using PyroVolumeDataPtr = ImplicitSharingPtr<const PyroVolumeData>;

/** Create a zero/empty 3D pyro volume metadata container (fields default to null/zero). */
PyroVolumeDataPtr create_volume(int3 res,
                                bool ground_collision = true,
                                float ground_height = 0.05f,
                                int boundary_mode = 0);

/** Shallow copy of PyroVolumeDataPtr into a new mutable handle reusing shared unchanged fields. */
ImplicitSharingPtr<PyroVolumeData> clone_volume_mutable(const PyroVolumeData &src);

/** Extract 3D Pyro volume from a Bundle compositor Result (returns nullptr if empty/unlinked). */
PyroVolumeDataPtr extract_volume(const compositor::Result &bundle_result);

/** Store a 3D Pyro volume handle inside a Bundle compositor Result. */
void store_volume(compositor::Context &context,
                  compositor::Result &out_bundle_result,
                  const PyroVolumeDataPtr &volume);

/** Cross-frame persistent 3D Pyro simulation session state. */
struct Pyro3DSimSession {
  int last_solved = INT_MIN;
  int input_frame = INT_MIN;
  Set<int> solved_frames;
  PyroVolumeDataPtr committed;
  PyroVolumeDataPtr input_snapshot;
};

Pyro3DSimSession &lookup_or_add_session(uint session_uid, int32_t output_node_id);
Pyro3DSimSession *lookup_session_ptr(uint session_uid, int32_t output_node_id);
void prepare_cook();
void reset_zone(uint session_uid, int32_t output_node_id);
void free_session_caches();
int resume_frame(const bNodeTree &ntree,
                 const Scene &scene,
                 int target_frame,
                 const Set<int> *demanded_nodes = nullptr);
bool should_hold_solved_frame(uint session_uid,
                              int32_t output_node_id,
                              int frame,
                              const Scene &scene);

/** Sanitize isotropic/bounded voxel resolution [32..160]. */
inline int3 sanitize_voxel_res(const int res_dim)
{
  const int r = std::clamp(res_dim, 16, 160);
  return int3(r, r, r);
}

/* --------------------------------------------------------------------
 * 3D Pyro Micro-Solver & Renderer Operations (GPU Compute + CPU Fallback)
 * -------------------------------------------------------------------- */

PyroVolumeDataPtr emit_3d(compositor::Context &context,
                          const PyroVolumeData *in_vol,
                          int3 default_res,
                          int shape,
                          float3 center,
                          float3 radius,
                          int mode,
                          float amount,
                          float dens_scale,
                          float temp_scale,
                          float fuel_scale,
                          float div_scale,
                          float radial_burst,
                          float3 src_vel,
                          float vel_noise,
                          float noise_scale,
                          float noise_amp,
                          float noise_seed);

PyroVolumeDataPtr combustion_3d(compositor::Context &context,
                                const PyroVolumeData &in_vol,
                                float ignition_temp,
                                float burn_rate,
                                float smoke_emit,
                                float heat_emit,
                                float expansion,
                                float flame_decay,
                                float dt);

PyroVolumeDataPtr buoyancy_3d(compositor::Context &context,
                              const PyroVolumeData &in_vol,
                              float buoyancy,
                              float gravity,
                              float ambient_temp,
                              float3 dir,
                              float dt);

PyroVolumeDataPtr turbulence_3d(compositor::Context &context,
                                const PyroVolumeData &in_vol,
                                float strength,
                                float scale,
                                int octaves,
                                float roughness,
                                float time,
                                int control_mode,
                                float dt);

PyroVolumeDataPtr disturbance_3d(compositor::Context &context,
                                 const PyroVolumeData &in_vol,
                                 float strength,
                                 float scale,
                                 bool rotate_only,
                                 float seed,
                                 int control_mode,
                                 float dt);

PyroVolumeDataPtr dissipate_3d(compositor::Context &context,
                               const PyroVolumeData &in_vol,
                               int target_field,
                               float rate,
                               int control_mode,
                               float ctrl_min,
                               float ctrl_max,
                               bool invert_ctrl,
                               float min_val,
                               float dt);

PyroVolumeDataPtr advect_3d(compositor::Context &context,
                            const PyroVolumeData &in_vol,
                            int target_field,
                            bool maccormack,
                            int boundary_mode,
                            float dt,
                            float dissipation);

PyroVolumeDataPtr step_solver_3d(compositor::Context &context,
                                 const PyroVolumeData &in_vol,
                                 bool advect,
                                 bool project,
                                 bool ground_collision,
                                 float ground_height,
                                 int boundary_mode,
                                 int substeps,
                                 float dt,
                                 bool maccormack,
                                 float vorticity,
                                 int mg_vcycles,
                                 float vel_diss,
                                 float field_diss,
                                 float temp_cool);

void render_light_3d(compositor::Context &context,
                     const compositor::Domain &domain,
                     const PyroVolumeData &in_vol,
                     float3 light_dir,
                     compositor::Color light_col,
                     float light_int,
                     compositor::Color amb_col,
                     float amb_int,
                     compositor::Color smoke_col,
                     float shadow_dens,
                     float density_scale,
                     float flame_int,
                     float temp_scale,
                     float scatter_glow,
                     float scatter_radius,
                     float ao_strength,
                     float cam_yaw_deg,
                     float cam_pitch_deg,
                     float cam_dist,
                     float cam_fov_deg,
                     float3 target_offset,
                     int steps,
                     float jitter_seed,
                     compositor::Result *out_col,
                     compositor::Result *out_a);

void render_preview_slice_3d(compositor::Context &context,
                             const compositor::Domain &domain,
                             const PyroVolumeData &in_vol,
                             float slice_z,
                             compositor::Result *out_d,
                             compositor::Result *out_t,
                             compositor::Result *out_fl);

}  // namespace blender::nodes::pyro3d
