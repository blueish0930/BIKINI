/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <climits>
#include <cstdint>
#include <string>

#include "BLI_map.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_set.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "DNA_node_types.h"
#include "DNA_scene_types.h"

#include "BKE_node.hh"

#include "COM_context.hh"
#include "COM_node_operation.hh"
#include "COM_result.hh"

#include "GPU_context.hh"
#include "GPU_texture.hh"

#include "WM_types.hh"

struct bContext;
struct wmOperator;

namespace blender::nodes::image_sim_zone {

struct SimZoneKey {
  uint session_uid = 0;
  int32_t output_node_id = 0;

  uint64_t hash() const
  {
    return get_default_hash(session_uid, output_node_id);
  }

  friend bool operator==(const SimZoneKey &a, const SimZoneKey &b)
  {
    return a.session_uid == b.session_uid && a.output_node_id == b.output_node_id;
  }
};

/**
 * Durable cross-frame simulation field payload.
 * Stores standalone GPU_texture_create_2d() textures (NEVER compositor::Result, which holds a
 * stack-scoped Context* that dies at the end of cook_once()) or CPU byte copies / single values.
 */
struct SimFieldPayload {
  compositor::ResultType type = compositor::ResultType::Color;
  int2 size = int2(0);
  bool is_single = false;
  gpu::Texture *gpu_tex = nullptr;
  gpu::TextureFormat gpu_fmt = gpu::TextureFormat::SFLOAT_16_16_16_16;
  Vector<uint8_t> bytes;

  SimFieldPayload() = default;
  ~SimFieldPayload()
  {
    clear();
  }
  SimFieldPayload(const SimFieldPayload &) = delete;
  SimFieldPayload &operator=(const SimFieldPayload &) = delete;
  SimFieldPayload(SimFieldPayload &&other) noexcept
      : type(other.type),
        size(other.size),
        is_single(other.is_single),
        gpu_tex(other.gpu_tex),
        gpu_fmt(other.gpu_fmt),
        bytes(std::move(other.bytes))
  {
    other.gpu_tex = nullptr;
    other.size = int2(0);
    other.is_single = false;
  }
  SimFieldPayload &operator=(SimFieldPayload &&other) noexcept
  {
    if (this != &other) {
      clear();
      type = other.type;
      size = other.size;
      is_single = other.is_single;
      gpu_tex = other.gpu_tex;
      gpu_fmt = other.gpu_fmt;
      bytes = std::move(other.bytes);
      other.gpu_tex = nullptr;
      other.size = int2(0);
      other.is_single = false;
    }
    return *this;
  }

  bool empty() const
  {
    if (gpu_tex != nullptr) {
      return false;
    }
    return bytes.is_empty();
  }

  void clear()
  {
    if (gpu_tex != nullptr) {
      if (GPU_context_active_get() != nullptr) {
        GPU_texture_free(gpu_tex);
      }
      gpu_tex = nullptr;
    }
    bytes.clear();
    size = int2(0);
    is_single = false;
  }
};

struct SimZoneCache {
  int last_solved = INT_MIN;
  int input_frame = INT_MIN;
  int2 eval_resolution = int2(0);
  Set<int> solved_frames;
  Map<std::string, SimFieldPayload> input_snapshot;
  Map<std::string, SimFieldPayload> feedback;
};

/** Call once per cook (from image_nodes_evaluate.cc) to clear within-cook input snapshots. */
void prepare_cook();

/** Free all GPU/CPU zone feedback textures while GPU context is alive (exit/load/undo). */
void free_session_caches();

/** Clear feedback cache for a single simulation zone (Reset Simulation button). */
void reset_zone(uint session_uid, int32_t output_node_id);

/** Stable non-zero cache key for a simulation zone's persistent GPU multigrid pyramid. */
inline uint64_t zone_mg_cache_key(const uint session_uid, const int32_t output_node_id)
{
  const uint64_t key = (uint64_t(session_uid) << 32) | uint64_t(uint32_t(output_node_id));
  return (key == 0) ? 1ULL : key;
}

/** True if this zone already solved `frame` (> start_frame) and should hold its cached output. */
bool should_hold_solved_frame(uint session_uid,
                              int32_t output_node_id,
                              int frame,
                              const Scene &scene,
                              int2 expected_resolution = int2(0));

/** Emit a cached feedback field directly onto a zone Output socket when holding the same frame. */
bool emit_cached_feedback_socket(compositor::NodeOperation &op,
                                 uint session_uid,
                                 int32_t output_node_id,
                                 const char *socket_id);

/** Lookup or create the cache entry for a zone. */
SimZoneCache &lookup_or_add_cache(uint session_uid, int32_t output_node_id);

/** Lookup existing cache entry (or nullptr). */
SimZoneCache *lookup_cache_ptr(uint session_uid, int32_t output_node_id);

/** Clear a single cache entry's contents. */
void clear_cache(SimZoneCache &cache);

/** Scene FPS helper. */
float scene_fps(const Scene &scene);

/** Scene simulation start frame (respects preview range). */
int scene_sim_start_frame(const Scene &scene);

/** Owner tree session_uid with fallback to active cook tree session_uid. */
uint node_tree_session_uid(const bNode &node);

/** Capture a compositor Result (GPU texture, CPU buffer, or single value) into a durable payload. */
bool capture_result(compositor::Context &context,
                    compositor::Result &input,
                    SimFieldPayload &payload);

/** Load a durable payload into a freshly allocated Result in the current context. */
bool load_payload(compositor::Context &context,
                  const SimFieldPayload &payload,
                  compositor::Result &output);

/** Allocate a zero single value matching the output ResultType. */
void allocate_zero_output(compositor::Result &out_result);

/**
 * Compute Delta Time output for a simulation zone input node and handle start-frame/rewind reset.
 * Returns true if the current frame is at or before start_frame (cold-start / reset frame).
 */
bool begin_input_frame(compositor::NodeOperation &op,
                       uint session_uid,
                       int32_t output_node_id,
                       int frame);

/**
 * Emit a stateful socket on a Simulation Zone Input node:
 * loads durable feedback on frame > start_frame, or external initial value on start/cold frame.
 */
void emit_stateful_input_socket(compositor::NodeOperation &op,
                                uint session_uid,
                                int32_t output_node_id,
                                int frame,
                                bool at_start,
                                const char *socket_id);

/**
 * Emit a live external socket on a Simulation Zone Input node (e.g. Obstacle Mask, Source,
 * Feed/Kill Rate) — always reads external input every frame.
 */
void emit_external_input_socket(compositor::NodeOperation &op, const char *socket_id);

/** Store a computed Result into the zone's durable feedback slot for `socket_id`. */
void store_feedback_field(compositor::Context &context,
                          uint session_uid,
                          int32_t output_node_id,
                          int frame,
                          const char *socket_id,
                          compositor::Result &value);

/** Clear within-cook input snapshots after Output finishes storing feedback. */
void finish_output_frame(uint session_uid, int32_t output_node_id);

/** Shared poll/exec helpers for N-panel "Reset Simulation" button operators. */
bool reset_active_zone_poll(bContext *C, UString input_idname, UString output_idname);

wmOperatorStatus reset_active_zone_exec(bContext *C,
                                        wmOperator *op,
                                        UString input_idname,
                                        UString output_idname,
                                        const char *zone_label);

/**
 * Shared GPU geometric Multigrid pressure projection (Red-Black Gauss-Seidel V-cycles +
 * multi-pass collocated/obstacle correction).
 *
 * boundary_mode: 0 = Open (Dirichlet p=0 on domain borders), 1 = Closed (Neumann dp/dn=0, v_n=0).
 * extra_div (optional): physical target divergence rate in 1/sec (scaled internally by 1/H).
 * obs_mask / obs_vel (optional): solid obstacle mask (>0.5) and velocity.
 */
bool project_velocity_multigrid_gpu(compositor::Context &context,
                                    const compositor::Domain &domain,
                                    const compositor::Result &in_vel,
                                    const compositor::Result *extra_div,
                                    const compositor::Result *obs_mask,
                                    const compositor::Result *obs_vel,
                                    int total_vcycles,
                                    int boundary_mode,
                                    compositor::Result &out_vel,
                                    compositor::Result *out_pressure = nullptr,
                                    compositor::Result *out_div = nullptr,
                                    float axisymmetry = 0.0f,
                                    float axis_x = 0.5f,
                                    uint64_t mg_cache_key = 0);

/** CPU fallback mirror of `project_velocity_multigrid_gpu` with identical Batty obstacle weights. */
void project_velocity_multigrid_cpu(compositor::Context &context,
                                    const compositor::Domain &domain,
                                    const compositor::Result &in_vel,
                                    const compositor::Result *extra_div,
                                    const compositor::Result *obs_mask,
                                    const compositor::Result *obs_vel,
                                    int total_vcycles,
                                    int boundary_mode,
                                    compositor::Result &out_vel,
                                    compositor::Result *out_pressure = nullptr,
                                    compositor::Result *out_div = nullptr,
                                    float axisymmetry = 0.0f,
                                    float axis_x = 0.5f);

/**
 * Shared GPU advection helper supporting MacCormack (2nd-order limited) and RK2 CFL
 * semi-Lagrangian advection for Float, Float2, and Color fields.
 */
bool advect_field_gpu(compositor::Context &context,
                      const compositor::Domain &domain,
                      const compositor::Result &in_field,
                      const compositor::Result &vel,
                      float dt,
                      float dissipation,
                      bool use_maccormack,
                      compositor::Result &out_field,
                      int boundary_mode = 0);

/** Return sorted merged inclusive [start_frame, end_frame] cached ranges for all sim zones in
 * `ntree` (used by the Timeline editor to draw the purple simulation cache bar). */
Vector<int2> get_sim_cached_frame_ranges(const bNodeTree &ntree);

/**
 * Shared GPU Vorticity Confinement (Fedkiw-Stam-Jensen 2001):
 * amplifies small-scale curl vortices right before Multigrid pressure projection.
 */
bool apply_vorticity_confinement_gpu(compositor::Context &context,
                                     const compositor::Domain &domain,
                                     const compositor::Result &in_vel,
                                     float vorticity,
                                     float dt,
                                     compositor::Result &out_vel,
                                     const compositor::Result *obs_mask = nullptr);

/* --------------------------------------------------------------------
 * Staggered MAC Grid Solvers (GPU + CPU fallback)
 * u-faces have size (W+1, H), v-faces have size (W, H+1).
 * -------------------------------------------------------------------- */

bool mac_from_collocated_gpu(compositor::Context &context,
                             const compositor::Domain &domain,
                             const compositor::Result &v_new,
                             const compositor::Result *base_u,
                             const compositor::Result *base_v,
                             const compositor::Result *v_ref,
                             int boundary_mode,
                             compositor::Result &out_u,
                             compositor::Result &out_v);

bool mac_to_collocated_gpu(compositor::Context &context,
                           const compositor::Domain &domain,
                           const compositor::Result &in_u,
                           const compositor::Result &in_v,
                           compositor::Result &out_vel);

bool project_velocity_mac_gpu(compositor::Context &context,
                              const compositor::Domain &domain,
                              const compositor::Result &in_u,
                              const compositor::Result &in_v,
                              const compositor::Result *extra_div,
                              const compositor::Result *obs_mask,
                              const compositor::Result *obs_vel,
                              int total_vcycles,
                              int boundary_mode,
                              compositor::Result &out_u,
                              compositor::Result &out_v,
                              float axisymmetry = 0.0f,
                              float axis_x = 0.5f,
                              const compositor::Result *warm_p = nullptr,
                              compositor::Result *out_p = nullptr,
                              uint64_t mg_cache_key = 0,
                              bool reuse_weights = false);

bool apply_viscosity_mac_gpu(compositor::Context &context,
                             const compositor::Domain &domain,
                             const compositor::Result &in_u,
                             const compositor::Result &in_v,
                             float viscosity,
                             float dt,
                             int boundary_mode,
                             const compositor::Result *obs_mask,
                             const compositor::Result *obs_vel,
                             compositor::Result &out_u,
                             compositor::Result &out_v);

bool advect_field_mac_gpu(compositor::Context &context,
                          const compositor::Domain &domain,
                          const compositor::Result &in_field,
                          const compositor::Result &in_u,
                          const compositor::Result &in_v,
                          float dt,
                          float dissipation,
                          bool use_maccormack,
                          compositor::Result &out_field,
                          int boundary_mode = 0,
                          const compositor::Result *obs_mask = nullptr);

bool advect_velocity_mac_gpu(compositor::Context &context,
                             const compositor::Domain &domain,
                             const compositor::Result &in_u,
                             const compositor::Result &in_v,
                             float dt,
                             float damping,
                             bool use_maccormack,
                             int boundary_mode,
                             compositor::Result &out_u,
                             compositor::Result &out_v,
                             const compositor::Result *obs_mask = nullptr,
                             const compositor::Result *obs_vel = nullptr,
                             const compositor::Result *advect_u = nullptr,
                             const compositor::Result *advect_v = nullptr);

bool reflect_velocity_mac_gpu(compositor::Context &context,
                              const compositor::Domain &domain,
                              const compositor::Result &mid_u,
                              const compositor::Result &mid_v,
                              const compositor::Result &half_u,
                              const compositor::Result &half_v,
                              int boundary_mode,
                              const compositor::Result *obs_mask,
                              compositor::Result &out_u,
                              compositor::Result &out_v);

bool apply_vorticity_mac_gpu(compositor::Context &context,
                             const compositor::Domain &domain,
                             const compositor::Result &in_u,
                             const compositor::Result &in_v,
                             float vorticity,
                             float dt,
                             int boundary_mode,
                             const compositor::Result *obs_mask,
                             compositor::Result &out_u,
                             compositor::Result &out_v);

void mac_from_collocated_cpu(compositor::Context &context,
                             const compositor::Domain &domain,
                             const compositor::Result &v_new,
                             const compositor::Result *base_u,
                             const compositor::Result *base_v,
                             const compositor::Result *v_ref,
                             int boundary_mode,
                             compositor::Result &out_u,
                             compositor::Result &out_v);

void mac_to_collocated_cpu(compositor::Context &context,
                           const compositor::Domain &domain,
                           const compositor::Result &in_u,
                           const compositor::Result &in_v,
                           compositor::Result &out_vel);

void project_velocity_mac_cpu(compositor::Context &context,
                              const compositor::Domain &domain,
                              const compositor::Result &in_u,
                              const compositor::Result &in_v,
                              const compositor::Result *extra_div,
                              const compositor::Result *obs_mask,
                              const compositor::Result *obs_vel,
                              int total_vcycles,
                              int boundary_mode,
                              compositor::Result &out_u,
                              compositor::Result &out_v,
                              float axisymmetry = 0.0f,
                              float axis_x = 0.5f,
                              const compositor::Result *warm_p = nullptr,
                              compositor::Result *out_p = nullptr);

void apply_viscosity_mac_cpu(compositor::Context &context,
                             const compositor::Domain &domain,
                             const compositor::Result &in_u,
                             const compositor::Result &in_v,
                             float viscosity,
                             float dt,
                             int boundary_mode,
                             const compositor::Result *obs_mask,
                             const compositor::Result *obs_vel,
                             compositor::Result &out_u,
                             compositor::Result &out_v);

void advect_field_mac_cpu(compositor::Context &context,
                          const compositor::Domain &domain,
                          const compositor::Result &in_field,
                          const compositor::Result &in_u,
                          const compositor::Result &in_v,
                          float dt,
                          float dissipation,
                          bool use_maccormack,
                          compositor::Result &out_field,
                          int boundary_mode = 0);

void advect_velocity_mac_cpu(compositor::Context &context,
                             const compositor::Domain &domain,
                             const compositor::Result &in_u,
                             const compositor::Result &in_v,
                             float dt,
                             float damping,
                             bool use_maccormack,
                             int boundary_mode,
                             compositor::Result &out_u,
                             compositor::Result &out_v);

void apply_vorticity_mac_cpu(compositor::Context &context,
                             const compositor::Domain &domain,
                             const compositor::Result &in_u,
                             const compositor::Result &in_v,
                             float vorticity,
                             float dt,
                             int boundary_mode,
                             const compositor::Result *obs_mask,
                             compositor::Result &out_u,
                             compositor::Result &out_v);

bool resample_field_gpu(compositor::Context &context,
                        const compositor::Domain &dst_domain,
                        const compositor::Result &in_field,
                        compositor::Result &out_field,
                        float scale = 1.0f);

void resample_field_cpu(compositor::Context &context,
                        const compositor::Domain &dst_domain,
                        const compositor::Result &in_field,
                        compositor::Result &out_field,
                        float scale = 1.0f);

struct CPUResultView {
  compositor::Result downloaded;
  const compositor::Result *ptr = nullptr;
  CPUResultView(compositor::Context &context, const compositor::Result &src)
      : downloaded(context, src.type(), src.precision())
  {
    if (src.is_allocated() && !src.is_single_value() && src.is_stored_on_gpu()) {
      downloaded = src.download_to_cpu();
      ptr = &downloaded;
    }
    else {
      ptr = &src;
    }
  }
  ~CPUResultView()
  {
    if (downloaded.is_allocated()) {
      downloaded.release();
    }
  }
  const compositor::Result &get() const
  {
    return *ptr;
  }
};

struct AdjacencyMaps {
  compositor::Result adj_uv;
  compositor::Result mask;
  compositor::Result seam_mask;
  compositor::Result seam_angle;
  bool valid = false;

  explicit AdjacencyMaps(compositor::Context &context)
      : adj_uv(context, compositor::ResultType::Float3, compositor::ResultPrecision::Full),
        mask(context, compositor::ResultType::Float, compositor::ResultPrecision::Full),
        seam_mask(context, compositor::ResultType::Float, compositor::ResultPrecision::Full),
        seam_angle(context, compositor::ResultType::Float, compositor::ResultPrecision::Full)
  {
    adj_uv.set_reference_count(1);
    mask.set_reference_count(1);
    seam_mask.set_reference_count(1);
    seam_angle.set_reference_count(1);
  }

  void release()
  {
    if (adj_uv.is_allocated()) {
      adj_uv.release();
    }
    if (mask.is_allocated()) {
      mask.release();
    }
    if (seam_mask.is_allocated()) {
      seam_mask.release();
    }
    if (seam_angle.is_allocated()) {
      seam_angle.release();
    }
    valid = false;
  }
};

/** Extract UV Adjacency Bundle textures (AdjacencyUV, Mask, SeamMask, SeamAngle) for solvers. */
AdjacencyMaps extract_adjacency_maps(compositor::Context &context,
                                     const compositor::Result *bundle_in,
                                     bool upload_for_gpu);

bool adj_advect_field_gpu(compositor::Context &context,
                          const compositor::Domain &domain,
                          const compositor::Result &in_field,
                          const compositor::Result &vel,
                          const AdjacencyMaps &adj,
                          float dt,
                          float dissipation,
                          bool is_vector,
                          bool use_maccormack,
                          int boundary_mode,
                          compositor::Result &out_field);

bool adj_project_velocity_gpu(compositor::Context &context,
                              const compositor::Domain &domain,
                              const compositor::Result &in_vel,
                              const compositor::Result *extra_div,
                              const compositor::Result *obs_mask,
                              const compositor::Result *obs_vel,
                              const AdjacencyMaps &adj,
                              int total_vcycles,
                              int boundary_mode,
                              compositor::Result &out_vel);

bool adj_apply_vorticity_gpu(compositor::Context &context,
                             const compositor::Domain &domain,
                             const compositor::Result &in_vel,
                             const compositor::Result *obs_mask,
                             const AdjacencyMaps &adj,
                             float vorticity,
                             float dt,
                             compositor::Result &out_vel);

bool adj_apply_viscosity_gpu(compositor::Context &context,
                             const compositor::Domain &domain,
                             const compositor::Result &in_vel,
                             const compositor::Result *obs_mask,
                             const compositor::Result *obs_vel,
                             const AdjacencyMaps &adj,
                             float viscosity,
                             float dt,
                             compositor::Result &out_vel);

bool adj_extrapolate_field_gpu(compositor::Context &context,
                               const compositor::Domain &domain,
                               const compositor::Result &in_field,
                               const AdjacencyMaps &adj,
                               bool is_vector,
                               compositor::Result &out_field);

void adj_advect_field_cpu(compositor::Context &context,
                          const compositor::Domain &domain,
                          const compositor::Result &in_field,
                          const compositor::Result &vel,
                          const AdjacencyMaps &adj,
                          float dt,
                          float dissipation,
                          bool is_vector,
                          bool use_maccormack,
                          int boundary_mode,
                          compositor::Result &out_field);

void adj_project_velocity_cpu(compositor::Context &context,
                              const compositor::Domain &domain,
                              const compositor::Result &in_vel,
                              const compositor::Result *extra_div,
                              const compositor::Result *obs_mask,
                              const compositor::Result *obs_vel,
                              const AdjacencyMaps &adj,
                              int total_vcycles,
                              int boundary_mode,
                              compositor::Result &out_vel);

void adj_apply_vorticity_cpu(compositor::Context &context,
                             const compositor::Domain &domain,
                             const compositor::Result &in_vel,
                             const compositor::Result *obs_mask,
                             const AdjacencyMaps &adj,
                             float vorticity,
                             float dt,
                             compositor::Result &out_vel);

void adj_apply_viscosity_cpu(compositor::Context &context,
                             const compositor::Domain &domain,
                             const compositor::Result &in_vel,
                             const compositor::Result *obs_mask,
                             const compositor::Result *obs_vel,
                             const AdjacencyMaps &adj,
                             float viscosity,
                             float dt,
                             compositor::Result &out_vel);

void adj_extrapolate_field_cpu(compositor::Context &context,
                               const compositor::Domain &domain,
                               const compositor::Result &in_field,
                               const AdjacencyMaps &adj,
                               bool is_vector,
                               compositor::Result &out_field);

}  // namespace blender::nodes::image_sim_zone
