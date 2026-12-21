/* SPDX-FileCopyrightText: 2025 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "BLI_function_ref.hh"
#include "BLI_index_range.hh"
#include "BLI_span.hh"
#include "BLI_vector.hh"

#include "COM_context.hh"
#include "COM_node_operation.hh"

struct bNodeTree;

namespace blender::compositor {

/* Returns an instance of a new UndefinedNodeOperation for the given node. See the class for more
 * information, */
NodeOperation *get_undefined_node_operation(Context &context, const bNode &node);

/**
 * Pass each available output through from the input with the same socket name (when present).
 * Used for Geometry Repeat/Simulation zone boundary nodes in Image Process so evaluation does
 * not crash and color data can flow (with multi-iteration / sim cache support).
 */
NodeOperation *get_pass_through_matching_sockets_operation(Context &context, const bNode &node);

/** Run a schedule with its own Repeat feedback, including when groups nest. */
void image_process_evaluate_repeat_passes(int iterations, FunctionRef<void(int)> evaluate_pass);
/** Image Process Repeat zone: current iteration index for multi-pass evaluation. */
int image_process_get_repeat_iteration();

/**
 * Drop all Image Process Simulation zone GPU caches.
 * Must run before #GPU_exit — static maps hold Result textures that free Vulkan images.
 */
void image_process_clear_zone_caches();

/**
 * Image Process Bake Image: when false (normal cook), Bake Image does not write files and is not
 * scheduled as an output. Set true only while the Bake operator runs.
 */
void image_process_set_bake_write_enabled(bool enabled);
bool image_process_bake_write_enabled();

/**
 * Image Process Paint: force-schedule a Paint node so Color input cooks without Viewer.
 * Pass node_identifier 0 / clear() to disable.
 */
void image_process_set_paint_force_schedule(uint tree_session_uid, int node_identifier);
void image_process_clear_paint_force_schedule();
bool image_process_paint_force_schedule_active();
uint image_process_paint_force_tree_session_uid();
int image_process_paint_force_node_identifier();

/**
 * Image Process Cache Bake: force-schedule the active Cache target node (even if unconnected
 * downstream or inside a nested Node Group).
 */
void image_process_set_cache_bake_target(uint tree_session_uid, int node_identifier);
void image_process_clear_cache_bake_target();
bool image_process_cache_bake_active();
uint image_process_cache_bake_tree_session_uid();
int image_process_cache_bake_node_identifier();

/**
 * Image Process multi-frame fill start. Simulation uses single-slot feedback only (always
 * returns `target_frame` for sim). Fluid may still request a short fill window.
 */
int image_process_sim_resume_frame(const bNodeTree &ntree, int target_frame);

/**
 * Invalidate multi-frame fluid history after `keep_frame`. Simulation has no dense history.
 */
void image_process_sim_invalidate_after(const bNodeTree &ntree, int keep_frame);

/**
 * Contiguous frame ranges held in Fluid zone caches (Simulation no longer reports multi-frame).
 * Used to draw the purple timeline cache strip (TH_SIMULATED_FRAMES).
 */
Vector<IndexRange> image_process_sim_cached_frame_ranges();

/** Checkpoint frames only. Drawn as brighter ticks. */
Vector<IndexRange> image_process_sim_checkpoint_frame_ranges();

/**
 * Image Process partial cook: only schedule these terminal node identifiers (Viewer / File Output
 * / Bake). Empty filter = cook all demand roots (full dirty edit). Used so frame updates on a
 * Fluid branch do not re-evaluate independent Image Output modules.
 */
void image_process_set_terminal_filter(Span<int> node_identifiers);
void image_process_clear_terminal_filter();
bool image_process_terminal_filter_active();
bool image_process_terminal_filter_contains(int node_identifier);
/** Current partial-cook terminal identifiers (empty when filter inactive). */
Span<int> image_process_terminal_filter_get();

/** Call once at the start of each Image Process cook (clears stale sim input snapshots). */
void image_process_prepare_cook();

/** Active Image Process simulation namespace (root tree or nested group instance). */
void image_process_set_cook_tree_session_uid(uint session_uid);
uint image_process_cook_tree_session_uid();
uint image_process_group_instance_uid(uint parent_uid, int32_t node_id, uint group_uid);
void image_process_foreach_instance_uid(uint tree_uid, FunctionRef<void(uint)> fn);

/** Wipe Image Process Simulation feedback for one zone (by Output node id). */
void image_process_reset_sim_zone(uint session_uid, int32_t output_node_id);

/** Active Time Shift capture target node identifier (0 when inactive, thread-local). */
void image_process_set_timeshift_capture_node_id(int node_identifier);
int image_process_timeshift_capture_node_id();

/** Optional predicate allowing Image Process nodes (Cache hit / Time Shift) to skip unneeded
 * upstream branches in scheduler.cc::is_input_needed(). */
using ImageProcessInputSkipFn = bool (*)(const Context &context,
                                         const bNode &node,
                                         const bNodeSocket &input);
void image_process_set_input_skip_fn(ImageProcessInputSkipFn fn);
bool image_process_should_skip_input(const Context &context,
                                     const bNode &node,
                                     const bNodeSocket &input);

/** Optional hooks allowing Image Process static-frontier nodes to bypass execute() on cache hit
 * and memoize GPU-resident outputs across frames on cache miss. */
using ImageProcessStaticCacheLoadFn = bool (*)(const Context &context,
                                               const bNode &node,
                                               NodeOperation &operation);
using ImageProcessStaticCacheStoreFn = void (*)(const Context &context,
                                                const bNode &node,
                                                NodeOperation &operation);
void image_process_set_static_cache_fns(ImageProcessStaticCacheLoadFn load_fn,
                                        ImageProcessStaticCacheStoreFn store_fn);
bool image_process_try_load_static_cache(const Context &context,
                                         const bNode &node,
                                         NodeOperation &operation);
void image_process_store_static_cache(const Context &context,
                                      const bNode &node,
                                      NodeOperation &operation);

}  // namespace blender::compositor
