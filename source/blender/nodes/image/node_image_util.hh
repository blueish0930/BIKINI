/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* IMAGE_NODES_MVP: image node utilities (poll / type base). */

/** \file
 * \ingroup nodes
 */

#pragma once

#include <optional>

#include "BLI_function_ref.hh"
#include "BLI_string_ref.hh"

#include "DNA_node_types.h"

#include "BKE_node_legacy_types.hh"

#include "node_util.hh"

#include "NOD_image.hh"
#include "NOD_menu_value.hh"
#include "NOD_register.hh"
#include "NOD_socket.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_search_link.hh"

namespace blender {

bool img_node_poll_default(const bke::bNodeType *ntype,
                           const bNodeTree *ntree,
                           const char **r_disabled_hint);

void img_node_type_base(bke::bNodeType *ntype,
                        UString idname,
                        std::optional<int16_t> legacy_type = std::nullopt);

namespace nodes::node_image_cache_cc {
void free_session_caches();
bool should_skip_upstream_image_input(const compositor::Context &context,
                                      const bNode &node,
                                      StringRef input_identifier);
Vector<int2> get_cache_node_frame_ranges(const bNodeTree &ntree);
void pack_caches_for_save(Main &bmain);
void cleanup_packed_caches_after_save(Main &bmain);
void unpack_caches_after_load(Main &bmain);
}

namespace nodes::node_image_ocean_evaluate_cc {
void free_session_caches();
}

namespace nodes::node_image_write_at_pixel_cc {
void free_session_caches();
}

namespace nodes::node_image_geo_to_adjacency_cc {
void free_session_caches();
}

namespace nodes::node_image_time_shift_cc {
bool should_skip_upstream_image_input(const compositor::Context &context, const bNode &node);
}

namespace gpu {
class Shader;
class StorageBuf;
}

/** Cache a dynamically built GTE compute shader by string key; freed in #image_process_clear_session_caches. */
gpu::Shader *gte_cached_compute_shader(StringRef key_str, FunctionRef<gpu::Shader *()> build);
void gte_free_compute_shader_cache();

/**
 * GPU Union-Find connected-component labeling on `keys_ssbo` (uint[W*H], 0 = background).
 * Writes dense 0..num_regions-1 labels (0xFFFFFFFFu = background) into `labels_ssbo`.
 */
uint32_t gte_gpu_ccl_compact(gpu::StorageBuf *keys_ssbo,
                             gpu::StorageBuf *labels_ssbo,
                             int2 size,
                             bool use_diagonals);

bool image_nodes_eval_timeshift_subgraph(Main &bmain,
                                         Scene &scene,
                                         bNodeTree &ntree,
                                         int target_frame,
                                         int2 resolution,
                                         int capture_node_id);

}  // namespace blender
