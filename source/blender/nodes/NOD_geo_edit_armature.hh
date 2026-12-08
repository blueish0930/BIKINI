/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <optional>

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_set.hh"

namespace blender {

struct bNode;
struct bNodeTree;

namespace nodes {

void edit_armature_cache_geometry(const bNodeTree &tree,
                                  const bNode &node,
                                  bke::GeometrySet geometry);

std::optional<bke::GeometrySet> edit_armature_copy_cached_geometry(const bNodeTree &tree,
                                                                   const bNode &node);

void edit_armature_clear_cache(const bNodeTree &tree, const bNode &node);

void edit_armature_free_all_caches();

/** Returns true if the node currently holds a committed armature edit result. */
bool edit_armature_has_result(const bNode &node);

/** Build a new ArmatureGeometry from the node's stored edit result, if any. */
std::optional<bke::ArmatureGeometry> edit_armature_copy_result(const bNode &node);

/** Store a committed ArmatureGeometry into the node (pass nullptr to reset/clear). */
void edit_armature_set_result(bNode &node, const bke::ArmatureGeometry *armature);

bool is_edit_armature_node(const bNode &node);

}  // namespace nodes
}  // namespace blender
