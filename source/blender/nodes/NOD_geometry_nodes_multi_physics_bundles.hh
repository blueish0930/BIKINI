/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

#pragma once

#include "NOD_bundle_type.hh"

namespace blender::nodes::multi_physics_bundles {

const FlatBundleTypePtr &multi_physics_state_bundle_type();
const NestedBundleTypePtr &multi_physics_world_bundle_type();

void register_multi_physics_bundle_types();

}  // namespace blender::nodes::multi_physics_bundles
