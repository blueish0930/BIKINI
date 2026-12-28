/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "NOD_bundle_type.hh"

namespace blender::nodes::mpm_bundles {

const FlatBundleTypePtr &mpm_container_bundle_type();
const FlatBundleTypePtr &mpm_material_bundle_type();
const FlatBundleTypePtr &mpm_source_bundle_type();
const FlatBundleTypePtr &mpm_collider_bundle_type();
const FlatBundleTypePtr &mpm_force_bundle_type();
const FlatBundleTypePtr &mpm_state_bundle_type();
const NestedBundleTypePtr &mpm_world_bundle_type();

void register_mpm_bundle_types();

}  // namespace blender::nodes::mpm_bundles
