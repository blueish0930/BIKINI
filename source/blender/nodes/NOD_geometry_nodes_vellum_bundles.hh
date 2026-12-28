/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "NOD_bundle_type.hh"

namespace blender::nodes::vellum_bundles {

const FlatBundleTypePtr &vellum_body_bundle_type();
const FlatBundleTypePtr &vellum_constraint_bundle_type();
const FlatBundleTypePtr &vellum_collider_bundle_type();
const FlatBundleTypePtr &vellum_force_bundle_type();
const FlatBundleTypePtr &vellum_property_bundle_type();
const FlatBundleTypePtr &vellum_state_bundle_type();
const NestedBundleTypePtr &vellum_world_bundle_type();

void register_vellum_bundle_types();

}  // namespace blender::nodes::vellum_bundles
