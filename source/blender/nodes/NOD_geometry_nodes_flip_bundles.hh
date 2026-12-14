/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "NOD_bundle_type.hh"

namespace blender::nodes::flip_bundles {

const FlatBundleTypePtr &flip_domain_bundle_type();
const FlatBundleTypePtr &flip_source_bundle_type();
const FlatBundleTypePtr &flip_boundary_bundle_type();
const FlatBundleTypePtr &flip_collider_bundle_type();
const FlatBundleTypePtr &flip_force_bundle_type();
const FlatBundleTypePtr &flip_viscosity_bundle_type();
const FlatBundleTypePtr &flip_surface_tension_bundle_type();
const FlatBundleTypePtr &flip_particle_control_bundle_type();
const FlatBundleTypePtr &flip_state_bundle_type();
const NestedBundleTypePtr &flip_world_bundle_type();

void register_flip_bundle_types();

}  // namespace blender::nodes::flip_bundles
