/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 */

#pragma once

#include "NOD_bundle_type.hh"

namespace blender::nodes::pyro_bundles {

const FlatBundleTypePtr &pyro_domain_bundle_type();
const FlatBundleTypePtr &pyro_source_bundle_type();
const FlatBundleTypePtr &pyro_combustion_bundle_type();
const FlatBundleTypePtr &pyro_shaping_bundle_type();
const FlatBundleTypePtr &pyro_collider_bundle_type();
const FlatBundleTypePtr &pyro_state_bundle_type();
const NestedBundleTypePtr &pyro_world_bundle_type();

void register_pyro_bundle_types();

}  // namespace blender::nodes::pyro_bundles
