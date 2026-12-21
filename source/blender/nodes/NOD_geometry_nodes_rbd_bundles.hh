/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "NOD_bundle_type.hh"

namespace blender::nodes::rbd_bundles {

const FlatBundleTypePtr &rbd_bodies_bundle_type();
const FlatBundleTypePtr &rbd_constraints_bundle_type();
const FlatBundleTypePtr &rbd_state_bundle_type();
const NestedBundleTypePtr &rbd_world_bundle_type();

void register_rbd_bundle_types();

}  // namespace blender::nodes::rbd_bundles
