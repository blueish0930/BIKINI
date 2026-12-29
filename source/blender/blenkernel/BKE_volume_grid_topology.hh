/* SPDX-License-Identifier: GPL-2.0-or-later */
#pragma once

#include <cstdint>

namespace blender::bke::volume_grid {

/* Optional interface for immutable, lazy GPU grids with leaf-only topology.
 * Bounds use the same inclusive index space as the corresponding OpenVDB tree. */
struct VolumeLeafStats {
  int64_t count;
  int min[3], max[3];
};

class VolumeLeafStatsProvider {
 public:
  virtual ~VolumeLeafStatsProvider() = default;
  virtual bool leaf_stats(VolumeLeafStats &r_stats) const = 0;
};

}  // namespace blender::bke::volume_grid
