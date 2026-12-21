/* SPDX-License-Identifier: GPL-2.0-or-later */
#pragma once
#include <cstdint>

namespace blender::geometry {
/* Borrowed, read-only CUDA pointers. The consumer enqueues its final read
 * before returning; the producer retains the allocation across that stream. */
struct PyroBrickView {
  int device, count;
  int bounds[6];
  float origin[3], dx;
  const int32_t *coords;
  const float *density, *temperature, *fuel, *flame, *vx, *vy, *vz;
};
using PyroBrickConsumer = bool (*)(const PyroBrickView &, void *);
bool pyro_cuda_visit_bricks(uint64_t id, void *stream, PyroBrickConsumer consume, void *user);
bool pyro_visit_bricks(uint64_t id, void *stream, PyroBrickConsumer consume, void *user);
}

