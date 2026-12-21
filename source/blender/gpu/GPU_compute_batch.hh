/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <cstdint>
#include <functional>
#include <memory>

#include "BLI_function_ref.hh"

namespace blender::gpu {
class Texture;

/* A scope local to a single compute evaluation. Readbacks complete before the scope
 * ends, so CPU consumers always see the current frame. Never retain caller buffers. */
class ComputeBatch {
 public:
  using Publish = std::function<void(FunctionRef<void(float *)>)>;
  using Timing = std::function<void(int64_t)>;

  bool allow_readback = true;
  static thread_local ComputeBatch *active;
  static std::unique_ptr<ComputeBatch> create(bool profile);
  virtual ~ComputeBatch() = default;
  virtual int timestamp() = 0;
  virtual void measure(int start, Timing callback) = 0;
  virtual bool read_rgba(Texture *texture, Publish publish) = 0;
  virtual void finish() = 0;
};
}  // namespace blender::gpu
